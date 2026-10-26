"""One seed/architecture, validation-only selection, bounded training and diagnostics."""
from collections import Counter
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler
from .data import EpisodeDataset, write_json
from .policy import (Config, Policy, joint_loss, action_gate_loss, component_log_prob,
                     decode_candidate, sample_action, save_checkpoint, load_checkpoint,
                     initialize_from_sequences)
from .sequence import Sequence, compile_sequence


class BalancedActWaitSampler(Sampler):
    """Visit every ACT row once and pair it with one seeded WAIT row per epoch."""

    def __init__(self, dataset, *, seed=0):
        self.act = [i for i, row in enumerate(dataset.rows) if row.get("kind") == "act"]
        self.wait = [i for i, row in enumerate(dataset.rows) if row.get("kind") == "wait"]
        if not self.act or not self.wait:
            raise ValueError("action-gated training requires both ACT and WAIT episodes")
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return 2*len(self.act)

    def __iter__(self):
        rng = random.Random(self.seed+self.epoch)
        self.epoch += 1
        acts = self.act.copy()
        rng.shuffle(acts)
        waits = (rng.sample(self.wait, len(acts)) if len(self.wait) >= len(acts)
                 else rng.choices(self.wait, k=len(acts)))
        return iter([index for pair in zip(acts, waits) for index in pair])


def _optimizer(model, continuous_lr):
    continuous_layers = [model.coordinates, model.duration]
    if model.delay is not None:
        continuous_layers.append(model.delay)
    if model.gaps is not None:
        continuous_layers.append(model.gaps)
    continuous = [parameter for layer in continuous_layers for parameter in layer.parameters()]
    continuous_ids = {id(parameter) for parameter in continuous}
    other = [parameter for parameter in model.parameters() if id(parameter) not in continuous_ids]
    return torch.optim.AdamW((dict(params=other, lr=3e-4),
                              dict(params=continuous, lr=continuous_lr)))


def _confusion_add(counts, labels, predictions):
    for actual, predicted in zip(labels.reshape(-1).tolist(), predictions.reshape(-1).tolist()):
        counts[(int(actual >= .5), int(predicted >= .5))] += 1


def _confusion_dict(counts):
    return dict(true_positive=counts[(1, 1)], false_positive=counts[(0, 1)],
                true_negative=counts[(0, 0)], false_negative=counts[(1, 0)])


def fit(dataset_path, out, *, device="cpu", epochs=100, small=False, max_seconds=3600,
        continuous_lr=3e-4, on_commit=lambda: None):
    from .data import read_json
    if read_json(dataset_path).get('schema') == 'scene_dataset_v3':
        from .plan_training import fit_plans
        return fit_plans(dataset_path,out,device=device,epochs=epochs,max_seconds=max_seconds,
                         continuous_lr=continuous_lr,on_commit=on_commit)
    if not 1 <= epochs <= 100 or not 0 < max_seconds <= 86400:
        raise ValueError("1–100 epochs and a finite time cap required")
    if not np.isfinite(continuous_lr) or continuous_lr <= 0:
        raise ValueError("continuous_lr must be finite and positive")
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    train = EpisodeDataset(dataset_path, "train")
    schema = train.manifest.get("schema")
    if schema not in ("scene_dataset_v1", "scene_dataset_v2"):
        raise ValueError("unsupported scene dataset schema")
    gated = schema == "scene_dataset_v2"
    cfg = Config(**train.manifest["capacity"],
                 **(dict(width=64, layers=1) if small else {}), action_gate=gated)
    train.cfg = cfg
    validation = EpisodeDataset(dataset_path, "validation", cfg)
    if gated:
        # Check the training contract before initializing or creating the output directory.
        train_sampler = BalancedActWaitSampler(train, seed=0)
        if any(row.get("kind") not in ("act", "wait") for row in train.rows):
            raise ValueError("v2 training episodes must declare kind='act' or kind='wait'")
        if not any(row.get("kind") == "act" for row in validation.rows):
            raise ValueError("v2 validation requires at least one ACT episode for checkpoint selection")
        if not any(row.get("kind") == "wait" for row in validation.rows):
            raise ValueError("v2 validation requires at least one WAIT episode for gate evaluation")
    else:
        train_sampler = None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    model = Policy(cfg).to(device)
    initial_rows = ([row for row in train.rows if row.get("kind") == "act"] if gated else train.rows)
    seeds = initialize_from_sequences(
        model, [Sequence.from_dict(row["sequence"]) for row in initial_rows if row.get("sequence") is not None])
    optimizer = _optimizer(model, continuous_lr)
    if gated:
        batches = DataLoader(train, batch_size=8, sampler=train_sampler)
    else:
        batches = DataLoader(train, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0))
    val_batches = DataLoader(validation, batch_size=8)
    seed_rows = ([row for row in train.rows if row.get("kind") == "act"] if gated else train.rows)
    provenance = dict(counts=dict(Counter(r["provenance"] for r in train.rows)),
                      view=train.manifest["view"], dataset=str(Path(dataset_path).resolve()), seed=0,
                      source_recordings=sorted({r["source_recording"] for r in train.rows}),
                      validation_recordings=sorted({r["source_recording"] for r in validation.rows}),
                      initialization=dict(method="farthest_complete_training_sequences_v1",
                                          episodes=[seed_rows[i]["id"] for i in seeds]),
                      action_gate=dict(logit="act_logit", positive="ACT", threshold=.5) if gated else None,
                      continuous_lr=continuous_lr,
                      review_counts=dict(Counter(r.get("reviewer","human") for r in train.rows)))
    if train.manifest.get('raw_label_authorization') is not None:
        provenance['raw_label_authorization']=train.manifest['raw_label_authorization']
    start, best, wait, history = time.monotonic(), float("inf"), 0, []
    for epoch in range(1, epochs+1):
        if time.monotonic()-start >= max_seconds:
            break
        model.train()
        loss_sum, count, gate_loss_sum, gate_count, act_loss_sum, act_count = 0., 0, 0., 0, 0., 0
        interrupted = False
        for batch in batches:
            if time.monotonic()-start >= max_seconds:
                interrupted = True
                break
            batch = {k:v.to(device) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["frames"])
            sequence_loss = joint_loss(prediction, batch, cfg)
            if gated:
                gate_loss = action_gate_loss(prediction, batch)
                loss = sequence_loss+gate_loss
                batch_act_count = int((batch["act"].reshape(-1) >= .5).sum())
                act_loss_sum += float(sequence_loss.detach())*batch_act_count
                act_count += batch_act_count
                gate_loss_sum += float(gate_loss.detach())*len(batch["frames"])
                gate_count += len(batch["frames"])
            else:
                loss = sequence_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(sequence_loss.detach())*len(batch["frames"])
            count += len(batch["frames"])
        if interrupted:
            break
        model.eval()
        total, validation_act_count, val_gate_loss_sum, val_gate_count = 0., 0, 0., 0
        validation_confusion = Counter()
        with torch.inference_mode():
            for batch in val_batches:
                batch = {k:v.to(device) for k,v in batch.items()}
                prediction = model(batch["frames"])
                batch_act_count = int((batch["act"].reshape(-1) >= .5).sum()) if gated else len(batch["frames"])
                if batch_act_count:
                    total += float(joint_loss(prediction, batch, cfg))*batch_act_count
                    validation_act_count += batch_act_count
                if gated:
                    gate_loss = action_gate_loss(prediction, batch)
                    val_gate_loss_sum += float(gate_loss)*len(batch["frames"])
                    val_gate_count += len(batch["frames"])
                    _confusion_add(validation_confusion, batch["act"], prediction["act_logit"].sigmoid())
        if not validation_act_count:
            raise ValueError("validation has no ACT episode for checkpoint selection")
        value = total/validation_act_count
        if not np.isfinite(value):
            raise ValueError("nonfinite validation loss")
        row = dict(epoch=epoch,
                   train_joint_nll=(act_loss_sum/act_count if gated else loss_sum/count),
                   validation_joint_nll=value, elapsed_s=time.monotonic()-start)
        if gated:
            row.update(train_gate_bce=gate_loss_sum/gate_count,
                       validation_gate_bce=val_gate_loss_sum/val_gate_count,
                       validation_gate_confusion=_confusion_dict(validation_confusion))
        history.append(row)
        print(history[-1], flush=True)
        if value < best:
            best, wait = value, 0
            save_checkpoint(out/"best.pt", model, epoch=epoch, validation=value, provenance=provenance)
        else:
            wait += 1
        write_json(out/"history.json", history)
        on_commit()
        if wait >= 10:
            break
    if not (out/"best.pt").exists():
        raise RuntimeError("time cap reached before a validated checkpoint; no checkpoint selected")
    model, _ = load_checkpoint(out/"best.pt", device)
    report = diagnostics(model, validation, device=device)
    write_json(out/"diagnostics.json", report)
    on_commit()
    return history, report


@torch.inference_mode()
def diagnostics(model, dataset, *, device="cpu"):
    if model.cfg.timed_plan:
        from .plan_training import plan_diagnostics
        return plan_diagnostics(model,dataset,device=device)
    if model.cfg.action_gate:
        return _gated_diagnostics(model, dataset, device=device)
    model.eval()
    counts, invalid, examples, probabilities, nll, winners = Counter(), Counter(), [], [], {}, Counter()
    generator = torch.Generator().manual_seed(0)
    # Shuffle whole scenes across episodes (temporal ordering within a scene is retained).
    order = np.random.default_rng(0).permutation(len(dataset))
    for index in range(len(dataset)):
        item = dataset[index]
        batch = {k:v[None].to(device) for k,v in item.items()}
        prediction = model(batch["frames"])
        winners[int(component_log_prob(prediction, batch, model.cfg).argmax(-1))] += 1
        probabilities.append(prediction["mixture"].softmax(-1)[0].cpu().tolist())
        selected = int(torch.multinomial(prediction["mixture"].softmax(-1)[0].cpu(), 1, generator=generator))
        counts[selected] += 1
        for candidate in range(model.cfg.candidates):
            try:
                sequence = decode_candidate(prediction, model.cfg, candidate)
                compile_sequence(sequence)
                if candidate == selected:
                    examples.append(dict(episode=dataset.rows[index]["id"], candidate=candidate, sequence=sequence.to_dict()))
            except (ValueError, OverflowError) as exc:
                invalid["all_candidates"] += 1
                if candidate == selected:
                    invalid["sampled"] += 1
                    examples.append(dict(episode=dataset.rows[index]["id"], candidate=candidate, rejection=str(exc)))
        variants = dict(normal=prediction, blank=model(torch.zeros_like(batch["frames"])),
                        shuffled=model(dataset[int(order[index])]["frames"][None].to(device)))
        for name, pred in variants.items():
            nll[name] = nll.get(name, 0.)+float(joint_loss(pred, batch, model.cfg))/len(dataset)
    return dict(episodes=len(dataset), sampled_candidate_counts=dict(counts), best_fit_candidate_counts=dict(winners),
                invalid=dict(invalid), candidate_probabilities=probabilities, joint_nll=nll, samples=examples,
                note="Candidate variety and likelihood do not establish landed behaviors; shuffle requires multiple scenes.")



def sequence_error(prediction, target):
    """Compare one intact candidate to one complete label; never match constituents."""
    a,b=prediction.gestures,target.gestures
    result=dict(gesture_count_match=len(a)==len(b))
    if len(a)!=len(b):return result
    result['segment_counts_match']=all(len(x.path.points)==len(y.path.points) for x,y in zip(a,b))
    if not result['segment_counts_match']:return result
    distances=np.concatenate([np.linalg.norm(np.asarray(x.path.points)-np.asarray(y.path.points),axis=-1) for x,y in zip(a,b)])
    result.update(max_point_error=float(distances.max()),mean_point_error=float(distances.mean()),
        max_onset_error_ms=max(abs(x.onset_ms-y.onset_ms) for x,y in zip(a,b)),
        max_waypoint_time_error_ms=max(max(abs(u-v) for u,v in zip(x.path.times_ms,y.path.times_ms)) for x,y in zip(a,b)))
    return result

def _gated_diagnostics(model, dataset, *, device="cpu"):
    model.eval()
    counts, invalid, examples, probabilities, act_probabilities = Counter(), Counter(), [], [], []
    nll, winners, gate_confusion, gate_outputs = {}, Counter(), Counter(), []
    generator = torch.Generator().manual_seed(0)
    order = np.random.default_rng(0).permutation(len(dataset))
    gate_bce_total = 0.
    act_rows = 0
    reconstruction_errors=[]
    for index in range(len(dataset)):
        item = dataset[index]
        batch = {key: value[None].to(device) for key, value in item.items()}
        truth = float(item["act"].item())
        prediction = model(batch["frames"])
        act_probability = float(prediction["act_logit"][0].sigmoid().cpu())
        gate_bce_total += float(action_gate_loss(prediction, batch))
        _confusion_add(gate_confusion, torch.tensor([truth]), torch.tensor([act_probability]))
        probabilities.append(prediction["mixture"].softmax(-1)[0].cpu().tolist())

        blank = model(torch.zeros_like(batch["frames"]))
        shuffled_frames = dataset[int(order[index])]["frames"][None].to(device)
        shuffled = model(shuffled_frames)
        gate_outputs.append(dict(
            episode=dataset.rows[index]["id"], act=bool(truth >= .5),
            normal=float(prediction["act_logit"][0].sigmoid().cpu()),
            blank=float(blank["act_logit"][0].sigmoid().cpu()),
            shuffled=float(shuffled["act_logit"][0].sigmoid().cpu())))

        if truth >= .5:
            act_rows += 1
            act_probabilities.append(prediction["mixture"].softmax(-1)[0].cpu().tolist())
            best=int(component_log_prob(prediction,batch,model.cfg).argmax(-1))
            winners[best]+=1
            try:
                errors=sequence_error(decode_candidate(prediction,model.cfg,best),Sequence.from_dict(dataset.rows[index]['sequence']))
            except (ValueError,OverflowError) as exc:errors=dict(rejection=str(exc))
            reconstruction_errors.append(dict(episode=dataset.rows[index]['id'],candidate=best,**errors))
            for name, variant in (("normal", prediction), ("blank", blank), ("shuffled", shuffled)):
                nll[name] = nll.get(name, 0.)+float(joint_loss(variant, batch, model.cfg))

        sampled = None
        try:
            sampled = sample_action(prediction, model.cfg, generator)
        except (ValueError, OverflowError) as exc:
            invalid["sampled"] += 1
            examples.append(dict(episode=dataset.rows[index]["id"], act=bool(truth >= .5),
                                 act_probability=act_probability, rejection=str(exc)))
        else:
            if sampled["act"]:
                candidate = sampled["candidate"]
                counts[candidate] += 1
                try:
                    compile_sequence(sampled["sequence"])
                    examples.append(dict(episode=dataset.rows[index]["id"], act=True,
                                         act_probability=act_probability, candidate=candidate,
                                         candidate_probabilities=sampled["candidate_probabilities"],
                                         sequence=sampled["sequence"].to_dict()))
                except (ValueError, OverflowError) as exc:
                    invalid["sampled"] += 1
                    examples.append(dict(episode=dataset.rows[index]["id"], act=True,
                                         act_probability=act_probability, candidate=candidate,
                                         rejection=str(exc)))
            else:
                examples.append(dict(episode=dataset.rows[index]["id"], act=False,
                                     act_probability=act_probability, candidate=None, sequence=None))

        # Candidate validity is measured on every observed scene. A WAIT output is
        # still useful for checking whether the decoder would accept its candidates.
        for candidate in range(model.cfg.candidates):
            try:
                compile_sequence(decode_candidate(prediction, model.cfg, candidate))
            except (ValueError, OverflowError):
                invalid["all_candidates"] += 1
    if not act_rows:
        raise ValueError("gated diagnostics require at least one ACT validation episode")
    nll = {name: value/act_rows for name, value in nll.items()}
    return dict(episodes=len(dataset), act_validation_joint_nll=nll["normal"],
                gate_bce=gate_bce_total/len(dataset), gate_confusion=_confusion_dict(gate_confusion),
                gate_outputs=gate_outputs,reconstruction_errors=reconstruction_errors, sampled_candidate_counts=dict(counts),
                best_fit_candidate_counts=dict(winners), invalid=dict(invalid),
                candidate_probabilities=probabilities, act_candidate_probabilities=act_probabilities,
                joint_nll=nll, samples=examples,
                note="ACT sequence NLL is whole-sequence mixture likelihood; WAIT rows train only the gate. Candidate variety, structure, and likelihood do not establish landed behaviors; shuffle requires multiple scenes.")


@torch.inference_mode()
def benchmark(cfg, *, device="cpu", repeats=20):
    model = Policy(cfg).to(device).eval()
    return benchmark_model(model,device=device,repeats=repeats)


@torch.inference_mode()
def benchmark_model(model, *, device="cpu", repeats=20):
    frames = torch.zeros(1,6,3,448,207,device=device)
    def sync():
        if str(device).startswith("cuda"): torch.cuda.synchronize()
        elif str(device)=="mps": torch.mps.synchronize()
    for _ in range(3): model(frames)
    sync()
    durations=[]
    for _ in range(repeats):
        start=time.perf_counter()
        model(frames); sync()
        durations.append((time.perf_counter()-start)*1000)
    return dict(device=str(device), repeats=repeats, median_ms=float(np.median(durations)),
                p95_ms=float(np.quantile(durations,.95)), maximum_ms=max(durations),
                freshness_limit_ms=250, includes_preprocessing=False)
