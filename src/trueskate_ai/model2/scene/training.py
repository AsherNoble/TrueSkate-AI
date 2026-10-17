"""One seed/architecture, validation-only selection, bounded training and diagnostics."""
from collections import Counter
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import EpisodeDataset, write_json
from .policy import Config, Policy, joint_loss, component_log_prob, decode_candidate, save_checkpoint, load_checkpoint, initialize_from_sequences
from .sequence import Sequence, compile_sequence


def fit(dataset_path, out, *, device="cpu", epochs=100, small=False, max_seconds=3600, on_commit=lambda: None):
    if not 1 <= epochs <= 100 or not 0 < max_seconds <= 86400:
        raise ValueError("1–100 epochs and a finite time cap required")
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    train = EpisodeDataset(dataset_path, "train")
    cfg = Config(**train.manifest["capacity"], **(dict(width=64, layers=1) if small else {}))
    train.cfg = cfg
    validation = EpisodeDataset(dataset_path, "validation", cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    model = Policy(cfg).to(device)
    seeds = initialize_from_sequences(model, [Sequence.from_dict(row["sequence"]) for row in train.rows])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    batches = DataLoader(train, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0))
    val_batches = DataLoader(validation, batch_size=8)
    provenance = dict(counts=dict(Counter(r["provenance"] for r in train.rows)),
                      view=train.manifest["view"], dataset=str(Path(dataset_path).resolve()), seed=0,
                      source_recordings=sorted({r["source_recording"] for r in train.rows}),
                      validation_recordings=sorted({r["source_recording"] for r in validation.rows}),
                      initialization=dict(method="farthest_complete_training_sequences_v1",
                                          episodes=[train.rows[i]["id"] for i in seeds]))
    start, best, wait, history = time.monotonic(), float("inf"), 0, []
    for epoch in range(1, epochs+1):
        if time.monotonic()-start >= max_seconds:
            break
        model.train()
        loss_sum, count, interrupted = 0., 0, False
        for batch in batches:
            if time.monotonic()-start >= max_seconds:
                interrupted = True
                break
            batch = {k:v.to(device) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = joint_loss(model(batch["frames"]), batch, cfg)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(batch["frames"])
            count += len(batch["frames"])
        if interrupted:
            break
        model.eval()
        total = 0.
        with torch.inference_mode():
            for batch in val_batches:
                batch = {k:v.to(device) for k,v in batch.items()}
                total += float(joint_loss(model(batch["frames"]), batch, cfg))*len(batch["frames"])
        value = total/len(validation)
        if not np.isfinite(value):
            raise ValueError("nonfinite validation loss")
        history.append(dict(epoch=epoch, train_joint_nll=loss_sum/count, validation_joint_nll=value,
                            elapsed_s=time.monotonic()-start))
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


@torch.inference_mode()
def benchmark(cfg, *, device="cpu", repeats=20):
    model = Policy(cfg).to(device).eval()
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
