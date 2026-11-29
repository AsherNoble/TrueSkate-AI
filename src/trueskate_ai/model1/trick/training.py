"""Trick Model 1 MVP v0 training: curved v1's fit() with the model, loss and scoring swapped.

Kept: seeds and deterministic algorithms, a checkpoint and validation file every epoch,
the checkpoint chosen on validation only, exact resume, and a test split scored once.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from trueskate_ai.model1.curved.capture import file_sha256
from trueskate_ai.model1.curved.contract import digest, save_json
from trueskate_ai.model1.curved.training import atomic_checkpoint
from .contract import SCHEMA
from .dataset import TrickDataset, load_bundle
from .decoder import FIT_TOLERANCE, LEVELS, decode, score_clip
from .model import (PicoModel, TrickModel, loss_function, initialize_endpoints, LEGACY_ARCHITECTURE,
                    ENDPOINT_ARCHITECTURE, COMMAND_TARGETS)


@dataclass(frozen=True)
class Recipe:
    epochs: int = 60
    batch_size: int = 8
    base_channels: int = 16
    lr: float = .001
    weight_decay: float = .01
    seed: int = 0
    endpoints: bool = False
    accumulation: int = 1


def implementation_hash():
    model1 = Path(__file__).parents[1]
    return digest({name: file_sha256(model1/name) for name in (
        "trick/training.py", "trick/model.py", "trick/dataset.py", "trick/decoder.py", "trick/contract.py",
        "curved/model.py", "pico_clips.py", "pico_decoder.py")})


def duration_bin(ms) -> str:
    return "50–99" if ms < 100 else "100–199" if ms < 200 else "200–399" if ms < 400 else "400–600"


def spread(values) -> dict | None:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return dict(count=len(values), p10=float(np.percentile(values, 10)), p50=float(np.percentile(values, 50)),
                p90=float(np.percentile(values, 90)), mean_abs=float(np.mean(np.abs(values))))


def rate(items, key) -> float:
    return float(np.mean([bool(item[key]) for item in items])) if items else 0.


def summarize(rows) -> dict:
    if not rows:
        raise ValueError("empty evaluation")
    gestures = [dict(s, device=row["device"], park=row.get("park", "unknown")) for row in rows for s in row["strokes"]]
    matched = [s for s in gestures if s["matched"]]
    passes = [f"pass_{level:g}" for level in LEVELS]
    result = dict(clips=len(rows), strokes=len(gestures), predicted=sum(r["predicted_strokes"] for r in rows),
                  count_accuracy=rate(rows, "count_ok"), matched_rate=rate(gestures, "matched"),
                  extra_per_clip=float(np.mean([r["extra_strokes"] for r in rows])),
                  timing_pass=rate(gestures, "timing_ok"),
                  compiler_validity=rate(gestures, "compiler_valid"),
                  mean_path_error=float(np.mean([s["path_mean"] for s in matched])) if matched else 1.,
                  **{f"gesture_{key}": rate(gestures, key) for key in passes},
                  **{f"clip_{key}": rate(rows, f"clip_{key}") for key in passes},
                  errors={key: spread([s[key] for s in matched]) for key in (
                      "onset_error_ms", "release_error_ms", "duration_error_ms",
                      "path_mean", "path_p95", "path_max", "start_error", "end_error", "endpoint_shortfall")},
                  strata={})
    for field in ("family", "pieces", "duration_bin", "device", "park"):
        groups = {}
        for s in gestures:
            groups.setdefault(str(s[field]), []).append(s)
        result["strata"][field] = {
            name: dict(count=len(items), matched=rate(items, "matched"), timing_pass=rate(items, "timing_ok"),
                       path_max_p50=spread([s["path_max"] for s in items if s["matched"]]),
                       **{key: rate(items, key) for key in passes})
            for name, items in sorted(groups.items())}
    result["endpoint_bias"] = {family: float(np.mean([s["endpoint_shortfall"] for s in matched
                                if s["family"] == family])) if any(s["family"] == family for s in matched) else None
                               for family in ("pop", "flick")}
    result["equal_park_pass_0.02"] = float(np.mean([
        value["pass_0.02"] for value in result["strata"]["park"].values()]))
    return result


def selection_key(summary, *, endpoints=False) -> tuple:
    if not endpoints:
        return (summary["gesture_pass_0.05"], summary["timing_pass"], -summary["mean_path_error"])
    endpoint = summary["errors"]["end_error"]
    start = summary["errors"]["start_error"]
    return (summary["equal_park_pass_0.02"], -(endpoint["mean_abs"]+start["mean_abs"])/2
            if endpoint and start else -1., summary["timing_pass"])


@torch.no_grad()
def predict(model, video, times, *, device, fit_tolerance=FIT_TOLERANCE) -> list[list[dict]]:
    """Decoded gestures for a batch of 120-frame clips (uint8 video, clip times in seconds)."""
    model.eval()
    pred = model(video.to(device), times.to(device))
    values = {k: v.float().cpu().numpy() for k, v in pred.items() if k != "heatmap"}
    if 'endpoints' in values:
        from ..pico_decoder import decode as pico_decode
        return [pico_decode(*(values[k][i] for k in ('xy','contact','down','up')), times[i].numpy(),
                            values['endpoints'][i]) for i in range(len(video))]
    return [decode(values["xy"][i], values["contact"][i], values["down"][i], values["up"][i], times[i].numpy(),
                    fit_tolerance=fit_tolerance, **{k: values[k][i] for k in ("down_xy", "up_xy") if k in values})
            for i in range(len(video))]


class PicoTrainingWindows:
    """Slice existing episode targets without creating contact events at cuts."""

    target_version = 'complete-source-v1'
    variable = True

    def __init__(self, episodes):
        self.episodes = episodes
        self.windows = [(i, start) for i, meta in enumerate(episodes.meta)
                        for start in range(0, len(meta["frame_times_s"]), 120)]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        i, start = self.windows[index]
        episode = self.episodes[i]
        window = {key: value[start:start+120] for key, value in episode.items()
                  if key not in ("index", "count")}
        window["times"] = window["times"] - window["times"][0]
        return window


@torch.no_grad()
def predict_episode(model, episode, device):
    from ..pico_decoder import decode as pico_decode

    times = episode["times"]
    sums = {}
    counts = torch.zeros(len(times))
    starts = list(range(0, max(1, len(times) - 119), 96))
    if starts[-1] + 120 < len(times):
        starts.append(len(times) - 120)
    model.eval()
    for start in starts:
        window = slice(start, start + 120)
        local = times[window] - times[start]
        prediction = model(episode["video"][None, window].to(device), local[None].to(device))
        counts[window] += 1
        for key in ("xy", "contact", "down", "up", "endpoints"):
            values = prediction[key][0].float().cpu()
            if key not in sums:
                sums[key] = torch.zeros((len(times), *values.shape[1:]))
            sums[key][window] += values
    averaged = {key: values / counts.reshape(-1, *([1] * (values.ndim - 1)))
                for key, values in sums.items()}
    return pico_decode(*(averaged[key].numpy() for key in ("xy", "contact", "down", "up")),
                       times.numpy(), averaged["endpoints"].numpy())


def evaluate(model, dataset, *, device, batch_size=8) -> dict:
    rows = []
    if getattr(dataset, "variable", False):
        predictions = ((i, predict_episode(model, dataset[i], device)) for i in range(len(dataset)))
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        predictions = ((index, gestures) for batch in loader
                       for index, gestures in zip(batch["index"].tolist(),
                                                  predict(model, batch["video"], batch["times"], device=device)))
    for index, gestures in predictions:
        row = dataset.rows[index]
        score = score_clip(gestures, dataset.meta[index],
                           require_compiler_validity=model.endpoints is True or bool(row.get("campaign")))
        for gesture_score in score["strokes"]:
            gesture_score["duration_bin"] = duration_bin(gesture_score["duration_ms"])
        rows.append(dict(id=row["id"], device=row["device"], park=row.get("park", "unknown"), recording=row["recording"], run=row["run"],
                         prediction=gestures, **score))
    return dict(summary=summarize(rows), samples=rows)


def fit(train, validation, out: Path, *, recipe=Recipe(), identity, device="cpu",
        resume=False, stop_after_epochs=None, on_commit=lambda: None, initialize=None):
    """Core engine; also takes tiny synthetic datasets for deterministic resume tests."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if recipe.epochs < 1 or recipe.batch_size < 1 or recipe.accumulation < 1:
        raise ValueError("positive training limits required")
    random.seed(recipe.seed)
    np.random.seed(recipe.seed)
    torch.manual_seed(recipe.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(recipe.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    target_version = getattr(train,'target_version',None)
    if target_version not in (None, "complete-source-v1"):
        raise ValueError("unknown training target version")
    if target_version != getattr(validation,'target_version',None):
        raise ValueError('training/validation target versions differ')
    if target_version and recipe.endpoints:
        raise ValueError("WDA endpoint training requires a WDA command bundle")
    if target_version:
        model = PicoModel(recipe.base_channels).to(device)
    else:
        model = TrickModel(recipe.base_channels, endpoints=recipe.endpoints).to(device)
    if initialize is not None and not resume:
        state = torch.load(initialize, map_location="cpu", weights_only=False)["model"]
        if recipe.endpoints:
            initialize_endpoints(model, state)
        else:
            model.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    generator = torch.Generator().manual_seed(recipe.seed)
    config = dict(target_version=target_version, recipe=asdict(recipe), identity=identity,
                  initialization_sha256=file_sha256(initialize) if initialize else None,
                  implementation=implementation_hash(),
                  train_count=len(train), validation_count=len(validation), device=str(device),
                  torch_version=torch.__version__, numpy_version=np.__version__)
    if target_version is None:
        config.update(architecture=ENDPOINT_ARCHITECTURE if recipe.endpoints else LEGACY_ARCHITECTURE,
                      target_semantics=COMMAND_TARGETS)
    start, history, best_key, best_epoch = 0, [], None, None
    latest = out/"latest.json"
    if resume:
        pointer = json.loads(latest.read_text())
        path = out/pointer["checkpoint"]
        if file_sha256(path) != pointer["sha256"]:
            raise ValueError("checkpoint changed")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["config"] != config:
            raise ValueError("resume inputs, implementation or recipe changed")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start, history = payload["epoch"], payload["history"]
        best_key, best_epoch = tuple(payload["best_key"]), payload["best_epoch"]
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"])
        generator.set_state(payload["loader_rng"])
        if str(device).startswith("cuda"):
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
    elif latest.exists() or (out/"config.json").exists():
        raise ValueError("existing training run requires --resume")
    else:
        save_json(out/"config.json", config)
    loader = DataLoader(train, batch_size=recipe.batch_size, shuffle=True, generator=generator, num_workers=0)
    end = recipe.epochs if stop_after_epochs is None else min(recipe.epochs, start + stop_after_epochs)
    for epoch in range(start + 1, end + 1):
        began = time.monotonic()
        model.train()
        losses = []
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = loss_function(model(batch["video"], batch["times"]), batch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            group_size = min(recipe.accumulation, len(loader)-(step//recipe.accumulation)*recipe.accumulation)
            (loss/group_size).backward()
            if (step+1) % recipe.accumulation == 0 or step+1 == len(loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        metrics = evaluate(model, validation, device=device, batch_size=recipe.batch_size)
        key = selection_key(metrics["summary"], endpoints=recipe.endpoints)
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=metrics["summary"],
                            elapsed_s=time.monotonic() - began))
        name = f"epoch-{epoch:03}.pt"
        payload = dict(schema=SCHEMA, config=config, epoch=epoch, model=model.state_dict(),
                       optimizer=optimizer.state_dict(), history=history, best_key=best_key, best_epoch=best_epoch,
                       python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                       loader_rng=generator.get_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else None)
        atomic_checkpoint(out/name, payload)
        save_json(out/f"validation-{epoch:03}.json", metrics, exclusive=False)
        save_json(latest, dict(checkpoint=name, sha256=file_sha256(out/name),
                               best_checkpoint=f"epoch-{best_epoch:03}.pt", epoch=epoch,
                               complete=epoch == recipe.epochs), exclusive=False)
        on_commit()  # Modal volume commit, after a complete atomic epoch.
        summary = metrics["summary"]
        print(json.dumps(dict(epoch=epoch, loss=round(history[-1]["loss"], 4), elapsed_s=round(history[-1]["elapsed_s"], 1),
                              count=round(summary["count_accuracy"], 3), timing=round(summary["timing_pass"], 3),
                              path=round(summary["mean_path_error"], 4),
                              **{k: round(summary[f"gesture_pass_{k}"], 3) for k in ("0.02", "0.05")})), flush=True)
    return json.loads(latest.read_text())


def train(bundle: Path, out: Path, *, recipe=Recipe(), device="cpu", resume=False, stop_after_epochs=None,
          on_commit=lambda: None, pico=False, initialize=None):
    """`pico`: an expanded Pico bundle (model1/pico_clips.py) instead of a trick bundle."""
    if pico:
        from trueskate_ai.model1.pico_clips import PicoClipDataset, bundle_hash
        data, identity = PicoClipDataset, dict(bundle=bundle_hash(bundle), kind="pico")
    else:
        index, manifest = load_bundle(bundle)
        data, identity = TrickDataset, dict(bundle=index["sha256"], manifest=manifest["sha256"])
    training = data(bundle, "train")
    if getattr(training, "variable", False):
        if recipe.batch_size != 1:
            raise ValueError("variable Pico episodes require batch size 1")
        training = PicoTrainingWindows(training)
    validation = data(bundle, "validation", campaign_only=True) if recipe.endpoints and not pico else data(bundle, "validation")
    return fit(training, validation, out, recipe=recipe,
               identity=identity, device=device, resume=resume,
               stop_after_epochs=stop_after_epochs, on_commit=on_commit, initialize=initialize)


def load_model(checkpoint: Path, *, device="cpu") -> TrickModel:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    version = payload['config'].get('target_version')
    if version not in (None,'complete-source-v1'): raise ValueError('unknown checkpoint target version')
    architecture = payload["config"].get("architecture", LEGACY_ARCHITECTURE)
    if architecture not in (LEGACY_ARCHITECTURE, ENDPOINT_ARCHITECTURE):
        raise ValueError("unknown Model 1 architecture")
    if architecture == ENDPOINT_ARCHITECTURE and payload["config"].get("target_semantics") != COMMAND_TARGETS:
        raise ValueError("endpoint checkpoint must identify WDA command targets")
    channels = payload["config"]["recipe"]["base_channels"]
    if version:
        if architecture == ENDPOINT_ARCHITECTURE:
            raise ValueError("Pico targets are incompatible with the WDA endpoint architecture")
        model = PicoModel(channels).to(device)
    else:
        model = TrickModel(channels, endpoints=architecture == ENDPOINT_ARCHITECTURE).to(device)
    model.load_state_dict(payload["model"])
    return model


def test_once(bundle: Path, out: Path, *, device="cpu", on_commit=lambda: None, pico=False):
    """Score the validation-chosen checkpoint on the test split; a second call refuses."""
    out = Path(out)
    pointer = json.loads((out/"latest.json").read_text())
    if not pointer["complete"]:
        raise ValueError("finish training before exposing test")
    chosen = out/pointer["best_checkpoint"]
    if pico:
        from trueskate_ai.model1.pico_clips import PicoClipDataset as data, bundle_hash
        expected = bundle_hash(bundle)
    else:
        data, expected = TrickDataset, load_bundle(bundle)[0]["sha256"]
    if torch.load(chosen, map_location="cpu", weights_only=False)["config"]["identity"]["bundle"] != expected:
        raise ValueError("checkpoint was trained on another bundle")
    # Consume the exposure before loading test labels: an interrupted test still counts.
    save_json(out/"test-exposure.json", dict(bundle=expected, checkpoint=chosen.name,
                                             checkpoint_sha256=file_sha256(chosen)))
    on_commit()
    model = load_model(chosen, device=device)
    test = data(bundle, "test", campaign_only=True) if model.endpoints is True else data(bundle, "test")
    result = evaluate(model, test, device=device)
    save_json(out/"test-results.json", result)
    on_commit()
    return result["summary"]
