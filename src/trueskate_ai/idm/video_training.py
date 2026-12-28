"""Train the video network on admitted recordings, without naming index or middle."""
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .finger_labels import clusters
from .timed_augment import SETTINGS as AUGMENTATION, augment_window
from .timed_contacts import STEP_US, query_targets
from .timed_dataset import evaluation_episodes, file_hash, frame_transform_version, load_bundle, query_grid, without_excluded
from .timed_teacher import loss_function
from .timed_training import VIDEO_CHECKPOINT as CHECKPOINT, atomic_save, evaluate, training_score_regions
from .video_model import STRIDE, VideoIDM, centres

CLIP_FRAMES = 480          # 8 s; shorter recordings are used whole
TOGETHER_US = 33_000       # touch-downs this close have no reliable order
REST_US = 25_000           # an output this recently lifted is not reused, or two touches could merge
WEIGHT_DECAY = .05
BLIND_EPOCHS = 3           # stop paying for a network that still reports nothing
SCORES = ("reference", "predicted", "matched", "strict_pass", "strict_f1", "event_f1", "matched_error_summary")


def unnamed(labels):
    """Board touches as "first finger down" and "second finger down", never index or middle.

    A touch takes the first output unless that one is still busy or has only
    just lifted. When two touches start together, either order counts as right.
    """
    board = sorted((c for c in labels["contacts"] if c["track"] < 2), key=lambda c: (c["down_us"], c["track"]))
    if labels["tracks_known"][0] != labels["tracks_known"][1]:
        raise ValueError("both board fingers must be observed")
    busy, placed, spans, previous = [None, None], [], [], None
    for group in clusters(board):
        group = sorted(group, key=lambda c: (c["down_us"], c["track"]))
        for c in group:
            free = [k for k in (0, 1) if busy[k] is None or busy[k] < c["down_us"]]
            if not free:
                raise ValueError("more than two board fingers down together")
            rested = [k for k in free if busy[k] is None or c["down_us"]-busy[k] >= REST_US]
            k = rested[0] if rested else min(free, key=lambda k: busy[k])
            busy[k] = c["up_us"]
            placed.append(dict(c, track=k, finger="undefined", reason="unnamed"))
        together = any(b["down_us"]-a["down_us"] <= TOGETHER_US and b["down_us"] < a["up_us"]
                       for a, b in zip(group, group[1:]))
        spans.append([None if previous is None else (previous+group[0]["down_us"])//2, not together])
        previous = max(c["up_us"] for c in group)
    contacts = placed+[c for c in labels["contacts"] if c["track"] == 2]
    return dict(labels, contacts=sorted(contacts, key=lambda c: (c["down_us"], c["track"])),
                finger_spans=spans, roles_known=[False, False], fingers="unnamed")


def training_clips(records, epoch, seed):
    """Cut every training stretch into clips of up to 8 s, at different places each epoch."""
    rng = random.Random(f"{seed}/{epoch}")
    clips = []
    for i, (row, _, _, _) in enumerate(records):
        if row["split"] != "train":
            continue
        for start, length in evaluation_episodes(row):
            cuts = [start]
            if length > CLIP_FRAMES:
                cuts += range(start+rng.randint(CLIP_FRAMES//4, CLIP_FRAMES), start+length, CLIP_FRAMES)
            for a, b in zip(cuts, [*cuts[1:], start+length]):
                if b-a >= 30:
                    clips.append((i, a, b))
    rng.shuffle(clips)
    return clips


def load_clip(records, clip):
    i, a, b = clip
    _, frames, t, labels = records[i]
    q = query_grid(t[a], t[b-1])
    target = query_targets(labels, q)
    if any(c["track"] < 2 and c["down_us"] < q[0] < c["up_us"] for c in labels["contacts"]):
        # The clip opens mid-touch: which finger came first is out of sight, so accept either.
        target["finger_free"] = target["finger_free"] | (target["finger_span"] == target["finger_span"][0])
    return {k: torch.from_numpy(np.asarray(v))[None] for k, v in dict(
        video=np.array(frames[a:b]).transpose(0, 3, 1, 2), frame_s=((t[a:b]-t[a])/1e6).astype(np.float32),
        query_s=((q-t[a])/1e6).astype(np.float32), **target).items()}


def choice_loss(choice, item):
    """Teach each output which map place its finger is at.

    The distance loss alone lets an unsure output point half way between two
    fingers for free. Skipped where either output may take either finger.
    """
    h, w = (size//STRIDE for size in item["video"].shape[-2:])
    xy = ((item["xy_lower"][0]+item["xy_upper"][0])/2).clamp(0, 1)
    gap = (xy[:, :, None]-centres(h, w, xy))*xy.new_tensor([w, h])      # in map places
    target = (-(gap**2).sum(-1)).softmax(-1)
    known = (item["level"][0, :, :2] > 0) & item["level_known"][0, :, :2] & ~item["finger_free"][0][:, None]
    return (-(target*choice.float()).sum(-1)*known).sum()/known.sum().clamp(min=1)


def read_ahead(records, clips, workers=3):
    """Load clips in order, a few ahead of the training step: reading packed video takes time."""
    with ThreadPoolExecutor(workers) as pool:
        waiting = deque()
        try:
            for clip in clips:
                waiting.append(pool.submit(load_clip, records, clip))
                if len(waiting) > workers:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
        finally:
            for job in waiting:
                job.cancel()


def where_loss(where, item):
    """Teach which map places hold a finger in each frame, or none; never which finger it is."""
    h, w = (size//STRIDE for size in item["video"].shape[-2:])
    q, frame = item["query_s"][0], item["frame_s"][0]
    at = torch.searchsorted(q.contiguous(), frame.contiguous()).clamp(max=len(q)-1)
    down = (item["level"][0, at, :2] > 0) & item["level_known"][0, at, :2]
    xy = ((item["xy_lower"][0, at]+item["xy_upper"][0, at])/2).clamp(0, .9999)
    place = (xy[..., 1]*h).long()*w+(xy[..., 0]*w).long()
    target = where.new_zeros(len(frame), h*w+1, dtype=torch.float32).scatter_add_(1, place, down.float())
    target[:, -1] = (~down.any(1)).float()
    target = target/target.sum(1, keepdim=True)
    known = item["level_known"][0, at, :2].all(1)
    return (-(target*where.float().log_softmax(1)).sum(1)*known).sum()/known.sum().clamp(min=1)


def train_step(model, opt, item, *, lr, onoff_weight):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    device = item["video"].device.type
    if device == "mps":
        raise ValueError("Apple's graphics chip computes wrong gradients for clips over 56 frames; use cpu or cuda")
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        out = model(item["video"], item["frame_s"], item["query_s"])
    loss = loss_function(out, item, onoff_weight)+where_loss(out["where"], item)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


def best_epoch(history):
    return max(history, key=lambda r: (r["validation"]["event_f1"], r["validation"]["strict_f1"]))["epoch"]


def train(manifest, out, *, epochs, device, seed=0, resume=False, commit=lambda: None, expected_bundle=None,
          lr=5e-4, onoff_weight=3., patience=None, stop_at=None, shape=None, init=None):
    """Fit from scratch, or carry on from the ``init`` checkpoint's weights; keep the checkpoint with the best validation event F1 (strict F1 breaks ties)."""
    if epochs < 1 or (patience is not None and patience < 1):
        raise ValueError("epochs and patience must be at least 1")
    identity, records = load_bundle(manifest)
    if expected_bundle is not None and identity != expected_bundle:
        raise ValueError("bundle contents changed after upload")
    records, left_out = without_excluded(records)
    records = [(row, frames, t, unnamed(labels)) for row, frames, t, labels in records if row["split"] != "test"]
    if {row["split"] for row, *_ in records} != {"train", "validation"}:
        raise ValueError("train and validation recordings required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    latest = out/"latest.pt"
    if latest.exists() != resume:
        raise ValueError("invalid resume state")
    transforms = Counter(frame_transform_version(row) for row, *_ in records if row["split"] == "train")
    if len(transforms) != 1:
        raise ValueError("training recordings must share one frame transform")
    torch.manual_seed(seed)
    start = torch.load(init, map_location=device, weights_only=False) if init is not None else None
    if start is not None:
        if start["schema"] != CHECKPOINT or shape is not None:
            raise ValueError("init needs a video network checkpoint, which sets the shape")
        shape = start["config"]["shape"]
    model = VideoIDM(**(shape or {})).to(device)
    if start is not None:
        model.load_state_dict(start["model"])
    config = dict(shape=model.shape, seed=seed, bundle=identity, step_us=STEP_US, epochs=epochs, lr=lr,
                  onoff_weight=onoff_weight, clip_frames=CLIP_FRAMES, augmentation=dict(AUGMENTATION),
                  patience=patience, fingers="unnamed", select="event_f1", frame_transform=next(iter(transforms)),
                  training_frame_transforms=dict(transforms), excluded=left_out, together_us=TOGETHER_US,
                  rest_us=REST_US, weight_decay=WEIGHT_DECAY, where_loss=1., window=model.window, context=model.context)
    if init is not None:
        config["init"] = file_hash(init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    first, best, history = 1, (-1., -1.), []
    if resume:
        saved = torch.load(latest, map_location=device, weights_only=False)
        if saved["schema"] != CHECKPOINT or saved["config"] != config:
            raise ValueError("resume bundle or configuration changed")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        first, best, history = saved["epoch"]+1, tuple(saved["best"]), saved["history"]
        # latest.pt is saved first, so an interrupted save is finished here.
        if best_epoch(history) == saved["epoch"]:
            atomic_save({k: saved[k] for k in ("schema", "config", "model", "epoch")}, out/"best.pt")
        (out/"validation.json").write_text(json.dumps(history, indent=2))
        commit()
    regions = training_score_regions(records, seed)
    per_epoch = max(1, len(training_clips(records, 1, seed)))
    for epoch in range(first, epochs+1):
        if len(history) >= BLIND_EPOCHS and not any(
                r["validation"]["predicted"] or (r["training"] or {}).get("predicted") for r in history):
            print("Stopping: no touch reported yet, so the network is not reading the video", flush=True)
            break
        if patience and history:
            if history[-1]["epoch"]-best_epoch(history) >= patience:
                break
        if stop_at is not None and history and time.time()+1.1*max(r["seconds"] for r in history[-3:])+60 >= stop_at:
            print("Stopping at the committed epoch before the reservation expires", flush=True)
            break
        began, losses = time.monotonic(), []
        model.train()
        for step, item in enumerate(read_ahead(records, training_clips(records, epoch, seed))):
            done = min(1., (epoch-1+step/per_epoch)/epochs)
            rate = lr*min(1., ((epoch-1)*per_epoch+step+1)/300)*(.02+.98*(1+math.cos(math.pi*done))/2)
            item = {k: v.to(device) for k, v in item.items()}
            item = augment_window(item, f"{seed}/{epoch}/{step}")
            losses.append(train_step(model, opt, item, lr=rate, onoff_weight=onoff_weight))
        validation = evaluate(model, records, "validation", device)
        seen = evaluate(model, records, "train", device, regions=regions) if regions else None
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=validation,
                            training=seen and dict(regions=len(regions), **{k: seen[k] for k in SCORES}),
                            seconds=time.monotonic()-began))
        payload = dict(schema=CHECKPOINT, config=config, model=model.state_dict(), epoch=epoch)
        key = (validation["event_f1"], validation["strict_f1"])
        improved, best = key > best, max(key, best)
        atomic_save(dict(**payload, best=best, history=history, optimizer=opt.state_dict()), latest)
        if improved:
            atomic_save(payload, out/"best.pt")
        (out/"validation.json").write_text(json.dumps(history, indent=2))
        commit()
        print(json.dumps(dict(epoch=epoch, loss=history[-1]["loss"], seconds=history[-1]["seconds"],
                              validation=validation["event_f1"], training=seen and seen["event_f1"])), flush=True)
    return history
