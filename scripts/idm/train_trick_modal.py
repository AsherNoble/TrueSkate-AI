"""Trick IDM MVP v0: freeze and pack the clips on the laptop, then train on one Modal L4.

Use Python (not `modal run`): the budget check runs before the app is created. Every
Modal call has a runtime cap, and `--approved-budget-usd` must cover that cap at the
L4 + 4 CPU + 16 GiB rate plus $0.50. Checkpoints go to the models volume, committed every
epoch; fetch them with `modal volume get trueskate-models trick-model1-v0/<run> <dir>`.

  freeze   --data-root DIR --roots trial trial-xr2 --out manifest.json
  pack     --manifest manifest.json --data-root DIR --out BUNDLE [--width 64 --height 144]
  upload   --bundle BUNDLE
  upload   --pico-bundle DIR   (a build_pico_bundle.py output; frames stay compressed on the volume)
  train    --bundle-hash H --run NAME --approved-budget-usd X --max-seconds S [--epochs N] [--batch-size N]
           [--resume] [--pico]
  test     --bundle-hash H --run NAME --approved-budget-usd X --max-seconds S   (once per run)
           [--timed --budget-ledger L]   (timed: scores the run's validation-selected best.pt)
  summary  --run-dir DIR   (a fetched run: the chosen epoch's validation, and test if scored)
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))

DATA_VOLUME = os.environ.get("TRUESKATE_IDM_DATA_VOLUME", "trueskate-trick-model1")  # override per dataset
MODELS_VOLUME = "trueskate-models"
RUNS = "trick-model1-v0"
PICO_RUNS = "pico-model1"
TIMED_RUNS = "pico-timed-model1"
OVERHEAD_USD = .5


def hourly_usd() -> float:
    from trueskate_ai.idm.curved.cloud import RATES
    return 3600*(RATES["gpu_l4_s"] + 4*RATES["cpu_core_s"] + 16*RATES["memory_gib_s"])


def approved_seconds(amount: float, seconds: int, *, maximum=3600) -> int:
    if not math.isfinite(amount) or amount <= 0 or not 60 <= seconds <= maximum:
        raise ValueError(f"explicit positive budget and a runtime cap of 60–{maximum} s required")
    if amount < seconds/3600*hourly_usd() + OVERHEAD_USD:
        raise ValueError(f"the cap costs up to ${seconds/3600*hourly_usd():.2f}; "
                         f"the approved budget must cover it plus ${OVERHEAD_USD:.2f}")
    return seconds


def save_atomic(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as handle:
        json.dump(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(handle.name, path)


def execute(args) -> dict:
    seconds = approved_seconds(args.approved_budget_usd, args.max_seconds,
                               maximum=43200 if getattr(args, "job_file", None) else 3600)
    deadline = getattr(args, "deadline_epoch", None)
    if deadline is not None and (not math.isfinite(deadline) or deadline <= time.time()):
        raise ValueError("absolute training deadline has expired")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run) or not re.fullmatch(r"[a-f0-9]{64}", args.bundle_hash):
        raise ValueError("a simple run name and an exact bundle hash are required")
    recipe = {k: getattr(args, k, None) for k in ("epochs", "base_channels", "batch_size", "lr",
                                                    "onoff_weight", "patience", "init")}
    recipe = {k: v for k, v in recipe.items() if v is not None}
    timed = getattr(args,"timed",False)
    unique_windows = getattr(args, "unique_windows", False)
    if unique_windows:
        if not timed:
            raise ValueError("unique windows require the timed teacher")
        recipe["unique_windows"] = True
    if getattr(args, "augment", False):
        if not timed:
            raise ValueError("--augment applies to the timed teacher only")
        recipe["augment"] = True
    if getattr(args, "video", False):
        # Never names index or middle (idm/video_training.py).
        if not timed or unique_windows or getattr(args, "finger_labels", None) or getattr(args, "augment", False) or "base_channels" in recipe:
            raise ValueError("--video needs --timed and takes no width, augment, unique windows or finger labels")
        if "epochs" not in recipe:
            raise ValueError("--video needs --epochs, which sets its learning-rate schedule")
        if recipe["epochs"] < 1 or recipe.get("patience", 1) < 1:
            raise ValueError("--video needs --epochs and --patience of at least 1")
        recipe["video"] = True
    reference = getattr(args, "baseline", None)
    if reference:
        if not unique_windows or not recipe.get("init") or not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+\.pt", reference):
            raise ValueError("baseline requires a V4 Net2Net init and a timed checkpoint path")
        recipe["baseline"] = reference
    fingers = getattr(args, "finger_labels", None)
    if fingers and not timed:
        raise ValueError("--finger-labels applies to the timed teacher only")
    if unique_windows and not fingers:
        raise ValueError("V4 training requires --finger-labels (build_finger_labels.py)")
    finger_text = None
    if fingers:
        from trueskate_ai.idm.finger_labels import read
        read(fingers)
        finger_text = Path(fingers).read_text()
        recipe["finger_labels"] = hashlib.sha256(finger_text.encode()).hexdigest()
    if recipe.keys() & {"lr","onoff_weight","patience","init"} and not timed:
        raise ValueError("--lr, --onoff-weight, --patience and --init apply to the timed teacher only")
    if "init" in recipe and (not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+\.pt", recipe["init"])):
        raise ValueError("--init names <run>/<name>.pt under the timed runs folder")
    if timed:
        if getattr(args,"test_after",False) or args.pico:
            raise ValueError("timed teacher uses a separate training run and explicit final test")
        if recipe.get("batch_size",1) != 1:
            raise ValueError("timed teacher currently uses one native window per batch")
        if not args.budget_ledger:
            raise ValueError("timed training requires a shared cumulative budget ledger")
        job_identity=dict(run=args.run,bundle_hash=args.bundle_hash,recipe=recipe,
                          **({"command":"test"} if args.command=="test" else {}),
                          seconds=seconds,resume=getattr(args,"resume",False))
        if args.job_file and args.job_file.exists():
            prior=json.loads(args.job_file.read_text())
            if prior.get("timed_launch")!=job_identity:
                raise ValueError("existing job file identifies a different timed launch; use a new path")
            return prior
        reserve_timed_budget(args.budget_ledger,args.run,seconds,args.approved_budget_usd, v4=unique_windows)
    import modal
    app = modal.App("trueskate-trick-model1")
    image = (modal.Image.debian_slim(python_version="3.11")
             .apt_install("ffmpeg", "libglib2.0-0")
             .pip_install("torch==2.12.0", "opencv-python-headless==4.13.0.92", "numpy==2.4.6", "scipy==1.17.1",
                          "pillow==12.2.0", "av==18.1.1")
             .env({"PYTHONPATH": "/root/src", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
             .add_local_dir(str(ROOT/"src/trueskate_ai"), remote_path="/root/src/trueskate_ai"))
    data = modal.Volume.from_name(DATA_VOLUME)
    models = modal.Volume.from_name(MODELS_VOLUME)

    @app.function(image=image, gpu="L4", cpu=(4, 4), memory=(16384, 16384), timeout=seconds, serialized=True,
                  retries=0, max_containers=1, scaledown_window=2,
                  # Modal now rejects ephemeral disks under 512 GiB; the timed teacher reads the volume directly.
                  **({} if timed else dict(ephemeral_disk=512*1024)), volumes={"/data": data, "/models": models})
    def worker(mode, bundle_hash, run, resume, recipe, pico, evaluate_after, launch_token, stop_at, timed, finger_text=None):
        if launch_token:
            # The same Modal input may restart on a new container after preemption.
            # Its reservation has a single wall-clock deadline across those incarnations.
            import signal
            left = int(stop_at - time.time())
            if left < 1:
                raise TimeoutError("campaign attempt reservation expired")
            signal.alarm(left)
            modal.Dict.from_name("trueskate-pico-launches", create_if_missing=True)[launch_token] = modal.current_function_call_id()
        import torch
        from trueskate_ai.idm.trick.training import Recipe, test_once, train
        if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name():
            raise RuntimeError("expected pinned L4")
        torch.set_num_threads(4)
        bundle, out = Path("/data")/bundle_hash, Path("/models")/(PICO_RUNS if pico else RUNS)/run
        if timed:
            import signal
            left=int(stop_at-time.time())
            if left<1:
                raise TimeoutError("timed teacher runtime reservation expired")
            signal.alarm(left)
            from trueskate_ai.idm.timed_training import train as timed_train, test_once as timed_test
            fingers=None
            if finger_text is not None:
                fingers=Path("/tmp/finger-labels.json")
                fingers.write_text(finger_text)
            if mode=="test":
                return timed_test(bundle/"bundle.json",Path("/models")/TIMED_RUNS/run,"cuda",fingers=fingers,
                                  commit=models.commit,expected_bundle=bundle_hash)
            from trueskate_ai.idm.timed_training import continues_launch
            # Modal reruns the same call on a new container after preemption.
            resume=continues_launch(Path("/models")/TIMED_RUNS/run,modal.current_function_call_id(),resume)
            models.commit()
            if recipe.get("video"):
                from trueskate_ai.idm.video_training import train as video_train
                return video_train(bundle/"bundle.json",Path("/models")/TIMED_RUNS/run,epochs=recipe["epochs"],
                                   device="cuda",resume=resume,commit=models.commit,expected_bundle=bundle_hash,stop_at=stop_at,
                                   **{k:recipe[k] for k in ("lr","onoff_weight","patience") if k in recipe},
                                   **({"init":Path("/models")/TIMED_RUNS/recipe["init"]} if "init" in recipe else {}))
            return timed_train(bundle/"bundle.json",Path("/models")/TIMED_RUNS/run,
                               width=recipe.get("base_channels",None if "init" in recipe else 24),epochs=recipe.get("epochs",60),
                               device="cuda",resume=resume,commit=models.commit,expected_bundle=bundle_hash,
                               unique_windows=recipe.get("unique_windows", False),fingers=fingers,
                               augment=recipe.get("augment"),
                               baseline=(Path("/models")/TIMED_RUNS/recipe["baseline"] if "baseline" in recipe else None),
                               stop_at=stop_at if recipe.get("unique_windows") else None,
                               **({"lr":recipe["lr"]} if "lr" in recipe else {}),
                               **({"onoff_weight":recipe["onoff_weight"]} if "onoff_weight" in recipe else {}),
                               **({"patience":recipe["patience"]} if "patience" in recipe else {}),
                               **({"init":Path("/models")/TIMED_RUNS/recipe["init"]} if "init" in recipe else {}))
        if pico:  # frames are stored compressed; expand them onto local disk to memory-map
            from trueskate_ai.idm.pico_clips import bundle_hash as pico_hash, expand
            bundle = expand(bundle, Path("/tmp/bundle"))
            if pico_hash(bundle) != bundle_hash:
                raise ValueError("stored Pico bundle does not match its hash")
        if launch_token and (out / "latest.json").is_file():
            resume = True
        if mode == "train":
            result = train(bundle, out, recipe=Recipe(**recipe), device="cuda", resume=resume,
                           on_commit=models.commit, pico=pico)
            if evaluate_after and not (launch_token and (out / "test-results.json").exists()):
                test_once(bundle, out, device="cuda", on_commit=models.commit, pico=pico)
            return result
        return test_once(bundle, out, device="cuda", on_commit=models.commit, pico=pico)

    arguments = (args.command, args.bundle_hash, args.run, getattr(args, "resume", False), recipe,
                 getattr(args, "pico", False), getattr(args, "test_after", False), getattr(args, "launch_token", None), min(time.time() + seconds, deadline) if deadline is not None else time.time() + seconds, timed,
                 *([finger_text] if finger_text is not None else []))
    job_file = getattr(args, "job_file", None)
    if job_file and job_file.exists():
        return dict(job_id=json.loads(job_file.read_text())["job_id"])
    with app.run(detach=bool(job_file)):
        if not job_file:
            return worker.remote(*arguments)
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("absolute training deadline expired before launch")
        call = worker.spawn(*arguments)
        result = dict(job_id=call.object_id)
        if timed:
            result["timed_launch"]=job_identity
        save_atomic(job_file, result)
        return result


def upload(bundle: Path) -> dict:
    from trueskate_ai.idm.curved.capture import file_sha256
    from trueskate_ai.idm.trick.dataset import load_bundle
    index, _ = load_bundle(bundle)
    for entry in index["files"].values():
        if file_sha256(bundle/entry["frames"]) != entry["frames_sha256"]:
            raise ValueError("bundle frames changed")
    import modal
    volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
    with volume.batch_upload(force=False) as batch:
        batch.put_directory(str(bundle), "/" + index["sha256"])
    gib = sum(p.stat().st_size for p in Path(bundle).rglob("*") if p.is_file())/2**30
    return dict(volume=DATA_VOLUME, bundle_hash=index["sha256"], gib=round(gib, 3))


def check_campaign_disk(bundle):
    index = json.loads((bundle / "bundle.json").read_text())
    if "remaining" not in index:
        return
    if any(index["remaining"].values()) or not all(e.get("packed_frames") for e in index["recordings"]):
        raise ValueError("complete packed episode bundle required")
    frames = sum(length for e in index["recordings"] for _, length in e["episodes"])
    size = frames * index["image_width"] * index["image_height"] * 3
    extra = sum((bundle / e["labels"]).stat().st_size + 256 for e in index["recordings"])
    if size + extra > 128 * 2**30:
        raise ValueError("bundle exceeds worker disk reservation")


def upload_pico(bundle: Path) -> dict:
    check_campaign_disk(bundle)
    from trueskate_ai.idm.pico_clips import bundle_hash
    name = bundle_hash(bundle)
    import modal
    volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
    with volume.batch_upload(force=False) as batch:
        index = json.loads((bundle / "bundle.json").read_text())
        files = {"bundle.json", *(entry[key] for entry in index["recordings"] for key in ("labels", "frames"))}
        for relative in sorted(files):
            batch.put_file(str(bundle / relative), f"/{name}/{relative}")
    gib = sum((bundle / relative).stat().st_size for relative in files)/2**30
    return dict(volume=DATA_VOLUME, bundle_hash=name, gib=round(gib, 3))


def reserve_timed_budget(ledger,run,seconds,approved, *, v4=False):
    """Reserve every attempt in full before deployment, including interrupted launches."""
    cost=math.ceil((hourly_usd()*seconds/3600+OVERHEAD_USD)*100)/100
    reserve_cloud_cost(ledger, run, seconds, cost, min(25.00 if v4 else 19.99, approved))


def reserve_cloud_cost(ledger, run, seconds, cost, cap):
    """Shared ledger for V4 CPU staging, assembly and GPU segments, including retries."""
    if not (math.isfinite(cost) and math.isfinite(cap) and 0 < cost <= cap <= 25):
        raise ValueError("invalid cloud reservation")
    ledger=Path(ledger)
    ledger.parent.mkdir(parents=True,exist_ok=True)
    with ledger.with_suffix(ledger.suffix+".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=json.loads(ledger.read_text()) if ledger.exists() else []
        if sum(round(r["reserved_usd"]*100) for r in rows)+round(cost*100)>round(cap*100):
            raise ValueError("cumulative timed teacher budget exhausted")
        rows.append(dict(run=run,seconds=seconds,reserved_usd=cost,created=time.time()))
        save_atomic(ledger,rows)


def upload_timed(bundle):
    from trueskate_ai.idm.timed_dataset import load_bundle
    identity,rows=load_bundle(bundle/"bundle.json")
    import modal
    volume=modal.Volume.from_name(DATA_VOLUME,create_if_missing=True)
    paths={"bundle.json",*(r[0][k] for r in rows for k in ("frames","pts","labels"))}
    if any("skateboard" in row[0] for row in rows):
        # The timed bundle digest also binds the immutable slot catalogue.
        paths.add("skateboards.json")
    with volume.batch_upload(force=False) as batch:
        for relative in sorted(paths):
            batch.put_file(str(bundle/relative),f"/{identity}/{relative}")
    return dict(volume=DATA_VOLUME,bundle_hash=identity)


def summary(run_dir: Path) -> dict:
    if not (run_dir/"latest.json").exists() and (run_dir/"latest.pt").is_file():
        import torch
        from trueskate_ai.idm.timed_training import CHECKPOINT, VIDEO_CHECKPOINT
        latest=torch.load(run_dir/"latest.pt",map_location="cpu",weights_only=False)
        best=torch.load(run_dir/"best.pt",map_location="cpu",weights_only=False)
        history=json.loads((run_dir/"validation.json").read_text())
        if (latest.get("schema") not in (CHECKPOINT,VIDEO_CHECKPOINT) or best.get("schema")!=latest["schema"]
                or latest["config"]!=best["config"] or latest["history"]!=history
                or latest["epoch"]!=history[-1]["epoch"]):
            raise ValueError("inconsistent timed checkpoint or validation history")
        chosen=next(row for row in history if row["epoch"]==best["epoch"])
        result=dict(schema=latest["schema"],epochs=latest["epoch"],chosen_epoch=best["epoch"],
                    bundle=latest["config"]["bundle"],config=latest["config"],
                    validation=chosen["validation"],training=chosen.get("training"),epoch_seconds=[row["seconds"] for row in history])
        if (run_dir/"test-results.json").exists():
            result["test"]=json.loads((run_dir/"test-results.json").read_text())
        return result
    pointer = json.loads((run_dir/"latest.json").read_text())
    chosen = int(pointer["best_checkpoint"][6:9])
    validation = json.loads((run_dir/f"validation-{chosen:03}.json").read_text())["summary"]
    result = dict(epochs=pointer["epoch"], complete=pointer["complete"], chosen_epoch=chosen, validation=validation)
    if (run_dir/"test-results.json").exists():
        result["test"] = json.loads((run_dir/"test-results.json").read_text())["summary"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--data-root", type=Path, required=True)
    f.add_argument("--roots", nargs="+", required=True)
    f.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("pack")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=144)
    p.add_argument("--jobs", type=int, default=4)
    u = sub.add_parser("upload")
    which = u.add_mutually_exclusive_group(required=True)
    which.add_argument("--bundle", type=Path)
    which.add_argument("--pico-bundle", type=Path)
    which.add_argument("--timed-bundle", type=Path)
    for mode in ("train", "test"):
        r = sub.add_parser(mode)
        r.add_argument("--bundle-hash", required=True)
        r.add_argument("--run", required=True)
        r.add_argument("--approved-budget-usd", type=float, required=True)
        r.add_argument("--max-seconds", type=int, required=True)
        r.add_argument("--pico", action="store_true", help="a Pico bundle (idm/pico_clips.py)")
        r.add_argument("--timed",action="store_true",help="three-track timed Pico teacher")
        r.add_argument("--budget-ledger",type=Path,help="same local ledger for every timed campaign GPU reservation")
        r.add_argument("--job-file", type=Path)
        r.add_argument("--finger-labels", type=Path, help="timed: build_finger_labels.py output; required for V4")
        if mode == "train":
            r.add_argument("--epochs", type=int)
            r.add_argument("--base-channels", type=int)
            r.add_argument("--batch-size", type=int)
            r.add_argument("--resume", action="store_true")
            r.add_argument("--baseline", help="score the parent of the V4 warm start on the final validation set")
            r.add_argument("--unique-windows", action="store_true", help="V4: one loss per native query, rotating training boundaries")
            r.add_argument("--video", action="store_true", help="timed: the video attention network, fingers unnamed; needs --epochs")
            r.add_argument("--augment", action="store_true", help="timed: vary each training window's colours and position (always on with --unique-windows)")
            r.add_argument("--lr", type=float, help="timed teacher AdamW rate (default 1e-3; 5e-4 with --video)")
            r.add_argument("--onoff-weight", type=float, help="timed: scale of the contact on/off losses (default 1; 3 with --video)")
            r.add_argument("--patience", type=int, help="timed: stop after N epochs without a better validation event F1")
            r.add_argument("--init", help="timed: warm-start from <run>/<name>.pt on the models volume; "
                           "the architecture (e.g. a grow_checkpoint.py output) comes from that checkpoint")
            r.add_argument("--test-after", action="store_true")
            r.add_argument("--deadline-epoch",type=float,help="absolute UTC POSIX deadline, in addition to the runtime cap")
    s = sub.add_parser("summary")
    s.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        from trueskate_ai.idm.trick.dataset import freeze
        manifest = freeze(args.data_root, args.roots, args.out)
        result = dict(sha256=manifest["sha256"], counts=manifest["counts"], excluded=len(manifest["excluded"]))
    elif args.command == "pack":
        from trueskate_ai.idm.trick.dataset import pack
        index = pack(args.manifest, args.data_root, args.out, size=(args.width, args.height), jobs=args.jobs)
        result = dict(bundle_hash=index["sha256"], clips=len(index["files"]))
    elif args.command == "upload":
        result = upload_timed(args.timed_bundle) if args.timed_bundle else upload_pico(args.pico_bundle) if args.pico_bundle else upload(args.bundle)
    elif args.command == "summary":
        result = summary(args.run_dir)
    else:
        result = execute(args)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
