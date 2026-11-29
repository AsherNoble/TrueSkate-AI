"""Budgeted endpoint campaign benchmark on one L4, four physical cores, 64 GiB.

Run with the main checkout .venv Python. Test labels are never loaded by benchmark.
Reserve every attempt before calling Modal, including failed builds. Output and
ledger live in the evidence folder (or tmp while staging).
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))


def benchmark(bundle, out):
    import resource
    import statistics
    import time
    import torch
    from torch.utils.data import DataLoader
    from trueskate_ai.model1.trick.dataset import TrickDataset
    from trueskate_ai.model1.trick.model import TrickModel, loss_function
    from trueskate_ai.model1.trick.training import evaluate
    from trueskate_ai.model1.curved.training import atomic_checkpoint
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    began = time.monotonic()
    train = TrickDataset(bundle, "train", limit=32)
    val = TrickDataset(bundle, "validation", limit=8)
    load = (time.monotonic()-began)/(len(train)+len(val))
    model = TrickModel(endpoints=True).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    loader = DataLoader(train, batch_size=4, shuffle=False)
    batch_size, accumulation = 4, 1
    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    try:
        for batch in loader:
            start = time.monotonic()
            batch = {k: v.cuda() for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss_function(model(batch["video"], batch["times"]), batch).backward()
            optimizer.step()
            torch.cuda.synchronize()
            elapsed.append((time.monotonic()-start)/len(batch["video"]))
    except torch.cuda.OutOfMemoryError:
        # A separate diagnosed attempt is required: do not report a partial benchmark.
        raise RuntimeError("batch 4 OOM: rerun benchmark with batch 2/accumulation 2") from None
    start = time.monotonic()
    evaluate(model, val, device="cuda", batch_size=batch_size)
    validation = (time.monotonic()-start)/len(val)
    start = time.monotonic()
    atomic_checkpoint(out, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                               torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
    checkpoint = time.monotonic()-start
    return dict(load_s_per_clip=load, train_s_per_clip=statistics.median(elapsed[1:] or elapsed),
                validation_s_per_clip=validation, checkpoint_s=checkpoint, fixed_s=30.,
                host_bytes_per_clip=train.frames[0].nbytes*1.05,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                measured_train=len(train), measured_validation=len(val), batch_size=batch_size,
                accumulation=accumulation, elapsed_s=time.monotonic()-began)


def execute(args):
    from trueskate_ai.model1.trick.campaign import Ledger, USD_PER_SECOND
    if args.seconds < 60 or args.seconds > 1200:
        raise ValueError("benchmark cap must be 60–1200 seconds")
    # Include a full conservative build/startup reservation in overhead.
    ledger = Ledger(args.ledger)
    ledger.reserve(args.attempt, "benchmark", args.seconds*USD_PER_SECOND)
    ledger.reserve(args.attempt+"-startup", "overhead", args.startup_reservation)
    import modal
    app = modal.App("trueskate-command-recovery-benchmark")
    image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "libglib2.0-0")
             .pip_install("torch==2.12.0", "opencv-python-headless==4.13.0.92", "numpy==2.4.6",
                          "scipy==1.17.1", "pillow==12.2.0")
             .env({"PYTHONPATH": "/root/src", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
             .add_local_dir(str(ROOT/"src/trueskate_ai"), remote_path="/root/src/trueskate_ai"))
    volume = modal.Volume.from_name("trueskate-trick-model1")

    @app.function(image=image, gpu="L4", cpu=(4, 4), memory=(65536, 65536), timeout=args.seconds,
                  retries=0, serialized=True, max_containers=1, scaledown_window=2, volumes={"/data": volume})
    def worker(bundle_hash):
        import torch
        if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name():
            raise RuntimeError("expected L4")
        return benchmark(Path("/data")/bundle_hash, Path("/tmp/benchmark.pt"))

    with modal.enable_output(), app.run():
        result = worker.remote(args.bundle)
    # Keep reservation until Modal's final usage receipt is reconciled, including startup.
    args.out.write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--attempt", required=True)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--startup-reservation",type=float,choices=(.1,.5),default=.5)
    print(json.dumps(execute(p.parse_args()), indent=2))
