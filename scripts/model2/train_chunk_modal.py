"""Bounded Modal L4 training for the chunked touch-state Model 2.

Reserves against the same sprint ledger as train_scene_modal.py (cloud-budget.json under
--sprint-root) before uploading; reservations are not refunded automatically.
"""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_scene_modal import ROOT, reserve  # noqa: E402

from trueskate_ai.model2.chunk_training import load_clips  # noqa: E402


def execute(args):
    if not args.sprint_root.is_absolute() or not args.dataset.is_absolute():
        raise ValueError('absolute dataset and sprint roots required')
    for split in ('train', 'validation'):          # exercise the loader before paying
        manifest, clips = load_clips(args.dataset, split, args.chunk)
        if not clips:
            raise ValueError(f'no {split} clips')
    planner = bool(args.horizon or args.flow)
    if (args.outcomes or args.blank or args.motion) and not planner:
        raise ValueError('--outcomes, --blank and --motion need the planner (--horizon or --flow)')
    if args.relative and not args.flow:
        raise ValueError('--relative needs --flow')
    if args.motion and args.flow:
        raise ValueError('--motion is for the frame-by-frame planner, not --flow')
    if planner and (args.bins <= 0 or args.chunk != 3):
        raise ValueError('the planner needs --bins > 0 and --chunk 3')   # fail here, not after paying
    ledger = reserve(args.sprint_root, args.run, args.max_seconds)
    options = dict(width=args.width, layers=args.layers, heads=args.heads, chunk=args.chunk, bins=args.bins,
                   still=args.still, strong=args.strong, horizon=args.horizon, outcomes=args.outcomes, blank=args.blank, motion=args.motion,
                   flow=args.flow, relative=args.relative)
    ledger['reservations'][-1].update(dataset=str(args.dataset), model='plan_policy' if planner else 'chunk_policy', epochs=args.epochs, **options)
    (args.sprint_root/'cloud-budget.json').write_text(json.dumps(ledger, indent=1))
    import modal
    volume = modal.Volume.from_name('trueskate-models')
    data_run = args.reuse_data or args.run      # reuse: that run's upload of this same dataset
    if not args.reuse_data:
        prefix = f'/chunk-policy/{args.run}'
        with volume.batch_upload(force=False) as upload:
            upload.put_file(str(args.dataset/'manifest.json'), prefix+'/data/manifest.json')
            for row in manifest['recordings']:
                upload.put_file(str(args.dataset/f"{row['id']}.npz"), prefix+f"/data/{row['id']}.npz")
    app = modal.App('trueskate-chunk-policy')
    image = (modal.Image.debian_slim(python_version='3.11').apt_install('libglib2.0-0')
             .pip_install('torch==2.12.0', 'opencv-python-headless==4.13.0.92', 'numpy==2.4.6')
             .env({'PYTHONPATH': '/root/src'})
             .add_local_dir(str(ROOT/'src/trueskate_ai'), remote_path='/root/src/trueskate_ai'))

    @app.function(image=image, gpu='L4', cpu=(4, 4), memory=(16384, 16384), timeout=args.max_seconds,
                  retries=0, max_containers=1, scaledown_window=2, volumes={'/models': volume}, serialized=True)
    def worker(run, data_run, seconds, epochs, batch_size, options):
        import torch
        from trueskate_ai.model2.chunk_policy import Config
        from trueskate_ai.model2.chunk_training import train
        if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name():
            raise RuntimeError('expected L4')
        base = Path('/models')/'chunk-policy'/run
        try:
            shape = dict(width=options['width'], layers=options['layers'], heads=options['heads'],
                         chunk=options['chunk'], bins=options['bins'])
            if options['horizon'] or options['flow']:   # planning Model 2
                from trueskate_ai.model2.plan_policy import PlanConfig
                from trueskate_ai.model2.plan_training import train
                extra = dict(blank=options['blank'], saved=volume.commit)   # preemption resumes from here
                cfg = PlanConfig(**shape, horizon=options['horizon'] or 60, outcomes=options['outcomes'], motion=options['motion'],
                                 flow=options['flow'], flow_relative=options['relative'])
            else:
                cfg, extra = Config(**shape), {}
            best, history = train(Path('/models')/'chunk-policy'/data_run/'data', base/'training', epochs=epochs,
                                  batch_size=batch_size, device='cuda', max_seconds=max(60, seconds-180), cfg=cfg,
                                  still=options['still'], strong=options['strong'], **extra)
            return dict(best=best, history=history)
        finally:
            volume.commit()

    with app.run(detach=True):      # a laptop sleep or network drop must not stop the run
        # spawn: a detached call keeps running if this laptop sleeps (a blocking .remote() was cancelled, v2-03)
        call = worker.spawn(args.run, data_run, args.max_seconds, args.epochs, args.batch_size, options)
        print(f'call {call.object_id}; outputs land in chunk-policy/{args.run}/training', flush=True)
        result = call.get()
    (args.sprint_root/f'{args.run}-result.json').write_text(json.dumps(result, indent=1))
    print(f"best epoch {result['best']['epoch']}: {json.dumps(result['best'])}")
    print(f"Reservation total: ${sum(r['reserved_usd'] for r in ledger['reservations']):.2f}; "
          f"fetch chunk-policy/{args.run}/training from trueskate-models")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True); p.add_argument('--sprint-root', type=Path, required=True)
    p.add_argument('--run', required=True); p.add_argument('--max-seconds', type=int, default=1800)
    p.add_argument('--epochs', type=int, default=120); p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--width', type=int, default=128); p.add_argument('--layers', type=int, default=4)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--chunk', type=int, default=6, help='frames per decision (3 = every 50 ms)')
    p.add_argument('--bins', type=int, default=0, help='position cells per axis (0 = regressed positions)')
    p.add_argument('--still', action='store_true', help='hold the board still 0.5-3 s before the first touch')
    p.add_argument('--horizon', type=int, default=0, help='planning Model 2: longest plan in frames (0 = plain chunked)')
    p.add_argument('--outcomes', action='store_true', help='planner: condition on attempt outcome (landed/failed)')
    p.add_argument('--blank', action='store_true', help='planner: blank the frames of random chunks in training')
    p.add_argument('--motion', action='store_true', help='planner: a held finger moves by a predicted per-frame step')
    p.add_argument('--flow', type=int, default=0, help='planner: frames per plan, written at once by flow matching')
    p.add_argument('--relative', action='store_true', help='--flow: a held finger plans offsets from where it is')
    p.add_argument('--strong', action='store_true', help='stronger per-clip colour/contrast/position changes')
    p.add_argument('--reuse-data', help="earlier run whose upload of this same dataset to reuse")
    execute(p.parse_args())


if __name__ == '__main__':
    main()
