"""Capture XR2 gameplay, optionally alongside an external view of the robotic hand."""
import argparse
import asyncio
import csv
import os
from pathlib import Path
import time


async def capture_game(screen, folder, seconds):
    intervals = []
    deadline = time.monotonic() + seconds
    with (folder / "frames.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["request_ns", "receive_ns", "image"])
        while time.monotonic() < deadline:
            start = time.monotonic_ns()
            data = await asyncio.wait_for(screen.get_screenshot(), 4)
            end = time.monotonic_ns()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid screenshot payload")
            name = f"{len(intervals):04d}.png"
            (folder / name).write_bytes(data)
            writer.writerow([start, end, name])
            stream.flush()
            intervals.append((start, end))
    return intervals


async def capture(args):
    from pymobiledevice3.remote.native_tunnel import NativeRemotedTunnel
    from pymobiledevice3.remote.userspace_tunnel import UserspaceRsdTunnel
    from pymobiledevice3.services.dvt.instruments.dvt_provider import DvtProvider
    from pymobiledevice3.services.dvt.instruments.screenshot import Screenshot

    args.out.mkdir(parents=True, exist_ok=False)
    game = args.out / "game"
    game.mkdir()
    udid = os.environ["IPHONE_XR2_UDID"]
    tunnel = NativeRemotedTunnel if args.tunnel == "native" else UserspaceRsdTunnel
    async with tunnel(serial=udid) as rsd:
        if rsd.udid.replace("-", "").lower() != udid.replace("-", "").lower():
            raise RuntimeError("Resolved device differs from configured XR2")
        async with DvtProvider(rsd) as dvt, Screenshot(dvt) as screen:
            await asyncio.wait_for(screen.get_screenshot(), 8)
            if args.game_only:
                samples = await capture_game(screen, game, args.seconds)
                print(f"{len(samples)} game images")
                return
            await capture_pair(screen, args, game)


async def capture_pair(screen, args, game):
    hand = args.out / "hand"
    hand.mkdir()
    executable = args.app.resolve() / "Contents" / "MacOS" / "ioscap"
    with (hand / "capture.log").open("w") as log:
        camera = await asyncio.create_subprocess_exec(
            str(executable), args.hand_source, str(args.seconds + 2),
            str(hand), "2", stdout=log, stderr=log,
        )
    try:
        async with asyncio.timeout(15):
            while not any(hand.glob("f*.jpg")):
                if camera.returncode is not None:
                    raise RuntimeError("Hand capture ended before the first frame")
                await asyncio.sleep(0.05)
        samples = await capture_game(screen, game, args.seconds)
        await asyncio.wait_for(camera.wait(), 12)
    finally:
        if camera.returncode is None:
            camera.kill()
            await camera.wait()
    times = sorted(int(p.stem.split("-")[-1]) for p in hand.glob("f*.jpg"))
    overlap = sum(times[0] <= start <= end <= times[-1] for start, end in samples)
    if not overlap or camera.returncode:
        raise RuntimeError("Incomplete paired observation")
    print(f"{len(times)} hand images, {len(samples)} game images, {overlap} inside hand capture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tunnel", choices=("native", "userspace"), default="native")
    parser.add_argument("--game-only", action="store_true")
    parser.add_argument("--app", type=Path)
    parser.add_argument("--hand-source", help="ioscap selector for the phone viewing the hand")
    parser.add_argument("--seconds", type=int, choices=range(1, 61), metavar="1..60", default=8)
    parser.add_argument("--out", type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()
    if not args.game_only and not (args.app and args.hand_source):
        parser.error("Paired capture requires --app and --hand-source")
    asyncio.run(asyncio.wait_for(capture(args), args.seconds + 60))
