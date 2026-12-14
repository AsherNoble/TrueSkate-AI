"""Install only the approved Pico image and verify the full original on restore."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from v4_device.context import IMAGE_SHA, PILOT, STOCK_SHA, active_root, guard, marker


def main():
    campaign = active_root()
    root = campaign / "jitter-candidate"
    owner = marker(campaign)
    STOCK = (
        campaign.parent
        / PILOT
        / "inbound-load-and-pilot-01/five-ms-candidate/deployed.bin"
    )
    IMAGE = root / "build/pico_stream.ino.bin"
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("install", "restore"))
    parser.add_argument("tag")
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum():
        raise ValueError("invalid tag")
    if args.action == "install" and guard(campaign)["owner"] != owner:
        raise RuntimeError("missing owned rig booking")
    stock = STOCK.read_bytes()
    if len(stock) != 4194304 or hashlib.sha256(stock).hexdigest() != STOCK_SHA:
        raise RuntimeError("stock recovery image differs from the known original")
    image = IMAGE.read_bytes()
    if hashlib.sha256(image).hexdigest() != IMAGE_SHA:
        raise RuntimeError("candidate differs from the approved image")
    recovery = root / "stock-sectors.bin"
    payload = stock[: 4096 * ((len(image) + 4095) // 4096)]
    if recovery.exists() and recovery.read_bytes() != payload:
        raise RuntimeError("recovery prefix differs")
    recovery.write_bytes(payload)
    prepared = root / "prepared.json"
    if not prepared.exists():
        prepared.write_text(
            json.dumps(
                {
                    "sha256": IMAGE_SHA,
                    "bytes": len(image),
                    "original_sha256": STOCK_SHA,
                    "recovery_bytes": len(payload),
                },
                indent=2,
            )
            + "\n"
        )
    pkg = Path.home() / (
        "Library/Arduino15/packages/rp2040/tools/pqt-openocd/4.0.1-8ec9d6f"
    )
    start = [
        str(pkg / "bin/openocd"),
        "-s",
        str(pkg / "share/openocd/scripts"),
        "-f",
        "interface/cmsis-dap.cfg",
        "-f",
        "target/rp2350.cfg",
        "-c",
        "adapter speed 1000",
    ]
    if args.action == "install":
        ops = (
            f"verify_image {recovery} 0x10000000 bin; flash write_image erase {IMAGE} 0x10000000 bin; "
            f"verify_image {IMAGE} 0x10000000 bin"
        )
        target = image
    else:
        ops = (
            f"flash write_image erase {recovery} 0x10000000 bin; verify_image {recovery} 0x10000000 bin; "
            f"verify_image {STOCK} 0x10000000 bin"
        )
        target = payload
    command = (
        "init; reset halt; set rc [catch {" + ops + "} msg]; reset run; "
        "if {$rc} {echo $msg; shutdown error}; echo VERIFIED; shutdown"
    )
    log = root / (args.tag + ".log")
    with log.open("x") as sink:
        done = subprocess.run(
            start + ["-c", command],
            stdout=sink,
            stderr=subprocess.STDOUT,
            timeout=200,
            check=False,
        )
    if done.returncode or "VERIFIED" not in log.read_text():
        raise RuntimeError("SWD verification failed: " + str(log))
    print(args.action, "verified", hashlib.sha256(target).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
