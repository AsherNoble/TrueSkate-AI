"""Run four bounded UIKit/USB traces over the established XR2 debug probe and Wi-Fi."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

OPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OPS))
from record_pico_kickflips import WRAPPER, http
from xr2_timed_paths.schedule import RUNS, build


WDA_LAUNCH_ATTEMPTS = 3
WDA_RELAUNCH_BACKOFF_S = 5
TUNNEL_OPEN_ATTEMPTS = 3
TUNNEL_RETRY_BACKOFF_S = 5
OVERLAY = "AutomationModeUI"


def reset_overlay(python, address, port, log):
    """End iOS's automation overlay before a fresh WDA launch.

    Each launch leaves the overlay one unresponsive input connection that the
    phone's input and display process keeps servicing. Game frames come late
    more often as they pile up (V4-147-20261214). iOS starts a new overlay for
    the next session. Best effort: a failed lookup or kill is logged in wda.log
    and the launch goes ahead.
    """
    dvt = [python, "-m", "pymobiledevice3", "developer", "dvt"]
    rsd = ["--rsd", address, str(port)]
    try:
        out = subprocess.run(dvt + ["proclist"] + rsd, capture_output=True, text=True,
                             timeout=30, check=True).stdout
        pids = [p["pid"] for p in json.loads(out[out.index("["):]) if p.get("name") == OVERLAY]
        for pid in pids:
            done = subprocess.run(dvt + ["kill", str(pid)] + rsd, capture_output=True, text=True, timeout=30)
            log.write(f"--- overlay reset: ended {OVERLAY} pid {pid} (exit {done.returncode})\n")
        if not pids:
            log.write(f"--- overlay reset: no {OVERLAY} running\n")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
        log.write(f"--- overlay reset skipped: {type(error).__name__}\n")
    log.flush()


def finish(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(5)


def open_tunnel(stack, args, out):
    """Open the batch's own Wi-Fi tunnel, retrying a failure before it is ready.

    Until the tunnel reports ready nothing reaches the phone, so a transient
    timeout over Wi-Fi is retried a bounded number of times (one stopped
    V4-147-20261214's cycle L). Each failed attempt is ended and logged in
    tunnel.log. The last failure is raised unchanged. Identity checks on a
    ready tunnel are never retried.
    """
    for attempt in range(1, TUNNEL_OPEN_ATTEMPTS + 1):
        if attempt > 1:
            time.sleep(TUNNEL_RETRY_BACKOFF_S)
        tunnel = subprocess.Popen(["sudo", "-n", WRAPPER, args.phone_ip], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
        try:
            for line in tunnel.stdout:
                if not line.startswith("{"):
                    continue
                ready = json.loads(line)
                if ready["event"] == "pmd3-tunnel-error":
                    raise RuntimeError(ready["error"])
                if ready["event"] == "pmd3-tunnel-ready":
                    break
            else:
                raise RuntimeError("XR2 tunnel closed before ready")
        except RuntimeError as error:
            tunnel.stdin.close()
            finish(tunnel)
            with (out / "tunnel.log").open("a") as log:
                log.write(f"--- tunnel open attempt {attempt} of {TUNNEL_OPEN_ATTEMPTS} failed: {error}\n")
            if attempt == TUNNEL_OPEN_ATTEMPTS:
                raise
            continue
        stack.callback(finish, tunnel)
        stack.callback(tunnel.stdin.close)
        return tunnel, ready


@contextmanager
def connection(args, out, *, require_wda=True):
    with ExitStack() as stack:
        if args.rsd:
            address, port = args.rsd
        else:
            tunnel, ready = open_tunnel(stack, args, out)
            if ready["host"] != args.phone_ip:
                raise RuntimeError("Wi-Fi tunnel resolved a different address")
            address, port = ready["address"], str(ready["rsd_port"])
            # Drain the owned tunnel throughout the session. A full logging pipe
            # can block its event loop even while its network link is healthy.
            def drain():
                with (out / "tunnel.log").open("a") as log:
                    for line in tunnel.stdout:
                        log.write(line)
                        log.flush()
            threading.Thread(target=drain, daemon=True).start()
        verify = """
import asyncio,sys
from pathlib import Path
from pymobiledevice3.remote.remote_service_discovery import RemoteServiceDiscoveryService
async def run():
    async with RemoteServiceDiscoveryService((sys.argv[1],int(sys.argv[2]))) as r:
        if r.udid.casefold()!=Path(sys.argv[3]).read_text().strip().casefold():
            raise ValueError('RSD target differs from registered XR2')
asyncio.run(run())
"""
        subprocess.run([args.tunnel_python, "-c", verify, address, port, args.device_id_file],
                       check=True, timeout=20)
        # An exact stopped-attachment export worker must not launch or
        # otherwise manage WDA while a separate physical owner plays.
        if not require_wda:
            yield address,port
            return
        base = "http://" + args.phone_ip + ":8100"
        def wda_ready():
            try:
                return http(base + "/status", timeout=2)["value"]["ready"] is True
            except OSError:
                return False
        if not wda_ready():
            if not args.runner:
                raise RuntimeError("WDA is stopped, provide the installed XR2 runner bundle")
            log = stack.enter_context((out / "wda.log").open("x"))
            reset_overlay(args.tunnel_python, address, port, log)
            # WDA is not running here, so a fresh launch restarts nothing
            # healthy. A transient service connect timeout over the Wi-Fi
            # tunnel ends the runner early; relaunch it a bounded number of
            # times before declaring the launch failed. All attempts share
            # wda.log so connection-only evidence keeps its two file names.
            for attempt in range(1, WDA_LAUNCH_ATTEMPTS + 1):
                if attempt > 1:
                    log.write(f"--- bounded WDA launch attempt {attempt} of {WDA_LAUNCH_ATTEMPTS}\n")
                    log.flush()
                    time.sleep(WDA_RELAUNCH_BACKOFF_S)
                runner = subprocess.Popen([args.tunnel_python, "-m", "pymobiledevice3", "developer", "dvt",
                                           "xcuitest", args.runner, "--rsd", address, port],
                                          stdout=log, stderr=subprocess.STDOUT)
                stack.callback(finish, runner)
                limit = time.monotonic() + 45
                while not wda_ready():
                    if runner.poll() is not None or time.monotonic() > limit:
                        break
                    time.sleep(.5)
                else:
                    break
                finish(runner)
            else:
                raise RuntimeError("bounded XR2 WDA launch failed, see wda.log")
        yield address, port


def resume_trace(folder, pair, mode, scorer):
    if not folder.exists():
        return False
    required = ("plan.json", "player.json", "receipts.json", "phone.jsonl", "clock-postflight.json")
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"{folder.name} already exists. Recover its evidence before resuming. Missing {missing}")
    plan = json.loads((folder / "plan.json").read_text())
    player = json.loads((folder / "player.json").read_text())
    if plan != build(pair) or player.get("path_mode") != mode or player.get("status") != "passed":
        raise ValueError(f"{folder.name} does not match the requested completed run")
    checked = scorer(folder)
    (folder / "comparison.json").write_text(json.dumps(checked, indent=2) + "\n")
    if not checked["usb_matches_schedule"]:
        raise RuntimeError(f"{folder.name} USB differs from the planned trajectory")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="verify and reuse each existing completed trace")
    p.add_argument("--port", required=True)
    p.add_argument("--phone-ip", required=True)
    p.add_argument("--rsd", nargs=2, help="use an already established XR2 tunnel")
    p.add_argument("--tunnel-python", required=True)
    p.add_argument("--helper", required=True)
    p.add_argument("--runner", help="registered WDA runner bundle to start if idle")
    p.add_argument("--device-id-file", default="/usr/local/libexec/trueskate/xr2.udid")
    args = p.parse_args()
    os.umask(0o077)
    if args.resume and not args.out.is_dir():
        p.error("--resume requires an existing comparison directory")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    from xr2_timed_paths.analyze import analyze_suite, analyze_trace
    with connection(args, args.out) as (address, port):
        for index, (pair, mode) in enumerate(RUNS):
            label = f"{index + 1:02d}-{pair}-{mode}"
            folder = args.out / label
            if args.resume and resume_trace(folder, pair, mode, analyze_trace):
                continue
            plan = args.out / (label + ".plan.json")
            plan.write_text(json.dumps(build(pair)) + "\n")
            # An aborted earlier experiment may still have a named log in the app.
            run = f"paths-{time.time_ns()}-{index}"
            with (args.out / (label + ".run.json")).open("x") as stream:
                json.dump(dict(run=run, pair=pair, mode=mode), stream)
            subprocess.run([sys.executable, str(OPS / "xr2_touch_timeline/run_helper_pilot.py"),
                            "--out", str(args.out / label), "--plan", str(plan), "--run", run,
                            "--path-mode", mode, "--helper", args.helper, "--phone-ip", args.phone_ip,
                            "--port", args.port, "--rsd", address, port, "--tunnel-python", args.tunnel_python,
                            "--scene-ops", str(OPS)], check=True, timeout=120)
            checked = analyze_trace(args.out / label)
            (args.out / label / "comparison.json").write_text(json.dumps(checked, indent=2) + "\n")
            if not checked["usb_matches_schedule"]:
                raise RuntimeError(f"{label} USB differs from the planned trajectory; remaining dispatches stopped")
    result = analyze_suite(args.out)
    print(json.dumps(result["summary"], indent=2))
    return 0 if result["summary"]["usb_matches_schedule"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
