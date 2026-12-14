"""Laptop delivery of one prepared V4 packet. Check first, then detach on the rig."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
import os
import re
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

from v4_release import campaign, safe_relative
from v4_runtime import regular, require


def packet(directory, spec, key):
    """Build the transport from named inputs only. Never include watch credentials."""
    out = io.BytesIO()
    pins = {"campaign.json": key, "release.tar.gz": spec["archive_sha256"]}
    for parent, items in (("inputs", spec["indexes"]), ("release", spec["files"])):
        pins.update({parent + "/" + name: identity for name, identity in items.items()})
    with tarfile.open(mode="w:gz", fileobj=out) as sender:
        for name, digest in pins.items():
            path = regular(directory / safe_relative(name))
            data = path.read_bytes()
            require(
                hashlib.sha256(data).hexdigest() == digest, "changed transfer input"
            )
            info = tarfile.TarInfo(name)
            info.mode = 0o700 if os.access(path, os.X_OK) else 0o600
            info.size = len(data)
            sender.addfile(info, io.BytesIO(data))
    return out.getvalue()


def launch_alerts(evidence, run, status, prior_seq, now):
    """Check the Worker receipt and the phone reservation it protects."""
    ack = evidence("heartbeat-ack")
    phone = evidence("phone-state")
    beat = evidence("heartbeat")
    if not (
        all(row.get("run") == run for row in (ack, phone, beat))
        and type(ack.get("seq")) is int
        and type(beat.get("seq")) is int
        and 0 < ack["seq"] <= beat["seq"]
        and ack.get("incident", True) is None
        and isinstance(phone.get("sequence"), str)
        and phone["sequence"].startswith("v4-" + run[:16] + "-")
        and phone["sequence"] == beat.get("standby")
    ):
        return False
    if status == "finished":
        # A fully reconciled resume can reuse its original closed acknowledgment.
        return (
            beat.get("event") == "finish" and beat["seq"] == ack["seq"]
            and ack.get("closed") is True and ack.get("next", True) is None
            and phone.get("status") == "closed"
        )
    # Older runners could publish a running snapshot during receipt replay.
    # A new beat may already be in flight when we read the last accepted one.
    return (
        status == "running" and beat.get("event") in ("start", "resume", "beat")
        and ack["seq"] > prior_seq and ack.get("closed") is False
        and type(ack.get("next")) is int and ack["next"] > now * 1000
        and phone.get("status") == "armed"
        and type(phone.get("due")) is int and phone["due"] > now
    )


def wait_for_launch(process, evidence, spec, key, previous, prior_seq, *, seconds=90):
    """Confirm this process or leave it untouched for manual reconciliation."""
    run = spec["run"]
    until = time.monotonic() + seconds
    while True:
        # Poll first so a quick terminal exit always gets one final read.
        exited = process.poll() is not None
        state = evidence("state")
        if state != previous and state.get("pid") == process.pid:
            started = evidence("started")
            status = state.get("status")
            if not (
                type(state["pid"]) is int
                and state.get("run") == started.get("run") == run
                and started.get("key") == key and state.get("incident") is None
                and status in ("running", "finished")
            ):
                break
            if launch_alerts(evidence, run, status, prior_seq, time.time()):
                if status == "finished":
                    # Only this run contributes to final totals. ETA includes history.
                    final = evidence("finished")
                    rows = state.get("observed", [])
                    if (
                        state.get("phase") == "done"
                        and final.get("run") == run and final.get("key") == key
                        and type(final.get("completed")) is int
                        and type(state.get("completed")) is int
                        and state["completed"] == final["completed"] == len(rows) == len(spec["cycles"])
                        and all(type(row["clips"]) is int and row["clips"] > 0 for row in rows)
                        and type(final.get("verified")) is int
                        and final["verified"] == sum(row["clips"] for row in rows)
                    ):
                        return status
                    break
                if not exited and process.poll() is None:
                    return status
        if exited or time.monotonic() >= until:
            break
        time.sleep(.2)
    raise SystemExit("Launch unconfirmed. Inspect status and heartbeat without redispatching.")


# This bootstrap lives on the laptop and travels on stdin's SSH command line.
# It verifies the entire checked transfer before installing or importing code.
BOOT = inspect.getsource(launch_alerts) + inspect.getsource(wait_for_launch) + r"""
import hashlib,io,json,os,sys,subprocess,tarfile,tempfile,time
from pathlib import Path,PurePosixPath
os.umask(0o077)
base=Path.home()/"trueskate-ai-releases"
def check(ok):
    if not ok:raise RuntimeError("invalid or changed V4 installation")
def verify(p,key):
    check(p.resolve(strict=True)==p and p.is_file())
    raw=p.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==key)
    return raw
name,action,key,sha,watch,*service=sys.argv[1:]
root=base/name
check(root.parent==base and base.resolve(strict=True)==base and base.is_dir())
if action=="install":
    data=sys.stdin.buffer.read(64*2**20)
    check(hashlib.sha256(data).hexdigest()==sha and not os.path.lexists(root))
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage=Path(tmp)/"package"
        stage.mkdir(mode=0o700)
        total=0
        with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as archive:
            for f in archive:
                member=PurePosixPath(f.name)
                total+=f.size
                check(f.isfile() and not member.is_absolute() and ".." not in member.parts
                      and f.name==str(member) and total<160*2**20)
                target=stage/member
                target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                with target.open("xb") as out:
                    out.write(archive.extractfile(f).read())
                    out.flush()
                    os.fsync(out.fileno())
                target.chmod(0o700 if f.mode&0o111 else 0o600)
        check(not os.path.lexists(root))
        stage.rename(root)
    action="check"
check(root.resolve(strict=True)==root and not root.stat().st_mode&0o077)
spec=json.loads(verify(root/"campaign.json",key))
for parent,pins in (("release",spec["files"]),("inputs",spec["indexes"])):
    folder=root/parent
    for p in folder.rglob("*"):
        check(not p.is_symlink() and (p.is_dir() or p.relative_to(folder).as_posix() in pins))
    for f,pin in pins.items():verify(folder/f,pin)
verify(root/"release.tar.gz",spec["archive_sha256"])
runner=root/"release/scripts/ops/v4_runner.py"
args=[sys.executable,"-IBu",str(runner),"--package",str(root),"--key",key,
      "--watch",str(base/watch/"watch.json")]
env=dict(HOME=str(Path.home()),PATH="/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
         LC_ALL="C",TRUESKATE_PARK_PROFILE="round4",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
         VECLIB_MAXIMUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
if action in ("install-services","verify-services","renew-test-profile"):
    check(len(service)==1)
    sys.exit(subprocess.run(args+["--service-folder",service[0],action],cwd=root,env=env).returncode)
check(not service)
if action in ("swap","give-back","swap-status"):
    check("identity" in spec)
    args[2]=str(root/"release/scripts/ops/v4_identity_play.py")
    sys.exit(subprocess.run(args[:7]+[action],cwd=root,env=env).returncode)
if action in ("check","status"):
    sys.exit(subprocess.run(args+[action],cwd=root,env=env).returncode)
# Popen alone cannot prove that the child acquired the campaign lock or
# registered its first alarm. Read only atomic receipts from this launch.
run=spec["run"]
folder=Path.home()/"trueskate-evidence"/("V4-RUN-"+run)
def evidence(stem):
    path=folder/(stem+".json")
    if not os.path.lexists(path):return {}
    check(path.resolve(strict=True)==path and path.is_file())
    row=json.loads(path.read_bytes())
    check(isinstance(row,dict))
    return row

pending=False
preflight=None
if action=="resume" and spec.get("previous_setup"):
    pending=evidence("started")["key"]!=key
if action=="run" or pending:
    result=subprocess.run(args+["check"],cwd=root,env=env,stdout=subprocess.PIPE,check=True)
    checked=json.loads(result.stdout.splitlines()[-1])
    check(checked["ready"] is True and checked.get("run",spec["run"])==spec["run"])
    check(action=="resume" or not spec.get("previous_setup"))
    if action=="run":
        preflight=checked["eta"]
        check(preflight["closure"]["seconds"] and preflight["campaign"]["seconds"]>0)
check(action in ("run","resume"))
previous=evidence("state")
prior_seq=evidence("heartbeat-ack").get("seq",0)
check(type(prior_seq) is int and prior_seq>=0)

log=root/("runner-"+str(time.time_ns())+".log")
with log.open("xb") as out:
    p=subprocess.Popen(args+[action],cwd=root,env=env,stdin=subprocess.DEVNULL,
                       stdout=out,stderr=subprocess.STDOUT,close_fds=True,start_new_session=True)
status=wait_for_launch(p,evidence,spec,key,previous,prior_seq)
receipt=dict(detached=p.pid,run=run,log=log.name,package=name,status=status)
if preflight is not None:receipt["preflight_eta"]=preflight
print(json.dumps(receipt),flush=True)
"""


def acknowledge(action, run, output):
    """The Tailscale SSH client can exit zero after a remote exception."""
    rows = output.splitlines()
    require(rows, "rig returned no receipt, check status before doing anything again")
    reply = json.loads(rows[-1])
    require(isinstance(reply, dict), "unknown rig response")
    if action in ("run", "resume"):
        require(
            reply.get("run") == run
            and type(reply.get("detached")) is int
            and reply["detached"] > 1
            and isinstance(reply.get("log"), str)
            and re.fullmatch(r"runner-[0-9]+\.log", reply["log"])
            and reply.get("status") in ("running", "finished"),
            "launch unconfirmed, check status and heartbeat without redispatching",
        )
        if action == "run":
            require(
                isinstance(reply.get("preflight_eta"), dict)
                and reply["preflight_eta"].get("closure")
                and reply["preflight_eta"].get("campaign"),
                "missing launch estimate, check status without redispatching",
            )
    elif action in ("install", "check"):
        require(
            type(reply.get("ready")) is bool and reply.get("run", run) == run,
            "incomplete or mismatched rig check",
        )
    elif action in ("swap", "give-back", "swap-status"):
        require(
            reply.get("run") == run
            and type(reply.get("installed")) is bool and type(reply.get("restored")) is bool
            and (action == "swap-status" or type(reply.get("worker")) is int),
            "unconfirmed temporary runner step, check swap-status before anything else",
        )
    elif action == "status":
        require(
            reply.get("run") == run
            and reply.get("status") in ("running", "blocked", "finished"),
            "wrong campaign status",
        )
    else:
        require(
            reply.get("ready") is True
            and reply.get("idle") is True
            and reply.get("game") is True
            and reply.get("replies", 0) >= 5,
            "no service verification",
        )
    return reply


def transport(host):
    if not host:
        return ["tailscale", "ssh", "training-server@training-server"]
    require(re.fullmatch("[a-zA-Z0-9.-]+", host), "invalid SSH host")
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "training-server@" + host,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--watch-directory", required=True)
    parser.add_argument(
        "--ssh-host",
        help="Use an explicit SSH host on the tailnet if tailscale ssh is unavailable",
    )
    parser.add_argument("--service-folder")
    parser.add_argument(
        "action",
        choices=(
            "install",
            "check",
            "run",
            "resume",
            "status",
            "swap",
            "give-back",
            "swap-status",
            "verify-services",
            "renew-test-profile",
            "install-services",
        ),
    )
    args = parser.parse_args()
    require(
        re.fullmatch(r"v4-watch-[a-z0-9-]+", args.watch_directory),
        "unexpected watch directory",
    )
    service = args.action in (
        "verify-services",
        "install-services",
        "renew-test-profile",
    )
    require(
        service == (args.service_folder is not None)
        and (
            not service
            or re.fullmatch(r"V4-XR2-[a-zA-Z0-9-]{1,64}", args.service_folder)
        ),
        "expected a private XR2 service folder",
    )
    spec = campaign(args.packet, args.key)
    name = "v4-campaign-" + spec["commit"][:10] + "-" + spec["run"][:10]
    payload = packet(args.packet, spec, args.key) if args.action == "install" else b""
    require(len(payload) < 64 * 2**20, "packet too large")
    release_home = Path("/Users/training-server")
    executable = release_home / "trueskate-ai-runtime/.venv/bin/python"
    remote = shlex.join(
        [
            str(executable),
            "-IB",
            "-c",
            BOOT,
            name,
            args.action,
            args.key,
            hashlib.sha256(payload).hexdigest(),
            args.watch_directory,
            *([args.service_folder] if service else []),
        ]
    )
    connection = transport(args.ssh_host)
    launching = args.action in ("run", "resume")
    try:
        result = subprocess.run(
            [*connection, remote],
            input=payload,
            timeout=900 if service or args.action in ("swap", "give-back") else 300 if launching else 210,
            stdout=subprocess.PIPE,
            check=False,
        )
        if result.returncode and not launching:
            raise SystemExit(result.returncode)
        require(result.returncode == 0, "unconfirmed SSH result")
        reply = acknowledge(args.action, spec["run"], result.stdout)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
        if launching:
            raise SystemExit(
                "Launch unconfirmed. Check status and the independent heartbeat. "
                "Do not redispatch."
            ) from None
        raise
    print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
