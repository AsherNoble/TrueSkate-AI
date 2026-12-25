"""One physical, foreground-only Pico-to-phone measurement on a prepared XR2.

Use the scene-policy player's src and scripts/ops on PYTHONPATH. An operator-provided
RSD session and WDA are already live. Output must be a fresh private directory.
"""
import argparse
import base64
import gc
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time

from build_schedule import build
from capture_utils import (ForegroundPort, accept_helper_log, event_logger, is_timeline_helper,
                           validate_pts, wait_for_foreground, wda_session_id)
from clock_probe import sample
from bench_pico_disarmed_link import run as check_board
from collect_pico_gestures import start_recording
from play_pico_kickflip import run as play
from record_pico_kickflips import GAME, http, is_reply_timeout, wda_read
from trueskate_ai.control.pico_protocol import Knot


READ_BUDGET_S = 10.


def status_read(phone, path, *, seconds=READ_BUDGET_S, request=None):
    """Idempotent WDA status read (GET) that tolerates one late reply inside `seconds`.

    A 3-minute smoke lost one reply ~10 s after the stock stop (2026-12-08). The
    callers' checks are unchanged; taps, launches and stops are never retried.
    """
    until = time.monotonic() + seconds
    def budget():
        left = until - time.monotonic()
        if left <= 0:
            raise TimeoutError("WDA status read budget exhausted: " + path)
        return left
    return wda_read(phone + path, budget, request=request or http)["value"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--path-mode", choices=("legacy", "timed"),
                    help="bounded paired UIKit/USB comparison, with no XCTest video")
    ap.add_argument("--wda-session",help="reuse the parent stock collector's WDA session")
    ap.add_argument("--phase-anchors",action="store_true",help="four isolated helper contacts; never start a recording")
    ap.add_argument("--expected-boot",type=int,help="require this board boot challenge before arming")
    ap.add_argument("--pause-file",type=Path)
    ap.add_argument("--qualification", action="store_true",
                    help="record the fixed three-contact helper test with native video and timed receipts")
    ap.add_argument("--metal-marker", action="store_true",
                    help="request the signed helper's presentation-timestamped Metal marker")
    ap.add_argument("--attachment-directory", choices=("Attachments", "tmp/Attachments"),
                    help="require this specific recorder location for pull and verified cleanup")
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--helper", help="the signed standalone UIKit bundle")
    target.add_argument("--web-dir", type=Path, help="private directory of the temporary Safari measurement server")
    ap.add_argument("--phone-ip", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--rsd", nargs=2, required=True)
    ap.add_argument("--tunnel-python", required=True)
    ap.add_argument("--cleanup-python", help="Python environment used by the scene-policy attachment cleanup tool")
    ap.add_argument("--scene-ops", type=Path, required=True)
    args = ap.parse_args()
    if args.helper and not is_timeline_helper(args.helper):
        raise ValueError("expected the standalone project touch logger")
    import serial
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    def save(name,data):
        (args.out/name).write_text(json.dumps(data)+"\n")
    event = event_logger(args.out / "events.jsonl")
    def service(script,*values):
        python = args.cleanup_python if script == "delete_phone_recordings.py" and args.cleanup_python else args.tunnel_python
        call = [python,str(args.scene_ops/script),"--rsd",*args.rsd,*values]
        result = subprocess.run(call, text=True, capture_output=True, timeout=180)
        with (args.out/(script+".log")).open("a") as log:
            log.write(result.stdout+"\n"+result.stderr+"\n")
        result.check_returncode()
        return json.loads(result.stdout.splitlines()[-1])
    def board_port():
        return serial.Serial(args.port,baudrate=1000000,timeout=0,write_timeout=0,exclusive=True)
    def board_check(stage):
        with board_port() as port:
            time.sleep(.3)
            port.reset_input_buffer()
            check_board(port,mode="paced",count=8,output=args.out/("clock-"+stage+".json"),
                        require_clock_progress=True)
        event("board-"+stage)
    from trueskate_ai.control import pico_timed_path as timed
    plan=json.loads(args.plan.read_text())
    report_step_us=timed.physical_step(plan)
    if report_step_us != timed.STEP_US and not (args.qualification or args.phase_anchors):
        raise ValueError("coarse cadence needs explicit helper qualification or anchors")
    if args.phase_anchors:
        from xr2_timed_paths.touch_anchors import build as anchors
        if args.qualification or args.path_mode!="timed" or not args.helper:
            raise ValueError("clock anchors require timed signed-helper playback without a recorder")
        expected_plan=anchors()
    elif args.qualification:
        from xr2_timed_paths import contact_order, overlap_motion, reviewed_motion, receiver_speed_tiers
        from xr2_timed_paths.schedule import qualification
        if args.path_mode != "timed" or not args.helper:
            raise ValueError("three-contact qualification requires the signed helper and timed mode")
        plans = {contact_order.PHASE: contact_order.build, reviewed_motion.PHASE: reviewed_motion.build}
        phase = plan.get("phase")
        if phase in receiver_speed_tiers.PHASES and report_step_us!=receiver_speed_tiers.STEP:
            raise ValueError('receiver speed tier requires explicit 5 ms physical cadence')
        expected_plan = (receiver_speed_tiers.build(phase) if phase in receiver_speed_tiers.PHASES else
                         overlap_motion.build(phase) if phase in (overlap_motion.PAIRS, overlap_motion.TRIPLES,
                                                                  overlap_motion.JOIN, overlap_motion.ZOOM)
                         else plans.get(phase, qualification)())
    elif args.path_mode:
        from xr2_timed_paths.schedule import build as build_comparison
        if not args.helper or plan.get("phase_pair") not in ("first", "second"):
            raise ValueError("paired playback requires the signed helper and a known phase pair")
        expected_plan = build_comparison(plan["phase_pair"])
    else:
        expected_plan = build()
    if report_step_us != timed.STEP_US:
        expected_plan = timed.retime_plan(expected_plan, report_step_us)
    if plan != expected_plan:
        raise ValueError("plan differs from the approved isolated helper schedule")
    knots=tuple(Knot(r[0],tuple(r[1:])) for r in plan.get("scheduled_knots", []))
    save("plan.json",plan)
    native_video = not args.path_mode or args.qualification
    if native_video:
        daemon=subprocess.run(["launchctl","print","system/com.trueskate.remotexpc-tunnel"],capture_output=True,text=True,check=True)
        if "state = running" not in daemon.stdout: raise RuntimeError("recording cleanup tunnel is down")
    phone="http://"+args.phone_ip+":8100"
    def read(path):
        return status_read(phone, path)
    if read("/status")["ready"] is not True:
        raise RuntimeError("WDA not ready")
    if args.phase_anchors and read("/wda/video") is not None:
        raise ValueError("touch anchors must run outside the stock movie")
    original=read("/wda/activeAppInfo")["bundleId"]
    if args.phase_anchors and (original != GAME or read("/wda/locked")
                               or args.pause_file and args.pause_file.exists()):
        raise ValueError("stock touch anchors require unlocked, unpaused foreground gameplay")
    session=wda_session_id(phone,http,args.wda_session)
    base=phone+"/session/"+session
    def foreground():
        return http(phone+"/wda/activeAppInfo",timeout=3)["value"]["bundleId"]

    def foreground_or_unknown():
        # For polling loops with their own deadline: a late reply is 'unknown'
        # (never the expected app), so the loop keeps polling; other errors raise.
        try:
            return foreground()
        except Exception as exc:
            if is_reply_timeout(exc):
                return None
            raise
    bundle = "com.apple.mobilesafari" if args.web_dir else args.helper
    web_document = None

    def web_ready():
        if not args.web_dir:
            return True
        path = args.web_dir / "heartbeat.json"
        if not path.exists():
            return False
        beat = json.loads(path.read_text())
        geometry = beat["geometry"]
        return (beat.get("ready", True) and beat["run"] == args.run
                and (not web_document or beat["document"] == web_document)
                and time.monotonic() - beat["last_rig_monotonic_s"] < 1.5
                and geometry["visibility"] == "visible" and geometry["pointer_supported"]
                and geometry.get("viewport_scale", 1) == 1
                and 300 <= geometry["screen_width"] <= 500 and geometry["screen_height"] > geometry["screen_width"]
                and geometry["surface_height"] >= .65 * geometry["screen_height"])

    def expected_foreground():
        return not (args.pause_file and args.pause_file.exists()) and foreground() == bundle and web_ready()

    launched=False
    completed=False
    clock_stop=threading.Event()
    thread=None
    helper_log="Documents/timeline-"+args.run+".jsonl"
    phone_log=args.out/"phone.jsonl"
    backgrounded=False

    def background_helper():
        nonlocal backgrounded
        if launched and args.helper and not backgrounded:
            if read("/wda/activeAppInfo")["bundleId"] == bundle:
                http(phone+"/wda/homescreen", {})
            backgrounded=True

    def export_helper_log():
        staged=args.out/"phone.partial.jsonl"
        result=service("pull_phone_file.py","--identifier",args.helper,"--path",helper_log,"--output",str(staged))
        accept_helper_log(staged, phone_log, args.run, result["bytes"])

    token=secrets.token_hex(24)
    try:
        board_check("preflight")
        counter={"valid":0}
        if args.web_dir:
            private_url=(args.web_dir/"launch-url.txt").read_text().strip()
            http(base+"/url",{"bundleId":bundle,"url":private_url})
            launched=True
            deadline=time.monotonic()+20
            while not web_ready() and time.monotonic()<deadline:
                time.sleep(.1)
            if not web_ready():
                raise RuntimeError("Safari measurement page did not return a live visible portrait viewport and clock")
            web_document=json.loads((args.web_dir/"heartbeat.json").read_text())["document"]
        else:
            # The logger binds its run ID and token only at process launch.
            http(base+"/wda/apps/terminate", {"bundleId": bundle})
            launch_args = ["--timeline-run",args.run,"--timeline-token",token]
            if args.metal_marker:
                launch_args.append("--timeline-metal")
            http(base+"/wda/apps/launch",{"bundleId":bundle,"arguments":launch_args,
                                         "shouldWaitForQuiescence":False})
            launched=True
            wait_for_foreground(foreground_or_unknown, bundle)

            def phone_clock():
                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock, (args.out/"phone-clock.jsonl").open("x",buffering=1) as log:
                    sock.connect((args.phone_ip,39817))
                    for seq in range(700):
                        if clock_stop.is_set(): break
                        started=time.monotonic()
                        row=sample(sock,args.run,token,seq)
                        log.write(json.dumps(row)+"\n")
                        if not row.get("timeout"): counter["valid"]+=1
                        clock_stop.wait(max(0,started+.12-time.monotonic()))

            thread=threading.Thread(target=phone_clock,daemon=True)
            thread.start()
            deadline=time.monotonic()+8
            while counter["valid"]<5 and time.monotonic()<deadline:
                time.sleep(.1)
            if counter["valid"]<5:
                event("helper-clock-failed", foreground=foreground(), valid=counter["valid"])
                try:
                    (args.out/"helper-clock-failed.png").write_bytes(base64.b64decode(http(phone+"/screenshot")["value"]))
                except Exception as error:
                    event("diagnostic-screenshot-failed", error=type(error).__name__)
                raise RuntimeError("helper clock did not return five authenticated exchanges")
        if not expected_foreground():
            raise RuntimeError("measurement receiver left foreground")
        if args.phase_anchors and read("/wda/video") is not None:
            raise ValueError("refusing helper anchors while a recorder is active")
        recording = start_recording(phone,60,event,"helper") if native_video else None
        if recording is not None:
            save("recording.json",recording)
        stop=None
        play_error=None
        try:
            if recording and recording.get("recovered_start"):
                raise RuntimeError("recorder start acknowledgement lost; ending before dispatch")
            if not expected_foreground(): raise RuntimeError("receiver left foreground before playback")
            unsafe=threading.Event()
            finished=threading.Event()
            def guard():
                while not finished.wait(.5):
                    try:
                        if expected_foreground(): continue
                    except Exception:
                        pass
                    unsafe.set()
                    return
            watcher=threading.Thread(target=guard,daemon=True)
            with board_port() as raw:
                time.sleep(.25)
                raw.reset_input_buffer()
                watcher.start()
                gc.collect()
                gc.disable()
                try:
                    event("playback-start")
                    if args.path_mode == "timed":
                        program = dict(timed_gestures=plan["gestures"], timed_duration_ms=plan["seconds"] * 1000, report_step_us=report_step_us)
                        if args.qualification or args.phase_anchors:
                            program["board_phase_us"] = plan["board_phase_us"]
                    else:
                        program = dict(knots=knots)
                    played=play(ForegroundPort(raw,unsafe), expected_boot=args.expected_boot, **program, evidence_path=args.out/"receipts.json")
                    if args.path_mode:
                        played["path_mode"] = args.path_mode
                    save("player.json",played)
                    if played["status"]!="passed" or unsafe.is_set(): raise RuntimeError("executor or app guard failed")
                finally:
                    gc.enable()
                    finished.set()
                    watcher.join(4)
            event("playback-finished")
            time.sleep(.5)
        except Exception as error:
            play_error=error
            event("playback-failed",error=str(error))
        finally:
            if recording is not None:
                stop=http(phone+"/wda/video/stop",{},timeout=45)["value"]
                save("recording-stop.json",stop)
                event("recording-stopped")
        post_error=None
        try:
            board_check("postflight")
        except Exception as error:
            post_error=error
            event("postflight-failed",error=str(error))
        time.sleep(.7)
        if args.web_dir:
            (args.web_dir/"request-stop").touch()
        else:
            clock_stop.set()
            background_helper()
        pts=[]
        if recording is not None:
            movie=args.out/"native.mp4"
            uid=recording["uuid"]
            if stop and stop.get("uuid") and stop["uuid"]!=uid:
                raise ValueError("recording UUID mismatch; exact-file audit required")
            if not stop or not stop.get("uuid"):
                event("stop-unconfirmed",name="helper")
                if play_error is None:
                    play_error=RuntimeError("recorder stop did not identify the recording")
            location = args.attachment_directory or "Attachments"
            pulled=service("pull_phone_file.py","--path",location+"/"+uid,"--output",str(movie))
            save("movie-export.json", pulled)
            if not movie.is_file() or not movie.stat().st_size == pulled["bytes"] > 0:
                raise RuntimeError("incomplete native movie export; retaining phone attachment")
            subprocess.run(["/usr/local/bin/ffmpeg","-v","error","-xerror","-i",str(movie),"-f","null","-"],check=True,timeout=90)
            buf=subprocess.check_output(["/usr/local/bin/ffprobe","-v","error","-select_streams","v:0","-show_frames",
                   "-show_entries","frame=best_effort_timestamp_time","-of","json",str(movie)],timeout=90)
            pts=[float(r["best_effort_timestamp_time"]) for r in json.loads(buf)["frames"]]
            save("native_pts.json",pts)
            # The exact start UUID, full remote byte count and complete decode verify
            # the local backup. Scientific duration/PTS failure is scored separately.
            cleanup = ["--uuid",uid,"--saved-file"]
            if args.attachment_directory:
                cleanup += ["--directory",args.attachment_directory]
            result = service("delete_phone_recordings.py",*cleanup)
            if args.attachment_directory and (result.get("asked") != 1 or
                    result.get("locations") != [args.attachment_directory]):
                raise ValueError("saved recording was not positively identified at the expected location")
            save("cleanup.json", result)
            validate_pts(pts, 0 if play_error is not None else plan["seconds"])
        if args.helper:
            export_helper_log()
        else:
            status_file=args.web_dir/"server-status.json"
            limit=time.monotonic()+6
            while not status_file.exists() and time.monotonic()<limit:
                time.sleep(.1)
            if not status_file.exists() or not json.loads(status_file.read_text()).get("flushed"):
                raise RuntimeError("the browser did not flush its final events")
            counter["valid"]=json.loads(status_file.read_text())["clock_exchanges"]
        if play_error is not None: raise play_error
        if post_error is not None: raise post_error
        event("complete",native_frames=len(pts),phone_clock_exchanges=counter["valid"])
        completed=True
    finally:
        clock_stop.set()
        if thread: thread.join(2)
        if args.web_dir:
            (args.web_dir/"request-stop").touch()
        if launched and args.helper and not phone_log.exists():
            try:
                background_helper()
                export_helper_log()
            except Exception as error:
                event("helper-log-unavailable",error=type(error).__name__)
        if launched and original != "com.apple.springboard" and (backgrounded or original != bundle):
            if (os.getenv("TRUESKATE_V4_GAME_RETURN")=="1" and completed and backgrounded
                    and args.phase_anchors and args.expected_boot is None and original==GAME
                    and args.run.startswith("anchors-before-")):
                from v4_device.navigation import return_after_anchors
                return_after_anchors(args.out, phone, base, http)
            else:
                http(base+"/wda/apps/activate",{"bundleId":original})
        elif launched and args.helper and original=="com.apple.springboard":
            http(base+"/wda/apps/terminate",{"bundleId":args.helper})
        event("session-ended")


if __name__=="__main__":
    main()
