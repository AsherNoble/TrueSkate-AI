"""XR1-only manually armed prototype, using existing fleet/recording protections."""
from collections import Counter
from pathlib import Path
import os
import shutil
import subprocess
import time
import numpy as np
import torch
from .attempt import record_attempt
from .data import read_json, write_json
from .policy import load_checkpoint, decode_candidate
from .sequence import Sequence, compile_sequence
from .stream import Stream
from .wda_transport import direct_submit
from .runtime import prepare_cpu_inference


def xr1_config(appium_port=4723):
    from trueskate_ai.sim.device import DEVICES
    if type(appium_port) is not int or not 1 <= appium_port <= 65535:
        raise ValueError("valid Appium port required")
    return dict(next(d for d in DEVICES if d["name"] == "iPhone_XR"), appium_port=appium_port)


def acquire_observation(stream, model, device):
    """Warm before acquiring input, after potentially slow session setup.

    These are the same five zero-frame warm-ups, not scene predictions. Waiting
    for a newly received frame afterwards keeps all warm-up time out of input age.
    """
    if model is not None:
        with torch.inference_mode():
            for _ in range(5):
                model(torch.zeros(1,6,3,448,207,device=device))
    return stream.wait_snapshot(1., fresh=True)


def run(args):
    from dotenv import load_dotenv
    from trueskate_ai.model1.trick import live
    from trueskate_ai.sim.device import BUNDLE_ID, DEVICES, DeviceSession
    from trueskate_ai.collection.wda_action_timing import _http_json, WDAActionTimingCapture
    from trueskate_ai.collection.xctest_capture import XCTestScreenRecorder
    live.require_rig()
    if not args.root.is_absolute() or not args.env_file.is_absolute() or not args.arm_note.strip() or not args.settings_note.strip():
        raise ValueError("absolute paths, manual reset/arm note and settings note required")
    args.root.mkdir(parents=True, exist_ok=True)
    model, provenance, replay = None, None, None
    if args.checkpoint:
        model, checkpoint = load_checkpoint(args.checkpoint,args.device)
        provenance=checkpoint["provenance"]
        prepare_cpu_inference(model)
    else:
        payload=read_json(args.replay)
        replay=Sequence.from_dict(payload["sequence"])
        compile_sequence(replay)
        provenance=payload["provenance"]
        if provenance not in ("raw","assisted","downstream_control"):
            raise ValueError("replay must carry explicit provenance")
    load_dotenv(args.env_file,override=True)
    cfg=xr1_config(args.appium_port)
    udid=os.environ.get(cfg["env_key"])
    if not udid: raise ValueError("XR1 UDID must come from rig .env")
    base=f"http://127.0.0.1:{cfg['wda_port']}"
    with live.busy_lock(args.busy_lock,owner="scene-policy one-shot XR1",out=args.root):
        stage="learned" if model else "replay"
        used=list(args.root.glob(f"{stage}-[0-9][0-9]/planned.json"))
        if len(used)>=20: raise ValueError(f"20 {stage} attempts already used in this sprint root")
        out=args.root/f"{stage}-{len(used)+1:02d}"
        if out.exists(): raise ValueError("partial attempt directory exists; inspect it before continuing")
        if shutil.disk_usage(args.root).free<live.MIN_FREE_BYTES: raise RuntimeError("less than 8 GiB free")
        tunnel=subprocess.check_output(["launchctl","print","system/com.trueskate.remotexpc-tunnel"],text=True)
        if "state = running" not in tunnel: raise RuntimeError("root recording tunnel not running")
        live.attachments_clear(udid)
        def sessions():
            value=_http_json(f"http://127.0.0.1:{cfg['appium_port']}/appium/sessions").get("value")
            if not isinstance(value,list) or any(not isinstance(s,dict) or not s.get("id") for s in value):
                raise RuntimeError("Appium session discovery unavailable")
            return [s["id"] for s in value]
        if sessions() or _http_json(base+"/status").get("sessionId"):
            raise RuntimeError("XR1 session already owned")
        if _http_json(base+"/wda/activeAppInfo").get("value",{}).get("bundleId")!=BUNDLE_ID:
            raise RuntimeError("True Skate must already be frontmost")
        if _http_json(base+"/wda/video").get("value") is not None: raise RuntimeError("recorder not idle")
        worker=DeviceSession(cfg,new_command_timeout_s=3600)
        stream, original = Stream(cfg["mjpeg_port"]),None
        try:
            worker.connect();driver=worker.driver
            if (worker.device_w,worker.device_h)!=(414,896): raise RuntimeError("XR1 execution layout differs")
            if (driver.capabilities.get("udid") or driver.capabilities.get("appium:udid"))!=udid:
                raise RuntimeError("session device identity differs")
            owned=_http_json(base+"/status").get("sessionId")
            state=_http_json(f"{base}/session/{owned}/wda/actionTiming").get("value",{})
            if state.get("schema_version")!=1 or state.get("build_revision")!=live.WDA_REVISION or state.get("enabled"):
                raise RuntimeError("WDA timing identity/idle check failed")
            def ownership():
                if sessions()!=[driver.session_id] or not owned or _http_json(base+"/status").get("sessionId")!=owned:
                    raise RuntimeError("session ownership changed")
                if driver.query_app_state(BUNDLE_ID)!=4: raise RuntimeError("game process not foreground")
                guard()
            def guard():
                if _http_json(base+"/wda/activeAppInfo").get("value",{}).get("bundleId")!=BUNDLE_ID:
                    raise RuntimeError("True Skate foreground lost")
            ownership()
            settings=dict(mjpegServerFramerate=30,mjpegScalingFactor=25,mjpegServerScreenshotQuality=60)
            original={k:driver.get_settings().get(k) for k in settings}
            driver.update_settings(settings)
            actual=driver.get_settings()
            if any(actual.get(k)!=v for k,v in settings.items()): raise RuntimeError("MJPEG settings not applied")
            stream.start()
            stream.wait_snapshot(5.)
            observation, observation_error, observation_failed = None, None, False
            def choose(directory):
                nonlocal observation, observation_error, observation_failed
                try:
                    frames,times,native=acquire_observation(stream,model,args.device)
                except Exception:
                    observation_failed=True
                    observation_error=stream.diagnostics()
                    raise
                observation=(frames,times)
                before=time.monotonic()
                if model:
                    with torch.inference_mode():
                        pred=model(torch.from_numpy(frames)[None].to(args.device))
                        probabilities=pred["mixture"].softmax(-1)[0].cpu()
                        selected=int(torch.multinomial(probabilities,1))
                    decision=dict(candidate=selected,probabilities=probabilities.tolist(),
                                  candidate_output={k:v[0,selected].detach().cpu().tolist() for k,v in pred.items() if k!="mixture"},
                                  provenance=provenance,input_received_s=times.tolist())
                    try:
                        sequence=decode_candidate(pred,model.cfg,selected)
                    except Exception:
                        # No touch can follow a rejected decode; retain the sampled
                        # candidate even though choose never returned a decision.
                        write_json(directory/"decision.json",decision)
                        raise
                else: sequence,decision=replay,dict(candidate=None,probabilities=None)
                decision.update(sequence=sequence.to_dict(),provenance=provenance,
                                input_received_s=times.tolist(),observation_prepared_s=before,
                                input_age_before_inference_ms=(before-times[-1])*1000,
                                inference_s=time.monotonic()-before)
                return sequence,float(times[-1]),decision
            def finalize_observation(directory):
                if observation is not None:
                    frames,times=observation
                    np.savez(directory/"observation.npz",frames=frames,received_s=times)
                elif observation_failed:
                    write_json(directory/"observation-error.json",observation_error)
            record_attempt(out,recorder=XCTestScreenRecorder(driver,fps=60),
                           timing=WDAActionTimingCapture(wda_port=cfg["wda_port"],expected_revision=live.WDA_REVISION),
                           perform=lambda p:driver.execute("actions",p),submit=lambda p,t:direct_submit(base,p,t),
                           guard=guard,choose=choose,finalize_observation=finalize_observation,
                           stream_error=lambda:stream.error,
                           metadata=dict(schema="scene_attempt_v1",stage=stage,park="The Workshop",device="iPhone_XR",
                                         arm_note=args.arm_note,settings_note=args.settings_note,provenance=provenance))
            ownership()
        finally:
            stream.stop()
            try:
                if original is not None: worker.driver.update_settings(original)
            finally: worker.disconnect()
    print(f"Attempt saved: {out}. Run verify-attempt before interpreting the outcome.")
    return out
