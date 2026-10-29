"""XR1-only manually armed prototype, using existing fleet/recording protections."""
from collections import Counter
from pathlib import Path
import os
import shutil
import subprocess
import time
import math
import numpy as np
import torch
from .attempt import record_attempt
from .data import read_json, write_json
from .policy import load_checkpoint, decode_candidate
from .stream import Stream
from .wda_transport import direct_submit,direct_get
from .runtime import prepare_cpu_inference
from .plan import Plan
from .replay import load_replay, action_record, ReplayPair, play_pair_arm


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


def sampling_distribution(probabilities, temperature=1.):
    if not math.isfinite(temperature) or temperature<=0:
        raise ValueError('positive finite sampling temperature required')
    if probabilities.ndim!=1 or not torch.isfinite(probabilities).all() or (probabilities<0).any() or probabilities.sum()<=0:
        raise ValueError('invalid candidate probabilities')
    if temperature==1.:return probabilities
    weights=probabilities.pow(1./temperature)
    return weights/weights.sum()


def select_candidate(probabilities, diagnostic_candidate=None, temperature=1.):
    """Keep normal mixture sampling; an explicit override is diagnostic evidence."""
    weights=sampling_distribution(probabilities,temperature)
    if diagnostic_candidate is None:return int(torch.multinomial(weights,1))
    if type(diagnostic_candidate) is not int or not 0<=diagnostic_candidate<len(probabilities):
        raise ValueError('invalid diagnostic candidate')
    return diagnostic_candidate


def run(args):
    from dotenv import load_dotenv
    from trueskate_ai.model1.trick import live
    from trueskate_ai.sim.device import BUNDLE_ID, DEVICES, DeviceSession
    from trueskate_ai.collection.wda_action_timing import _http_json, WDAActionTimingCapture
    from trueskate_ai.collection.xctest_capture import XCTestScreenRecorder
    live.require_rig()
    session_mode = getattr(args,"session",False)
    diagnostic_candidate=getattr(args,'diagnostic_candidate',None)
    sampling_temperature=getattr(args,'sampling_temperature',1.)
    if diagnostic_candidate is not None and not args.checkpoint:
        raise ValueError('live candidate diagnostic requires a checkpoint')
    if not args.root.is_absolute() or not args.env_file.is_absolute() or not args.arm_note.strip() or not args.settings_note.strip():
        raise ValueError("absolute paths, manual reset/arm note and settings note required")
    args.root.mkdir(parents=True, exist_ok=True)
    model, provenance, replay = None, None, None
    if args.checkpoint:
        model, checkpoint = load_checkpoint(args.checkpoint,args.device)
        provenance=checkpoint["provenance"]
        if model.cfg.timed_plan:
            provenance={**provenance, 'checkpoint':dict(path=str(args.checkpoint.resolve()),
                schema=checkpoint['schema'],epoch=checkpoint['epoch'],validation=checkpoint['validation'],
                config=checkpoint['config'])}
        if session_mode != bool(model.cfg.action_gate or model.cfg.timed_plan):
            raise ValueError('v3/v4 policy requires session command; v1/v2 use run')
        prepare_cpu_inference(model)
    else:
        payload=read_json(args.replay)
        replay=load_replay(payload)
        provenance=payload["provenance"]
        if provenance not in ("raw","assisted","downstream_control"):
            raise ValueError("replay must carry explicit provenance")
    load_dotenv(args.env_file,override=True)
    cfg=xr1_config(args.appium_port)
    udid=os.environ.get(cfg["env_key"])
    if not udid: raise ValueError("XR1 UDID must come from rig .env")
    base=f"http://127.0.0.1:{cfg['wda_port']}"
    from contextlib import nullcontext
    from .session import time_allowance
    paired_replay=isinstance(replay,ReplayPair)
    timed_replay=isinstance(replay,(Plan,ReplayPair))
    timed_mode=timed_replay or (model is not None and model.cfg.timed_plan)
    if session_mode or timed_replay:
        from urllib.parse import urlsplit
        def _http_json(url):
            parsed=urlsplit(url)
            return direct_get(f'{parsed.scheme}://{parsed.netloc}',parsed.path,.5)
    budget=getattr(args,'rig_budget_seconds',None)
    with live.busy_lock(args.busy_lock,owner="scene-policy XR1",out=args.root), (time_allowance(args.root,cap_s=(budget or 1800) if session_mode else budget) if session_mode or budget is not None else nullcontext()):
        stage=("learned_diagnostic" if diagnostic_candidate is not None else "learned") if model else "replay"
        prefix="session" if session_mode else stage
        used=list(args.root.glob(f"{prefix}-*/planned.json"))
        if not session_mode and len(used)>=20: raise ValueError(f"20 {stage} attempts already used in this sprint root")
        out=args.root/f"{prefix}-{len(used)+1:02d}"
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
        command_config,original_timeout=None,None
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
            observations, reset_images, reset_rows = [], [], []
            comparison_decisions=[]
            arm_index=0
            stream_failure=None
            def check_health():
                nonlocal stream_failure
                error=stream.health_error()
                if error is not None and stream_failure is None:
                    stream_failure=dict(error=str(error),checked_s=time.monotonic(),**stream.diagnostics())
                return error
            warmed = False
            controller = None
            prepare = None
            def choose(directory):
                nonlocal observation, observation_error, observation_failed, warmed
                try:
                    if session_mode or timed_replay: ownership()
                    frames,times,native=acquire_observation(stream,model if not session_mode or not warmed else None,args.device)
                    warmed = True
                except Exception:
                    observation_failed=True
                    observation_error=stream.diagnostics()
                    raise
                observation=(frames,times)
                if timed_mode:stream.begin_plan(float(times[-1]))
                if session_mode or paired_replay:
                    observations.append((frames,times))
                before=time.monotonic()
                if model:
                    with torch.inference_mode():
                        pred=model(torch.from_numpy(frames)[None].to(args.device))
                        probabilities=pred["mixture"].softmax(-1)[0].cpu()
                        selected=None if session_mode else select_candidate(probabilities,diagnostic_candidate,sampling_temperature)
                    act_probability=float(pred['act_logit'][0].sigmoid().cpu()) if model.cfg.action_gate else 1.
                    if session_mode and not np.isfinite(act_probability): raise ValueError('nonfinite ACT probability')
                    is_act=act_probability>.5
                    if session_mode and is_act: selected=select_candidate(probabilities,diagnostic_candidate,sampling_temperature)
                    decision=dict(candidate=selected if is_act else None,probabilities=probabilities.tolist(),
                                  act=is_act,act_probability=act_probability,
                                  candidate_output={k:v[0,selected].detach().cpu().tolist() for k,v in pred.items() if k not in ("mixture","act_logit")} if is_act else None,
                                  provenance=provenance,input_received_s=times.tolist())
                    decision.update(sampling_temperature=sampling_temperature,
                        sampling_probabilities=sampling_distribution(probabilities,sampling_temperature).tolist())
                    if diagnostic_candidate is not None:decision['diagnostic_candidate_override']=diagnostic_candidate
                    try:
                        sequence=decode_candidate(pred,model.cfg,selected) if is_act else None
                    except Exception:
                        # No touch can follow a rejected decode; retain the sampled
                        # candidate even though choose never returned a decision.
                        write_json(directory/"decision.json",decision)
                        raise
                else:
                    sequence=replay.arms[arm_index] if paired_replay else replay
                    source=payload['arms'][arm_index].get('source') if paired_replay else payload.get('source')
                    decision=dict(candidate=None,probabilities=None,replay_source=source)
                if isinstance(sequence,Plan):
                    decision.pop('act_probability',None)
                decision.update(**action_record(sequence),provenance=provenance,
                                input_received_s=times.tolist(),observation_prepared_s=before,
                                input_age_before_inference_ms=(before-times[-1])*1000,
                                inference_s=time.monotonic()-before)
                if session_mode or paired_replay:
                    decision['observation_index']=len(observations)-1
                return sequence,float(times[-1]),decision
            def finalize_observation(directory):
                if timed_mode:
                    write_json(directory/"stream-diagnostics.json",dict(final=stream.diagnostics(),failure=stream_failure))
                if session_mode or paired_replay:
                    for i,(frames,times) in enumerate(observations):
                        np.savez_compressed(directory/f'observation-{i:04d}.npz',frames=frames,received_s=times)
                    write_json(directory/'session.json',dict(schema='scene_session_v1',
                        decisions=controller.decisions if controller else comparison_decisions,resets=controller.resets if controller else reset_rows))
                    for i,png in enumerate(reset_images): (directory/f'reset-{i:03d}.png').write_bytes(png)
                elif observation is not None:
                    frames,times=observation
                    np.savez(directory/"observation.npz",frames=frames,received_s=times)
                if timed_replay:
                    write_json(directory/'reset.json',reset_rows)
                    for i,png in enumerate(reset_images): (directory/f'reset-{i:03d}.png').write_bytes(png)
                if observation_failed:
                    write_json(directory/"observation-error.json",observation_error)
            recorder=XCTestScreenRecorder(driver,fps=60)
            if session_mode or timed_replay:
                command_config=driver.command_executor._client_config
                original_timeout=command_config.timeout
                command_config.timeout=1.
                class SessionRecorder(XCTestScreenRecorder):
                    def stop_and_save(self,path):
                        # Stop retrieves the complete base64 attachment. Restore the
                        # normal transfer timeout before issuing this final request.
                        command_config.timeout=original_timeout
                        return super().stop_and_save(path)
                recorder=SessionRecorder(driver,fps=60)
                from .session import Controller
                from .attempt import _wda_failed
                from trueskate_ai.collection.gameplay_filter import is_menu_frame,is_editor_frame,is_bolt_modal_frame
                import cv2
                def reset(directory, row):
                    nonlocal warmed
                    warmed=False
                    ownership()
                    png=driver.get_screenshot_as_png()
                    image=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_COLOR)
                    if image is None: raise RuntimeError('reset screenshot decode failed')
                    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                    if is_menu_frame(rgb,allow_idle_navigation=True) or is_editor_frame(rgb) or is_bolt_modal_frame(rgb):
                        raise RuntimeError('blocking menu before reset')
                    reset_images.append(png)
                    payload={'gestures':[{'waypoints':[{'x':207,'y':49},{'x':207,'y':49,'duration_ms':50}]}]}
                    row.update(payload=payload,submitted_s=time.monotonic())
                    if _wda_failed(direct_submit(base,payload,1.)):
                        raise RuntimeError('position reset failed; no retry')
                    time.sleep(3.)
                    ownership()
                if session_mode:
                    controller=Controller(choose=choose,submit=lambda p,t:direct_submit(base,p,t),
                        guard=guard,reset=reset,stream_error=check_health if timed_mode else lambda:stream.error,
                        end_plan=stream.end_plan if timed_mode else None,input_guarded=True,  # choose() guards in session mode
                        # Each plan starts from a reset, as the operator's clips did, after its landing settles.
                        plans_per_reset=1,settle_s=4.)
                if not paired_replay:
                    def prepare():
                        initial=dict(reason='initial',started_s=time.monotonic())
                        (controller.resets if controller else reset_rows).append(initial)
                        reset(out,initial);initial['returned_s']=time.monotonic()
            def comparison_window(directory,deadline,gestures):
                nonlocal arm_index
                play_pair_arm(arm_index,directory,deadline,gestures,choose=choose,reset=reset,
                    submit=lambda p,t:direct_submit(base,p,t),guard=guard,stream_error=check_health,
                    decisions=comparison_decisions,resets=reset_rows,end_plan=stream.end_plan)
                arm_index+=1
            record_attempt(out,recorder=recorder,
                           timing=WDAActionTimingCapture(wda_port=cfg["wda_port"],expected_revision=live.WDA_REVISION),
                           perform=lambda p:driver.execute("actions",p),submit=lambda p,t:direct_submit(base,p,t),
                           guard=guard,choose=choose,finalize_observation=finalize_observation,
                           stream_error=check_health if timed_mode else lambda:stream.error,
                           play_window=comparison_window if paired_replay else controller.play_window if controller else None,prepare=prepare,
                           metadata=dict(schema="scene_session_v1" if session_mode or paired_replay else "scene_attempt_v1",stage=stage,park="The Workshop",device="iPhone_XR",
                                         arm_note=args.arm_note,settings_note=args.settings_note,provenance=provenance,
                                         sampling_temperature=sampling_temperature))
            ownership()
        finally:
            if command_config is not None: command_config.timeout=original_timeout
            stream.stop()
            try:
                if original is not None: worker.driver.update_settings(original)
            finally: worker.disconnect()
    print(f"Attempt saved: {out}. Run verify-attempt before interpreting the outcome.")
    return out
