"""Bounded one-shot recording. Rig preflight and observation/model are supplied by live.py."""
from dataclasses import asdict
from pathlib import Path
import time
from trueskate_ai.research.linear_speed_probe import deadline_sleep
from .data import write_json
from .execution import execute
from trueskate_ai.model1.trick.schedule import marker_payload
from trueskate_ai.model1.trick.live import WDA_REVISION


def _wda_failed(response):
    if not isinstance(response, dict):
        return True
    value = response.get("value")
    return bool(response.get("status", 0) != 0 or response.get("error") or
                isinstance(value, dict) and value.get("error"))


def record_attempt(out, *, recorder, timing, perform, submit, guard, choose, stream_error,
                   metadata, finalize_observation=None, clock=time.monotonic, sleep=deadline_sleep, play_window=None, prepare=None):
    """One recorder start, ≤one minute, three calibration markers; no resets/retries.

    choose() runs ONCE and returns sequence, newest model-input receive timestamp,
    and a serializable decision record. Optional observation evidence is finalized
    after recording and timing stop, outside the execution lead-time path.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    controls = [dict(kind="control", role=role, slot_s=slot, payload=marker_payload())
                for role,slot in (("start",.5),("middle",28.),("end",57.5))]
    write_json(out/"planned.json", dict(wda_revision=WDA_REVISION, commands=controls, **metadata))
    events, execution, failures, video = [], [], [], None
    decision = None
    control_preparation = []
    execution_preparation = {}
    started = False
    phase = "setup"
    status = "technical_failure"
    start = clock()

    def control(spec):
        sleep(max(0.,start+spec["slot_s"]-.5-clock()))
        preparation = dict(role=spec["role"], requested_s=start+spec["slot_s"], guard_started_s=clock())
        control_preparation.append(preparation)
        guard()
        preparation["guard_returned_s"] = clock()
        sleep(max(0.,start+spec["slot_s"]-clock()))
        preparation["ready_s"] = clock()
        if clock() > start+spec["slot_s"]+.1:
            raise TimeoutError(f"{spec['role']} calibration marker deadline missed")
        event=dict(kind="control", role=spec["role"], instrumented=True,call_start_monotonic_s=clock())
        events.append(event)
        response=perform(spec["payload"])
        event["call_end_monotonic_s"]=clock()
        if _wda_failed(response):
            raise RuntimeError("calibration request failed")

    try:
        if prepare is not None: prepare()
        guard(); timing.start()
        start_call=clock(); recorder.start(); started=True; start=clock()
        if start-start_call>1: raise TimeoutError("recorder start exceeded one second; no retry")
        control(controls[0])
        sleep(max(0.,start+2-clock()))
        if play_window is not None:
            phase = "session"
            play_window(out,start+27.,execution)
            phase = "calibration"
            control(controls[1])
            sleep(max(0.,start+30.-clock()))
            phase = "session"
            play_window(out,start+56.5,execution)
            phase = "calibration"
            control(controls[2])
        else:
            phase = "prediction"
            sequence, received, decision=choose(out)
            if clock()>start+5: raise TimeoutError("observation/inference exceeded attempt lead time")
            phase = "execution"
            def submission_guard():
                execution_preparation["guard_started_s"] = clock()
                try: guard()
                finally: execution_preparation["guard_returned_s"] = clock()
            from .plan import Plan
            extra=dict(timing=execution_preparation.setdefault('plan_timing',{})) if isinstance(sequence,Plan) else {}
            execute(sequence,submit=submit,frame_received_s=received,stream_error=stream_error,
                    guard=submission_guard,clock=clock,sleep=sleep,events=execution,**extra)
            phase = "calibration"
            control(controls[1]); control(controls[2])
        guard()
        sleep(max(0.,start_call+59.5-clock()))
        status = "executed"
    except BaseException as exc:
        if isinstance(exc, ValueError) and phase in ("prediction", "execution", "session") and (not execution or play_window is not None):
            status = "rejected_prediction"
        failures.append(dict(phase=phase,error=f"{type(exc).__name__}: {exc}"))
    finally:
        if started:
            try:
                result=recorder.stop_and_save(out/"original.mov")
                video={k:str(v) if isinstance(v,Path) else v for k,v in asdict(result).items()}
            except Exception as exc: failures.append(dict(error=f"recorder stop: {exc}"))
        if timing.active:
            try: write_json(out/"wda-timing.json",timing.stop())
            except Exception as exc: failures.append(dict(error=f"timing stop: {exc}"))
        if finalize_observation is not None:
            try: finalize_observation(out)
            except Exception as exc:
                failures.append(dict(error=f"observation evidence write: {type(exc).__name__}: {exc}"))
                status = "technical_failure"
        if decision is not None:
            try: write_json(out/"decision.json", decision)
            except Exception as exc:
                failures.append(dict(error=f"decision evidence write: {type(exc).__name__}: {exc}"))
                status = "technical_failure"
        write_json(out/"execution.json",dict(events=events,gestures=execution,video=video,failures=failures,
                                            control_preparation=control_preparation,execution_preparation=execution_preparation,
                                            status="technical_failure" if failures and status=="executed" else status,
                                            error=failures[0]["error"] if failures else None))
    if failures: raise RuntimeError(failures[0]["error"])
    return out
