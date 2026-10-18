"""One arm, one sequence, no retry. The transport must honour its total timeout."""
import time
from trueskate_ai.research.linear_speed_probe import deadline_sleep
from .sequence import MAX_EXECUTION_S, compile_sequence


def execute(sequence, *, submit, frame_received_s, stream_error, guard,
            clock=time.monotonic, sleep=deadline_sleep, size=(414, 896), events=None, deadline_s=None):
    """Origin is first submission, after inference and the per-attempt guard.

    submit(payload, timeout_s) sends one request. No network polling is inserted
    between gestures. Late returns shift later submissions, never the origin.
    events is caller-owned so partial execution survives an exception.
    """
    payloads = compile_sequence(sequence, size)  # validate EVERYTHING before touching
    events = [] if events is None else events
    guard()
    origin = None
    for i, (gesture, payload) in enumerate(zip(sequence.gestures, payloads)):
        if origin is not None:
            sleep(max(0., origin + gesture.onset_ms/1000 - clock()))
        if stream_error() is not None:
            raise RuntimeError(f"stream failed: {stream_error()}")
        now = clock()
        if origin is None:
            age = now-frame_received_s
            if not 0 <= age <= .250:
                raise RuntimeError(f"model input stale at first submission: {age:.3f}s")
            origin = now
        deadline = min(origin+MAX_EXECUTION_S, deadline_s) if deadline_s is not None else origin+MAX_EXECUTION_S
        remaining = deadline-now
        if remaining <= 0 or gesture.path.times_ms[-1]/1000 > remaining:
            raise TimeoutError("attempt execution deadline exhausted")
        row = dict(index=i, requested_s=origin+gesture.onset_ms/1000,
                   submitted_s=now, lateness_s=now-(origin+gesture.onset_ms/1000), payload=payload)
        events.append(row)
        try:
            response = submit(payload, remaining)
            row["returned_s"] = clock()
            value = response.get("value") if isinstance(response, dict) else None
            if not isinstance(response, dict) or response.get("status", 0) != 0 or response.get("error") or (
                    isinstance(value, dict) and value.get("error")):
                raise RuntimeError(f"WDA execution error: {response!r}")
            if stream_error() is not None:
                raise RuntimeError(f"stream failed: {stream_error()}")
            if clock() > deadline:
                raise TimeoutError("request exceeded attempt deadline; no retry")
        except Exception as exc:
            row.update(returned_s=clock(), error=str(exc))
            raise
    return events
