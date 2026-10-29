"""One arm, one sequence, no retry. The transport must honour its total timeout."""
import time
from trueskate_ai.research.linear_speed_probe import deadline_sleep
from .sequence import MAX_EXECUTION_S, compile_sequence


def execute(sequence, *, submit, frame_received_s, stream_error, guard,
            clock=time.monotonic, sleep=deadline_sleep, size=(414, 896), events=None, deadline_s=None, timing=None):
    """Origin is first submission, after inference and the per-attempt guard.

    submit(payload, timeout_s) sends one request. No network polling is inserted
    between gestures. Late returns shift later submissions, never the origin.
    events is caller-owned so partial execution survives an exception.
    """
    from .plan import Plan
    if isinstance(sequence, Plan):
        return execute_plan(sequence, submit=submit, frame_received_s=frame_received_s,
            stream_error=stream_error, guard=guard, clock=clock, sleep=sleep, size=size,
            events=events, deadline_s=deadline_s, timing=timing)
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


def execute_plan(plan, *, submit, frame_received_s, stream_error, guard,
                 clock=time.monotonic, sleep=deadline_sleep, size=(414,896), events=None,
                 deadline_s=None, timing=None, payloads=None, input_guarded=False):
    """Consume inference time from initial delay; retain the true model-input clock.

    payloads: compile_plan(plan, size), when the caller already compiled it.
    input_guarded: the caller ran the foreground guard immediately before
    acquiring this model input, so acceptance skips a second WDA round trip
    (operator-approved 2026-10-29). A guard still follows any actual pause.
    """
    from .plan import compile_plan
    if payloads is None:
        payloads = compile_plan(plan, size)  # reject the entire plan before waiting
    events = [] if events is None else events
    timing = {} if timing is None else timing
    if not input_guarded: guard()
    accepted = clock()
    age = accepted-frame_received_s
    timing.update(input_received_s=frame_received_s, accepted_s=accepted, input_guarded=input_guarded,
                  input_age_at_acceptance_s=age, intentional_delay_s=plan.delay_ms/1000,
                  predicted_start_s=frame_received_s+plan.delay_ms/1000)
    if not 0 <= age <= .250:
        raise RuntimeError(f'model input stale at plan acceptance: {age:.3f}s')
    end = accepted+MAX_EXECUTION_S
    if deadline_s is not None: end = min(end,deadline_s)
    def healthy():
        error=stream_error()
        if error is not None: raise RuntimeError(f'stream failed: {error}')
        if clock() > end: raise TimeoutError('plan execution deadline exhausted')
    def wait_until(target):
        if target > end: raise TimeoutError('plan wait exceeds execution deadline')
        while clock() < target:
            healthy()
            sleep(min(.02,target-clock()))
        healthy()
    waited = timing['predicted_start_s'] > accepted
    wait_until(max(timing['predicted_start_s'],accepted))
    if not payloads:
        timing.update(completed_s=clock(),pause_only=True)
        return events
    # Recheck foreground/ownership after an actual pause. Otherwise the
    # acceptance guard, or the caller's guard before input, is the latest check.
    if waited: guard()
    healthy()
    first = clock()
    lateness = max(0.,first-timing['predicted_start_s'])
    timing.update(first_submitted_s=first,input_age_at_first_submission_s=first-frame_received_s,
                  unplanned_lateness_s=lateness)
    if lateness > .250:
        raise RuntimeError(f'first submission unplanned lateness: {lateness:.3f}s')
    # As in the legacy executor, actual request time is capped from the first
    # submission. Inference must not silently shorten an otherwise valid plan.
    # compile_plan already caps nominal initial delay plus sequence at 20 s.
    end = first+MAX_EXECUTION_S
    if deadline_s is not None: end = min(end,deadline_s)
    for i,(gesture,payload) in enumerate(zip(plan.sequence.gestures,payloads)):
        requested = first+gesture.onset_ms/1000
        wait_until(max(clock(),requested))
        now=clock()
        remaining=end-now
        if remaining <= 0 or gesture.path.times_ms[-1]/1000 > remaining:
            raise TimeoutError('plan execution deadline exhausted')
        row=dict(index=i,requested_s=requested,submitted_s=now,lateness_s=now-requested,
                 input_age_s=now-frame_received_s,intentional_delay_s=plan.delay_ms/1000,payload=payload)
        events.append(row)
        try:
            response=submit(payload,remaining)
            row['returned_s']=clock()
            value=response.get('value') if isinstance(response,dict) else None
            if not isinstance(response,dict) or response.get('status',0)!=0 or response.get('error') or (isinstance(value,dict) and value.get('error')):
                raise RuntimeError(f'WDA execution error: {response!r}')
            healthy()
        except BaseException as exc:
            row.update(returned_s=clock(),error=str(exc));raise
    timing['completed_s']=clock()
    return events
