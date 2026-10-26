"""Load complete diagnostic replays without changing their timing or provenance."""
from dataclasses import dataclass
import time
from trueskate_ai.research.linear_speed_probe import deadline_sleep
from .plan import Plan, compile_plan
from .sequence import Sequence, compile_sequence


@dataclass(frozen=True)
class ReplayPair:
    arms: tuple


def load_replay(payload):
    if payload.get('provenance') not in ('raw', 'assisted', 'downstream_control'):
        raise ValueError('replay must carry explicit provenance')
    if 'arms' in payload:
        if 'plan' in payload or 'sequence' in payload or len(payload['arms'])!=2:
            raise ValueError('comparison requires exactly two complete plan arms')
        plans=tuple(Plan.from_dict(x['plan']) for x in payload['arms'])
        for p in plans:
            compile_plan(p)
            if p.sequence is None:raise ValueError('comparison arms require gestures')
        return ReplayPair(plans)
    if ('plan' in payload) == ('sequence' in payload):
        raise ValueError('replay requires exactly one plan or sequence')
    if 'plan' in payload:
        action = Plan.from_dict(payload['plan'])
        compile_plan(action)
    else:
        action = Sequence.from_dict(payload['sequence'])
        compile_sequence(action)
    return action


def action_record(action):
    if isinstance(action, Plan):
        return dict(plan=action.to_dict(), act=action.sequence is not None,
                    sequence=action.sequence.to_dict() if action.sequence else None)
    return dict(sequence=action.to_dict() if action is not None else None)


def play_pair_arm(index, directory, deadline, gestures, *, choose, reset, submit,
                  guard, stream_error, decisions, resets, end_plan, clock=time.monotonic, sleep=deadline_sleep):
    """One reset and one complete plan per calibration window; never resample."""
    from .execution import execute_plan
    row=dict(reason='comparison_arm',arm_index=index,started_s=clock())
    resets.append(row);reset(directory,row);row['returned_s']=clock()
    action,received,decision=choose(directory)
    decision.update(status='executing',sequence_index=index,gesture_start=len(gestures),timing={})
    decisions.append(decision)
    try:
        execute_plan(action,submit=submit,frame_received_s=received,stream_error=stream_error,
                     guard=guard,events=gestures,deadline_s=deadline,timing=decision['timing'],clock=clock,sleep=sleep)
        decision.update(status='executed',completed_s=clock())
    except BaseException as exc:
        decision.update(status='execution_error',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        decision['gesture_end']=len(gestures)
        for event in gestures[decision['gesture_start']:]:event['sequence_index']=index
        end_plan()
