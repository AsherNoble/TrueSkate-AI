"""Load complete diagnostic replays without changing their timing or provenance."""
from .plan import Plan, compile_plan
from .sequence import Sequence, compile_sequence


def load_replay(payload):
    if payload.get('provenance') not in ('raw', 'assisted', 'downstream_control'):
        raise ValueError('replay must carry explicit provenance')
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
