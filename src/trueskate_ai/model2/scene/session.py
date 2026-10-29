"""Finite feedback between complete sequences, never between their gestures."""
from dataclasses import dataclass, field
import time
from .execution import execute, execute_plan
from .plan import Plan, compile_plan, execution_reservation_s
from .sequence import compile_sequence, MAX_EXECUTION_S
from trueskate_ai.research.linear_speed_probe import deadline_sleep


@dataclass
class Controller:
    choose: object
    submit: object
    guard: object
    reset: object
    stream_error: object
    clock: object = time.monotonic
    sleep: object = deadline_sleep
    decisions: list = field(default_factory=list)
    resets: list = field(default_factory=list)
    since_reset: int = 0
    waiting_since: float | None = None
    end_plan: object = None
    input_guarded: bool = False  # choose() runs the foreground guard just before acquiring input
    plans_per_reset: int = 3     # executed plans between position resets
    settle_s: float = 0.         # watch the outcome land before the next reset or decision

    def play_window(self, directory, deadline, gestures):
        """Admit complete timed plans using their serialized execution estimate.

        A late/blocked prediction is retained as deferred, never resampled to fit.
        Unexpected request overruns stop the session; calibration is never touched
        while an execution is in progress.
        """
        self.waiting_since = None  # calibration interruption isn't learned WAIT
        while self.clock() < deadline-5.:
            if self.stream_error() is not None:
                raise RuntimeError(f'stream failed: {self.stream_error()}')
            if self.since_reset >= self.plans_per_reset or (self.waiting_since is not None and self.clock()-self.waiting_since >= 10):
                if deadline-self.clock()<11: break
                reason=('three_sequences' if self.plans_per_reset==3 else 'after_each_plan' if self.plans_per_reset==1 else f'{self.plans_per_reset}_sequences') \
                    if self.since_reset>=self.plans_per_reset else 'ten_seconds_wait'
                row=dict(reason=reason,started_s=self.clock());self.resets.append(row)
                self.reset(directory, row)
                row['returned_s']=self.clock();self.since_reset=0;self.waiting_since=None
            if self.clock() >= deadline-5.: break
            # choose acquires a fresh observation and checks ownership before inference.
            try:
                sequence,received,decision=self.choose(directory)
            except BaseException as exc:
                self.decisions.append(dict(status='rejected_prediction' if isinstance(exc,ValueError) else 'observation_error',
                    decided_s=self.clock(),error=f'{type(exc).__name__}: {exc}'))
                raise
            pause_only = sequence is None or (isinstance(sequence,Plan) and sequence.sequence is None)
            row=dict(decision,decided_s=self.clock(),status='wait' if pause_only else 'selected')
            self.decisions.append(row)
            payloads=None
            if isinstance(sequence,Plan):
                payloads=compile_plan(sequence)  # once per decision; reused below
                if pause_only:
                    if self.waiting_since is None:self.waiting_since=received
                    row['timing']={}
                    try:
                        execute_plan(sequence,submit=self.submit,frame_received_s=received,
                            stream_error=self.stream_error,guard=self.guard,clock=self.clock,sleep=self.sleep,
                            events=gestures,deadline_s=deadline,timing=row['timing'],
                            payloads=payloads,input_guarded=self.input_guarded)
                    except BaseException as exc:
                        row.update(status='execution_error',error=f'{type(exc).__name__}: {exc}');raise
                    finally:
                        if self.end_plan:self.end_plan()
                    row['completed_s']=self.clock()
                    continue
            if sequence is None:
                if self.stream_error() is not None: raise RuntimeError('stream failed during WAIT')
                if not 0 <= self.clock()-received <= .250: raise RuntimeError('WAIT input stale')
                if self.waiting_since is None:self.waiting_since=self.clock()
                self.sleep(min(.2,max(0.,deadline-self.clock())))
                continue
            if payloads is None:compile_sequence(sequence)  # reject even when the selected ACT cannot fit
            # Legacy execution keeps its full reservation. Short timed plans
            # need not leave most of a minute idle; actual timeouts stay capped
            # at both 20 s and the absolute calibration-window deadline.
            reservation=execution_reservation_s(sequence,payloads) if isinstance(sequence,Plan) else MAX_EXECUTION_S
            row['execution_reservation_s']=reservation
            if self.clock()+reservation+.5 > deadline:
                row['status']='deferred_for_calibration'
                if self.end_plan:self.end_plan()
                break
            self.waiting_since=None
            sequence_index=sum(d.get('status')=='executed' for d in self.decisions)
            begin=len(gestures)
            row.update(status='executing',sequence_index=sequence_index,gesture_start=begin)
            try:
                runner=execute_plan if isinstance(sequence,Plan) else execute
                extra=dict(timing=row.setdefault("timing",{}),payloads=payloads,
                           input_guarded=self.input_guarded) if isinstance(sequence,Plan) else {}
                runner(sequence,**extra,submit=self.submit,frame_received_s=received,
                    stream_error=self.stream_error,guard=self.guard,clock=self.clock,sleep=self.sleep,
                    events=gestures,deadline_s=deadline)
            except BaseException as exc:
                row.update(status='execution_error',error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                if self.end_plan:self.end_plan()
                for event in gestures[begin:]:event['sequence_index']=sequence_index
                row['gesture_end']=len(gestures)
            row.update(status='executed',completed_s=self.clock())
            self.since_reset+=1
            settle_end=min(self.clock()+self.settle_s,deadline)
            while self.clock() < settle_end:
                if self.stream_error() is not None: raise RuntimeError(f'stream failed: {self.stream_error()}')
                self.sleep(min(.2,settle_end-self.clock()))


def time_allowance(root, *, clock=time.monotonic, cap_s=1800):
    """Reserve setup/recording/retrieval time inside the already-held rig lock."""
    from contextlib import contextmanager
    from pathlib import Path
    from .data import read_json,write_json
    @contextmanager
    def allowance():
        path=Path(root)/'session-time-budget.json'
        if cap_s not in (240,1200,1800):raise ValueError('approved rig time cap must be 240, 1200 or 1800 seconds')
        ledger=read_json(path) if path.exists() else dict(cap_s=float(cap_s),reservations=[])
        if ledger['cap_s']!=cap_s:raise ValueError('approved rig time cap differs from existing ledger')
        if sum(r['charged_s'] for r in ledger['reservations'])+90 > cap_s:
            raise ValueError('active rig budget exhausted')
        row=dict(reserved_s=90.,charged_s=90.,status='started')
        ledger['reservations'].append(row);write_json(path,ledger)
        start=clock()
        try:yield
        finally:
            row.update(elapsed_s=clock()-start,charged_s=max(90.,clock()-start),status='finished')
            write_json(path,ledger)
    return allowance()
