"""Offline fake Modal tests: never import a real client or send a paid job."""
import argparse
import json
from pathlib import Path
import sys
import time

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/ops'))
import train_recursive_after_capture as handoff


def rows(cells):
    return [dict(park=p,skateboard=s,clips=n) for (p,s),n in cells.items()]


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))


def args(tmp_path, *, complete=True):
    manifest=tmp_path/'manifest.json'
    capture=tmp_path/'capture'
    save(manifest,dict(quotas=rows(handoff.EXPECTED)))
    observed=dict(handoff.EXPECTED)
    if not complete:
        observed[next(iter(observed))]-=1
    save(capture/'campaign.json',dict(manifest_sha256=handoff.file_hash(manifest),quota_progress=rows(observed)))
    return argparse.Namespace(campaign=[(manifest,capture)],out=tmp_path/'handoff',
        run='fictional-run',ledger=tmp_path/'ledger.json',budget=19.99,deadline=time.time()+40000,
        wait=False,poll_seconds=1,benchmark_seconds=4500,main_seconds=36000,max_epochs=60)


def fail(*a,**kw):
    pytest.fail('unexpected child or Modal access')


def test_partial_quota_refuses_even_upload(tmp_path):
    a=args(tmp_path,complete=False)
    result=handoff.run(a,client_factory=fail,run_child=fail)
    assert result['admitted']==599 and result['status']=='stopped'
    assert not a.ledger.exists()


def test_wrong_quota_and_ledger_manifest_refused(tmp_path):
    a=args(tmp_path)
    manifest,capture=a.campaign[0]
    state=handoff.load(capture/'campaign.json')
    state['manifest_sha256']='not-current'
    save(capture/'campaign.json',state)
    with pytest.raises(ValueError,match='different manifest'):
        handoff.run(a,client_factory=fail,run_child=fail)
    cells=dict(handoff.EXPECTED)
    cells[next(iter(cells))]=19
    save(manifest,dict(quotas=rows(cells)))
    state['manifest_sha256']=handoff.file_hash(manifest)
    state['quota_progress']=rows(cells)
    save(capture/'campaign.json',state)
    with pytest.raises(ValueError,match='exactly 20'):
        handoff.progress(a.campaign)


class FakeJob:
    def __init__(self,events):
        self.events=events
    def require_new_run(self,run):
        self.events.append('new-run')
    def status(self,job):
        self.events.append('status:'+job)
        return 'SUCCESS'
    def cancel(self,job):
        pytest.fail('unexpected cancellation')
    def fetch(self,run,out):
        self.events.append('fetch:'+out.name)
        epochs=2 if out.name.startswith('benchmark') else 6
        out.mkdir()
        (out/'best.pt').write_bytes(b'fake-best')
        (out/'latest.pt').write_bytes(b'fake-latest')
        save(out/'validation.json',[dict(epoch=e,validation=dict(strict_f1=.5+e*.01,event_f1=.7),
                                        seconds=300) for e in range(1,epochs+1)])


def fake_child(a,events,*,bad_compact=False):
    coverage=dict(mode='full',target=rows(handoff.EXPECTED),park_skateboard_episodes=rows(handoff.EXPECTED),
                  episodes={'120':200,'300':200,'600':200},split_episodes={'train':{},'validation':{},'test':{}},
                  bundle_sha256='a'*64)
    splits={s:dict(contacts={'0':1}) for s in ('train','validation','test')}
    def run(cmd,log,deadline):
        cmd=list(map(str,cmd))
        action=Path(cmd[0]).name if cmd[0].endswith('assemble_timed_pico_corpus.py') else cmd[1]
        events.append(action)
        if action=='assemble_timed_pico_corpus.py':
            assert '--full' in cmd
            folder=Path(cmd[cmd.index('--out')+1])
            save(folder/'coverage.json',coverage)
            return coverage
        if action=='compact':
            folder=Path(cmd[cmd.index('--out')+1])
            save(folder/'bundle.json',dict(compact_of='a'*64))
            return dict(compact_of='a'*64,episodes=600,bundle='b'*64)
        if action=='check':
            compact='compact-bundle' in cmd[2]
            return dict(episodes=599 if compact and bad_compact else 600,trainable=True,width=12,
                        splits=splits,bundle=('b' if compact else 'a')*64)
        if action=='upload':
            return dict(bundle_hash='b'*64)
        if action=='train':
            epochs=int(cmd[cmd.index('--epochs')+1])
            seconds=int(cmd[cmd.index('--max-seconds')+1])
            phase='main' if '--resume' in cmd else 'benchmark'
            assert '--deadline-epoch' in cmd
            from train_trick_modal import reserve_timed_budget
            reserve_timed_budget(a.ledger,a.run,seconds,a.budget)
            save(Path(cmd[cmd.index('--job-file')+1]),dict(job_id=phase,timed_launch=dict(
                run=a.run,bundle_hash='b'*64,recipe=dict(epochs=epochs,base_channels=12),
                seconds=seconds,resume='--resume' in cmd)))
            return {}
        if action=='summary':
            folder=Path(cmd[-1])
            history=handoff.load(folder/'validation.json')
            n=len(history)
            return dict(bundle='b'*64,config=dict(width=12,step_us=2000),epochs=n,
                        chosen_epoch=n,epoch_seconds=[300]*n)
        pytest.fail('unexpected child: '+str(cmd))
    return run


def test_full_gate_benchmark_main_and_no_duplicate_launch_on_resume(tmp_path):
    a=args(tmp_path)
    a.max_epochs=6
    events=[]
    child=fake_child(a,events)
    result=handoff.run(a,client_factory=lambda:FakeJob(events),run_child=child)
    assert result['status']=='complete'
    assert result['selected']=='main-checkpoint/best.pt'
    assert events[:5]==['assemble_timed_pico_corpus.py','check','compact','check','upload']
    assert events.count('train')==2
    assert handoff.reserved(a.ledger)<=19.99
    assert handoff.run(a,client_factory=fail,run_child=fail)==result


def test_failed_compact_preflight_blocks_first_modal_call(tmp_path):
    a=args(tmp_path)
    events=[]
    with pytest.raises(ValueError,match='preflight'):
        handoff.run(a,client_factory=fail,run_child=fake_child(a,events,bad_compact=True))
    assert events==['assemble_timed_pico_corpus.py','check','compact','check']


def test_absolute_time_and_budget_cap(tmp_path):
    a=args(tmp_path)
    now=1000
    assert handoff.runtime_cap(a.ledger,19.99,1100,36000,now=now)==0
    assert handoff.runtime_cap(a.ledger,19.99,1400,36000,now=now)==280
    save(a.ledger,[dict(reserved_usd=19.99)])
    assert handoff.runtime_cap(a.ledger,19.99,999999,36000,now=now)==0


def test_expired_modal_cli_rejects_before_reservation(tmp_path):
    from train_trick_modal import execute
    a=argparse.Namespace(approved_budget_usd=19.99,max_seconds=120,job_file=tmp_path/'job.json',
                         deadline_epoch=time.time()-10)
    with pytest.raises(ValueError,match='deadline'):
        execute(a)
    assert not a.job_file.exists()

def test_restart_reconciles_known_job_without_duplicate_budget(tmp_path):
    a=args(tmp_path)
    a.max_epochs=6
    events=[]
    class Interrupted(FakeJob):
        def status(self,job):
            raise RuntimeError('transient disconnected monitor')
    driver=fake_child(a,events)
    with pytest.raises(RuntimeError,match='disconnected'):
        handoff.run(a,client_factory=lambda:Interrupted(events),run_child=driver)
    assert events.count('train')==1
    result=handoff.run(a,client_factory=lambda:FakeJob(events),run_child=driver)
    assert result['status']=='complete' and events.count('train')==2
    assert len(handoff.load(a.ledger))==2


def test_unknown_launch_never_retried(tmp_path):
    a=args(tmp_path)
    events=[]
    driver=fake_child(a,events)
    def interrupted(cmd,*extra):
        if cmd[1]=='train':
            events.append('start')
            raise RuntimeError('interrupted before job receipt')
        return driver(cmd,*extra)
    with pytest.raises(RuntimeError,match='interrupted'):
        handoff.run(a,client_factory=lambda:FakeJob(events),run_child=interrupted)
    with pytest.raises(RuntimeError,match='ambiguous launch'):
        handoff.run(a,client_factory=lambda:FakeJob(events),run_child=driver)
    assert events.count('start')==1 and events.count('train')==0

def test_child_preserves_dependency_path_and_authoritative_cwd(tmp_path,monkeypatch):
    import os
    deps=tmp_path/'deps'
    deps.mkdir()
    (deps/'rig_only_module.py').write_text('value = "available"\n')
    monkeypatch.setenv('PYTHONPATH',str(deps))
    result=handoff.child(['-c','import os,json,rig_only_module; print(json.dumps(dict('
        'cwd=os.getcwd(), path=os.environ["PYTHONPATH"], dep=rig_only_module.value)))'],
        tmp_path/'child.json',time.time()+10)
    assert Path(result['cwd'])==handoff.ROOT
    assert result['path'].split(os.pathsep)==[str(handoff.ROOT/'src'),str(handoff.OPS),str(deps)]
    assert result['dep']=='available'
