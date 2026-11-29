import base64
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths.replaykit import marker_liveness as live


class Clock:
    def __init__(self):
        self.now=100.
        self.polls=0
        self.next=lambda i:None

    def monotonic(self):
        return self.now

    def sleep(self,dt):
        self.now+=dt
        self.polls+=1
        self.next(self.polls)


@pytest.fixture
def capture(tmp_path,monkeypatch):
    clock=Clock()
    monkeypatch.setattr(live,'time',clock)
    folder=tmp_path/'broadcast'
    folder.mkdir()
    path=folder/'samples.jsonl'
    uid=str(uuid.uuid4()).upper()  # NSUUID.UUIDString in the signed extension
    path.write_text(json.dumps(dict(kind='start',sequence=0,stream=uid,uptime=28.,
        schema='xr2-replaykit-pts-v1'))+'\n')
    ping=dict(stage='opening',run='test',seq=7,host_send_s=99.898,phone_receive_s=49.9,
              phone_send_s=49.901,host_receive_s=99.902)
    (tmp_path/'phone-clock.jsonl').write_text(json.dumps(ping)+'\n')
    args=(tmp_path,'test',SimpleNamespace(poll=lambda:None),tmp_path/'pause')

    def video(i,code,*,seq=None,callback=None):
        grid=bytes([250]+[250 if code is not None and (code>>j)&1 else 0 for j in range(16)]+[0])+bytes(640)
        if code is None:
            grid=bytes(658)
        return dict(kind='video',stream=uid,sequence=i if seq is None else seq,
            pts=i*16667,scale=1000000,epoch=0,flags=1,callback_uptime_s=50+i/60 if callback is None else callback,
            cells=base64.b64encode(grid).decode())

    def append(row):
        with path.open('a') as f:
            f.write(row if isinstance(row,str) else json.dumps(row)+'\n')

    return clock,path,args,video,append


def test_new_partial_lines_and_changing_markers(capture):
    clock,path,args,video,append=capture
    # A partially written record starts before entry and cannot provide proof.
    first=json.dumps(video(1,10))
    append(first[:30])
    # Complete a different new record across two reads.
    part=json.dumps(video(3,12))
    chunks={1:first[30:]+'\n',2:video(2,11),3:part[:40],4:part[40:]+'\n',5:video(4,13),6:video(5,14)}
    clock.next=lambda i:append(chunks[i]) if i in chunks else None
    result=live.wait_for_live_markers(*args,110.)
    assert [s['sequence'] for s in result['marker_samples']]==[2,3,4,5]
    assert [s['code'] for s in result['marker_samples']]==[11,12,13,14]
    assert result['opening_clock_seq']==7 and result['run']=='test'


@pytest.mark.parametrize('case',['static','invalid','missing_packet','stale','missed_pts','out_of_epoch'])
def test_gaps_static_stale_or_invalid_never_qualify(capture,case):
    clock,path,args,video,append=capture
    rows=[video(i,i) for i in range(1,5)]
    if case=='static': rows=[video(i,2) for i in range(1,5)]
    if case=='invalid': rows[1]=video(2,None)
    if case=='missing_packet': rows[2]['sequence']=4; rows[3]['sequence']=5
    if case=='stale':
        for row in rows: row['callback_uptime_s']-=1
    if case=='missed_pts':
        for row in rows[2:]: row['pts']+=16667
    if case=='out_of_epoch': rows[2]['epoch']=1
    clock.next=lambda i:append(rows[i-1]) if i<=len(rows) else None
    with pytest.raises(TimeoutError,match='fresh sequence'):
        live.wait_for_live_markers(*args,200.)
    assert clock.monotonic()==103.


@pytest.mark.parametrize('kind',['pause','end'])
def test_lifecycle_termination_during_same_read_forbids_start(capture,kind):
    clock,path,args,video,append=capture
    def deliver(i):
        if i<=4:
            append(video(i,i))
        if i==4:
            append(dict(kind=kind,stream=video(i,0)['stream'],sequence=5))
    clock.next=deliver
    with pytest.raises(RuntimeError,match='ended, paused'):
        live.wait_for_live_markers(*args,200.)


def test_old_run06_shape_fails_even_with_plausible_code_and_deadline_wins(capture):
    clock,path,args,video,append=capture
    # 06 supplied 82 contiguous old videos and one accidental code 7. A fresh
    # opening exchange followed all those callbacks, and no new packet arrived.
    for seq in range(1245,1327):
        append(video(seq, {1251:511,1256:7,1261:0}.get(seq),callback=45+(seq-1245)/60))
    with pytest.raises(TimeoutError):
        live.wait_for_live_markers(*args,100.08)
    assert clock.monotonic()==100.08


def test_wrong_run_interruption_and_paused_operator(capture):
    clock,path,args,video,append=capture
    with pytest.raises(ValueError,match='same-run'):
        live.wait_for_live_markers(args[0],'different',*args[2:],110.)
    args[2].poll=lambda:1
    with pytest.raises(RuntimeError,match='receiver ended'):
        live.wait_for_live_markers(*args,110.)
    args[2].poll=lambda:None
    args[3].touch()
    with pytest.raises(RuntimeError,match='operator paused'):
        live.wait_for_live_markers(*args,110.)
