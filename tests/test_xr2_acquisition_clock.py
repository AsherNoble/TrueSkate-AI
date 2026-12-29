import copy
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths import acquisition_clock as ac, export_game_labels as export, game_witness as gw


def coded(code):
    image=np.zeros((432,200),np.uint8)+32
    for i in range(18):
        v=i==0 or (i<=16 and code>>(i-1)&1)
        image[52:67,10+i*10:20+i*10]=255 if v else 0
    return image


def test_metal_positive_presentations_and_block_holdout():
    assert ac.marker_id(coded(45321))==45321
    ambiguous=coded(7)
    ambiguous[52:67,20:30]=110
    assert ac.marker_id(ambiguous) is None
    pts=np.arange(240)/60
    rows=[dict(kind='presented',run='a',frame_id=i,presented_uptime_s=20+t) for i,t in enumerate(pts)]
    rows[4]['presented_uptime_s']=0
    frames,stats=ac.matched_presentations(pts,np.arange(240),rows)
    assert stats['dropped_presentations']==1 and stats['matched_frames']==238
    model=ac.marker_fit(frames)
    assert model['heldout_codes']==60 and model['heldout_max_absolute_ms']<1e-8
    with pytest.raises(ValueError,match='ambiguous'):
        ac.matched_presentations(pts,np.arange(240),rows+rows[:1])


def test_real_pixels_and_interior_timing_required(tmp_path,monkeypatch):
    n=100
    pts=np.arange(n)/60
    rng=np.random.default_rng(832)
    raw=[]
    for i in range(n):
        if i<18 or i>=82:
            raw.append(cv2.cvtColor(coded(i),cv2.COLOR_GRAY2RGB))
        else:
            thumbnail=rng.integers(15,245,(32,16,3),dtype=np.uint8)
            raw.append(cv2.resize(thumbnail,(200,432),interpolation=cv2.INTER_NEAREST))
    # Substitute the decoded source alone. Exercise the production marker and
    # screenshot conversions on actual RGB frames with the original clock.
    from trueskate_ai.collection import native_video
    monkeypatch.setattr(native_video,'native_frames',
        lambda _:((t,av.VideoFrame.from_ndarray(img,format='rgb24')) for t,img in zip(pts,raw)))
    def save(name,data): (tmp_path/name).write_text(json.dumps(data))
    manifest=dict(recording_uuid='same',run='r')
    save('recording.json',{'uuid':'same'})
    save('native_pts.json',pts.tolist())
    events=[dict(kind='presented',run='r',frame_id=i,presented_uptime_s=20.+t)
            for i,t in enumerate(pts) if i<18 or i>=82]
    events.extend(dict(kind=kind,run='r',uptime_s=t) for kind,t in [
        ('started',19.),('active',19.9),('inactive',20.3),('active',21.36),('inactive',21.7)])
    (tmp_path/'phone.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in events))
    from xr2_timed_paths.workshop_bookends import lifecycle_windows
    save('marker-bookends.json',dict(manifest,schema='timed-helper-marker-bookends-v1',
                                     windows=lifecycle_windows(tmp_path/'phone.jsonl','r')))
    shots=[]
    def shot(i,app,lag):
        p=tmp_path/f'shot-{len(shots)}.png'
        cv2.imwrite(str(p),cv2.cvtColor(raw[i],cv2.COLOR_RGB2BGR))
        shots.append(dict(path=p.name,app=app,sha256=ac.digest(p),start_uptime_s=20+pts[i]+lag,
                          end_uptime_s=20+pts[i]+lag+.00005))
    for i in (5,7): shot(i,'helper',.002)
    for i in (30,43,58):
        shot(i-1,'game',1/60-.0002)
        shot(i,'game',.0002)
    for i in (87,89): shot(i,'helper',.002)
    witness=dict(schema='xr2-device-screenshot-brackets-v1',clock='device-system-uptime',
                 capture='XCUIScreen.main.screenshot',shots=shots,**manifest)
    save('frame-witnesses.json',witness)
    result=gw.verify_game(tmp_path,5000)
    assert len(result['game_transitions'])==3 and len(result['regions'])==2
    assert result['regions'][0]['presentation_bound_s']<.001
    save('frame-witnesses.json',dict(witness,shots=[s for s in shots if s['app']=='helper']))
    with pytest.raises(ValueError,match='in-game'):
        gw.verify_game(tmp_path,5000)
    save('frame-witnesses.json',dict(witness,recording_uuid='elsewhere'))
    with pytest.raises(ValueError,match='identity'):
        gw.verify_game(tmp_path,5000)


def ledger_fixture():
    from trueskate_ai.control.pico_timed_path import compile_path,VERSION
    g=dict(onset_ms=0,times_ms=[0,4],xs=[.4,.41],ys=[.5,.51],finger=0,purpose='training',gesture_id='0',role='index')
    plan={'gestures':[g],'schema':export.SCHEDULE,'scheduled_training_intervals_ms':[[-2,6]]}
    origin=1000942
    path=compile_path([g],origin)
    reports=[]
    for i,t in enumerate(range(path.first_slot_us-2000,path.lift_slot_us+4001,2000)):
        state=path.state_at(t)
        states=[[bool(state.mask&(1<<j)),*state.coords[2*j:2*j+2]] for j in range(3)]
        if t==path.lift_slot_us: lifted=dict(board_us=t,finger=0,report_id=i,x=4100,y=5100)
        reports+= [dict(kind='Submission',session=1,report_id=i,board_us=t,state=states),
                   dict(kind='Completion',session=1,report_id=i,board_us=t+400,success=True)]
    ledger=dict(failed=False,execution_receipts=reports,raw_lifts=[lifted],summary=dict(
        status='passed',trajectory_version=VERSION,gesture_origin_board_us=origin,
        timed_receipt_check={'matched':True},submitted=len(reports)//2,completed=len(reports)//2))
    return plan,ledger


def test_missing_receipt_or_wrong_raw_lift_refused():
    plan,ledger=ledger_fixture()
    reports=ledger['execution_receipts']
    lifted,=ledger['raw_lifts']
    c,=export.source_contacts(ledger,plan)
    assert c['lift_xy']==[.41,.51] and c['lift'][1]==lifted['board_us']+400
    corrupt=copy.deepcopy(ledger)
    corrupt['raw_lifts'][0]['report_id']+=1
    with pytest.raises(ValueError,match='raw HID'):
        export.source_contacts(corrupt,plan)
    with pytest.raises(ValueError,match='missing USB'):
        export.source_contacts(dict(ledger,execution_receipts=reports[:2]+reports[4:]),plan)


def test_regions_drop_unqualified_components_and_preserve_edge_bounds():
    class Clock:
        def covers(self,x): return True
        def bounds(self,x): return [x-.00002,x+.00002]
        def inverse(self,x): return [x-.00002,x+.00002]
    def stroke(track,at,name,training=True):
        return dict(finger=track,path=[(at-400,at,5000,5000)],lift=(at+19600,at+20000,0,0),
            lift_xy=[.5,.5],gesture=dict(purpose='training' if training else 'clock_check',
                                         gesture_id=name,role='index'))
    model=dict(native_origin_s=0,phone_origin_s=0,phone_seconds_per_video_second=1,
               all_unique_max_absolute_ms=.01)
    witness=dict(marker_fit=model,regions=[dict(native_start_s=0,native_end_s=1,presentation_bound_s=.0001)])
    actual=[stroke(0,100000,'solo'),stroke(0,300000,'cal',False),
            stroke(0,600000,'index'),stroke(1,605000,'middle'),stroke(2,610000,'spin')]
    profile={(0,):dict(ok=True,max_speed={'0':0},time_us=[-10,10],position_error=.001)}
    intervals,cal,labels,refusals=export.project(actual,witness,Clock(),Clock(),profile,np.arange(60)/60,5000,.02,
                                                 [(1000,950000)])
    c,=labels
    assert c['down_interval_us'][0]<c['down_us']<c['down_interval_us'][1]
    assert c['up_us']==120000 and c['lift_xy']==[.5,.5]
    assert all(not (a<=610000<=b) for a,b in intervals) and cal[0][0]<300000
    assert len(refusals)==4


def test_speed_scale_admits_fast_contacts_but_not_confused_reports_or_jumps():
    class Clock:
        def covers(self,x): return True
        def bounds(self,x): return [x,x]
        def inverse(self,x): return [x,x]
    def refusals(rule,delay_us=300,qualified=6.1,moves=(300,)*5):
        ys=np.cumsum([1000,*moves]).tolist()
        path=[(at-400,at,5000,y) for at,y in zip(range(100000,130000,5000),ys)]
        contact=dict(finger=0,path=path,lift=(129600,130000,0,0),lift_xy=[.5,ys[-1]/1e4],
                     gesture=dict(purpose='training',gesture_id='fast',role='index'))
        model=dict(native_origin_s=0,phone_origin_s=0,phone_seconds_per_video_second=1,all_unique_max_absolute_ms=.01)
        witness=dict(marker_fit=model,regions=[dict(native_start_s=0,native_end_s=1,presentation_bound_s=.0001)])
        profile={(0,):dict(ok=True,max_speed={'0':qualified},time_us=[-delay_us,delay_us],position_error=.001)}
        _,_,labels,refused=export.project([contact],witness,Clock(),Clock(),profile,np.arange(60)/60,5000,.02,
                                          [(1000,950000)],position_rule=rule)
        assert len(labels)+len(refused)==1
        return [r['reason'] for r in refused]
    position=['spatiotemporal uncertainty exceeds position budget']
    # 3% of the screen per 5 ms report: 6 screens/s.
    assert refusals(None)==position
    assert refusals(export.SPEED_SCALE)==[]
    assert refusals(export.SPEED_SCALE,qualified=5.)==['motion exceeds speed qualified on this track']
    # Timing loose enough to confuse two reports is refused at any speed.
    assert refusals(export.SPEED_SCALE,delay_us=5200)==['time uncertainty exceeds budget']
    # An impossible jump (24 screens/s) fails without a written speed limit.
    assert refusals(export.SPEED_SCALE,qualified=99.,moves=(100,100,1200,100,100))==position


def test_helper_or_missing_game_evidence_never_publishes_training_labels(tmp_path):
    p=tmp_path
    for name in ('native.mp4','receipts.json'): (p/name).write_bytes(b'dummy')
    (p/'plan.json').write_text(json.dumps({'target':'standalone-touch-receiver'}))
    report,labels=export.compute(p,p)
    assert report['status']=='withheld' and labels is None
    (p/'plan.json').write_text(json.dumps({'schema':export.SCHEDULE}))
    (p/'capture.json').write_text('{"status":"captured"}')
    (p/'scene.json').write_text('{}')
    result=export.publish(p,p,5000,.02)
    assert result['status']=='withheld' and not (p/'labels.json').exists()
    with pytest.raises(ValueError): export.verify_export(p)


@pytest.mark.parametrize(('with_extra_receiver','anchors'),[(False,False),(True,False),(True,True)])
def test_export_binding_retry_and_recompute(tmp_path,monkeypatch,with_extra_receiver,anchors):
    game=tmp_path/'game'
    game.mkdir()
    receiver=tmp_path/'receiver'
    receiver.mkdir()
    plan,ledger=ledger_fixture()
    def write(name,obj): (game/name).write_text(json.dumps(obj))
    write('capture.json',dict(status='captured'))
    write('plan.json',plan)
    write('receipts.json',ledger)
    write('scene.json',dict(park={'park':'Workshop'},deck={'id':'example'}))
    write('native_pts.json',(np.arange(120)/60).tolist())
    (game/'native.mp4').write_bytes(b'fixture')
    for name in ('phone-clock.jsonl','clock-preflight.json','clock-postflight.json','clock-preflight.bin','clock-postflight.bin'):
        (game/name).write_bytes(b'fixture')
        (receiver/name).write_bytes(b'fixture')
    for name in ('plan.json','player.json','receipts.json','phone.jsonl'):
        (receiver/name).write_bytes(b'helper')
    assert export.publish(game,receiver,5000,.02)['status']=='withheld'
    write('marker-bookends.json',dict(run='example'))
    write('frame-witnesses.json',{})
    model=dict(native_origin_s=0,phone_origin_s=0,phone_seconds_per_video_second=1,
               all_unique_max_absolute_ms=.001)
    monkeypatch.setattr(export,'verify_game',lambda *a:dict(marker_fit=model,regions=[
        dict(native_start_s=.90,native_end_s=1.10,presentation_bound_s=.00002)]))
    class Clock:
        metrics={'heldout_centerline_max_violation_ms':0.}
        def covers(self,t): return True
        def bounds(self,t): return [t,t]
        def inverse(self,t): return [t,t]
    monkeypatch.setattr(export,'usb_exchanges',lambda *a:[])
    monkeypatch.setattr(export,'phone_exchanges',lambda *a:[])
    monkeypatch.setattr(export,'fit',lambda *a: Clock())
    motion={'0':dict(max_speed=20.,worst_residual_us=90)}
    def capabilities(*args,direct=False,expected_report_step_us=None):
        profile=dict(ok=True,max_speed={'0':20},time_us=[-300,300],position_error=.0002)
        if direct:
            profile['direct_motion']=motion
        return {(0,):profile}
    monkeypatch.setattr(export,'receiver_capabilities',capabilities)
    if anchors:
        from xr2_timed_paths import direct_touch_clock
        write('capture.json',dict(status='captured',touch_anchors=True))
        missing=export.publish(game,receiver,5000,.02)
        assert missing['status']=='withheld' and 'touch-anchors.json' in missing['reason']
        write('touch-anchors.json',{})
        write('recording.json',{'uuid':'same-capture'})
        clock=dict(board_origin_s=1.,phone_sample_origin_s=1.0002,slope=1.,supported_board_s=[.8,1.3],
                   worst_absolute_ms=.021,anchor_residuals_ms=[0.,0.,.03,-.01])
        monkeypatch.setattr(direct_touch_clock,'score_stock_brackets',lambda folder:clock)
        for part in ('anchors-before','anchors-after'):
            import shutil
            shutil.copytree(receiver,game/part)
    additional=[]
    if with_extra_receiver:
        import shutil
        additional=[tmp_path/'second-receiver']
        shutil.copytree(receiver,additional[0])
    passed=export.publish(game,receiver,5000,.02,additional)
    assert passed['status']=='passed'
    verified=export.verify_export(game)
    assert verified['contacts'][0]['lift_xy']==[.41,.51]
    assert verified['source']['clock_evidence_sha256']==ac.digest(game/'clock-evidence.json')
    assert export.publish(game,receiver,5000,.02,additional)==passed
    if anchors:
        row=verified['contacts'][0]
        expected=export.source_contacts(ledger,plan)[0]['path'][0][1]+200
        # Stock tap residual (30 us) + held-out receiver movement (90 us) + frame (20 us).
        assert row['down_us']==expected
        assert expected-141 <= row['down_interval_us'][0] <= expected-140
        assert expected+140 <= row['down_interval_us'][1] <= expected+141
        assert 'same-boot' in verified['source']['sample_clock']
        clock['phone_sample_origin_s']+=.1
        with pytest.raises(ValueError,match='reproduce'):
            export.verify_export(game)
        clock['phone_sample_origin_s']=1.0002
        motion['0']['max_speed']=0
        report,refused=export.compute(game,receiver,additional_receivers=additional)
        assert refused is None and 'at this speed' in report['refused'][0]['reason']
        motion['0']['max_speed']=20.
        (game/'anchors-after/clock-postflight.bin').write_bytes(b'changed anchor bytes')
        with pytest.raises(ValueError,match='reproduce'):
            export.verify_export(game)
        return
    changed=additional[0] if additional else receiver
    (changed/'phone.jsonl').write_bytes(b'changed helper observations')
    with pytest.raises(ValueError,match='reproduce'):
        export.verify_export(game)


def test_continuous_stock_profile_never_accepts_alternative_or_missing_touch_clock(tmp_path):
    from trueskate_ai.collection.pico_training_schedule import CONTINUOUS_PROFILE
    p=tmp_path
    for name in ('native.mp4','receipts.json'): (p/name).write_bytes(b'dummy')
    (p/'plan.json').write_text(json.dumps(dict(schema=export.SCHEDULE,timing_profile=CONTINUOUS_PROFILE)))
    (p/'scene.json').write_text('{}')
    for capture in (dict(status='captured'),dict(status='captured',frame_witness_source='game-display-cadence',touch_anchors=False)):
        (p/'capture.json').write_text(json.dumps(capture))
        report,labels=export.compute(p,p)
        assert report['status']=='withheld' and 'continuous stock plan requires independent' in report['reason'] and labels is None
