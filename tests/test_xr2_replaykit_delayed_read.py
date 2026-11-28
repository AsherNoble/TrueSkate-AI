import json
from pathlib import Path
import plistlib
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths.replaykit import compare_reads, receive, stage
from test_xr2_replaykit import fixture


def save(path,rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def source(folder):
    folder.mkdir()
    main,log,_,packets=fixture(folder)
    packets[0].update(uptime=99.8,delayed_read_ms=10,delayed_read_schema='xr2-paired-buffer-read-v1')
    pairs=[]
    for row in packets[1:-1]:
        seq=row['sequence']
        row['surface']=[(seq%2)+1,seq//2,seq//2]
        t=row['callback_uptime_s']
        packet=dict(kind='delayed_read',stream=row['stream'],sequence=seq,status='read',surface=row['surface'],
                    source_pts=[row[k] for k in ('pts','scale','flags','epoch')],cells=row['cells'],
                    read_uptimes_s=[t,t+.0002,t+.0101,t+.0103])
        pairs.append(packet)
    packets[-1]['delayed_totals']=dict(attempted=72,sent=72,encoding_failures=0,send_failures=0,expired_or_finished=0)
    # The early read at frame 10 shows frame 8, while its delayed read shows frame 10.
    packets[11]['cells']=packets[9]['cells']
    packets.pop(40)
    pairs.pop(29)
    # Keep evidence from a scheduler overrun and a wakeup beyond the 12-ms cutoff.
    pairs[32]['status']='overran'
    pairs[32]['read_uptimes_s'][3]+= .010
    pairs[33]['status']='missed'
    pairs[33]['read_uptimes_s'][2:]=[pairs[33]['read_uptimes_s'][0]+.013]*2
    pairs[33].pop('cells')
    pairs[20],pairs[21]=pairs[21],pairs[20]
    pairs.append(pairs[1].copy())
    save(main,packets)
    save(folder/'read-pairs.jsonl',pairs)
    run=json.loads(log.read_text().splitlines()[0])['run']
    (folder.parent/'live-source-markers.json').write_text(json.dumps(dict(run=run,stream=packets[0]['stream'])))
    (folder.parent/'marker-intent.json').write_text(json.dumps(dict(run=run)))
    return main,log,pairs,packets


def test_recovery_on_same_original_pts_and_all_omissions_reported(tmp_path):
    folder=tmp_path/'broadcast'
    _,log,_,_=source(folder)
    result=compare_reads.compare(folder, log)
    assert result['training_admission'] is False and result['original_stream']['missing_packets']==1
    assert result['original_without_side']==result['side_without_original']==1
    assert result['duplicates']==1 and result['side_packet_reordering']==1
    assert result['side_packets_missing_after_send']==1
    assert result['side_status']=={'read':69,'overran':1,'missed':1}
    assert result['qualified_pairs']==68 and result['unpaired_main_frames']==3
    assert result['same_buffer_marker_changes']['newer']==1
    original,late=result['markers']['original_paired'],result['markers']['delayed_paired']
    assert original['opening']['edges']['reversals']==1
    assert late['opening']['edges'].get('reversals',0)==0
    assert original['clock_failure'] and late['clock_failure'] is None
    assert late['bookend_clock']['heldout_max_ms']<.01
    (tmp_path/'marker-intent.json').write_text('{"run":"different"}')
    with pytest.raises(ValueError,match='authenticated stream'):
        compare_reads.compare(folder,log)


@pytest.mark.parametrize('broken,reason',[
    ('identity','identity'),('pts','CMTime'),('deadline','deadline'),('surface','backing'),
    ('duplicate','duplicate'),('end','end counts')])
def test_contradictory_evidence_rejected(tmp_path,broken,reason):
    folder=tmp_path/'broadcast'
    main,_,pairs,packets=source(folder)
    if broken=='identity': pairs[0]['stream']=str(uuid.uuid4())
    if broken=='pts': pairs[0]['source_pts'][0]+=1
    if broken=='deadline': pairs[0]['read_uptimes_s'][3]+=.015
    if broken=='surface': pairs[0]['surface']=[99,5,5]
    if broken=='duplicate': pairs.append(dict(pairs[0],status='missed'))
    if broken=='end': packets[-1]['delayed_totals']['sent']-=1
    save(folder/'read-pairs.jsonl',pairs)
    save(main,packets)
    with pytest.raises(ValueError,match=reason):
        compare_reads.compare(folder,None)


def test_receiver_keeps_one_source_sequence_per_callback_and_only_authenticated_side(tmp_path,monkeypatch):
    uid=str(uuid.uuid4())
    key='a'*32
    base=dict(stream=uid,key=key)
    start=dict(base,kind='start',schema='xr2-replaykit-pts-v1',sequence=0,
               delayed_read_schema='xr2-paired-buffer-read-v1',delayed_read_ms=10)
    side=dict(base,kind='delayed_read',sequence=1,status='missed')
    main=dict(base,kind='video',sequence=1,cells='pixels')
    # Repeated start, wrong build, peer, token, stream and out-of-order delivery.
    packets=[(dict(start,delayed_read_ms=3),'registered'),(start,'registered'),(start,'registered'),
             (side,'wrong-peer'),(dict(side,key='secret'),'registered'),(dict(side,stream=str(uuid.uuid4())),'registered'),
             (side,'registered'),(main,'registered'),(dict(base,kind='end',sequence=2),'registered')]
    class Socket:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def settimeout(self,*args): pass
        def bind(self,*args): pass
        def recvfrom(self,*args):
            row,peer=packets.pop(0)
            return json.dumps(row).encode(),(peer,3931)
    monkeypatch.setattr(receive.socket,'socket',lambda *args:Socket())
    out=tmp_path/'cap'
    assert receive.receive(dict(receiver='rig',port=3931,key=key,delayed_read_ms=10),
                           'registered',out)==dict(complete=True,packets=3,read_pair_packets=1)
    assert [r['kind'] for r in map(json.loads,(out/'samples.jsonl').read_text().splitlines())]==['start','video','end']
    assert json.loads((out/'read-pairs.jsonl').read_text())=={k:v for k,v in side.items() if k!='key'}


def test_delay_is_separately_opt_in_and_range_checked_before_staging(tmp_path,monkeypatch):
    monkeypatch.setattr(stage.subprocess,'run',lambda *a,**k:None)
    for name,delay in [('old',None),('experiment',10)]:
        out=tmp_path/name
        stage.stage(out,'org.example.marker','127.0.0.1',39831,build_version='10',delayed_read_ms=delay,
                    paced_markers=(delay is not None))
        data=plistlib.loads((out/'Witness/WitnessConfig.plist').read_bytes())
        assert data.get('delayed_read_ms')==delay
        settings=json.loads((out/'project.yml').read_text())['targets']['TouchTimeline']['settings']['base']
        assert ('TIMELINE_PACED_MARKERS=1' in settings['GCC_PREPROCESSOR_DEFINITIONS']) == (delay is not None)
    for bad in (0,11,-1,True,2.5):
        with pytest.raises(ValueError,match='1 to 10'):
            stage.stage(tmp_path/'never','org.example.marker','127.0.0.1',39831,delayed_read_ms=bad)
    assert not (tmp_path/'never').exists()


def test_fixed_offset_prediction_transfers_neither_bookend_into_the_other():
    groups=[dict(role='opening',start_uptime_s=99.,end_uptime_s=101.),
            dict(role='closing',start_uptime_s=109.,end_uptime_s=111.)]
    rows=[]
    presentations={}
    for i in range(20):
        t=100.+(10. if i>=10 else 0.)+i/60.
        rows.append(dict(seq=i,code=i,callback=t,pts_s=t))
        presentations[i]=t+(1/60 if i<10 else 0)
    check=compare_reads._outcomes(rows,presentations,groups)['fixed_offset_crosscheck']
    assert check['opening_median_ms']==pytest.approx(1000/60)
    assert check['closing_median_ms']==0
    assert check['worst_opposite_phase_ms']==pytest.approx(1000/60)
