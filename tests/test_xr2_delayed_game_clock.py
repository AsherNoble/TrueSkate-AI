import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_xr2_replaykit_delayed_read import source, save
from test_xr2_replaykit_stock import synthetic_capture
from xr2_timed_paths.replaykit import stock
from xr2_timed_paths.replaykit.compare_reads import stable_delayed_samples


def test_delayed_selection_preserves_missing_slots_and_rejects_a_mutating_buffer(tmp_path):
    folder=tmp_path/'broadcast'
    _,_,pairs,_=source(folder)
    target=pairs[4]
    target['surface']=[target['surface'][0],170,171]
    save(folder/'read-pairs.jsonl',pairs)
    samples, receipt=stable_delayed_samples(folder)
    seq=[s['seq'] for s in samples]
    assert target['sequence'] not in seq and 30 not in seq
    assert len(seq)==len(set(seq))==receipt['stable_delayed_samples']
    assert receipt['original_samples']>len(seq) and len(receipt['delayed_sidecar_sha256'])==64


def test_compare_moving_delayed_pixels_from_the_same_callback(tmp_path):
    packets=synthetic_capture(tmp_path)
    packets[0].update(delayed_read_ms=10,delayed_read_schema='xr2-paired-buffer-read-v1')
    side=[]
    for r in packets[1:-1]:
        seq=r['sequence']
        r['surface']=[7+seq%2,seq//2,seq//2]
        t=r['callback_uptime_s']
        side.append(dict(kind='delayed_read',status='read',sequence=seq,stream=r['stream'],surface=r['surface'],
                         read_uptimes_s=[t,t+.0002,t+.0101,t+.0102],cells=r['cells'],
                         source_pts=[r[k] for k in ('pts','scale','flags','epoch')]))
    packets[-1]['delayed_totals']=dict(attempted=len(side),sent=len(side),encoding_failures=0,
                                      send_failures=0,expired_or_finished=0)
    save(tmp_path/'broadcast'/'samples.jsonl',packets)
    save(tmp_path/'broadcast'/'read-pairs.jsonl',side)
    result=stock.measured_game(tmp_path,5000,use_delayed=True)
    assert result['source_marker_clock']['unit_rate_cross_bookend_max_ms']<.001
    assert result['marker_fit']['unit_rate_cross_bookend_max_ms']<.001
    assert result['covered_seconds']>1 and result['game_transitions']
    assert result['stream']['target_delay_ms']==10


def test_endpoint_predictions_expose_discrete_one_refresh_slip():
    def marks(start,offset):
        return [(i,start+i/60,i,start+i/60+offset,0) for i in range(18)]
    assert stock._native_cross_bookend_error_ms([marks(0,100),marks(30,100+1/60)])==pytest.approx(1000/60)
