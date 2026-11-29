from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"/"ops"))
from xr2_timed_paths.replaykit.analyze import distinct_native_frames, match_game


def test_dense_match_reproduces_exact_l1_thresholds_and_ties():
    rng=np.random.default_rng(25)
    original=rng.integers(10,240,(250,640),dtype=np.uint8)
    original[7]=original[6]
    queries=np.vstack([original[6],original[100]+4,original[101]+5,original[180:190]])
    result=distinct_native_frames(queries,original)
    expected=[]
    for query in queries:
        scores=np.abs(original.astype(int)-query).mean(axis=1)
        i,j=np.argsort(scores,kind="stable")[:2]
        expected.append(i if scores[i]<=4 and scores[j]-scores[i]>=max(1,scores[i]/2) else -1)
    np.testing.assert_array_equal(result,expected)
    assert result[:3].tolist()==[-1,100,-1]


def test_every_adjacent_source_pair_is_searched_in_long_run():
    rng=np.random.default_rng(77)
    grids=rng.integers(0,256,(503,640),dtype=np.uint8)
    pts=np.arange(len(grids))/60
    samples=[dict(seq=i+1,pts_s=t,grid=grids[i]) for i,t in enumerate(pts)]
    clock=dict(phone_origin_s=100,pts_origin_s=0,rate=1,heldout_max_ms=.1)
    native=dict(phone_origin_s=100,native_origin_s=0,phone_seconds_per_video_second=1,
                heldout_max_absolute_ms=.1)
    rows=match_game(samples,clock,[{"end_uptime_s":99},{"start_uptime_s":110}],pts,grids,native)
    assert [r["native_frame"] for r in rows]==list(range(1,len(grids)))
