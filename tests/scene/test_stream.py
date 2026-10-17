import numpy as np
import pytest
from trueskate_ai.model2.scene.stream import Stream
from trueskate_ai.model2.scene.observation import prepare,sample_indices


def test_live_snapshot_uses_same_sampler_and_rgb_conversion():
    stream=Stream()
    frames=[np.full((16,8,3),(i,10,30),np.uint8) for i in range(12)]
    times=np.arange(12)/60+1
    stream.frames.extend(zip(times,frames))
    actual,stamps,_=stream.snapshot()
    indices=sample_indices(times,times[-1])
    assert np.array_equal(actual,prepare([frames[i] for i in indices]))
    assert np.array_equal(stamps,times[indices])
    assert actual[0,0,0,0]==pytest.approx(30/255)
    stream.error=OSError('disconnected')
    with pytest.raises(RuntimeError,match='disconnected'):stream.snapshot()
