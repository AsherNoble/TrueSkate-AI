"""Stock display acquisition moves setup off the scarce native recording clock."""
import asyncio
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths.frame_witness.dvt_transition import recording_trigger


@pytest.mark.parametrize('outcome', ['record', 'release', 'pause', 'replace'])
def test_connected_observer_arms_before_waiting_for_owned_recording(tmp_path, outcome):
    endpoint_path = tmp_path/'observer-rsd.json'
    endpoint = dict(address='::1', port=1234, challenge=uuid4().hex)
    endpoint_path.write_text(json.dumps(endpoint))
    armed = tmp_path/'observer-armed.json'
    paused = tmp_path/'PAUSE'
    uid = str(uuid4())
    async def run():
        async def clock():
            assert not armed.exists() and not (tmp_path/'recording.json').exists()
        deadline = time.monotonic()+1
        trigger = asyncio.create_task(recording_trigger(tmp_path,endpoint_path,endpoint,deadline,
                                                       paused.exists,prearm=True,clock=clock))
        await asyncio.sleep(0)
        receipt = json.loads(armed.read_text())
        assert receipt['challenge']==endpoint['challenge'] and receipt['armed_host_s']<deadline
        assert not trigger.done()
        if outcome=='release':
            endpoint_path.unlink()
        elif outcome=='pause':
            paused.touch()
        elif outcome=='replace':
            endpoint_path.write_text(json.dumps(dict(endpoint, challenge=uuid4().hex)))
        (tmp_path/'recording.json').write_text(json.dumps(dict(uuid=uid)))
        if outcome=='record':
            assert await trigger==uid
        else:
            with pytest.raises((TimeoutError,RuntimeError),match='stopped|changed'):
                await trigger
    asyncio.run(run())


@pytest.mark.parametrize('bad', ['stale','challenge','unavailable'])
def test_prearm_failures_never_publish_readiness(tmp_path, bad):
    endpoint_path = tmp_path/'observer-rsd.json'
    endpoint = dict(address='::1',port=1234,challenge=uuid4().hex if bad!='challenge' else 'bad')
    endpoint_path.write_text(json.dumps(endpoint))
    if bad=='stale':
        (tmp_path/'recording.json').write_text(json.dumps(dict(uuid=str(uuid4()))))
    async def clock():
        raise RuntimeError('service unavailable')
    with pytest.raises((RuntimeError,ValueError),match='already started|challenge|service unavailable'):
        asyncio.run(recording_trigger(tmp_path,endpoint_path,endpoint,time.monotonic()+1,
                                     lambda:False,prearm=True,clock=clock))
    assert not (tmp_path/'observer-armed.json').exists()


def test_original_diagnostic_can_attach_after_native_start(tmp_path):
    endpoint_path = tmp_path/'observer-rsd.json'
    endpoint = dict(address='::1',port=1234)
    endpoint_path.write_text(json.dumps(endpoint))
    uid = str(uuid4())
    (tmp_path/'recording.json').write_text(json.dumps(dict(uuid=uid)))
    async def clock():
        pytest.fail('original diagnostic must not require a pretrigger clock call')
    assert asyncio.run(recording_trigger(tmp_path,endpoint_path,endpoint,time.monotonic()+1,
                                        lambda:False,prearm=False,clock=clock))==uid
    assert not (tmp_path/'observer-armed.json').exists()
