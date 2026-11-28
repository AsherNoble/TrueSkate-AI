"""Exercise the extension's real pixel read, Core Media clocks and UDP JSON encoder."""
import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('xcrun'), reason='uses Apple media frameworks')


@pytest.fixture(scope='module')
def executable(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    source = root / 'scripts/ops/xr2_timed_paths/replaykit'
    executable = tmp_path_factory.mktemp('replaykit-video') / 'video-sample'
    frameworks = ['Foundation', 'CoreVideo', 'CoreMedia', 'IOSurface']
    subprocess.run(['xcrun', '--sdk', 'macosx', 'clang', '-fobjc-arc', '-I', str(source),
                    str(source/'VideoSample.m'), str(root/'tests/fixtures/xr2_replaykit_video.m'),
                    *(arg for name in frameworks for arg in ('-framework', name)),
                    '-o', str(executable)], check=True, capture_output=True)
    return executable


def test_raw_buffers_clocks_and_maximum_datagram(executable):
    wire = subprocess.check_output([str(executable)], timeout=10).splitlines()
    local, unsupported, largest = [json.loads(packet) for packet in wire]
    for row in (local, unsupported):
        assert (row['pts'], row['scale'], row['flags'], row['epoch']) == (123456789, 1000000, 1, 19)
        assert row['callback_uptime_s'] == 123456.125
        assert row['output_pts'] == [234567, 48000, 1, 0]
        assert row['size'] == [414, 896] and row['format'] == int.from_bytes(b'BGRA', 'big')
    assert local['kind'] == 'video' and local['duration'] == [0, 0, 0, 0]
    assert local['surface'] is None
    assert unsupported['kind'] == 'unsupported' and 'cells' not in unsupported
    for row in (local, largest):
        assert base64.b64decode(row['cells'], validate=True) == bytes([255]) * 658
    assert len(wire) == 3 and all(len(packet) < 1472 for packet in wire)
    assert largest['sequence'] == 2**64 - 1


def test_surface_id_and_seeds_across_actual_read(executable):
    result = subprocess.run([str(executable), 'surface'], capture_output=True, timeout=10)
    if result.returncode == 77:
        pytest.skip('host cannot allocate an IOSurface from this sandbox')
    result.check_returncode()
    packet = json.loads(result.stdout)
    assert len(result.stdout.rstrip()) < 1472 and packet['kind'] == 'video'
    assert packet['duration'] == [1, 60, 1, 0]
    sid, before, after = packet['surface']
    assert sid > 0 and before == after
    assert base64.b64decode(packet['cells'], validate=True) == bytes([255]) * 658
