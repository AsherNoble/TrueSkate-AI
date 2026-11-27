import importlib.util
from pathlib import Path
import struct

import pytest

spec = importlib.util.spec_from_file_location('optical_read',
    Path(__file__).resolve().parents[1] / 'scripts/ops/read_pico_optical_log.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def test_sram_read_never_halts_resumes_or_resets_cores():
    command = reader.read_command(Path('/tmp/optical log.bin'), 0x20001250)
    assert 'dump_image {/tmp/optical log.bin} 0x20001250 5136' in command
    assert all(word not in command for word in ('halt', 'resume', 'reset', 'mww', 'mwh', 'mwb'))


def test_unstable_or_overflowed_snapshots_are_refused():
    data = struct.pack('<4I', 0x4f505431, 1, 4, 0) + bytes(reader.SIZE-16)
    assert reader.validate_reads(data, data)['count'] == 4
    with pytest.raises(ValueError):
        reader.validate_reads(data, data[:-1])
    changed = data[:16] + bytes([1]) + data[17:]
    with pytest.raises(ValueError):
        reader.validate_reads(data, changed)
    overflow = struct.pack('<4I', 0x4f505431, 1, 128, 1) + bytes(reader.SIZE-16)
    with pytest.raises(ValueError):
        reader.validate_reads(overflow, overflow)
