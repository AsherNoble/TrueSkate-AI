from pathlib import Path
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import campaign_deferred_cleanup as cleanup
from collect_timed_pico_capture import save


def test_deferred_cleanup_delegates_complete_linked_uuid_contract(tmp_path,monkeypatch):
    import types
    save(tmp_path/'raw-acquisition.json',{})
    calls=[]
    module=types.SimpleNamespace(verify_deferred_finalization=lambda f:calls.append(f) or {'exact':'finalized'})
    monkeypatch.setitem(sys.modules,'finalize_deferred_native',module)
    assert cleanup.verify_capture_cleanup(tmp_path)=={'exact':'finalized'} and calls==[tmp_path]
    def unknown(_):raise ValueError('unknown residual UUID')
    module.verify_deferred_finalization=unknown
    with pytest.raises(ValueError,match='unknown'):cleanup.verify_capture_cleanup(tmp_path)


def test_ordinary_cleanup_still_requires_no_other_uuid(tmp_path):
    save(tmp_path/'cleanup.json',dict(remaining_uuids=[str(uuid.uuid4())]))
    with pytest.raises(ValueError,match='ordinary'):cleanup.verify_capture_cleanup(tmp_path)
