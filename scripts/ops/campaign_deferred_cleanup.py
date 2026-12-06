"""Retain ordinary isolated cleanup and the exact deferred cleanup contract."""
from pathlib import Path

from collect_timed_pico_capture import load


def verify_capture_cleanup(folder):
    folder=Path(folder).resolve()
    if (folder/'raw-acquisition.json').is_file():
        # The deferred finalizer independently verifies own absence, at
        # most one other UUID, exact linked predecessor/successor raw,
        # strict decoded backup, and immutable finalization receipt.
        from finalize_deferred_native import verify_deferred_finalization
        return verify_deferred_finalization(folder)
    if load(folder/'cleanup.json')['remaining_uuids']:
        raise ValueError('ordinary native capture cleanup has remaining attachments')
    return {}
