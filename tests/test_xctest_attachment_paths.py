import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('attachment_paths',
    Path(__file__).resolve().parents[1] / 'scripts/ops/xctest_attachment_paths.py')
paths = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paths)
UUID = '11111111-2222-4333-8444-555555555555'


def test_only_recording_uuid_paths_get_the_alternate_supported_layout():
    old, new = f'Attachments/{UUID}', f'tmp/Attachments/{UUID}'
    assert paths.candidate_paths('com.apple.testmanagerd', old) == (old, new)
    assert paths.candidate_paths('com.apple.testmanagerd', new) == (new, old)
    assert paths.candidate_paths('another.app', old) == (old,)


@pytest.mark.parametrize('path', ['Attachments/not-a-uuid', '../Attachments/'+UUID,
    'Attachments/../'+UUID, '/Attachments/'+UUID, 'Attachments//'+UUID, './Attachments/'+UUID])
def test_arbitrary_file_paths_are_never_reinterpreted(path):
    assert paths.candidate_paths('com.apple.testmanagerd', path) == (path,)


@pytest.mark.parametrize('directory', paths.DIRECTORIES)
def test_cleanup_accepts_only_uuid_leaves_in_the_requested_directory(directory):
    entries = [UUID, f'{directory}/{UUID}', '../'+UUID, '/'+UUID,
               f'{directory}/../{UUID}', f'other/{UUID}', 'random-file.mov']
    assert paths.recording_names(entries, directory) == {UUID}


def test_empty_listing_is_valid_but_unknown_entry_shape_fails():
    assert paths.recording_names([], 'tmp/Attachments') == set()
    with pytest.raises(ValueError):
        paths.recording_names([{'name': UUID}], 'tmp/Attachments')


@pytest.mark.parametrize("reply", [None, {}, {"FileList": "broken"},
                                  {"Error": {"Domain": "NSPOSIXErrorDomain", "Code": 13}}])
def test_partial_listing_never_proves_absence(reply):
    assert not paths.listed_recordings({"FileList": []}, paths.DIRECTORIES[0])
    with pytest.raises(ValueError):
        paths.listed_recordings(reply, paths.DIRECTORIES[1])
    assert not paths.listed_recordings({"Error": {"Domain": "NSPOSIXErrorDomain", "Code": 2}},
                                       paths.DIRECTORIES[1])
