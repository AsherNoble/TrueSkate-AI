import pytest
from trueskate_ai.model1.trick import review


def test_partial_export_preserves_unreviewed_status_and_strict_import(tmp_path, monkeypatch):
    selection = {'sha256': 'pick', 'clips': [{'code': '01'}, {'code': '02'}]}
    report = {'selection_sha256': 'pick', 'clips': [{'code': '01', 'verdict': 'F', 'reason': 'late ring'}]}
    monkeypatch.setattr(review, 'load_selection', lambda root: selection)
    path = review.save_report(tmp_path, report, partial=True)
    saved = review._read(path)
    assert saved['partial'] is True
    assert saved['clips'] == report['clips']
    with pytest.raises(ValueError, match='misses'):
        review.check_report(selection, saved)
    assert review.check_report(selection, saved, allow_partial=True) == [('01', 'F', 'late ring')]
    for clips in ([], [report['clips'][0]] * 2, [{'code': '01', 'verdict': 'F', 'reason': ''}]):
        with pytest.raises(ValueError):
            review.check_report(selection, dict(report, clips=clips), allow_partial=True)
