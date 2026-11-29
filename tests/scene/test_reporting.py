from trueskate_ai.model2.scene.data import write_json
from trueskate_ai.model2.scene.reporting import summarize


_MISSING = object()


def _dataset(path, rows):
    write_json(path, dict(coverage=rows))


def _attempt(root, name, provenance, *, stage="learned", behavior=None, outcome=None,
             error=None, status="executed", calibration=True):
    out = root / name
    out.mkdir()
    planned = dict(provenance=provenance)
    if stage is not _MISSING:
        planned["stage"] = stage
    write_json(out / "planned.json", planned)
    write_json(out / "execution.json", dict(error=error, status=status))
    if calibration is not None:
        write_json(out / "calibration.json", dict(accepted=calibration))
    if outcome is not None:
        write_json(out / "outcome.json", dict(behavior=behavior, outcome=outcome))
    return out


def test_replay_landings_are_visible_but_cannot_establish_full_chain(tmp_path):
    _dataset(tmp_path / "dataset.json", [
        dict(behavior="kickflip", included=True),
        dict(behavior="heelflip", included=False),
        dict(included=True),
    ])
    _attempt(tmp_path, "replay-1", "raw", stage="replay", behavior="kickflip", outcome="landed")
    _attempt(tmp_path, "replay-2", "raw", stage="replay", behavior="heelflip", outcome="landed")

    report = summarize(tmp_path / "dataset.json", tmp_path)
    raw = report["results"]["raw"]
    replay = raw["stages"]["replay"]

    assert replay["distinct_landed"] == ["heelflip", "kickflip"]
    assert replay["behaviors"]["heelflip"] == {"landed": 1}
    assert replay["multi_trick_milestone"] is False
    assert replay["full_chain_eligible"] is False
    assert raw["milestone_stage"] == "learned"
    assert raw["distinct_landed"] == []
    assert raw["multi_trick_milestone"] is False
    assert raw["stages"]["learned"]["behaviors"]["kickflip"] == {}
    assert report["coverage"]["heelflip"] == {"demonstrated": 1, "excluded": 1}
    assert report["coverage"]["unlabelled"] == {"demonstrated": 1, "included": 1}


def test_replay_and_learned_landings_do_not_combine_for_milestone(tmp_path):
    _dataset(tmp_path / "dataset.json", [
        dict(behavior="kickflip", included=True),
        dict(behavior="heelflip", included=True),
    ])
    _attempt(tmp_path, "replay", "raw", stage="replay", behavior="kickflip", outcome="landed")
    _attempt(tmp_path, "learned", "raw", stage="learned", behavior="heelflip", outcome="landed")

    raw = summarize(tmp_path / "dataset.json", tmp_path)["results"]["raw"]

    assert raw["stages"]["replay"]["distinct_landed"] == ["kickflip"]
    assert raw["stages"]["learned"]["distinct_landed"] == ["heelflip"]
    assert raw["distinct_landed"] == ["heelflip"]
    assert raw["multi_trick_milestone"] is False


def test_two_distinct_learned_landings_establish_provenance_milestone(tmp_path):
    _dataset(tmp_path / "dataset.json", [
        dict(behavior="kickflip", included=True),
        dict(behavior="heelflip", included=False),
    ])
    _attempt(tmp_path, "learned-1", "raw", stage="learned", behavior="kickflip", outcome="landed")
    _attempt(tmp_path, "learned-2", "raw", stage="learned", behavior="heelflip", outcome="landed")

    raw = summarize(tmp_path / "dataset.json", tmp_path)["results"]["raw"]

    assert raw["distinct_landed"] == ["heelflip", "kickflip"]
    assert raw["multi_trick_milestone"] is True
    assert raw["stages"]["learned"]["multi_trick_milestone"] is True
    assert raw["stages"]["learned"]["full_chain_eligible"] is True
    assert raw["stages"]["replay"]["multi_trick_milestone"] is False


def test_assisted_and_mixed_checkpoint_provenance_keep_existing_precedence(tmp_path):
    _dataset(tmp_path / "dataset.json", [
        dict(behavior="ollie", included=True),
        dict(behavior="heelflip", included=True),
        dict(behavior="kickflip", included=True),
    ])
    # Mixed raw + assisted checkpoint counts belong to the assisted bucket.
    _attempt(tmp_path, "assisted-1", {"counts": {"raw": 15, "assisted": 6}},
             behavior="ollie", outcome="landed")
    _attempt(tmp_path, "assisted-2", {"counts": {"raw": 15, "assisted": 6}},
             behavior="heelflip", outcome="landed")
    # Executor examples take precedence when provenance counts are mixed.
    _attempt(tmp_path, "control-replay", {"counts": {"raw": 1, "assisted": 1,
                                                       "downstream_control": 1}},
             stage="replay", behavior="kickflip", outcome="landed")

    results = summarize(tmp_path / "dataset.json", tmp_path)["results"]

    assert results["raw"]["counts"] == {}
    assert results["assisted"]["distinct_landed"] == ["heelflip", "ollie"]
    assert results["assisted"]["multi_trick_milestone"] is True
    assert results["downstream_control"]["stages"]["replay"]["distinct_landed"] == ["kickflip"]
    assert results["downstream_control"]["multi_trick_milestone"] is False


def test_failures_rejections_technical_results_and_pending_reviews_are_by_stage(tmp_path):
    _dataset(tmp_path / "dataset.json", [
        dict(behavior="kickflip", included=True),
        dict(behavior="heelflip", included=False),
    ])
    _attempt(tmp_path, "rejected", "raw", error="invalid prediction", status="rejected_prediction",
             calibration=None)
    _attempt(tmp_path, "execution-error", "raw", error="transport failed", status="technical_failure",
             calibration=None)
    _attempt(tmp_path, "bad-calibration", "raw", calibration=False)
    pending = _attempt(tmp_path, "pending", "raw", calibration=True)
    _attempt(tmp_path, "replay-failure", "raw", stage="replay", behavior="heelflip", outcome="failed")

    report = summarize(tmp_path / "dataset.json", tmp_path)
    raw = report["results"]["raw"]
    learned = raw["stages"]["learned"]
    replay = raw["stages"]["replay"]

    assert learned["counts"]["rejected_prediction"] == 1
    assert learned["counts"]["technical_failure"] == 2
    assert learned["counts"]["awaiting_review"] == 1
    assert learned["pending_reviews"] == [str(pending / "outcome.json")]
    assert replay["counts"]["failed"] == 1
    assert replay["behaviors"]["heelflip"] == {"failed": 1}
    assert report["pending_reviews"] == raw["pending_reviews"] == [str(pending / "outcome.json")]


def test_legacy_attempt_without_stage_is_explicitly_unknown(tmp_path):
    _dataset(tmp_path / "dataset.json", [
        dict(behavior="kickflip", included=True),
        dict(behavior="heelflip", included=True),
    ])
    _attempt(tmp_path, "legacy-1", "raw", stage=_MISSING, behavior="kickflip", outcome="landed")
    _attempt(tmp_path, "legacy-2", "raw", stage=_MISSING, behavior="heelflip", outcome="landed")

    raw = summarize(tmp_path / "dataset.json", tmp_path)["results"]["raw"]

    assert raw["stages"]["unknown"]["distinct_landed"] == ["heelflip", "kickflip"]
    assert raw["stages"]["unknown"]["full_chain_eligible"] is False
    assert raw["distinct_landed"] == []
    assert raw["multi_trick_milestone"] is False


def test_session_sequences_have_independent_outcomes_and_waits_are_not_tricks(tmp_path):
    _dataset(tmp_path/'dataset.json',[dict(behavior='kickflip',included=True)])
    session=_attempt(tmp_path,'session-01','raw')
    write_json(session/'planned.json',dict(schema='scene_session_v1',stage='learned',provenance='raw'))
    write_json(session/'session.json',dict(decisions=[dict(status='wait'),dict(status='executed',sequence_index=0),dict(status='executed',sequence_index=1)],resets=[dict(reason='initial')]))
    for i,behavior in enumerate(('kickflip','heelflip')):
        out=session/f'sequence-{i:03d}';out.mkdir()
        write_json(out/'outcome.json',dict(behavior=behavior,outcome='landed'))
    report=summarize(tmp_path/'dataset.json',tmp_path)
    assert report['sessions']==dict(sessions=1,wait=1,executed=2,resets=1)
    assert report['results']['raw']['counts']==dict(attempts=2,landed=2)
    assert report['results']['raw']['multi_trick_milestone']


def test_failed_pause_only_session_is_not_a_trick_attempt(tmp_path):
    _dataset(tmp_path/'dataset.json',[dict(behavior='kickflip',included=True)])
    session=_attempt(tmp_path,'session-pause','raw',error='live stream stale',status='technical_failure')
    write_json(session/'planned.json',dict(schema='scene_session_v1',stage='learned',provenance='raw'))
    write_json(session/'session.json',dict(decisions=[dict(status='execution_error',act=False,sequence=None,
        plan=dict(schema='scene_plan_v1',delay_ms=500,sequence=None))],resets=[]))
    report=summarize(tmp_path/'dataset.json',tmp_path)
    assert report['sessions']['technical_failure']==1
    assert report['sessions']['execution_error']==1
    assert report['results']['raw']['counts']=={}
    assert not report['results']['raw']['multi_trick_milestone']


def test_live_forced_head_diagnostics_stay_separate_from_autonomous_generation(tmp_path):
    _dataset(tmp_path/'dataset.json',[])
    for name,behavior in [('one','pop shove-it'),('two','varial kickflip')]:
        _attempt(tmp_path,name,'raw',stage='learned_diagnostic',behavior=behavior,outcome='landed')
    raw=summarize(tmp_path/'dataset.json',tmp_path)['results']['raw']
    assert len(raw['stages']['learned_diagnostic']['distinct_landed'])==2
    assert not raw['stages']['learned_diagnostic']['full_chain_eligible']
    assert not raw['multi_trick_milestone'] and not raw['distinct_landed']
