from trueskate_ai.model2.scene.data import write_json
from trueskate_ai.model2.scene.reporting import summarize


def test_separate_provenance_coverage_and_real_landings(tmp_path):
    write_json(tmp_path/'dataset.json',dict(coverage=[dict(behavior='kickflip',included=True),
        dict(behavior='heelflip',included=False),dict(included=True)]))
    for i,(provenance,behavior,landed,error) in enumerate([
            ('raw','kickflip',True,None),('assisted','heelflip',True,None),
            ('downstream_control','kickflip',True,None),('raw','heelflip',False,'bad path')]):
        out=tmp_path/f'attempt-{i}';out.mkdir()
        write_json(out/'planned.json',dict(provenance=provenance))
        write_json(out/'execution.json',dict(error=error,status='rejected_prediction' if error else 'executed'))
        write_json(out/'calibration.json',dict(accepted=True))
        write_json(out/'outcome.json',dict(behavior=behavior,outcome='landed' if landed else 'failed'))
    report=summarize(tmp_path/'dataset.json',tmp_path)
    assert all(not bucket['multi_trick_milestone'] for bucket in report['results'].values())
    assert report['results']['raw']['counts']['rejected_prediction']==1
    assert report['results']['raw']['behaviors']['heelflip']=={}
    assert report['coverage']['heelflip']['excluded']==1
    assert report['coverage']['unlabelled']['included']==1
