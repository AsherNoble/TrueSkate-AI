import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import campaign_plan_preflight_cache as cache
from collect_timed_pico_capture import save
import run_timed_pico_campaign as campaign
from trueskate_ai.collection.skateboards import PARKS


def test_exact_plan_preflight_cache_hashes_source_bytes_and_code(tmp_path,monkeypatch):
    path=tmp_path/'plan.json';save(path,dict(split='train',seed=1,sequences=[]))
    manifest=tmp_path/'manifest.json';save(manifest,dict(schema='pico-timed-capture-campaign-v1',
        quotas=[dict(park=PARKS[0],skateboard=0,clips=20)],
        recordings=[dict(id='r0',plan=str(path),park=PARKS[0],skateboard=0,park_reference='park.png')]))
    monkeypatch.setenv(cache.ENV,str(tmp_path/'cache'))
    monkeypatch.setattr(cache,'code_identity',lambda:'first-code')
    called=[]
    def validate(plan):
        called.append(plan['seed'])
        if plan['seed']<0:raise ValueError('invalid new plan')
    monkeypatch.setattr(campaign,'verify_plan',validate)
    assert campaign.read_campaign(manifest)==campaign.read_campaign(manifest)
    assert called==[1]
    save(path,dict(split='train',seed=2,sequences=[]))
    campaign.read_campaign(manifest);assert called==[1,2]
    monkeypatch.setattr(cache,'code_identity',lambda:'second-code')
    campaign.read_campaign(manifest);assert called==[1,2,2]
    save(path,dict(split='train',seed=-1,sequences=[]))
    with pytest.raises(ValueError,match='invalid new plan'):campaign.read_campaign(manifest)
    with pytest.raises(ValueError,match='invalid new plan'):campaign.read_campaign(manifest)
    assert called[-2:]==[-1,-1]
