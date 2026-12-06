import importlib.util
from pathlib import Path
import pytest


def module():
    path=Path(__file__).resolve().parents[2]/'scripts/policy/train_scene_modal.py'
    spec=importlib.util.spec_from_file_location('scene_cloud',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def test_aggregate_cloud_budget_and_no_implicit_retries(tmp_path):
    cloud=module()
    for i in range(6):cloud.reserve(tmp_path,str(i),3600)
    with pytest.raises(ValueError,match=r'US\$10'):cloud.reserve(tmp_path,'seventh',3600)
    with pytest.raises(ValueError,match='already reserved'):cloud.reserve(tmp_path,'0',60)
    with pytest.raises(ValueError,match='hard cap'):cloud.reserve(tmp_path,'long',3601)


def test_refinement_allows_only_two_reserved_jobs(tmp_path):
    cloud=module()
    cloud.reserve(tmp_path,'scaled',600,max_runs=2)
    cloud.reserve(tmp_path,'slower-continuous',600,max_runs=2)
    with pytest.raises(ValueError,match='allowance'):cloud.reserve(tmp_path,'third',60,max_runs=2)
