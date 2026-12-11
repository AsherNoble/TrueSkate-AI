from contextlib import contextmanager
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/ops"))
import finalize_saved_batch as batch
from collect_timed_pico_capture import file_hash, load, save


def test_fresh_connection_only_finalizes_named_stopped_movie(tmp_path,monkeypatch):
    capture=tmp_path/"captures"
    capture.mkdir()
    for rid in ("done","saved"):
        (capture/rid).mkdir()
    lease=tmp_path/"lease"
    lease.write_text("collector")
    monkeypatch.setattr(batch,"LEASE",lease)
    manifest=tmp_path/"manifest.json"
    save(manifest,{"recordings":[{"id":rid} for rid in ("done","saved")]})
    save(capture/"campaign.json",{"manifest_sha256":file_hash(manifest),"recordings":dict.fromkeys(("done","saved"),batch.PENDING),
                                  "pending_exports":[{"id":"done"},{"id":"saved"}]})
    save(capture/"done/capture.json",{"status":"captured"})
    save(capture/"saved/raw-acquisition.json",{"rig_owner":"collector"})
    cfg=tmp_path/"cfg.json"
    save(cfg,{"rig_owner":"collector","rsd":["expired","1"],"phone_ip":"phone","tunnel_python":"pmd"})
    base=tmp_path/"command.json"
    save(base,["--manifest",str(manifest),"--out",str(capture),"--","--rig-owner","collector",
               "--phone-ip","phone","--tunnel-python","pmd","--runner","runner"])
    observed=[]
    @contextmanager
    def connect(args,out):
        assert args.rsd is None and args.runner=="runner"
        yield "fresh",2
    monkeypatch.setattr(batch,"connection",connect)
    monkeypatch.setattr(batch,"finalize",lambda folder,config:observed.append((folder.name,config["rsd"])))
    monkeypatch.setattr(batch,"verify_deferred_finalization",lambda folder:observed.append(folder.name))
    batch.finish_saved(capture,manifest,cfg,base,"collector",tmp_path/"fresh")
    assert observed==[("saved",["fresh","2"]),"saved"]
    state=load(capture/"campaign.json")
    state["recordings"]["saved"]="admitted"
    save(capture/"campaign.json",state)
    with pytest.raises(ValueError,match="pending"):
        batch.finish_saved(capture,manifest,cfg,base,"collector",tmp_path/"never")
    lease.write_text("another")
    with pytest.raises(ValueError,match="lease"):
        batch.finish_saved(capture,manifest,cfg,base,"collector",tmp_path/"never")
    assert not (tmp_path/"never").exists()
