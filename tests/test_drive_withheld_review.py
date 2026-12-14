"""The proposed withheld-only list is conservative and has no apply capability."""
import pytest

from test_drive_archive import dump, recording
from test_drive_retention import closed
import drive_withheld_review as withheld
from drive_withheld_review import retention, archive, queue


def decision(**changes):
    return dict(dict(inactive_synthetic=True, human=False, audit=False, protected=False, active=False,
                     overlength=False, uncertain=False), **changes)


@pytest.fixture
def propose(closed, monkeypatch):
    directory, review_path, home, store = closed
    monkeypatch.setenv("HOME", str(home))
    pins = {k:v for k,v in retention.read(review_path).items() if k in
            ("tranche", "manifest_sha256", "ledger_sha256", "bundle_digest", "bundle_index_sha256")}
    def run(decisions):
        with queue.queue_lock(directory):
            return withheld.draft(directory, pins, decisions, guard=store.guard)
    return run


def test_draft_is_inert_and_full_round_trip_preserves_originals(closed, propose):
    directory, review, home, store = closed
    root = home / "trueskate-evidence"
    before = {p:archive.signature(p) for p in root.rglob("*") if p.is_file()}
    draft = propose({"late":decision(), "fault":decision()})
    assert draft["protected_ids"] == ["take"] and draft["inactive_compact_ids"] == []
    assert not draft["dependencies_cleared"]
    dump(review, draft)
    with pytest.raises(ValueError, match="clearance"):
        retention.prove(*closed)
    dump(review, dict(draft, dependencies_cleared=True))
    proof = retention.prove(*closed)
    assert proof["restore"]["supplemental"]["verified"] and "compact" not in proof["restore"]
    second = home/"independent"
    second.mkdir()
    retention.restore_proof(store, proof["archive"], proof["index_sha256"], second)
    for row in draft["withheld_evidence"].values():
        for name, sha in row["files"].items():
            assert archive.digest(archive.member(second, name)) == sha
    assert all(archive.signature(p)==sig for p, sig in before.items())
    assert not list(directory.rglob("eviction-plan.json"))


@pytest.mark.parametrize("flag", ["human","active","audit","protected","overlength","uncertain","inactive_synthetic"])
def test_uncleared_ids_block_the_whole_list(propose, flag):
    with pytest.raises(ValueError):
        propose({"late":decision(), "fault":decision(**{flag:flag!="inactive_synthetic"})})


@pytest.mark.parametrize("damage", ["unknown","admitted","missing","missing-approval","clock","length",
                                    "receipt","linked","status","overlap","review-change"])
def test_no_partial_publication_on_evidence_failure(closed, propose, damage):
    directory, review, home, store = closed
    captures = next((home / "trueskate-evidence").glob("*/captures"))
    late = captures/"late"
    targets = {"late": decision()}
    if damage in ("unknown","admitted"):
        targets["take" if damage=="admitted" else "other"] = decision()
    elif damage=="missing-approval":
        del targets["late"]["audit"]
    elif damage=="missing":
        (late/"cleanup.json").unlink()
    elif damage=="clock":
        dump(late/"native_pts.json",[1,2])
    elif damage=="length":
        path = late/"native-clock.json"
        ticks = list(range(7301))
        dump(path, dict(retention.read(path), pts=ticks))
        dump(late/"native_pts.json",[t/60 for t in ticks])
    elif damage=="receipt":
        dump(late/"receipts.json",{"modified":True})
    elif damage=="linked":
        (late/"other.mp4").hardlink_to(late/"native.mp4")
    elif damage=="status":
        dump(late/"clock-evidence.json",dict(status="passed"))
    elif damage=="overlap":
        dump(late/"labels.json",{})
    with pytest.raises((ValueError, FileNotFoundError)):
        draft = propose(targets)
        if damage == "review-change":
            dump(review, dict(draft, dependencies_cleared=True))
            dump(late/"cleanup.json",dict(remaining_uuids=[],changed=True))
            retention.prove(*closed)
    assert not any("/retention/" in name for name in store.files)
    assert not list(directory.rglob("restore-proof.json"))
