"""Tests for the public-safety check. Sample identifiers are assembled at runtime so this
file never contains a literal identifier for the check to flag."""
import importlib.util
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("public_safety", Path(__file__).parents[1] / "scripts/ops/check_public_safety.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

UDID = "00008020" + "-" + "001A2B3C4D5E6F70"
TAILSCALE_IP = ".".join(["100", "101", "2", "3"])
PERSONAL_EMAIL = "someone" + "@" + "outlook.com"
LAN_IP = ".".join(["192", "168", "1", "23"])
PUBLIC_IP = ".".join(["8", "8", "4", "4"])
TEAM_ID = "ABCDE" + "12345"


@pytest.mark.parametrize("text, problem", [
    (f"udid = {UDID}", "UDID"),
    (f"udid = {UDID.lower()}", "UDID"),
    (f"ssh rig@{TAILSCALE_IP}", "Tailscale"),
    (f"contact {PERSONAL_EMAIL}", "email"),
    (f"ssh rig@{LAN_IP}", "IP address"),
    (f"url = 'http://{LAN_IP}:8100/status'", "IP address"),
    (f'"ip": "{LAN_IP}"', "IP address"),
    (f"resolver {PUBLIC_IP}", "IP address"),
    (f"DEVELOPMENT_TEAM = {TEAM_ID}", "Team ID"),
    (f'"TeamIdentifier": ["{TEAM_ID}"]', "Team ID"),
    (f"WDA_HOST={LAN_IP}", "IP address"),
    (f"--host={LAN_IP}", "IP address"),
    (f"ip={LAN_IP}", "IP address"),
    (f"<key>com.apple.developer.team-identifier</key><string>{TEAM_ID}</string>", "Team ID"),
    (f"<string>{TEAM_ID}.com.facebook.WebDriverAgentRunner</string>", "Team ID"),
    (f"UDID={UDID}  # public-safety: allow", "UDID"),  # the marker never silences a UDID
    (f"contact {PERSONAL_EMAIL}  # public-safety: allow", "email"),
])
def test_identifiers_are_flagged(text, problem):
    assert any(problem in item for item in check.line_problems("a.md", text))


@pytest.mark.parametrize("text", [
    "Co-Authored-By: Claude <noreply" + "@anthropic.com>",
    "author 123+someone" + "@users.noreply.github.com",
    "git" + "@github.com:owner/repo.git",
    "ssh training-server@training-server",
    "commit " + "a" * 40,
    "example user" + "@example.com",
    "git config user.email t" + "@example.invalid",
    "opencv-python-headless==" + ".".join(["4", "10", "0", "84"]),
    "nvidia-curand>=" + ".".join(["10", "4", "0", "35"]),
    "pkg ~= " + ".".join(["1", "2", "3", "4"]),
    "bundle com.facebook.WebDriverAgentRunner.xctrunner",
    "serve on " + ".".join(["127", "0", "0", "1"]) + ":8400 or " + ".".join(["0", "0", "0", "0"]),
    "private range " + ".".join(["10", "0", "0", "0"]) + "/8",
    "docs use " + ".".join(["192", "0", "2", "10"]),
    "version " + ".".join(["1", "2", "3", "4", "5"]),
    f"pinned {'.'.join(['4', '13', '0', '92'])}  # public-safety: allow",
    "team_id = os.environ['TEAM_ID']",
])
def test_ordinary_text_passes(text):
    assert check.line_problems("a.md", text) == []


def test_address_outside_tailscale_range_is_a_plain_ip():
    assert check.line_problems("a.md", "address " + ".".join(["100", "0", "0", "1"])) == ["a.md: adds an IP address"]


def test_size_and_json_limits():
    assert check.file_problems("a.png", 500 * 1024, None) == []
    assert "500 KB" in check.file_problems("a.png", 500 * 1024 + 1, None)[0]
    assert check.file_problems("a.json", 10, 2000) == []
    assert "2,000-line" in check.file_problems("a.json", 10, 2001)[0]


def test_problems_reads_only_the_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = lambda *args: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t" + "@example.com", *args],
                                       check=True, capture_output=True)
    run("init", "-q")
    (tmp_path / "old.json").write_text("[\n" * 3000)  # pre-existing bulk is not re-flagged
    run("add", "-A"); run("commit", "-q", "-m", "base")
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (tmp_path / "clean.md").write_text("training-server only\n")
    run("add", "-A"); run("commit", "-q", "-m", "clean")
    assert check.problems(base) == []
    (tmp_path / "big.json").write_text("{}\n" * 2001)
    (tmp_path / "note.md").write_text(f"ask {PERSONAL_EMAIL}\n")
    run("add", "-A"); run("commit", "-q", "-m", "bad")
    found = check.problems(base)
    assert any("big.json" in item and "2,000-line" in item for item in found)
    assert any("note.md" in item and "email" in item for item in found)


def _repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    def run(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t" + "@example.com", *args],
                              check=True, capture_output=True, text=True).stdout.strip()
    run("init", "-q")
    (tmp_path / "base.md").write_text("start\n")
    run("add", "-A"); run("commit", "-q", "-m", "base")
    return run


def test_each_commit_catches_an_identifier_a_later_commit_removes(tmp_path, monkeypatch):
    run = _repo(tmp_path, monkeypatch)
    base = run("rev-parse", "HEAD")
    (tmp_path / "rig.sh").write_text(f"UDID={UDID}\n")
    run("add", "-A"); run("commit", "-q", "-m", "wip: hard-code")
    leaked = run("rev-parse", "HEAD")
    (tmp_path / "rig.sh").write_text("UDID=$IPHONE_XR_UDID\n")
    run("add", "-A"); run("commit", "-q", "-m", "wip: read .env")
    assert check.problems(base) == []  # the net change is clean...
    found = check.each_commit_problems(check.range_commits(base))
    assert found == [f"{leaked[:8]} rig.sh: adds a phone UDID"]  # ...but the first commit is public too


def test_renamed_and_non_ascii_files_are_checked(tmp_path, monkeypatch):
    run = _repo(tmp_path, monkeypatch)
    (tmp_path / "small.json").write_text("[\n" * 1990)
    run("add", "-A"); run("commit", "-q", "-m", "small")
    base = run("rev-parse", "HEAD")
    run("mv", "small.json", "results.json")
    (tmp_path / "results.json").write_text("[\n" * 2010)  # still similar enough to count as a rename
    (tmp_path / "café.md").write_text(f"contact {PERSONAL_EMAIL}\n")
    run("add", "-A"); run("commit", "-q", "-m", "grow and add")
    found = check.problems(base)
    assert any("results.json" in item and "2,000-line" in item for item in found)
    assert any("café.md" in item and "email" in item for item in found)
    assert check.each_commit_problems(check.range_commits(base)) != []


def test_pre_push_checks_only_commits_the_remote_lacks(tmp_path, monkeypatch):
    run = _repo(tmp_path, monkeypatch)
    (tmp_path / "old.md").write_text(f"ssh rig@{TAILSCALE_IP}\n")  # already public on the remote
    run("add", "-A"); run("commit", "-q", "-m", "old leak")
    run("update-ref", "refs/remotes/origin/main", "HEAD")
    (tmp_path / "new.md").write_text(f"team id: {TEAM_ID}\n")
    run("add", "-A"); run("commit", "-q", "-m", "new")
    head = run("rev-parse", "HEAD")
    zero = "0" * 40
    commits = check.pre_push_commits("origin", f"refs/heads/topic {head} refs/heads/topic {zero}\n")
    assert commits == [head]
    assert check.each_commit_problems(commits) == [f"{head[:8]} new.md: adds an Apple Team ID"]
    assert check.pre_push_commits("origin", f"(delete) {zero} refs/heads/topic {head}\n") == []


def test_plist_team_id_on_the_line_after_its_key(tmp_path, monkeypatch):
    run = _repo(tmp_path, monkeypatch)
    base = run("rev-parse", "HEAD")
    (tmp_path / "Export.plist").write_text(f"<key>teamID</key>\n<string>{TEAM_ID}</string>\n"
                                           "<key>method</key>\n<string>" + "ABCDE" + "FGHIJ</string>\n")
    run("add", "-A"); run("commit", "-q", "-m", "plist")
    assert check.problems(base) == ["Export.plist: adds an Apple Team ID"]


def test_merge_conflict_resolution_is_checked(tmp_path, monkeypatch):
    run = _repo(tmp_path, monkeypatch)
    main = run("rev-parse", "--abbrev-ref", "HEAD")
    run("checkout", "-q", "-b", "topic")
    (tmp_path / "base.md").write_text("topic side\n")
    run("commit", "-qam", "topic")
    run("checkout", "-q", main)
    (tmp_path / "base.md").write_text("main side\n")
    run("commit", "-qam", "main")
    base = run("rev-parse", "HEAD")
    run("checkout", "-q", "topic")
    subprocess.run(["git", "merge", "-q", main], capture_output=True)  # conflicts
    (tmp_path / "base.md").write_text(f"resolved: ssh rig@{LAN_IP}\n")
    run("commit", "-qam", "merge main")
    merge = run("rev-parse", "HEAD")
    found = check.each_commit_problems(check.range_commits(base))
    assert found == [f"{merge[:8]} base.md: adds an IP address"]


def test_pre_push_to_a_remote_without_tracking_refs(tmp_path, monkeypatch):
    run = _repo(tmp_path, monkeypatch)
    (tmp_path / "old.md").write_text(f"ssh rig@{TAILSCALE_IP}\n")  # already public on origin
    run("add", "-A"); run("commit", "-q", "-m", "old leak")
    run("update-ref", "refs/remotes/origin/main", "HEAD")
    (tmp_path / "new.md").write_text("clean\n")
    run("add", "-A"); run("commit", "-q", "-m", "new")
    head = run("rev-parse", "HEAD")
    zero = "0" * 40
    url = "https://example.com/backup.git"  # a URL push names no remote-tracking refs
    assert check.pre_push_commits(url, f"refs/heads/topic {head} refs/heads/topic {zero}\n") == [head]
    # The remote's reported tip is excluded too.
    assert check.pre_push_commits("backup", f"refs/heads/topic {head} refs/heads/topic {head}\n") == []
