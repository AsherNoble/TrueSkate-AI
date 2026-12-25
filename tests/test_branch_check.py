import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("branch_check", ROOT / "scripts/ops/branch_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A clone with a GitHub stand-in, plus helpers to commit and add worktrees."""
    remote, clone = tmp_path / "remote.git", tmp_path / "clone"

    def git(*args, cwd=clone):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=cwd,
                              check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    git("clone", "-q", str(remote), str(clone), cwd=tmp_path)

    def commit(name, text, cwd=clone):
        (Path(cwd) / name).write_text(text)
        git("add", "-A", cwd=cwd)
        git("commit", "-qm", f"add {name}", cwd=cwd)
        return git("rev-parse", "HEAD", cwd=cwd)

    def branch(name, base="origin/main"):
        path = tmp_path / "trees" / name
        git("worktree", "add", "-q", "--no-track", "-b", name, str(path), base)
        return path

    git("checkout", "-qB", "main")
    commit(".gitignore", "secret.env\n__pycache__/\n")
    git("push", "-q", "-u", "origin", "main")
    monkeypatch.chdir(clone)
    monkeypatch.setattr(check, "paths_in_use", lambda paths: set())
    git_tools = type("Repo", (), dict(git=staticmethod(git), commit=staticmethod(commit), branch=staticmethod(branch)))
    return git_tools


def merge_squashed(repo, name):
    repo.git("merge", "-q", "--squash", name)
    repo.git("commit", "-qm", f"squashed {name}")
    repo.git("push", "-q", "origin", "main")


def names(prefix):
    return subprocess.run(["git", "for-each-ref", "--format=%(refname)", prefix], capture_output=True, text=True).stdout


def test_a_squash_merged_branch_is_cleared_everywhere(repo):
    path = repo.branch("done")
    repo.commit("a.txt", "a", path)
    repo.git("push", "-q", "origin", "done")
    merge_squashed(repo, "done")
    assert "removed" in check.finish("done", [])
    assert not path.exists() and "done" not in names("refs/")
    assert "done" not in repo.git("ls-remote", "origin")


def test_unmerged_work_is_never_deleted(repo):
    path = repo.branch("open")
    repo.commit("a.txt", "a", path)
    repo.git("push", "-q", "origin", "open")
    with pytest.raises(RuntimeError, match="not in main"):
        check.finish("open", [])
    # Merged, then one more commit on the branch: the merged PR no longer covers it.
    old = repo.git("rev-parse", "open")
    repo.commit("b.txt", "b", path)
    with pytest.raises(RuntimeError, match="not in main"):
        check.finish("open", [dict(state="MERGED", headRefOid=old, headRefName="open")])
    assert path.exists() and "refs/heads/open" in names("refs/heads")


def test_newer_work_on_github_only_is_never_deleted(repo):
    path = repo.branch("ahead")
    first = repo.commit("a.txt", "a", path)
    repo.commit("b.txt", "b", path)
    repo.git("push", "-q", "origin", "ahead")
    repo.git("reset", "-q", "--hard", first, cwd=path)
    merge_squashed(repo, "ahead")
    with pytest.raises(RuntimeError, match="origin/ahead holds work"):
        check.finish("ahead", [])
    assert "ahead" in repo.git("ls-remote", "origin")


def test_a_merged_pr_counts_even_after_main_changed_the_same_lines(repo):
    path = repo.branch("changed")
    tip = repo.commit("a.txt", "a", path)
    merge_squashed(repo, "changed")
    repo.commit("a.txt", "rewritten")
    repo.git("push", "-q", "origin", "main")
    with pytest.raises(RuntimeError, match="not in main"):
        check.finish("changed", None)
    check.finish("changed", [dict(state="MERGED", headRefOid=tip, headRefName="changed")])


@pytest.mark.parametrize("file, reason", [("new.txt", "unsaved"), ("secret.env", "ignored")])
def test_files_git_would_lose_keep_the_worktree(repo, file, reason):
    path = repo.branch("messy")
    (path / file).write_text("x")
    with pytest.raises(RuntimeError, match=reason):
        check.finish("messy", [])
    assert (path / file).exists()


def test_caches_do_not_keep_the_worktree(repo):
    path = repo.branch("cached")
    (path / "__pycache__").mkdir()
    (path / "__pycache__" / "a.pyc").write_text("x")
    check.finish("cached", [])
    assert not path.exists()


def test_a_worktree_in_use_locked_or_uncheckable_is_kept(repo, monkeypatch):
    path = repo.branch("busy")
    monkeypatch.setattr(check, "paths_in_use", lambda paths: {str(path.resolve())})
    with pytest.raises(RuntimeError, match="in use"):
        check.finish("busy", [])
    monkeypatch.setattr(check, "paths_in_use", lambda paths: None)
    with pytest.raises(RuntimeError, match="could not check"):
        check.finish("busy", [])
    repo.git("worktree", "lock", str(path))
    with pytest.raises(RuntimeError, match="locked"):
        check.finish("busy", [])
    assert path.exists()


def test_main_and_kept_branches_are_never_deleted(repo):
    repo.git("branch", "preserve/old")
    for name in ("main", "preserve/old"):
        with pytest.raises(RuntimeError, match="never deleted"):
            check.finish(name, [])


def test_the_list_groups_stacked_branches_and_flags_what_is_at_risk(repo):
    lower = repo.branch("lower")
    repo.commit("a.txt", "a", lower)
    repo.git("push", "-q", "origin", "lower")
    upper = repo.branch("upper", "lower")
    repo.commit("b.txt", "b", upper)
    (upper / "c.txt").write_text("c")
    repo.branch("empty")
    repo.git("branch", "preserve/old", "upper")
    pr = dict(number=7, title="Upper work", state="OPEN", isDraft=True, headRefName="upper", headRefOid="x")
    text = check.report(check.survey([pr]), [], set(), True, False)
    assert "1 branch(es) not in main" in text
    assert "- upper: Upper work" in text and "draft PR #7" in text
    assert "1 commit(s) NOT PUSHED; 1 UNSAVED file(s)" in text
    assert "already contains: lower" in text
    assert "clear with --finish: empty" in text and "preserve/old" not in text


def test_an_unchanged_copy_of_a_local_file_does_not_keep_the_worktree(repo):
    path = repo.branch("copied")
    Path("secret.env").write_text("x")
    (path / "secret.env").write_text("edited")
    with pytest.raises(RuntimeError, match="ignored"):
        check.finish("copied", [])
    (path / "secret.env").write_text("x")
    check.finish("copied", [])
    assert not path.exists() and Path("secret.env").exists()


def test_a_new_worktree_gets_local_files_and_the_list_but_a_checkout_does_not(repo, tmp_path):
    (hooks := tmp_path / "hooks").mkdir()
    shutil.copy(ROOT / ".githooks/post-checkout", hooks)
    Path("scripts/ops").mkdir(parents=True)
    Path("scripts/ops/branch_check.py").write_text("import subprocess\nprint('LIST', "
        "subprocess.check_output(['git', '-C', '../../clone', 'branch', '--show-current'], text=True))\n")
    repo.commit(".worktreeinclude", "# local files\nsecret.env\n../outside.env\n")
    Path("secret.env").write_text("x")
    (tmp_path / "outside.env").write_text("x")
    made = subprocess.run(["git", "-c", f"core.hooksPath={hooks}", "worktree", "add", "-b", "new", "../trees/new"],
                          capture_output=True, text=True, check=True)
    assert "LIST main" in made.stderr  # the hook's git commands reach other worktrees correctly
    assert (tmp_path / "trees/new/secret.env").read_text() == "x"
    assert not (tmp_path / "trees/outside.env").exists()
    again = subprocess.run(["git", "-c", f"core.hooksPath={hooks}", "checkout", "-b", "other"],
                           capture_output=True, text=True, check=True)
    assert "LIST" not in again.stderr


def test_a_branch_github_already_deleted_is_still_cleared_here(repo, tmp_path):
    path = repo.branch("gone")
    repo.commit("a.txt", "a", path)
    repo.git("push", "-q", "origin", "gone")
    merge_squashed(repo, "gone")
    repo.git("update-ref", "-d", "refs/heads/gone", cwd=tmp_path / "remote.git")
    check.finish("gone", [])
    assert not path.exists() and "gone" not in names("refs/")


def test_a_push_made_after_the_check_is_not_deleted(repo, tmp_path):
    path = repo.branch("raced")
    repo.commit("a.txt", "a", path)
    repo.git("push", "-q", "origin", "raced")
    merge_squashed(repo, "raced")
    seen = repo.git("rev-parse", "origin/raced")
    newer = repo.commit("b.txt", "b", path)
    repo.git("push", "-q", "origin", "raced")
    repo.git("update-ref", "refs/remotes/origin/raced", seen)
    repo.git("reset", "-q", "--hard", seen, cwd=path)
    with pytest.raises(RuntimeError, match="changed on GitHub"):
        check.finish("raced", [])
    assert newer in repo.git("ls-remote", "origin") and path.exists()
