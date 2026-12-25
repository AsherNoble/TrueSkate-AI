"""List unfinished work at the start of a session, and clear up a merged branch.

    python3 scripts/ops/branch_check.py            # list unfinished work (changes nothing)
    python3 scripts/ops/branch_check.py --all      # the same, without shortening the list
    python3 scripts/ops/branch_check.py --finish BRANCH   # after its PR has merged

``--finish`` deletes the branch, its copy on GitHub and its worktree, and refuses
unless all of it is already in main: an ancestor of main, the exact commit a merged
PR ended on, or a branch whose merge into main would change nothing. It also refuses
when the worktree holds unsaved or ignored files, is locked, or is in use.

Agents run the list at the start of a session (AGENTS.md, "Sessions and worktrees"),
and .githooks/post-checkout prints it whenever a new worktree is made.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAIN = "origin/main"
EXEMPT = ("preserve/", "archive/")
WEEK_DAYS = 7
SHOWN = 12
# Ignored files that can be made again, so deleting them with a worktree loses nothing.
REMAKEABLE = {"__pycache__", ".pytest_cache", ".DS_Store", ".ruff_cache", ".mypy_cache"}


def run(*args: str, cwd: str | Path | None = None, timeout: float = 30) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"}
    try:
        return subprocess.run(args, cwd=cwd, env=env, text=True, errors="replace",
                              capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return subprocess.CompletedProcess(args, 1, "", str(error))


def git(*args: str, cwd: str | Path | None = None) -> str:
    result = run("git", *args, cwd=cwd)
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout.strip()


def pull_requests() -> list[dict] | None:
    """Every PR, newest first, or None when GitHub cannot be reached."""
    result = run("gh", "pr", "list", "--state", "all", "--limit", "300", "--json",
                 "number,title,state,isDraft,headRefName,headRefOid", timeout=8)
    try:
        return json.loads(result.stdout) if result.returncode == 0 else None
    except ValueError:
        return None


def worktrees() -> list[dict]:
    rows = []
    for block in git("worktree", "list", "--porcelain").split("\n\n"):
        fields = dict((line.split(" ", 1) + [""])[:2] for line in block.splitlines())
        if "worktree" in fields:
            rows.append(dict(path=fields["worktree"], locked="locked" in fields, main=not rows,
                             branch=fields.get("branch", "").removeprefix("refs/heads/") or None))
    return rows


def _ancestors() -> set[int]:
    parents = {}
    for line in run("ps", "-Ao", "pid=,ppid=").stdout.splitlines():
        pid, parent = map(int, line.split())
        parents[pid] = parent
    seen, pid = set(), os.getpid()
    while pid and pid not in seen:
        seen.add(pid)
        pid = parents.get(pid, 0)
    return seen


def paths_in_use(paths: list[str]) -> set[str] | None:
    """Worktrees where another program is running, or None when that cannot be checked."""
    result = run("lsof", "-w", "-n", "-P", "-d", "cwd", "-Fpn", timeout=10)
    if not result.stdout:
        return None
    own, pid, used = _ancestors(), 0, set()
    for line in result.stdout.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("n") and pid not in own:
            # The main checkout contains the other worktrees, so the longest match wins.
            inside = [p for p in paths if line[1:] == p or line[1:].startswith(p + "/")]
            if inside:
                used.add(max(inside, key=len))
    return used


def in_main(ref: str, prs: list[dict] | None) -> bool:
    tip = git("rev-parse", ref)
    if run("git", "merge-base", "--is-ancestor", tip, MAIN).returncode == 0:
        return True
    if any(pr["state"] == "MERGED" and pr["headRefOid"] == tip for pr in prs or []):
        return True
    merged = run("git", "merge-tree", "--write-tree", MAIN, tip)
    return merged.returncode == 0 and merged.stdout.split()[0] == git("rev-parse", f"{MAIN}^{{tree}}")


def _describe(name: str, ref: str, tree: dict | None, prs: list[dict] | None) -> dict:
    # Author dates survive a rebase, so they show how long the work has been waiting.
    dates = [int(x) for x in git("log", "--format=%at", f"{MAIN}..{ref}").split()]
    dirty = len(git("status", "--porcelain", cwd=tree["path"]).splitlines()) if tree else 0
    unpushed = int(git("rev-list", "--count", ref, "--not", "--remotes=origin"))  # on no GitHub branch at all
    return dict(name=name, ref=ref, tree=tree, commits=len(dates), dirty=dirty, unpushed=unpushed,
                last=max(dates, default=0), first=min(dates, default=0), subject=git("log", "-1", "--format=%s", ref),
                pr=next((p for p in prs or [] if p["headRefName"] == name and p["state"] == "OPEN"), None),
                done=in_main(ref, prs))


def survey(prs: list[dict] | None) -> list[dict]:
    """Every branch that is not main or kept on purpose, most recent work first."""
    trees = {t["branch"]: t for t in worktrees() if t["branch"] and Path(t["path"]).is_dir()}
    refs = {}
    for ref in git("for-each-ref", "--format=%(refname)", "refs/remotes/origin", "refs/heads").splitlines():
        name = ref.removeprefix("refs/heads/").removeprefix("refs/remotes/origin/")
        if name not in ("main", "HEAD") and not name.startswith(EXEMPT):
            refs[name] = ref  # local branches come second and win
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda item: _describe(*item, trees.get(item[0]), prs), refs.items()))
    rows.sort(key=lambda r: (-r["last"], r["name"]))
    for row in rows:
        row["inside"] = None
    for row in rows:
        if row["done"]:
            continue
        held = git("for-each-ref", "--format=%(refname)", f"--merged={row['ref']}",
                   "refs/remotes/origin", "refs/heads").split()
        for other in rows:
            if other is not row and not other["done"] and not other["inside"] and other["ref"] in held:
                if row["inside"] != other["name"]:
                    other["inside"] = row["name"]
    return rows


def _age(then: float) -> str:
    days = int((time.time() - then) // 86400)
    return "today" if days < 1 else "1 day ago" if days == 1 else f"{days} days ago"


def report(rows: list[dict], loose: list[tuple[str, int]], used: set[str], github: bool, everything: bool) -> str:
    open_rows = [r for r in rows if not r["done"] and not r["inside"]]
    out = [f"Unfinished work: {len(open_rows)} branch(es) not in main, most recent first.",
           "Before changing files, compare the user's request with this list (AGENTS.md, 'Sessions and worktrees')."]
    if not github:
        out.append("GitHub could not be reached, so pull requests are missing below.")
    for row in open_rows if everything else open_rows[:SHOWN]:
        facts = [f"last commit {_age(row['last'])}", f"{row['commits']} commit(s)"]
        if row["pr"]:
            facts.append(f"{'draft ' if row['pr']['isDraft'] else ''}PR #{row['pr']['number']}")
        if row["unpushed"]:
            facts.append(f"{row['unpushed']} commit(s) NOT PUSHED")
        if row["dirty"]:
            facts.append(f"{row['dirty']} UNSAVED file(s)")
        if row["first"] and time.time() - row["first"] > WEEK_DAYS * 86400:
            facts.append("OVER A WEEK OLD")
        if row["tree"] and row["tree"]["path"] in used:
            facts.append("in use by another program")
        out.append(f"- {row['name']}: {row['pr']['title'] if row['pr'] else row['subject']}")
        out.append(f"    {'; '.join(facts)}")
        out.append(f"    worktree: {row['tree']['path'] if row['tree'] else 'none'}")
        inner = [r["name"] for r in rows if r["inside"] == row["name"]]
        if inner:
            out.append(f"    already contains: {', '.join(inner)}")
    if len(open_rows) > SHOWN and not everything:
        out.append(f"...and {len(open_rows) - SHOWN} older one(s); see them with --all.")
    # A branch someone has just started also has nothing outside main, so leave out any in use.
    here = str(Path.cwd())
    done = [r["name"] + (f" ({r['dirty']} UNSAVED file(s) in {r['tree']['path']})" if r["dirty"] else "")
            for r in rows if r["done"]
            and not (r["tree"] and (r["tree"]["path"] in used or f"{here}/".startswith(r["tree"]["path"] + "/")))]
    if done:
        out.append(f"Nothing outside main (merged or empty), clear with --finish: {', '.join(done)}")
    for path, count in loose:
        out.append(f"Worktree on no branch with {count} unsaved file(s): {path}")
    return "\n".join(out)


def precious_ignored(path: str) -> list[str]:
    rows = git("status", "--porcelain", "--ignored", cwd=path).splitlines()
    names = [row[3:].strip('"').rstrip("/") for row in rows if row.startswith("!!")]
    main = Path(worktrees()[0]["path"])
    def copied(name):  # .githooks/post-checkout copies some of these in from the main checkout
        mine, original = Path(path, name), main / name
        return mine.is_file() and original.is_file() and filecmp.cmp(mine, original, shallow=False)
    return [n for n in names if not (set(Path(n).parts) & REMAKEABLE)
            and not n.endswith((".pyc", ".egg-info")) and not copied(n)]


def finish(name: str, prs: list[dict] | None) -> str:
    """Delete a merged branch everywhere, or raise with the reason it was kept."""
    if name == "main" or name.startswith(EXEMPT):
        raise RuntimeError(f"{name} is never deleted")
    local, remote = f"refs/heads/{name}", f"refs/remotes/origin/{name}"
    found = [r for r in (local, remote) if run("git", "show-ref", "--verify", "--quiet", r).returncode == 0]
    if not found:
        raise RuntimeError(f"no branch called {name}")
    tips = {ref: git("rev-parse", ref) for ref in found}
    # GitHub may have deleted its copy at the merge, or received a push since the last fetch.
    on_github = git("ls-remote", "origin", f"refs/heads/{name}").split()
    if on_github and on_github[0] != tips.get(remote):
        raise RuntimeError(f"{name} has changed on GitHub since it was last fetched")
    for ref, tip in tips.items():
        if not in_main(tip, prs):
            raise RuntimeError(f"{ref} holds work that is not in main"
                               + ("" if prs is not None else " (GitHub could not be reached to check its PR)"))
    if any(pr["state"] == "OPEN" and pr["headRefName"] == name for pr in prs or []):
        raise RuntimeError(f"{name} still has an open PR")
    tree = next((t for t in worktrees() if t["branch"] == name), None)
    if tree:
        path = tree["path"]
        if tree["main"]:
            raise RuntimeError("it is checked out in the user's main checkout")
        if tree["locked"]:
            raise RuntimeError(f"its worktree is locked: {path}")
        if git("status", "--porcelain", cwd=path):
            raise RuntimeError(f"its worktree has unsaved files: {path}")
        kept = precious_ignored(path)
        if kept:
            raise RuntimeError(f"its worktree has ignored files that git would delete: {', '.join(kept[:8])} in {path}")
        used = paths_in_use([t["path"] for t in worktrees()])
        if used is None:
            raise RuntimeError("could not check whether its worktree is in use")
        if path in used or Path.cwd().is_relative_to(path):
            raise RuntimeError(f"its worktree is in use: {path}")
        git("worktree", "remove", path)
    if local in found:
        git("update-ref", "-d", local, tips[local])  # only if it still points at the commit just checked
    if on_github:
        # The lease makes GitHub refuse if someone pushed since the check.
        result = run("git", "push", f"--force-with-lease=refs/heads/{name}:{tips[remote]}", "origin", f":refs/heads/{name}")
        if result.returncode:
            raise RuntimeError(f"removed here, but not on GitHub: {result.stderr.strip()}")
    elif remote in found:
        git("update-ref", "-d", remote, tips[remote])
    return f"Finished {name} (was {next(iter(tips.values()))[:12]}): branch and worktree removed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="Do not shorten the list")
    parser.add_argument("--finish", metavar="BRANCH", help="Delete BRANCH everywhere if all of it is in main")
    args = parser.parse_args()
    with ThreadPoolExecutor(2) as pool:
        fetch = pool.submit(run, "git", "fetch", "--quiet", "origin", timeout=10)
        prs = pull_requests()
        fetched = fetch.result().returncode == 0
    try:
        if args.finish:
            if not fetched:
                raise RuntimeError("could not fetch main from GitHub")
            print(finish(args.finish, prs))
            return
        trees = [t for t in worktrees() if Path(t["path"]).is_dir()]
        loose = [(t["path"], len(git("status", "--porcelain", cwd=t["path"]).splitlines()))
                 for t in trees if not t["branch"]]
        used = paths_in_use([t["path"] for t in trees]) or set()
        print(report(survey(prs), [x for x in loose if x[1]], used, prs is not None and fetched, args.all))
    except RuntimeError as error:
        sys.exit(f"{'Kept ' + args.finish if args.finish else 'Branch check failed'}: {error}")


if __name__ == "__main__":
    main()
