"""Fail when a change adds bulk files or personal identifiers to the public repository.

Checks every file added or modified between ``--base`` and ``--head``:

- files over 500 KB, and JSON files over 2,000 lines;
- added lines containing a phone UDID, a Tailscale or other IPv4 address, an Apple
  Team ID, or an email address other than a GitHub/Anthropic noreply address.

``--each-commit`` checks every commit in ``base..head`` on its own, so a commit
that adds an identifier is caught even when a later commit removes it: every
pushed commit is public. A merge commit is checked for what it adds beyond git's
automatic merge of its parents (a conflict resolution, say). ``--pre-push REMOTE``
reads git's pre-push input and checks each commit the push would newly publish
(``.githooks/pre-push``).

A line that only looks like an IP address or Team ID (a four-part version number,
say) can carry the marker ``public-safety: allow``. The marker never silences the
UDID, Tailscale or email checks. Never bypass the hook with --no-verify.

Bulk output belongs in the evidence folder (AGENTS.md, "Writing it down").
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

MAX_BYTES = 500 * 1024
MAX_JSON_LINES = 2000
ALLOW_MARKER = "public-safety: allow"
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
ZERO_SHA = "0" * 40
UDID = re.compile(r"\b[0-9A-F]{8}-[0-9A-F]{16}\b", re.IGNORECASE)
TAILSCALE = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
# A dotted quad not glued to a word or to a longer dotted number.
IPV4 = re.compile(rf"(?<![\w.])({_OCTET}(?:\.{_OCTET}){{3}})(?![\w]|\.\d)")
# Text just before a version pin (==, >=, <=, !=, ~=, ^, ~); a lone = (KEY=addr) is not one.
VERSION_PIN = re.compile(r"(?:[=<>!~]=|[\^~])\s*$")
# Loopback, unspecified, documentation ranges, network and broadcast addresses.
HARMLESS_IPV4 = re.compile(r"^(?:127\.|0\.|255\.|192\.0\.2\.|198\.51\.100\.|203\.0\.113\.)|\.(?:0|255)$")
_TEAM_KEY = r"(?i:development_team|team[-_ ]?identifier|team[-_ ]?id)"
TEAM_KEY = re.compile(_TEAM_KEY)
TEAM_ID = re.compile(rf"{_TEAM_KEY}(?:\W|</?(?:key|string|array)>){{0,8}}\b[A-Z0-9]{{10}}\b")
# An application identifier (Team ID, a dot, then a reverse-DNS bundle ID) starts with the Team ID.
APP_ID_PREFIX = re.compile(r"\b(?=[A-Z0-9]{0,9}\d)(?=[A-Z0-9]{0,9}[A-Z])[A-Z0-9]{10}\.[a-z][\w-]*\.[\w.-]+")
# A plist value on its own line, e.g. under <key>TeamIdentifier</key>.
PLIST_TEAM_VALUE = re.compile(r"<string>\s*[A-Z0-9]{10}\s*</string>")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
ALLOWED_EMAIL = re.compile(r"(@users\.noreply\.github\.com|^noreply@anthropic\.com|^git@github\.com"
                           r"|@example\.(com|org|net)|\.(invalid|test|example))$", re.IGNORECASE)


def git(*args: str) -> str:
    # quotePath=false keeps non-ASCII file names readable instead of octal-quoted.
    return subprocess.check_output(["git", "-c", "core.quotePath=false", *args], text=True, errors="replace")


def _adds_ip(text: str) -> bool:
    return any(not HARMLESS_IPV4.search(m[1]) and not VERSION_PIN.search(text[:m.start()])
               for m in IPV4.finditer(text))


def line_problems(path: str, text: str, after_team_key: bool = False) -> list[str]:
    """``after_team_key``: a Team ID key appeared on one of the two lines just before."""
    heuristic = ALLOW_MARKER not in text  # the marker silences only the IP and Team ID heuristics
    found = []
    if UDID.search(text):
        found.append(f"{path}: adds a phone UDID")
    if TAILSCALE.search(text):
        found.append(f"{path}: adds a Tailscale address")
    elif heuristic and _adds_ip(text):
        found.append(f"{path}: adds an IP address")
    if heuristic and (TEAM_ID.search(text) or APP_ID_PREFIX.search(text)
                      or (after_team_key and PLIST_TEAM_VALUE.search(text))):
        found.append(f"{path}: adds an Apple Team ID")
    if any(not ALLOWED_EMAIL.search(email) for email in EMAIL.findall(text)):
        found.append(f"{path}: adds an email address")
    return found


def file_problems(path: str, size: int, json_lines: int | None) -> list[str]:
    found = []
    if size > MAX_BYTES:
        found.append(f"{path}: {size // 1024} KB is over the 500 KB limit")
    if json_lines is not None and json_lines > MAX_JSON_LINES:
        found.append(f"{path}: {json_lines} JSON lines is over the 2,000-line limit")
    return found


def _diff_problems(spec: list[str], head: str, verb: tuple[str, ...] = ("diff",)) -> list[str]:
    # --no-renames: a renamed or copied file is checked as a new file, so a file that
    # grew past the limits while being renamed is not skipped.
    found: list[str] = []
    names = git(*verb, "--no-renames", "-z", "--name-only", "--diff-filter=AM", *spec)
    for path in filter(None, names.split("\0")):
        size = int(git("cat-file", "-s", f"{head}:{path}"))
        lines = git("show", f"{head}:{path}").count("\n") if path.endswith(".json") else None
        found += file_problems(path, size, lines)
    path, in_header, recent = None, False, []
    for line in git(*verb, "--no-renames", "-U0", "--no-color", "--no-ext-diff", *spec).splitlines():
        if line.startswith("diff --git "):
            path, in_header, recent = None, True, []
        elif in_header and line.startswith("+++ "):
            name = line[4:]
            if name.startswith('"') and name.endswith('"'):  # names with quotes or control characters
                name = name[1:-1]
            path = name[2:] if name.startswith("b/") else None
        elif line.startswith("@@"):
            in_header = False
        elif not in_header and path and line.startswith("+"):
            found += line_problems(path, line[1:], any(TEAM_KEY.search(prev) for prev in recent))
            recent = (recent + [line[1:]])[-2:]
    return list(dict.fromkeys(found))


def problems(base: str, head: str = "HEAD") -> list[str]:
    """The net change from the merge base of ``base`` and ``head`` to ``head``."""
    return _diff_problems([f"{base}...{head}"], head)


def commit_problems(commit: str) -> list[str]:
    """What one commit adds: relative to its parent (or to nothing, for a root). For a
    merge, what it adds beyond git's own merge of its parents, such as a conflict
    resolution; the merged commits themselves are checked on their own."""
    parents = git("rev-list", "--parents", "-n", "1", commit).split()[1:]
    if len(parents) > 1:
        found = _diff_problems([commit], commit, verb=("show", "--format=", "--remerge-diff"))
    else:
        found = _diff_problems([parents[0] if parents else EMPTY_TREE, commit], commit)
    return [f"{commit[:8]} {item}" for item in found]


def each_commit_problems(commits: list[str]) -> list[str]:
    found: list[str] = []
    for commit in commits:
        found += commit_problems(commit)
    return found


def range_commits(base: str, head: str = "HEAD") -> list[str]:
    return git("rev-list", "--reverse", f"{base}..{head}").split()


def _is_commit(sha: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True).returncode == 0


def pre_push_commits(remote: str, updates: str) -> list[str]:
    """Commits a push would newly publish, from git's pre-push stdin lines.

    Excludes what the remote already has: the tips it reports and its remote-tracking
    refs. A remote without tracking refs (a URL, or one just added) falls back to every
    remote's refs, so a push there never re-checks the whole public history."""
    rows = [line.split() for line in updates.splitlines() if line.strip()]
    tips = [row[1] for row in rows if row[1] != ZERO_SHA]  # a deletion publishes nothing
    if not tips:
        return []
    known = [row[3] for row in rows if len(row) > 3 and row[3] != ZERO_SHA and _is_commit(row[3])]
    has_refs = bool(git("for-each-ref", "--count=1", f"refs/remotes/{remote}/").strip())
    remotes = f"--remotes={remote}" if has_refs else "--remotes"
    return git("rev-list", "--reverse", *tips, "--not", remotes, *known).split()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base", help="Target branch commit, not the PR merge base")
    mode.add_argument("--pre-push", metavar="REMOTE", help="Check what a push to REMOTE would publish "
                      "(reads git's pre-push input on stdin)")
    parser.add_argument("--head", default="HEAD", help="Commit to check (default: HEAD)")
    parser.add_argument("--each-commit", action="store_true", help="Check every commit in base..head on its own")
    args = parser.parse_args()
    if args.pre_push:
        found = each_commit_problems(pre_push_commits(args.pre_push, sys.stdin.read()))
    elif args.each_commit:
        found = each_commit_problems(range_commits(args.base, args.head))
    else:
        found = problems(args.base, args.head)
    for item in found:
        print(item)
    if found:
        hint = ""
        if args.pre_push:
            hint = (" Nothing was pushed. Remove the identifier from the commit that added it"
                    " (amend, or squash it away), since every pushed commit is public.")
        sys.exit(f"Public-safety check failed: {len(found)} problem(s); see AGENTS.md, 'Writing it down'.{hint}")
    print("Public-safety check passed")


if __name__ == "__main__":
    main()
