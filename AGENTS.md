# Repository instructions

Canonical instructions for every agent. Claude Code and Codex read this file
directly; `.github/copilot-instructions.md` forwards here. Do not add a
`CLAUDE.md`: Claude Code loads `AGENTS.md` only when a project has none.

## Current direction

Behavioural cloning is authoritative. Read `research/SYSTEM_MAP.md` first, then
the short `research/JOURNAL.md`. Deadline: by 2026-11-20, a working version of
the whole project, even a crap one. The IDM (inverse dynamics model,
formerly Model 1) labels expert play offline, the policy (formerly Model 2)
plays live from screen frames, and its gestures run through WDA or the robotic
hand. The hand is built in the hardware repo and takes the same gestures through
a WDA-shaped API. Near-term target: a rough curved IDM MVP and the first
end-to-end kickflip in Workshop. Linear IDM is the current trained model;
hold, heatmap and temporal variants remain runnable experiments. The policy is
unfinished and on the critical path. PPO/CMA-ES implementations are retired in
tagged history.

## How research runs here

Explore is the default. Certify only when the user says a result is going into
the arXiv preprint or another public claim.

- **Explore:** fast, rough, disposable. No blinding, frozen protocols, digests
  or hash manifests, research attempt ceilings, no-replacement rules, amendment
  records or red-team reviews. Automated data checks and rig safety caps stay.
  Record what ran, the result and the decision in a few journal lines.
- **Certify:** the existing rigour (frozen protocol, blinded human judgement,
  untouched test data, pass rule stated in advance, red-team review, retained
  evidence). If you think something needs it, ask. Never escalate on your own.
- **North star:** the policy plays like the operator. On the phone, through WDA or
  the robotic hand, it makes the movements the operator would make for the trick
  they would go for, reacting to the screen, with the whole project working, even
  roughly, by 2026-11-20. Landing is a welcome side effect, not the goal or the
  headline number: a landing with the wrong movements is worse than a miss with
  the right ones. If landing were the point, this would still be the retired
  reinforcement-learning project. IDM recovery % is a proxy. Every
  proposal names the link in the SYSTEM_MAP chain it unblocks and how that
  moves toward the north star. Near-term target: a rough curved IDM MVP, even a bad one, because
  the end-to-end loop is blocked on it.
- **Thin slice:** one trick (kickflip), one park (Workshop), end to end, before
  widening. Don't polish a component past what the next link needs.
- **Enough precision, not maximum:** labels are accurate enough when the replayed
  gesture is recognisably the operator's. The operator's gestures are fast, so
  fast gestures must stay in the data: accept a larger position error the faster
  the finger moves, and never drop a gesture only for being fast. Don't set
  tolerances from landing rates. "Within one frame" is not a default target.
- **Proposals:** anything bigger than a quick check (offline, under about an
  hour, no rig time or spend) needs a short proposal the user approves or edits
  first: the question; the link it unblocks; a time/cost box; "if X then A,
  else B".
- **Finish with a recommendation.** Never stop at "inconclusive, needs more
  data"; say what to do next.
- **The user architects; agents execute.** Update `research/SYSTEM_MAP.md` in
  the same commit as any finding that changes the latency chain, a model's
  inputs or outputs, the blocker or the open decision. Explain plainly, without
  ML-lab jargon. A decision the user can't follow from that page isn't ready.

Kept in both modes: select checkpoints on validation and never re-score the
test split; honest park/device provenance; the rig invariants below; check
JOURNAL, GESTURES and the archive before re-testing an execution idea; tests for
the rig control path, data contracts and training loaders (one-off analysis
scripts need none).

## Writing it down

- `research/SYSTEM_MAP.md`: the one page to read first; at most ~150 lines.
- `research/JOURNAL.md`: one entry per result (**Ran**, **Result**,
  **Decision**), at most six lines. Keep 30 entries; drop the oldest freely
  (main's history keeps them). Preserve existing experiment IDs.
- Experiment records only when a journal entry can't hold the result. Open with
  a five-line summary (question, result, decision, next step, link). Aim for
  150 lines or fewer; no separate `REPORT.md`.
- Git holds code, tests, records, decisions, short summaries and the review
  exports a decision rests on. No committed file over 500 KB or JSON over 2,000
  lines. Images only as small JPGs, and only when a human judgement rests on them.
- Bulk output, and anything a record cites, lives in the evidence folder:
  `/Users/ashernoble/TrueSkate-evidence/<ID>/` on the laptop,
  `/Users/training-server/trueskate-evidence/<ID>/` on the rig. Each folder's
  `INDEX.md` maps old paths to new ones.
- **Off-machine storage is Google Drive, through rclone, and nothing else.** The
  project has never used Time Machine or Backblaze, or planned to, even if one is
  installed on a machine. Don't look for them, recommend them, count on them as a
  backup or report them as missing.
- `tmp/` is scratch that may be cleared at any time. Remove your own `tmp/`
  output when your branch merges.
- The repo is public. Never commit UDIDs, IP or email addresses, Apple Team IDs
  or personal device names. Use `.env` key names and the `training-server`
  hostname.

## Navigation and conventions

- `README.md`: architecture; `docs/WORKFLOWS.md`: runnable commands.
- `GESTURES.md`: authoritative gesture, bounds, timing and schema contracts.
- Human-review pages build on the curved audit review UI
  (`src/trueskate_ai/idm/curved/review.py`, `review.html`): a temporary
  local server, native frames and keyboard-first controls. Run the server as a
  background job. Export saves the checked report in the run folder and stops
  the server, so the job's end tells the agent where the report is (see
  `src/trueskate_ai/idm/trick/review.py`). No one-off static pages.
- `DEPLOYMENT.md`: rig operation, compatibility launchers and rollback.
- `.venv` in the main checkout is the only virtual environment. Run
  `python -m pytest` from your worktree's root with that `.venv`'s Python;
  scripts also need `PYTHONPATH=src` to import the worktree's code.
- Temporary output goes in `tmp/` (scratch; see "Writing it down");
  corpus/checkpoint artifacts stay out of Git.
- Use absolute filesystem paths in tools. Do not rely on tilde expansion.
- Commit messages: `type: message`, one coherent commit at a time.
- Prefer terse factual updates: what changed, evidence, next step.
- Preserve dirty work, including another session's. Treat the rig checkout as
  deployment state, not an untracked development line.
- Once a feature branch is merged into the default branch, delete it: local
  branch, remote branch and worktree. This applies here and to the WDA fork.
  Preserve/archive refs (`preserve/*`, `archive/*` tags) are exempt.

## Sessions and worktrees

- The main checkout belongs to the user. Agents only read it: no edits,
  commits, checkouts or pulls there.
- **A branch belongs to a task, not to a session.** Sessions sprawl and
  stop mid-way; the next agent continues the same branch. Each branch has one
  worktree, at `worktrees/<name>` in the main checkout, and one agent working in it at a time.
- **At the start,** after the user's first prompt and before changing any file, run
  `python3 scripts/ops/branch_check.py` and compare the request with its list of
  unfinished work:
  - It continues listed work: work in that worktree, read the draft PR's note, and tell the user in one line what you are continuing and its last
    step. If that worktree is in use by another program, ask first.
  - It is new work: from the main checkout, `git fetch origin`, then `git worktree
    add worktrees/<name> -b <branch> --no-track origin/main`. A git hook prints the
    list again at that point. If it needs unmerged work, continue that
    branch or ask to merge it first; don't start a branch from another branch.
  - It could be either: ask one short question.
  - It needs no file changes: answer it and leave branches alone.
  - If you made an empty worktree that you don't need, clear it with `--finish`
    (below) after leaving it.
- If the session drifts to unrelated work, put that on its own branch.
- **While working,** commit small WIP commits after each working step and push
  each one: `git push origin HEAD:refs/heads/<branch>`. Open a draft PR at the
  first push. If the public-safety check refuses a push, fix the cause.
- The draft PR's description is the handoff note: what it is for, what is done,
  what is next, and anything that would surprise the next agent. Update it when
  one of those changes. It is public and no check reads it, so keep identifiers
  out.
- The user may stop at any moment without a handoff. Begin inherited work with
  `git status` and `git log`, and trust git over any note or transcript.
- `.githooks/` refuses commits and merge commits on `main`, and pushes whose
  new commits add an identifier or bulk file (the public-safety check, commit by
  commit). Enable it once per clone with `git config core.hooksPath .githooks`.
  Never bypass it with `--no-verify`; mark a genuine false positive's line with
  `public-safety: allow`.

## Merging

- **The user signs off every merge; the agent does everything else.** Never merge
  without a yes to that merge.
- Ask when the work is finished, or when a branch is over a week old and
  something in it works (the list marks these). Ask at a natural pause, about one
  branch at a time, at most once per session. If the user doesn't answer, carry on.
- Before asking, bring the branch up to date with `main` and get every check
  passing. Then ask in two or three plain sentences: what it adds, whether the
  checks pass, anything risky, and "Merge it?". No commit or branch jargon.
- One yes covers squashing, waiting for the checks, merging and clearing up. If
  something changes what the user agreed to, ask again.
- Clear up with `python3 scripts/ops/branch_check.py --finish <branch>`, run from
  another worktree. It deletes the branch, its GitHub copy and its worktree, and
  refuses unless everything is already in `main`. If it refuses, report why; never
  force it or delete by hand.

## Commit hygiene

- Each PR lands on `main` as one commit. Split a PR only when it holds
  independent changes. WIP and other working commits stay on the branch and
  never reach `main`.
- Tag a branch only when a research record or evidence folder cites one of
  its commits. Then, before rebasing or squashing it, push an annotated tag
  at the branch tip, `archive/squash-YYYYMMDD/<branch>`, so the cited SHAs
  stay reachable. Squashing is not a retirement, so it needs no
  `research/ARCHIVE.md` entry.
- Squashed message: `type: message`, a short context paragraph, then one
  bullet per change. WIP commits never appear in it or in the PR
  description. If you tagged the branch, add the tag and its full tip SHA.
- Squash locally, force-push the one-commit branch, then use GitHub "Squash
  and merge"; the `main` ruleset requires a PR and allows no bypass. Merge
  stacked PRs in order, rebasing each next branch onto the new `main` first.

## Rig invariants

- Collection is OFF by operator intent. Do not infer authorization to resume
  an open-ended run from maintenance, device power-on, or stale heartbeat data.
  Use explicitly bounded isolated smoke tests when needed. Collector launchd
  jobs and collection watchdogs are disabled; the autonomous fixer is retired.
- The phones live at `training-server`; use
  `tailscale ssh training-server@training-server`. Do not assume local USB.
- **The Pico route is the standard for collection.** Only XR2 has one (a Pico 2
  and debug probe), so XR2 is the only collecting phone. XR1 is unplugged until
  it gets its own Pico route (a second Pico 2 and debug probe are planned); its
  Appium agent may still run and is harmless.
  XR2's cable goes to the Pico, not the rig. The rig reaches it only over Wi-Fi: each V4 batch opens its own
  pymobiledevice3 tunnel and starts WDA on the phone's address, port 8100, then
  stops both. So no iPhone on the rig's USB, XRs "unavailable" in `devicectl`,
  a 404 from the root tunnel registry and a closed WDA port between batches are
  all normal. They are not faults. See `DEPLOYMENT.md` "XR2 Pico route".
- UDIDs come from `.env`. XR1 WDA/Appium (USB route, when plugged in):
  8100/4723. XR2's 8103/4726 belong to the old USB route; V4 does not use them.
- XCTest recordings: one minute by default; two minutes allowed for the
  continuous 95 s plans (`continuous-95s-stock-v1`); three minutes allowed for
  the continuous 155 s plans (`continuous-155s-stock-v1`; operator approval
  2026-12-09). Stop returns only the UUID; the movie
  is pulled, fully decoded, then deleted by its exact UUID. At most two stopped
  movies may wait on the phone. Longer recordings need their own plan profile:
  never stretch a one-minute plan.
- Root `com.trueskate.remotexpc-tunnel` must be running for phones recorded
  over the rig's USB. Otherwise recording attachments accumulate and wedge the
  recorder. Recovery uses the documented attachment cleanup tool after
  confirming the daemon; never hammer recorder start. It only finds USB phones,
  so in the Pico route it loops on "No USB devices found". That is expected:
  V4 records and cleans up XR2 through its own per-batch Wi-Fi tunnel.
- Do not restart a healthy WDA service to test a hypothesis. A running WDA
  may survive an expired signing profile that prevents rebuilding it.
- Respect recorder start-failure caps, foreground guards, per-segment
  calibration, and decoded frame-count checks. Screenshot menu checks are
  optional where every gesture path avoids the protected controls
  (`DEPLOYMENT.md`). Never weaken admission to pass a smoke test.
- Training loaders exclude contamination markers. `.menu` is always excluded;
  stricter loaders also enforce their existing calibration and trail contracts.
- Preserve normalised coordinates and curved/overlapping/spin gestures. iPhone
  11 Display Zoom yields 375×812; XR devices expect 414×896. No y offset.
- Notifications belong to the fleet incident/recovery mechanism. No periodic
  failure reminders or agent-generated messages without explicit authorization.
- Collection smoke output must use an isolated directory and honest park provenance.
- Human-review viewer servers on the rig are temporary. Once the reviewer has
  returned the exported report's path, shut that viewer's server down. Do not
  leave old viewer servers running.
- Open pages for the user (viewers, dashboards, links) in Google Chrome, the
  user's preferred browser: `open -a "Google Chrome" <url>`.
- No paid cloud training or new research tranche without explicit authorization.

## Research hygiene

- Durable findings update `research/SYSTEM_MAP.md`, reference docs or
  individual experiment records. Historical events do not become current
  operating instructions automatically.
- `research/ARCHIVE.md` is byte-for-byte append-only. Append corrections that
  reference an existing ID; never edit/reorder/delete published entries.
- Retiring a whole system, research direction or batch of tools gets an ARCHIVE
  entry: full SHA, tag, original paths, recovery command and external artifact
  locations. Verify GitHub preservation before deleting source. Deleting single
  files from `main` needs only a clear commit message: `main` is never rewritten.
  Journal trims need no tag or ARCHIVE entry.
- Run `python scripts/ops/check_archive.py --base origin/main` and
  `python scripts/ops/check_public_safety.py --base origin/main` before merging.
  The second blocks files over 500 KB, JSON over 2,000 lines, UDIDs, IP
  addresses, Apple Team IDs and personal email addresses; CI runs it on every
  pushed commit. Changing the checkers/workflow is a
  deliberate policy change requiring review.
- Git tags do not back up ignored datasets, local logs, `.env`, or cloud volumes.
- Research holdouts are not refactor tests. Use synthetic fixtures and existing
  offline tests; preserve model/checkpoint and dataset schema compatibility.
