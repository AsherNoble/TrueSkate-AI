"""Reviewed attempt outcomes, separated by label provenance and execution stage."""
from collections import Counter, defaultdict
from pathlib import Path

from .data import read_json, PROVENANCES


KNOWN_STAGES = ("replay", "learned", "unknown")


def _provenance(planned):
    provenance = planned["provenance"]
    if isinstance(provenance, dict):
        counts = provenance.get("counts", {})
        # A checkpoint trained with any executor examples remains a control;
        # otherwise corrected human labels make the model assisted.
        provenance = ("downstream_control" if counts.get("downstream_control", 0) else
                      "assisted" if counts.get("assisted", 0) else "raw")
    if provenance not in PROVENANCES:
        raise ValueError("unknown attempt provenance")
    return provenance


def _stage(planned):
    # Older attempt records predate this field. Keep their evidence visible,
    # but never treat it as learned-stage evidence by assumption.
    value = planned.get("stage", "unknown")
    if not isinstance(value, str) or not value.strip():
        return "unknown"
    return value.strip()


def _new_bucket():
    return dict(counts=Counter(), behaviors=defaultdict(Counter), pending_reviews=[])


def _summary(bucket, coverage, *, stage=None):
    behaviors = {behavior: dict(counts) for behavior, counts in bucket["behaviors"].items()}
    # Coverage includes excluded source behaviors too. Empty outcome rows mean
    # no reviewed attempt demonstrated that behavior in this bucket.
    for behavior in coverage:
        behaviors.setdefault(behavior, {})
    landed = sorted(behavior for behavior, counts in behaviors.items() if counts.get("landed", 0))
    learned_stage = stage == "learned"
    return dict(
        counts=dict(bucket["counts"]),
        behaviors=behaviors,
        distinct_landed=landed,
        multi_trick_milestone=learned_stage and len(landed) >= 2,
        full_chain_eligible=learned_stage,
        pending_reviews=list(bucket["pending_reviews"]),
    )


def summarize(dataset_path, attempts_root):
    """Summarize reviewed outcomes without mixing replay and learned evidence.

    ``behaviors`` contains only behavior names from reviewed ``outcome.json``
    files. A provenance bucket's milestone uses distinct landed behaviors from
    its explicit ``learned`` stage; replay and legacy ``unknown`` outcomes are
    diagnostics and cannot establish the policy's full-chain milestone.
    """
    dataset = read_json(dataset_path)
    coverage = defaultdict(Counter)
    for row in dataset["coverage"]:
        behavior = row.get("behavior") or "unlabelled"
        coverage[behavior]["demonstrated"] += 1
        coverage[behavior]["included" if row["included"] else "excluded"] += 1

    outcomes = {
        provenance: dict(all=_new_bucket(), stages={stage: _new_bucket() for stage in KNOWN_STAGES})
        for provenance in PROVENANCES
    }
    pending = []
    session_counts=Counter()
    records=[]
    for path in sorted(Path(attempts_root).glob('*/execution.json')):
        planned=read_json(path.parent/'planned.json');execution=read_json(path)
        if planned.get('schema')=='scene_session_v1':
            session_counts['sessions']+=1
            session=read_json(path.parent/'session.json')
            session_counts['resets']+=len(session['resets'])
            for decision in session['decisions']:
                session_counts[decision['status']]+=1
            if execution['error']:
                session_counts['technical_failure']+=1
                # A failed pause-only session remains an operational failure,
                # without inventing a learned trick attempt or outcome.
                gesture_plan=any(d.get('act') is True or d.get('sequence') is not None
                    or d.get('status') in ('executed','executing') for d in session['decisions'])
                if gesture_plan:records.append((path,planned,execution,path.parent/'outcome.json'))
            else:
                for decision in session['decisions']:
                    if decision.get('status')=='executed':
                        review=path.parent/f"sequence-{decision['sequence_index']:03d}"/'outcome.json'
                        records.append((path,planned,execution,review))
        else:
            records.append((path,planned,execution,path.parent/'outcome.json'))
    for path,planned,execution,review in records:
        provenance = _provenance(planned)
        stage = _stage(planned)
        group = outcomes[provenance]
        stage_bucket = group["stages"].setdefault(stage, _new_bucket())

        group["all"]["counts"]["attempts"] += 1
        stage_bucket["counts"]["attempts"] += 1

        if execution["error"]:
            category = execution.get("status") or "technical_failure"
            group["all"]["counts"][category] += 1
            stage_bucket["counts"][category] += 1
            continue

        calibration = path.parent / "calibration.json"
        if not calibration.exists() or not read_json(calibration).get("accepted"):
            group["all"]["counts"]["technical_failure"] += 1
            stage_bucket["counts"]["technical_failure"] += 1
            continue

        if not review.exists():
            review_path = str(review)
            pending.append(review_path)
            group["all"]["pending_reviews"].append(review_path)
            stage_bucket["pending_reviews"].append(review_path)
            group["all"]["counts"]["awaiting_review"] += 1
            stage_bucket["counts"]["awaiting_review"] += 1
            continue

        result = read_json(review)
        if result.get("outcome") not in ("landed", "failed", "unclear") or not result.get("behavior"):
            raise ValueError(f"invalid outcome review: {review}")
        behavior, outcome = result["behavior"], result["outcome"]
        for bucket in (group["all"], stage_bucket):
            bucket["behaviors"][behavior][outcome] += 1
            bucket["counts"][outcome] += 1

    serial = {}
    for provenance, group in outcomes.items():
        stage_names = sorted(set(KNOWN_STAGES) | set(group["stages"]))
        stages = {
            stage: _summary(group["stages"].setdefault(stage, _new_bucket()), coverage, stage=stage)
            for stage in stage_names
        }
        # Keep the previous provenance-level fields. Their milestone now
        # reflects learned-stage results only, while behaviors/counts continue
        # to summarize all observed stages in that provenance bucket.
        learned = stages["learned"]
        serial[provenance] = dict(
            counts=dict(group["all"]["counts"]),
            behaviors=_summary(group["all"], coverage)["behaviors"],
            distinct_landed=learned["distinct_landed"],
            multi_trick_milestone=learned["multi_trick_milestone"],
            milestone_stage="learned",
            stages=stages,
            pending_reviews=list(group["all"]["pending_reviews"]),
        )

    return dict(
        coverage={behavior: dict(counts) for behavior, counts in coverage.items()},
        sessions=dict(session_counts),
        results=serial,
        pending_reviews=pending,
        milestone_semantics="two or more distinct landed behaviors in learned-stage reviewed outcomes; replay and unknown stages are diagnostic only",
    )
