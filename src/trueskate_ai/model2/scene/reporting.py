"""Actual reviewed outcomes, grouped by label provenance and full demonstrated repertoire."""
from collections import Counter, defaultdict
from pathlib import Path
from .data import read_json, PROVENANCES


def summarize(dataset_path, attempts_root):
    dataset=read_json(dataset_path)
    coverage=defaultdict(Counter)
    for row in dataset["coverage"]:
        behavior=row.get("behavior") or "unlabelled"
        coverage[behavior]["demonstrated"]+=1
        coverage[behavior]["included" if row["included"] else "excluded"]+=1
    outcomes={p:dict(counts=Counter(),behaviors=defaultdict(Counter)) for p in PROVENANCES}
    pending=[]
    for path in sorted(Path(attempts_root).glob("*/execution.json")):
        planned=read_json(path.parent/"planned.json")
        execution=read_json(path)
        provenance=planned["provenance"]
        if isinstance(provenance,dict):
            counts=provenance.get("counts",{})
            # Corrected + raw human training is assisted; any executor training stays a control.
            provenance=("downstream_control" if counts.get("downstream_control",0) else
                        "assisted" if counts.get("assisted",0) else "raw")
        if provenance not in outcomes: raise ValueError("unknown attempt provenance")
        bucket=outcomes[provenance]
        bucket["counts"]["attempts"]+=1
        if execution["error"]:
            category=execution.get("status","technical_failure")
            bucket["counts"][category]+=1
            continue
        calibration=path.parent/"calibration.json"
        if not calibration.exists() or not read_json(calibration).get("accepted"):
            bucket["counts"]["technical_failure"]+=1
            continue
        review=path.parent/"outcome.json"
        if not review.exists():
            pending.append(str(review));bucket["counts"]["awaiting_review"]+=1
            continue
        result=read_json(review)
        if result.get("outcome") not in ("landed","failed","unclear") or not result.get("behavior"):
            raise ValueError(f"invalid outcome review: {review}")
        bucket["behaviors"][result["behavior"]][result["outcome"]]+=1
        bucket["counts"][result["outcome"]]+=1
    serial={}
    for provenance,bucket in outcomes.items():
        behaviors={b:dict(c) for b,c in bucket["behaviors"].items()}
        # Preserve demonstrated but never generated behaviors as explicit zero rows.
        for behavior in coverage: behaviors.setdefault(behavior,{})
        landed=sorted(b for b,c in behaviors.items() if c.get("landed",0))
        serial[provenance]=dict(counts=dict(bucket["counts"]),behaviors=behaviors,
                                distinct_landed=landed,multi_trick_milestone=len(landed)>=2)
    return dict(coverage={b:dict(c) for b,c in coverage.items()},results=serial,pending_reviews=pending)
