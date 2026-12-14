"""Require visible navigation and independent scenery around the fixed route."""

import numpy as np
from collect_timed_pico_capture import file_hash
from PIL import Image

# Approved qualification frames. Verify the original, full native receipts.
REFS = (
    (
        "chunk-1797058552400223000-screenshots/00002-park-gameplay.png",
        "df39b293939b1d9ad399ad643b19a2c7463ddb6d41db62f52db4701a643c8727",
    ),
    (
        "chunk-1797060194503960000-screenshots/00004-board-06-selected.png",
        "561cd27dee1a093d9719b276886829ccb1ce76f9fd411b16517ef8173ace66fd",
    ),
)


def view(path):
    with Image.open(path) as im:
        if im.size != (828, 1792):
            raise ValueError("unexpected native viewport")
        a = np.asarray(im.convert("RGB").resize((414, 896)), dtype=np.float32)
    return regions(a)


def regions(a):
    if a.shape != (896, 414, 3):
        raise ValueError("incomplete screenshot")
    # Exclude Community. Its icon animates while both neighbouring controls stand still.
    return [a[827:869, x - 29 : x + 29] for x in (41, 124, 290, 373)] + [a[19:59, 5:47], a[84:129, 8:140]]


def score(a, b):
    return [float(np.abs(x - y).mean()) for x, y in zip(a, b, strict=True)]


def visible(sample, idle, me):
    if not all(len(x) == 6 for x in (sample, idle, me)):
        raise ValueError("missing comparison")
    base, menu = score(sample, idle), score(sample, me)
    if max(base[:4]) < 8 and menu[0] > 140 and menu[4] > 30:
        return dict(appearance="idle navigation", errors=base[:4])
    if max(menu) < 8 and base[0] > 140:
        return dict(appearance="ME navigation", errors=menu)
    raise ValueError("fixed park button is hidden or the screen changed")


def require_tabs(selector, profile, out, record, shot):
    current = out / shot["path"]
    if (
        selector.profile["park_open"] != [["tap", 124, 849]]
        or file_hash(current) != shot["sha256"]
        or current.resolve().parent != out.resolve() / "selector"
    ):
        raise ValueError("unreviewed button or changed screenshot")
    base = profile.parents[2] / "qualification"
    refs = []
    for path, sha in REFS:
        p = base / path
        if not p.resolve().is_relative_to(base.resolve()) or file_hash(p) != sha:
            raise ValueError("unreviewed navigation reference")
        refs.append(view(p))
    proof = visible(view(current), *refs)
    selector.check_idle()
    record["steps"].append(dict(park_tab=proof, reference_sha256=[h for _, h in REFS]))


def confirm_park(selector, out, receipt, reference):
    """Require the separate scenery match after the ordinary fixed command."""
    from collect_pico_gestures import verify_workshop

    photo = receipt["gameplay"]
    attempts = []
    for k in range(5):
        if k:
            selector.sleep(1)
            photo = selector.shot("park-stable")
        path = out / photo["path"]
        if path.resolve().parent != out.resolve() / "selector" or file_hash(path) != photo["sha256"]:
            raise ValueError("unreviewed park image")
        attempts.append(dict(gameplay=photo))
        receipt["scenery_checks"] = attempts
        try:
            proof = verify_workshop(
                path, reference, closed_door=False, allow_idle_navigation=True, menu_check=False
            )
        except ValueError as exc:
            attempts[-1]["refused"] = str(exc)
            continue
        if proof["screenshot_sha256"] != photo["sha256"] or proof["reference_sha256"] != file_hash(reference):
            raise ValueError("scene receipt differs")
        selector.check_idle()
        attempts[-1]["verified"] = proof
        return
    raise ValueError("fixed park route did not reach verified scenery")


REVIEWED_RESET = "5fee997bee655af6d837e4da90de0abaeb324ef43de60e6ab3edd5a2e8b616d4"


def reset_regions(path):
    # The close glyph, RESET title and all three options must be in the same places.
    with Image.open(path) as im:
        if im.size != (828, 1792):
            raise ValueError("unreviewed phone geometry")
        a = np.asarray(im.convert("RGB").resize((414, 896)), dtype=np.float32)
    return [
        a[y0:y1, x0:x1]
        for x0, y0, x1, y1 in (
            (6, 19, 47, 59),
            (10, 84, 105, 129),
            (29, 152, 243, 183),
            (29, 234, 265, 269),
            (29, 350, 213, 387),
        )
    ]


def reviewed_reset_exit(s, root, out, record, shot):
    """Dismiss only a twice-matched reviewed Reset screen. Never choose an item."""
    from trueskate_ai.collection.reset_menu import is_reset_menu, verify_reset_menu

    if out != root / "heals/before-batch":
        raise ValueError("wrong entry")

    def checked(photo):
        path = out / photo["path"]
        if (
            path.resolve().parent != out.resolve() / "selector"
            or path.is_symlink()
            or file_hash(path) != photo["sha256"]
        ):
            raise ValueError("changed entry screen")
        return path

    if not is_reset_menu(checked(shot)):
        return shot
    prior = root.parent / "M1-RECURSIVE-ROUND4H-20261213"
    ref = (
        prior
        / "batch-03/never-dispatched/recursive-v2-3m155-100157/scene-selection/00008-session-marker-menu.png"
    )
    if (
        ref.resolve(strict=True) != ref
        or file_hash(ref) != REVIEWED_RESET
        or not (prior / "controller-03/released-marker").samefile(prior / "controller-03/owner")
    ):
        raise ValueError("unreviewed reset reference")
    expected = reset_regions(ref)
    for i in range(2):
        if i:
            s.sleep(0.4)
            shot = s.shot("confirm-reviewed-reset")
        path = checked(shot)
        header = verify_reset_menu(path, header_only=True)
        errors = score(reset_regions(path), expected)
        if max(errors) >= 6:
            raise ValueError("screen differs from the inspected reset menu")
        record["steps"].append(
            dict(reset_header=header, image=shot, errors=errors, reference_sha256=REVIEWED_RESET)
        )
    s.check_idle()
    s.execute([["tap", 26, 40]])
    s.sleep(1)
    after = s.shot("after-reviewed-close")
    if is_reset_menu(checked(after)):
        raise ValueError("reset menu did not close")
    record["steps"].append(dict(closed=[26, 40], after=after))
    return after
