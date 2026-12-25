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
    return [a[827:869, x - 29 : x + 29] for x in (41, 124, 290, 373)] + [
        a[19:59, 5:47],
        a[84:129, 8:140],
    ]


def score(a, b):
    return [float(np.abs(x - y).mean()) for x, y in zip(a, b, strict=True)]


def visible(sample, idle, me):
    if not all(len(x) == 6 for x in (sample, idle, me)):
        raise ValueError("missing comparison")
    base, menu = score(sample, idle), score(sample, me)
    if max(base[:4]) < 8 and menu[0] > 140 and menu[4] > 30:
        return {"appearance": "idle navigation", "errors": base[:4]}
    if max(menu) < 8 and base[0] > 140:
        return {"appearance": "ME navigation", "errors": menu}
    raise ValueError("fixed park button is hidden or the screen changed")


def references(profile):
    """The approved idle and ME navigation views, checked against their hashes."""
    base = profile.parents[2] / "qualification"
    refs = []
    for path, sha in REFS:
        p = base / path
        if not p.resolve().is_relative_to(base.resolve()) or file_hash(p) != sha:
            raise ValueError("unreviewed navigation reference")
        refs.append(view(p))
    return refs


def require_tabs(selector, profile, out, record, shot):
    current = out / shot["path"]
    if (
        selector.profile["park_open"] != [["tap", 124, 849]]
        or file_hash(current) != shot["sha256"]
        or current.resolve().parent != out.resolve() / "selector"
    ):
        raise ValueError("unreviewed button or changed screenshot")
    proof = visible(view(current), *references(profile))
    selector.check_idle()
    record["steps"].append(
        {"park_tab": proof, "reference_sha256": [h for _, h in REFS]}
    )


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
        if (
            path.resolve().parent != out.resolve() / "selector"
            or file_hash(path) != photo["sha256"]
        ):
            raise ValueError("unreviewed park image")
        attempts.append({"gameplay": photo})
        receipt["scenery_checks"] = attempts
        try:
            proof = verify_workshop(
                path,
                reference,
                closed_door=False,
                allow_idle_navigation=True,
                menu_check=False,
            )
        except ValueError as exc:
            attempts[-1]["refused"] = str(exc)
            continue
        if proof["screenshot_sha256"] != photo["sha256"] or proof[
            "reference_sha256"
        ] != file_hash(reference):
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


# The option rows show the park through a translucent panel, so their raw
# pixels follow the scenery: 408 of 443 reviewed Reset screens across parks
# failed a raw match. Compare only the menu's light text there. Over those 443
# (from 3,650 scene screenshots, 2026-12-17) text differs by at most 0.384 of
# its pixels; options moved by 6 px differ by at least 0.68, missing ones by 1.
TEXT_LIMIT = 0.5


def text_mask(region):
    return (region.min(-1) > 110) & ((region.max(-1) - region.min(-1)) < 40)


def reset_match(regions, expected):
    """Raw errors for the close glyph and title, text mismatch for the options."""
    errors = score(regions[:2], expected[:2])
    text = []
    for x, y in zip(regions[2:], expected[2:], strict=True):
        a, b = text_mask(x), text_mask(y)
        text.append(float((a ^ b).sum() / max(1, (a | b).sum())))
    if max(errors) >= 6 or max(text) >= TEXT_LIMIT:
        raise ValueError("screen differs from the inspected reset menu")
    return errors, text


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
        or not (prior / "controller-03/released-marker").samefile(
            prior / "controller-03/owner"
        )
    ):
        raise ValueError("unreviewed reset reference")
    expected = reset_regions(ref)
    for i in range(2):
        if i:
            s.sleep(0.4)
            shot = s.shot("confirm-reviewed-reset")
        path = checked(shot)
        header = verify_reset_menu(path, header_only=True)
        errors, text = reset_match(reset_regions(path), expected)
        record["steps"].append(
            {
                "reset_header": header,
                "image": shot,
                "errors": errors,
                "text_mismatch": text,
                "reference_sha256": REVIEWED_RESET,
            }
        )
    s.check_idle()
    s.execute([["tap", 26, 40]])
    s.sleep(1)
    after = s.shot("after-reviewed-close")
    if is_reset_menu(checked(after)):
        raise ValueError("reset menu did not close")
    record["steps"].append({"closed": [26, 40], "after": after})
    return after


# The SLS park list XR2 was left on after a foreground loss during park
# selection (V4-147-20261214, run 9d26f72d). The next run's heal stopped on it.
REVIEWED_PARK_LIST = "922942ddb2ca8f47da3c963297c0d29e5bff5828bcf994d8eca087286abc26e7"
PARK_LIST_RUN = "V4-RUN-db936618c5336905f2331257795704e6"
PARK_LIST_SHOT = "failed-cycle/collector/heals/before-batch/selector/00001-heal-before.png"
# Checked on 204 heal and park-selection screenshots: the SKATEPARKS title
# matches every park list exactly and differs by at least 28.8 elsewhere; the
# selected SLS tab differs by at most 1.8, another selected tab by at least 15.5.
PARK_LIST_LIMIT = 6


def native(path):
    with Image.open(path) as im:
        if im.size != (828, 1792):
            raise ValueError("unreviewed phone geometry")
        return np.asarray(im.convert("RGB").resize((414, 896)), dtype=np.float32)


def park_list_regions(a):
    """Close glyph, SKATEPARKS title, SHOW: ALL, the SLS tab, still bottom bar.

    Keys, coins and park cards change over time and are left out, as is the
    animated Community icon.
    """
    return [
        a[y0:y1, x0:x1]
        for x0, y0, x1, y1 in (
            (6, 19, 47, 59),
            (8, 84, 170, 129),
            (262, 90, 406, 124),
            (210, 133, 310, 180),
            (0, 828, 80, 880),
            (85, 828, 165, 880),
            (250, 828, 414, 880),
        )
    ]


def red_title(a):
    """Every full-screen menu has a red title bar; gameplay never does."""
    b = a[84:129, 8:170]
    return float((b[..., 0] - (b[..., 1] + b[..., 2]) / 2).mean()) > 60


def reviewed_park_list_exit(s, root, out, record, shot):
    """Close only a twice-matched reviewed SLS park list. Never choose a park."""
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
        return native(path)

    if not red_title(checked(shot)):
        return shot
    prior = root.parent / PARK_LIST_RUN
    ref = prior / PARK_LIST_SHOT
    if (
        ref.resolve(strict=True) != ref
        or file_hash(ref) != REVIEWED_PARK_LIST
        or not (prior / "failed.json").is_file()
    ):
        raise ValueError("unreviewed park list reference")
    expected = park_list_regions(native(ref))

    def errors(a):
        return score(park_list_regions(a), expected)

    if errors(checked(shot))[1] >= PARK_LIST_LIMIT:
        return shot  # another menu; the gameplay check refuses it as before
    for i in range(2):
        if i:
            s.sleep(0.4)
            shot = s.shot("confirm-reviewed-park-list")
        found = errors(checked(shot))
        if max(found) >= PARK_LIST_LIMIT:
            raise ValueError("screen differs from the inspected park list")
        record["steps"].append(
            {"park_list": shot, "errors": found, "reference_sha256": REVIEWED_PARK_LIST}
        )
    s.check_idle()
    s.execute([["tap", 26, 40]])
    s.sleep(1)
    after = s.shot("after-reviewed-park-list-close")
    if errors(checked(after))[1] < PARK_LIST_LIMIT:
        raise ValueError("park list did not close")
    record["steps"].append({"closed": [26, 40], "after": after})
    return after


def return_after_anchors(folder, phone, base, http):
    """Choose a single app command before recording, never on a live movie."""
    import base64
    import time
    from urllib.error import HTTPError

    from collect_timed_pico_capture import GAME, validate_scene
    from v4_runtime import read, regular, require, sha, write
    from xr2_touch_timeline.capture_utils import wait_for_foreground

    from v4_device.context import active_root, guard

    root = active_root()
    take = folder.parent
    book = guard(root)
    require(
        folder == root / "captures" / take.name / "anchors-before"
        and folder.resolve(strict=True) == folder
        and take.name in book["plans"]
        and read(folder / "player.json")["status"] == "passed",
        "unowned opening calibration",
    )

    def current():
        return http(phone + "/wda/activeAppInfo", timeout=3)["value"]["bundleId"]

    def idle():
        require(
            guard(root) == book
            and http(phone + "/wda/locked", timeout=3)["value"] is False
            and http(phone + "/wda/video", timeout=3)["value"] is None
            and not any(
                (take / name).exists()
                for name in (
                    "marker-intent.json",
                    "start-intent.json",
                    "recording.json",
                )
            ),
            "game return requires the idle pre-recording window",
        )

    idle()
    payload = {"bundleId": GAME}
    state = http(base + "/wda/apps/state", payload, timeout=4)["value"]
    require(type(state) is int and state in (1, 2, 3, 4), "unknown game state")
    if state != 1:
        idle()
        http(base + "/wda/apps/activate", payload)
        return
    # Only a confirmed stopped game on an idle Home Screen may be launched.
    # Do not retry a rejected action or handle prompts on the user's behalf.
    require(current() == "com.apple.springboard", "unexpected foreground before launch")
    try:
        http(base + "/alert/text", timeout=4)
    except HTTPError as exc:
        if exc.code != 404:
            raise
    else:
        raise RuntimeError("system alert needs operator review")
    idle()
    evidence = root / "heals" / ("return-" + take.name)
    evidence.mkdir(mode=0o700)
    write(evidence / "intent.json", {"id": take.name, "state": state})
    http(base + "/wda/apps/launch", payload, timeout=20)
    wait_for_foreground(current, GAME, timeout=10)
    time.sleep(6)
    idle()
    require(current() == GAME, "game lost foreground after launch")
    (row,) = [
        r
        for r in read(root / "manifest.json", book["manifest_sha256"])["recordings"]
        if r["id"] == take.name
    ]
    shot = evidence / "game.png"
    write(
        shot,
        base64.b64decode(
            http(phone + "/screenshot", timeout=6)["value"], validate=True
        ),
    )
    scene = validate_scene(
        regular(shot),
        take / "park-reference.png",
        row["park"],
        None,
        None,
        skateboard=row["skateboard"],
        skateboard_reference=take / "skateboard-reference.png",
    )
    idle()
    require(current() == GAME, "game lost foreground during recheck")
    write(evidence / "verified.json", {"scene": scene, "sha256": sha(shot)})


# GESTURES.md: reset_position() taps (0.5 w, 0.0558 h); on XR2's 414x896 view.
RESET_TAP = [207, 50]


def shown(a, refs):
    try:
        visible(regions(a), *refs)
    except ValueError:
        return False
    return True


def hidden_navigation_exit(s, root, out, record, shot, refs):
    """Reset a board left mid-trick, once, when gameplay hides the navigation bar.

    Run e024ec9b, cycle O (2026-12-16): cycle N's last take left the board
    balanced on its edge with its trick text showing, so the game never brought
    the bar back and the heal stopped. One tap on the game's own reset button
    returned the board to its waypoint and the bar with it. Menus and a visible
    bar pass through untouched; the mandatory tab check still judges the result.
    """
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
        return native(path)

    a = checked(shot)
    if red_title(a) or shown(a, refs):
        return shot
    s.check_idle()
    s.execute([["tap", *RESET_TAP]])
    record["steps"].append({"hidden_navigation": shot, "reset": RESET_TAP})
    after = shot
    for k in range(4):
        s.sleep(1 if k else 2)
        after = s.shot("after-hidden-navigation-reset")
        if shown(checked(after), refs):
            break
    record["steps"].append({"after": after})
    return after
