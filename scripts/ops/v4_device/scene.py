"""Re-enter the qualified park and prove the equipped board before recording."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collect_timed_pico_capture import validate_scene
from fixed_scene_selector import LEASE, Selector, save, seed_state
from PIL import Image
from xr2_timed_paths.run_comparison import connection

from v4_device.context import PILOT, QUAL, active_root
from v4_device.context import guard as supervised
from v4_device.navigation import (
    confirm_park,
    hidden_navigation_exit,
    references,
    require_tabs,
    reviewed_park_list_exit,
    reviewed_reset_exit,
)

UNREACHED = "fixed park route did not reach verified scenery"
from v4_exclusions import PAIR, check_selection
from v4_runtime import regular, require


def first_park(booking, campaign, entry):
    """Only a reviewed Paris setup retry may change the initial park."""
    if "scene_retry" not in booking:
        return (
            "SLS 2016 Newark"
            if entry["park"] != "SLS 2016 Newark"
            else "Skatepark: Inbound"
        )
    rows = campaign["recordings"]
    require(
        booking["scene_retry"] == "newark-current"
        and booking.get("rolling_pair") is True
        and booking["target"] == 73
        and "withheld" not in booking
        and entry == rows[0]
        and set(booking["plans"]) == {r["id"] for r in rows},
        "invalid scene retry booking",
    )
    check_selection(campaign, PAIR[0], set(booking["reserved_ids"]))
    return "Skatepark: Inbound"


def main():
    root = active_root()
    pilot = root.parent / PILOT
    SEL = root.parent / QUAL / "release/config/xr2_fixed_selector_round4.json"
    booking = supervised(root)
    OWNER = booking["owner"]
    old = json.loads(
        (
            pilot / "inbound-load-and-pilot-01/third-capture-transaction/command.json"
        ).read_text()
    )
    opt = lambda k: old[old.index(k) + 1]
    label, rid, manifest = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if label != "before-batch" or manifest != root / "manifest.json":
        raise ValueError("invalid scene or manifest")
    campaign = json.loads(manifest.read_text())
    entry = next(r for r in campaign["recordings"] if r["id"] == rid)
    park, slot = entry["park"], int(entry["skateboard"])
    state = root / "selector-state.json"
    out = root / "heals" / label
    out.mkdir(parents=True, exist_ok=False)
    (out / "connection").mkdir()

    def guard():
        if supervised(root) != booking or LEASE.read_text().strip() != OWNER:
            raise RuntimeError("collection lease lost or paused")

    def redness(receipt, point):
        a = np.asarray(Image.open(out / receipt["path"]).convert("RGB"))
        s = a.shape[1] / 414
        x, y = point
        b = a[
            int((y - 8) * s) : int((y + 8) * s), int((x - 30) * s) : int((x + 30) * s)
        ].astype(float)
        return float((b[..., 0] - (b[..., 1] + b[..., 2]) / 2).mean())

    record = {"rid": rid, "park": park, "skateboard": slot, "steps": []}
    cfg = SimpleNamespace(
        rsd=None,
        phone_ip=opt("--phone-ip"),
        runner=opt("--runner"),
        tunnel_python=opt("--tunnel-python"),
        device_id_file="/usr/local/libexec/trueskate/xr2.udid",
    )
    try:
        via = first_park(booking, campaign, entry)
        with connection(cfg, out / "connection") as endpoint:
            url = "http://" + cfg.phone_ip + ":8100"
            seed_state(
                SEL, state, park, slot
            )  # placeholder so the selector can run; marked not-ready below
            s = Selector(url, SEL, out / "selector", guard, state=state)
            from record_pico_kickflips import http

            if (
                http(url + "/wda/activeAppInfo", timeout=4)["value"]["bundleId"]
                != "com.trueaxis.skate"
            ):
                http(
                    s.base + "/wda/apps/activate",
                    {"bundleId": "com.trueaxis.skate"},
                    timeout=20,
                )
                time.sleep(4)
            shot = s.shot("heal-before")
            record["steps"].append({"before": shot})
            guard()
            if "withheld" in booking:
                from v4_device.withheld import inspect_idle

                inspect_idle(root, booking, out / shot["path"], endpoint, opt, s)
            shot = reviewed_reset_exit(s, root, out, record, shot)
            shot = reviewed_park_list_exit(s, root, out, record, shot)
            shot = hidden_navigation_exit(s, root, out, record, shot, references(SEL))
            require_tabs(s, SEL, out, record, shot)
            inputs = json.loads((root / "controller" / "park-inputs.json").read_text())
            if entry["park_reference"] != inputs[park]["park_reference"]:
                raise ValueError("different target reference")
            if "scene_retry" in booking:
                start = regular(Path(inputs[via]["park_reference"]))
                target = regular(Path(entry["park_reference"]))
                require(not start.samefile(target), "identical retry park references")
            for destination in (via, park):
                receipt = s.select_park(destination)
                record["steps"].append(receipt)
                try:
                    confirm_park(
                        s, out, receipt, Path(inputs[destination]["park_reference"])
                    )
                except ValueError as exc:
                    # Selecting the park the phone is already in does not reload
                    # it, so the intermediate park can fail its start view. The
                    # phone is then outside the target, so the target selection
                    # still reloads; its own scenery check stays mandatory.
                    if destination != via or "scene_retry" in booking or str(exc) != UNREACHED:
                        raise
                    record["steps"].append({"via_unverified": via})
            cur = json.loads(state.read_text())
            save(state, dict(cur, ready=False))
            route = next(b for b in s.profile["skateboards"] if b["skateboard"] == slot)
            s.execute(
                s.profile["board_open"] + s.profile["board_home"] + route["moves"]
            )
            card = s.shot(f"board-{slot:02d}-card")
            r0 = redness(card, route["select"])
            if r0 > 60:
                s.execute([["tap", *route["select"]]])
                action = "selected"
            elif r0 < 20:
                action = "already equipped"
            else:
                raise RuntimeError(f"board card button unrecognised (redness {r0:.1f})")
            s.sleep(s.profile["board_settle"])
            after = s.shot(f"board-{slot:02d}-equipped")
            r1 = redness(after, route["select"])
            if r1 >= 20:
                raise RuntimeError(
                    f"board {slot} not shown equipped after selection (redness {r1:.1f})"
                )
            s.execute(s.profile["board_close"])
            record["steps"].append(
                {
                    "board": slot,
                    "card": card,
                    "card_redness": r0,
                    "action": action,
                    "equipped": after,
                    "equipped_redness": r1,
                }
            )
            proof = None
            for k in range(8):
                game = s.shot("heal-gameplay")
                try:
                    proof = validate_scene(
                        out / game["path"],
                        Path(entry["park_reference"]),
                        park,
                        None,
                        None,
                        skateboard=slot,
                        skateboard_reference=out / game["path"],
                        allow_idle_navigation=True,
                        menu_check=False,
                    )
                    break
                except ValueError as e:
                    record["steps"].append({"gameplay": game, "refused": str(e)})
                    time.sleep(1)
            if proof is None:
                raise RuntimeError("healed gameplay failed the park check")
            record["steps"].append({"gameplay": game, "verified": True})
            save(state, dict(cur, park=park, skateboard=slot, ready=True))
            record["status"] = "healed"
    except BaseException as e:
        record["status"] = "failed"
        record["error"] = repr(e)[:300]
        try:
            cur = json.loads(state.read_text())
            save(state, dict(cur, ready=False))
        except (OSError, ValueError, TypeError, RuntimeError) as failure:
            record["invalidation_failure"] = type(failure).__name__
    (out / "heal.json").write_text(json.dumps(record, indent=1, default=str))
    print(record["status"], record.get("error", ""), flush=True)
    sys.exit(0 if record["status"] == "healed" else 1)


if __name__ == "__main__":
    main()
