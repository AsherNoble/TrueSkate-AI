"""Frame-based foreground check for live play without WDA (60 fps USB capture).

Starting the CoreMediaIO capture drops the phone's WDA connections, so live play
checks True Skate from the captured frames instead: the gameplay HUD row (menu,
editor, reset, camera, rewind buttons) must match a reference, and none of the
existing menu/editor/modal detectors may fire. The HUD row also stays visible in
the spin button's look-down view.

Workshop only (XR2 capture, 2026-10-29, checked by eye on a contact sheet): all 143
Workshop capture frames and 7/7 Workshop screenshots pass; 22/22 Skateparks menu screens
and 3/3 loading views fail. Outside the Workshop it is unreliable: 11 of 13 gameplay
screenshots from other parks fail (top buttons hidden or washed out by bright scenery).
That errs towards stopping; other parks need their own check.

The score is the share of reference icon pixels present, so extra bright pixels (touch
trails crossing the button row) do not count against it; an IoU score stopped a live run
on a trail (0.53) while the share was 0.99. Share on 2026-10-29 sets: Workshop gameplay
0.88-1.00 (incl. 156 trail-heavy live frames), menus 0.22, loading and home screen 0.00.
"""
from __future__ import annotations

import cv2
import numpy as np

from trueskate_ai.collection.gameplay_filter import is_bolt_modal_frame, is_editor_frame, is_menu_frame

GRID = (104, 224)            # width, height the frame is reduced to
ROWS = (11, 21)              # HUD rows at that size (about 5-9% of the height)
CONTRAST = 35                # icon pixels: brighter than the row median by this much
MIN_SHARE = 0.6
_REFERENCE_HEX = (
    '00000000000000000000000000000000000000000000000000000000001c0000380001f8000000000000380000240001be00'
    '00101a60003600000200019e0001f0000000030000020001be0000f0000000018000240001f800000000000000000018000000'
    '0000000000000000000000000000000000000000000000000000000000000000')
REFERENCE = np.unpackbits(np.frombuffer(bytes.fromhex(_REFERENCE_HEX), np.uint8))[:10*104].reshape(10, 104).astype(bool)


def hud_mask(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cv2.resize(rgb, GRID, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(int)
    row = gray[ROWS[0]:ROWS[1]]
    return row > np.median(row)+CONTRAST


def hud_score(rgb: np.ndarray) -> float:
    """Share of the reference HUD icon pixels that are bright in this frame."""
    return float((hud_mask(rgb) & REFERENCE).sum()/REFERENCE.sum())


def gameplay_visible(rgb: np.ndarray) -> bool:
    """True Skate gameplay is on screen (RGB uint8 frame of the whole screen)."""
    return (hud_score(rgb) >= MIN_SHARE and not is_menu_frame(rgb, allow_idle_navigation=True)
            and not is_editor_frame(rgb) and not is_bolt_modal_frame(rgb))
