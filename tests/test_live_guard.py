import numpy as np
import cv2

from trueskate_ai.policy.live_guard import GRID, REFERENCE, ROWS, gameplay_visible, hud_score


def frame_with_hud(background=35, icon=110):
    small = np.full((GRID[1], GRID[0]), background, np.uint8)
    small[ROWS[0]:ROWS[1]][REFERENCE] = icon
    gray = cv2.resize(small, (828, 1792), interpolation=cv2.INTER_NEAREST)
    return np.repeat(gray[..., None], 3, axis=2)


def test_hud_present_counts_as_gameplay():
    rgb = frame_with_hud()
    assert hud_score(rgb) > .9 and gameplay_visible(rgb)


def test_missing_or_washed_out_hud_is_not_gameplay():
    assert not gameplay_visible(np.full((1792, 828, 3), 35, np.uint8))     # dark, no HUD
    assert not gameplay_visible(frame_with_hud(background=200, icon=220))  # low-contrast HUD (bright sky)


def test_bright_trails_across_the_button_row_do_not_hide_the_hud():
    rgb = np.ascontiguousarray(frame_with_hud())
    cv2.line(rgb, (100, 0), (700, 1792), (255, 170, 60), 40)   # a thick orange touch trail crossing the button row
    assert hud_score(rgb) > .9
