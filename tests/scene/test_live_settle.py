"""The settle gate's orange-pixel threshold uses the live 207x448 reference size."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    'live_settle_test', Path(__file__).resolve().parents[2]/'scripts/policy/play_chunk_live.py')
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)


class Clock:
    def __init__(self): self.now = 1.
    def __call__(self): return self.now
    def sleep(self, seconds): self.now += seconds


class Reader:
    def __init__(self, clock, image, moving=False):
        self.clock, self.image, self.moving = clock, image, moving
    def latest(self): return (self.clock(), 0, self.image)
    def since(self, _):
        before = np.zeros_like(self.image) if self.moving else self.image
        return [(self.clock()-.2, 0, before)]


def scene(scale=1, glowing=False):
    image = np.full((448, 207, 3), 50, dtype=np.uint8)
    # A little fixed orange scenery is admitted at the original live resolution.
    image[100:102, 20:23] = (255, 100, 0)
    if glowing: image[20:30, 100:110] = (255, 100, 0)
    return cv2.resize(image, (207*scale, 448*scale), interpolation=cv2.INTER_NEAREST)


@pytest.mark.parametrize('scale', [1, 2, 4])
def test_same_still_scene_passes_at_all_capture_sizes(scale):
    clock = Clock()
    image = scene(scale)
    assert live.settle_glow_pixels(image) == 6
    result = live.wait_settled(Reader(clock, image), sleep=clock.sleep, clock=clock)
    assert result == pytest.approx(.3)


@pytest.mark.parametrize('scale', [1, 2, 4])
def test_visible_glow_still_blocks_settle_at_all_capture_sizes(scale):
    clock = Clock()
    image = scene(scale, glowing=True)
    assert live.settle_glow_pixels(image) > 15
    assert live.wait_settled(Reader(clock, image), sleep=clock.sleep, clock=clock) is None


def test_motion_still_blocks_settle_without_orange_glow():
    clock = Clock()
    assert live.wait_settled(Reader(clock, scene(), moving=True), sleep=clock.sleep, clock=clock) is None
