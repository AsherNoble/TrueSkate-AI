import asyncio
import csv
import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


script = Path(__file__).resolve().parents[1] / "scripts/ops/ioscap/hand_demo.py"
spec = importlib.util.spec_from_file_location("hand_demo", script)
hand_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hand_demo)


@pytest.mark.parametrize("mode", ["overlap", "camera exited", "bad screenshot"])
def test_pair_lifecycle(tmp_path, monkeypatch, mode):
    game = tmp_path / "game"
    game.mkdir()
    hand = tmp_path / "hand"
    camera = SimpleNamespace(returncode=None)

    async def wait():
        if mode == "overlap":
            (hand / f"f0002-{time.monotonic_ns()}.jpg").touch()
            camera.returncode = 0
        return camera.returncode

    def kill():
        camera.returncode = -9

    camera.kill = kill
    camera.wait = AsyncMock(side_effect=wait)

    async def launch(*args, **kwargs):
        if mode == "camera exited":
            camera.returncode = 1
        else:
            (hand / f"f0001-{time.monotonic_ns()}.jpg").touch()
        return camera

    async def screenshot():
        await asyncio.sleep(0.005)
        return b"bad" if mode == "bad screenshot" else b"\x89PNG\r\n\x1a\n"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    args = SimpleNamespace(out=tmp_path, app=tmp_path, hand_source="fake", seconds=0.01)
    capture = hand_demo.capture_pair(SimpleNamespace(get_screenshot=screenshot), args, game)
    if mode == "overlap":
        asyncio.run(capture)
        with (game / "frames.tsv").open() as stream:
            frames = list(csv.DictReader(stream, delimiter="\t"))
        assert frames and all((game / row["image"]).is_file() for row in frames)
    elif mode == "camera exited":
        with pytest.raises(RuntimeError, match="before the first frame"):
            asyncio.run(capture)
    else:
        with pytest.raises(ValueError, match="Invalid screenshot"):
            asyncio.run(capture)
        assert camera.returncode == -9
        camera.wait.assert_awaited_once()
