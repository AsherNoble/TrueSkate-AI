"""Print changed HUD text and the corresponding game image for landing review."""
import argparse
import csv
from pathlib import Path

import cv2

from trueskate_ai.vision.vision_ocr import image_to_lines


def banner_lines(frame):
    height, width = frame.shape[:2]
    # Portrait XR banner crop used in the repo's repeatability review sheets.
    top, bottom = round(height * 230 / 1792), round(height * 480 / 1792)
    left, right = round(width * 120 / 828), round(width * 708 / 828)
    return image_to_lines(frame[top:bottom, left:right])


def review(folder):
    previous = []
    with (folder / "frames.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            path = folder / row["image"]
            frame = cv2.imread(str(path))
            if frame is None or frame.shape[0] <= frame.shape[1]:
                raise ValueError(f"Expected a portrait screenshot at {path}")
            lines = banner_lines(frame)
            if lines and lines != previous:
                print(f"{path.name}\t{' | '.join(lines)}")
            previous = lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="game directory from hand_demo.py")
    review(parser.parse_args().game)
