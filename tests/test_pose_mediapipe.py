"""Runs pose extraction against the real MediaPipe library, with nothing mocked.

Skipped unless the `pose` extra is installed; CI has a job that installs it.
The first run downloads the 9 MB pose model. The dancer is drawn, so no
real person's video is needed and the joint positions are known.
"""

import math

import cv2
import numpy as np
import pytest

from wcs_analyzer.pose import (
    LEFT_ANKLE, LEFT_HIP, LEFT_SHOULDER, NOSE,
    RIGHT_ANKLE, RIGHT_HIP, RIGHT_SHOULDER,
    compute_all_metrics,
    extract_poses,
)

pytest.importorskip("mediapipe", reason="needs the pose extra")

W, H, FPS, FRAMES = 480, 640, 30, 60
CX = W // 2


def _draw_person(step: int) -> np.ndarray:
    """A front-facing person; `step` lifts one foot (sign picks which)."""
    f = np.full((H, W, 3), (205, 210, 215), np.uint8)
    cv2.rectangle(f, (0, 560), (W, H), (120, 140, 160), -1)
    skin, shirt, trousers = (150, 180, 225), (150, 60, 40), (60, 50, 45)

    def line(a: tuple[int, int], b: tuple[int, int], color: tuple[int, int, int], width: int) -> None:
        cv2.line(f, a, b, color, width, cv2.LINE_AA)

    for d in (-1, 1):
        lift = max(0, d * step)
        line((CX + d * 24, 325), (CX + d * 28, 430 - lift), trousers, 34)
        line((CX + d * 28, 430 - lift), (CX + d * 30, 535 - lift), trousers, 34)
        cv2.ellipse(f, (CX + d * 38, 552 - lift), (24, 10), 0, 0, 360, (20, 20, 20), -1, cv2.LINE_AA)
        line((CX + d * 52, 191), (CX + d * 85, 255), shirt, 28)
        line((CX + d * 85, 255), (CX + d * 110, 325), skin, 20)
        cv2.circle(f, (CX + d * 112, 335), 14, skin, -1, cv2.LINE_AA)
    torso = np.array([(CX - 62, 175), (CX + 62, 175), (CX + 44, 340), (CX - 44, 340)])
    cv2.fillPoly(f, [torso], shirt, cv2.LINE_AA)
    cv2.rectangle(f, (CX - 13, 145), (CX + 13, 178), skin, -1)
    cv2.ellipse(f, (CX, 112), (34, 44), 0, 0, 360, skin, -1, cv2.LINE_AA)
    cv2.ellipse(f, (CX, 92), (37, 32), 0, 180, 360, (30, 40, 60), -1, cv2.LINE_AA)
    for d in (-1, 1):
        cv2.circle(f, (CX + d * 13, 110), 4, (30, 30, 30), -1, cv2.LINE_AA)
    line((CX, 114), (CX - 2, 126), (110, 140, 191), 3)
    cv2.ellipse(f, (CX, 137), (11, 4), 0, 0, 180, (80, 80, 170), 2)
    return f


def _write_clip(path, frames) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (W, H))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_finds_a_person_where_they_were_drawn(tmp_path):
    clip = tmp_path / "person.mp4"
    _write_clip(clip, (_draw_person(round(25 * math.sin(2 * math.pi * i / FPS))) for i in range(FRAMES)))

    data = extract_poses(clip, fps=10.0)

    assert len(data.frames) == FRAMES // 3
    assert [f.timestamp for f in data.frames] == pytest.approx([i / 10 for i in range(20)], abs=0.02)
    assert data.coverage >= 0.9

    seen = [f for f in data.frames if f.detected]
    assert all(len(f.landmarks) == 33 and len(f.visibility) == 33 for f in seen)
    # Front-facing, so the person's left side is on the right of the picture.
    for idx, x, y in [
        (NOSE, CX, 125),
        (LEFT_SHOULDER, CX + 53, 191), (RIGHT_SHOULDER, CX - 53, 191),
        (LEFT_HIP, CX + 25, 330), (RIGHT_HIP, CX - 25, 330),
        (LEFT_ANKLE, CX + 30, 525), (RIGHT_ANKLE, CX - 30, 525),
    ]:
        found_x = float(np.median([f.landmarks[idx][0] for f in seen])) * W
        found_y = float(np.median([f.landmarks[idx][1] for f in seen])) * H
        assert math.hypot(found_x - x, found_y - y) < 30, f"landmark {idx} at ({found_x:.0f}, {found_y:.0f})"

    metrics = compute_all_metrics(data)
    assert metrics["posture"]["mean_deg"] < 5
    assert metrics["footwork"]["steps_per_second"] > 0


def test_empty_scene_has_no_detections(tmp_path):
    clip = tmp_path / "empty.mp4"
    _write_clip(clip, (np.full((H, W, 3), 200, np.uint8) for _ in range(15)))

    data = extract_poses(clip, fps=10.0)

    assert len(data.frames) == 5
    assert data.coverage == 0.0
