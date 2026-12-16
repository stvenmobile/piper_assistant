"""
Does the head settle on someone sitting still? The real tracker and follower with a simulated camera (lag, frame
rate, missed detections) and pan servo. 2026-12-16: the head swung back and forth past Steve, about 30 times.

Version 1.0.0 - created 2026-12-16, last modified 2026-12-16
"""
import math
import random
from collections import deque

import pytest

from piper_brain.config import DEFAULTS
from piper_vision.follow import FollowConfig, Follower
from piper_vision.tracker import Tracker

F = DEFAULTS["vision"]["follow"]


def swing(distance_m, fps, lag_s, gain=F["gain"], check_fresh=True, bearing=12.0, seconds=30.0) -> tuple[float, float]:
    """(how far the head still moves after 10 s, how far off it ends up), in degrees. A person `bearing` to the left."""
    rnd, dt = random.Random(1), 0.002
    tracker = Tracker(1280, 720, 70.4, 0.8)
    follower = Follower(FollowConfig(gain=gain, pan_limits=(-60, 60), home=(0, 0)))
    top, acc = F["speed"] * 360 / 4096, F["acc"] * 100 * 360 / 4096
    face = 0.16 * tracker.f / distance_m
    pos = vel = goal = t = next_frame = last_follow = 0.0
    past, late = deque([0.0], maxlen=int(lag_s / dt) + 1), []
    while t < seconds:
        want = math.copysign(min(top, math.sqrt(2 * acc * abs(goal - pos))), goal - pos) if abs(goal - pos) > 0.05 else 0
        vel += max(-acc * dt, min(acc * dt, want - vel))
        pos += vel * dt
        t += dt
        past.append(pos)
        if t < next_frame:
            continue
        next_frame += 1 / fps
        angle = past[0] - bearing                               # where the camera saw them, `lag_s` ago (+ = right)
        boxes = []
        if abs(angle) < 33 and rnd.random() > 0.03:
            cx = 640 + tracker.f * math.tan(math.radians(angle)) + rnd.gauss(0, 2)
            boxes = [(cx - face / 2, 360 - face / 2, face, face, 0.9)]
        target = tracker.update(boxes, t)
        if t - last_follow >= 1 / F["rate_hz"]:
            last_follow = t
            h = tracker.angles(target)[0] if target else None
            fresh = not check_fresh or target is None or target.box is not None
            g = follower.update(t, pos, 0.0, h, None if h is None else 0.0, fresh=fresh)
            goal = g[0] if g else goal
        if t > 10:
            late.append(pos)
    return max(late) - min(late), abs(pos - bearing)


@pytest.mark.parametrize("distance_m", [1.0, 2.0])
@pytest.mark.parametrize("fps", [25, 12, 7])
@pytest.mark.parametrize("lag_s", [0.1, 0.2, 0.3])
def test_the_head_settles_on_someone_sitting_still(distance_m, fps, lag_s):
    moving, off = swing(distance_m, fps, lag_s)
    assert moving < 3 and off < 4


def test_the_old_way_did_swing():
    """So the test above would catch it coming back."""
    assert swing(2.0, 12, 0.2, gain=0.6, check_fresh=False)[0] > 40


def test_a_stale_position_never_steers_but_nobody_still_sends_the_head_home():
    f = Follower(FollowConfig(home=(0.0, 0.0), home_after_s=4.0))
    assert f.update(0.0, 10.0, 0.0, 20.0, 0.0) is not None
    assert f.update(0.1, 10.0, 0.0, 20.0, 0.0, fresh=False) is None
    assert f.update(1.0, 10.0, 0.0, None, None) is None
    assert f.update(4.1, 10.0, 0.0, None, None) == (0.0, 0.0)
