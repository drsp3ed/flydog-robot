"""Obstacle finder on drawn pictures. Needs numpy and opencv, no robot.

    python3 tests/test_floor.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ball_vision import BallDetector  # noqa: E402
from floor import LEARN_FRAMES, Floor  # noqa: E402
from simulate import Room  # noqa: E402


def picture(boxes=(), balls=None, light=0):
    room = Room(balls or {}, boxes)
    return cv2.resize(np.clip(room.draw().astype(int) + light, 0, 255).astype(np.uint8),
                      (320, 240), interpolation=cv2.INTER_AREA)


def leg(ahead, left, size=3):
    return (ahead + size / 2, left, size, size, 45)


class Obstacles(unittest.TestCase):
    def setUp(self):
        self.floor = Floor()
        while not self.floor.learn(picture()):
            pass

    def where(self, *args, **kwargs):
        self.floor.blocked = False
        return self.floor.look(picture(*args, **kwargs))["where"]

    def test_clear_floor(self):
        self.assertEqual(self.where(), "none")

    def test_distance(self):
        for cm, expected in ((30, "ahead"), (33, "ahead"), (38, "none"), (60, "none")):
            self.assertEqual(self.where([leg(cm, 0, 10)]), expected, cm)

    def test_sides(self):
        self.assertEqual(self.where([leg(28, 7)]), "left")
        self.assertEqual(self.where([leg(28, -7)]), "right")

    def test_beside_the_path_is_fine(self):
        for left in (16, -16):
            self.assertEqual(self.where([leg(25, left)]), "none")

    def test_bigger_path_once_blocked(self):
        box = [leg(40, 0, 10)]
        self.assertEqual(self.where(box), "none")
        self.floor.blocked = True
        self.assertEqual(self.floor.look(picture(box))["where"], "ahead")

    def test_ball_is_not_an_obstacle(self):
        small = picture(balls={"blue": (29, 0)})
        blue = BallDetector().detect(small)[0]["blue"]
        self.assertTrue(blue.is_circle)
        spot = ((blue.x + 1) * 160, (blue.y + 1) * 120, blue.radius_px)
        self.assertEqual(self.floor.look(small, [spot])["where"], "none")

    def test_follows_slow_light(self):
        for light in range(0, 60):
            self.assertEqual(self.floor.look(picture(light=light))["where"], "none", light)
        self.assertEqual(self.where([leg(28, 7)], light=59), "left")

    def test_patterned_floor_is_refused(self):
        floor, noisy = Floor(), np.zeros((240, 320, 3), np.uint8)
        noisy[:, ::2] = (0, 0, 255)
        with self.assertRaises(RuntimeError):
            for _ in range(LEARN_FRAMES):
                floor.learn(noisy)


if __name__ == "__main__":
    unittest.main()
