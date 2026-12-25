"""Layer AFTER the brain: turn DNa02 spikes into walking and turning.

DNa02 is a pair of neurons that steer the fly, one on each side of the body.
More spikes on the left one means "turn left", more on the right "turn right".
We only look at the difference, right minus left, in Hz.

No robot, camera or brain is needed to run this file; it is plain logic.
"""
import random
from collections import namedtuple

BLUE_HZ = 12.0         # blue: difference needed, in one frame
GREEN_HZ = 8.0         # green: difference needed, averaged over the scene
SPEED = 2.0            # cm/s
YAW = 0.25             # rad/s, positive = left

LEFT, RIGHT = 1, -1

Move = namedtuple("Move", "x_cms yaw_rads why")


class Decider:
    def __init__(self, speed=SPEED, yaw=YAW, rng=None):
        self.speed, self.yaw = speed, yaw
        self.rng = rng or random.Random()
        self.scene = None
        self.frames = 0         # brain frames since the scene changed
        self.total = 0.0        # sum of the differences used so far
        self.turn = 0           # LEFT, RIGHT or 0 = none chosen yet

    def _new_scene(self, scene):
        old, self.scene = self.scene, scene
        self.frames, self.total = 0, 0.0
        # Keep turning only while the same green ball passes the middle.
        # Green jumping from one side to the other means the old turn is wrong.
        same_green = (old is not None and old.startswith("green_")
                      and scene.startswith("green_")
                      and "green_centre" in (old, scene))
        if not same_green:
            self.turn = 0

    def _listen(self, diff_hz):
        """Update self.turn from the brain. Keeps the old turn if unclear."""
        self.frames += 1
        if self.frames == 1:
            return              # still contains the previous scene: ignore it
        if self.scene.startswith("blue_"):
            value, needed = diff_hz, BLUE_HZ
        else:
            self.total += diff_hz
            value, needed = self.total / (self.frames - 1), GREEN_HZ
        if abs(value) >= needed:
            self.turn = RIGHT if value > 0 else LEFT

    def decide(self, scene, diff_hz=None):
        """diff_hz = DNa02 right minus left; None if the brain was skipped."""
        if scene != self.scene:
            self._new_scene(scene)
        name = {LEFT: "left", RIGHT: "right", 0: ""}

        if scene in ("nothing", "blue_centre"):
            return Move(self.speed, 0.0, "walk straight")
        if scene in ("blue_close", "blue_lost", "green_unsure"):
            return Move(0.0, 0.0, "stop")

        if scene == "green_centre":
            if self.turn == 0:
                self.turn = self.rng.choice((LEFT, RIGHT))
            return Move(0.0, self.turn * self.yaw,
                        "turn %s on the spot" % name[self.turn])

        if diff_hz is None:
            raise ValueError("scene %s needs the brain" % scene)
        self._listen(diff_hz)

        if scene in ("blue_left", "blue_right"):
            if self.turn == 0:
                return Move(self.speed, 0.0, "walk straight, brain not sure yet")
            return Move(self.speed, self.turn * self.yaw,
                        "walk and turn %s" % name[self.turn])
        if scene in ("green_left", "green_right"):
            if self.turn == 0:
                return Move(0.0, 0.0, "wait, brain not sure yet")
            return Move(0.0, self.turn * self.yaw,
                        "turn %s on the spot" % name[self.turn])
        raise ValueError("unknown scene %r" % (scene,))
