"""Layer AFTER the brain: turn spikes into walking and turning.

DNa02 is a pair of neurons that steer the fly, one on each side of the body.
More spikes on the left one means "turn left", more on the right "turn right".
We only look at the difference, right minus left, in Hz.

DNp04 is the alarm pair, used for obstacles. It fires on the side where something
is close, so there we turn to the OTHER side.

No robot, camera or brain is needed to run this file; it is plain logic.
"""
import math
import random
from collections import namedtuple

BLUE_HZ = 12.0         # blue: difference needed, in one frame
GREEN_HZ = 8.0         # green: difference needed, averaged over the scene
ALARM_HZ = 40.0        # obstacle: difference needed, in one frame
MAX_TURN_FRAMES = 200  # 40 s of turning without finding a free way: give up
SPEED = 2.0            # cm/s
YAW = 0.25             # rad/s, positive = left

WANDER_DEG = 30.0      # --wander: biggest change of direction, to either side
WANDER_WAIT = (3.0, 6.0)   # --wander: seconds of straight walking in between

LEFT, RIGHT = 1, -1

Move = namedtuple("Move", "x_cms yaw_rads why")


class Wanderer:
    """Optional (--wander): what to do while there is nothing to see.

    Walk straight for a few seconds, then change direction by a random angle
    while walking on, and so on. The brain has no part in this. The angle is what
    we ask for (turning speed x time); the real one depends on the legs and floor.
    """

    def __init__(self, speed=SPEED, yaw=YAW, rng=None):
        self.speed, self.yaw = speed, yaw
        self.rng = rng or random.Random()
        self.reset()

    def reset(self):
        """Something came into view: forget the plan, start again afterwards."""
        self.until = None       # when the current part ends
        self.angle = 0.0        # degrees, positive = left, 0 = walking straight

    def decide(self, now):
        """now = when the picture was taken (s)."""
        if self.until is None:
            self.until = now + self.rng.uniform(*WANDER_WAIT)
        elif now >= self.until:
            if self.angle:
                self.angle = 0.0
                self.until = now + self.rng.uniform(*WANDER_WAIT)
            else:
                self.angle = self.rng.uniform(-WANDER_DEG, WANDER_DEG)
                self.until = now + math.radians(abs(self.angle)) / self.yaw
        if not self.angle:
            return Move(self.speed, 0.0, "wander, straight")
        side = LEFT if self.angle > 0 else RIGHT
        return Move(self.speed, side * self.yaw, "wander, turn %s %.0f degrees"
                    % ("left" if side == LEFT else "right", abs(self.angle)))


class Decider:
    def __init__(self, speed=SPEED, yaw=YAW, rng=None):
        self.speed, self.yaw = speed, yaw
        self.rng = rng or random.Random()
        self.scene = None
        self.frames = 0         # brain frames since the scene changed
        self.total = 0.0        # sum of the differences used so far
        self.turn = 0           # LEFT, RIGHT or 0 = none chosen yet
        self.avoiding = False   # an obstacle was part of this turn
        self.turned = 0         # frames spent turning since the first obstacle

    def _new_scene(self, scene):
        old, self.scene = self.scene, scene
        self.frames, self.total = 0, 0.0
        if self._keep_direction(old, scene):
            return
        # Keep turning only while the same green ball passes the middle.
        # Green jumping from one side to the other means the old turn is wrong.
        same_green = (old is not None and old.startswith("green_")
                      and scene.startswith("green_")
                      and "green_centre" in (old, scene))
        if not same_green:
            self.turn = 0

    def _keep_direction(self, old, scene):
        """With an obstacle in the story, keep turning the same way.

        A chair on the left and green on the right would otherwise send us back
        and forth between them for ever. So the first direction stays until the
        way is free AND we have walked past ("go_past").
        """
        in_the_way = scene.startswith(("obstacle_", "green_"))
        if scene.startswith("obstacle_") and not self.avoiding:
            self.avoiding, self.turned = True, 0
            if not (old or "").startswith("green_"):
                self.turn = 0           # blue's turn means nothing here
            return True                 # already turning away from green: go on
        if self.avoiding and (in_the_way or scene == "go_past"):
            return True
        self.avoiding = False
        return False

    def _listen(self, diff_hz):
        """Update self.turn from the brain. Keeps the old turn if unclear."""
        self.frames += 1
        if self.scene.startswith("obstacle_"):
            # DNp04 is silent in all other scenes, so its first answer is good.
            if self.turn == 0 and abs(diff_hz) >= ALARM_HZ:
                self.turn = LEFT if diff_hz > 0 else RIGHT      # away from the alarm
            return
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
        """diff_hz = right minus left of the pair we listen to; None if brain skipped."""
        if scene != self.scene:
            self._new_scene(scene)
        name = {LEFT: "left", RIGHT: "right", 0: ""}

        if scene in ("nothing", "blue_centre"):
            return Move(self.speed, 0.0, "walk straight")
        if scene == "go_past":
            self.turned = 0
            return Move(self.speed, 0.0, "way is free, walk past the obstacle")
        if scene in ("blue_close", "blue_lost", "green_unsure"):
            return Move(0.0, 0.0, "stop")

        if self.avoiding:
            if diff_hz is not None and scene.startswith("obstacle_"):
                self._listen(diff_hz)
            if self.turn == 0:
                return Move(0.0, 0.0, "wait, brain not sure yet")
            self.turned += 1
            if self.turned > MAX_TURN_FRAMES:
                return Move(0.0, 0.0, "stop, no free way found")
            return Move(0.0, self.turn * self.yaw,
                        "turn %s on the spot, obstacle" % name[self.turn])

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
