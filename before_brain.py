"""Layer BEFORE the brain: turn what the camera sees into one "scene".

A scene is one word for the situation ("blue_left", "green_centre", ...). Only
six scenes need the fly brain, and for those the scene also says which eye
neurons to stimulate:

    blue_left / blue_right     -> LC10a on that side   (fly turns towards it)
    green_left / green_right   -> LC16 on that side    (fly turns away from it)
    obstacle_left / _right     -> LC4 on that side     (fly's alarm: it is close!)

No robot, camera or brain is needed to run this file; it is plain logic.
"""
import random

CENTRE_IN = 0.15       # |x| below this: the ball is in the middle
CENTRE_OUT = 0.20      # once in the middle, it must pass this to count as a side
CLOSE_IN = 0.063       # blue radius at which we stop (about 28 cm, from trial I09)
CLOSE_OUT = 0.057      # once stopped, blue must look smaller than this to go on
CONFIRM = 2            # frames before a ball is trusted
UNROUND = 3            # frames after which green counts even if it does not look round
GRACE = 2              # frames a trusted ball may vanish (glare) before it is gone
WAIT_AFTER_CLOSE = 2.0  # s to stand still if blue vanishes right in front of us
GO_CM = 40.0           # how far to walk past an obstacle before looking for blue again.
                       # The camera cannot see the last 20 cm, so do not turn back early

STIMULUS = {
    "blue_left": ("LC10a", "left"),
    "blue_right": ("LC10a", "right"),
    "green_left": ("LC16", "left"),
    "green_right": ("LC16", "right"),
    "obstacle_left": ("LC4", "left"),
    "obstacle_right": ("LC4", "right"),
}


class Ball:
    """Follows one colour over time, so one bad frame does not change the scene."""

    def __init__(self, unround_after=None):
        self.unround_after = unround_after      # None: a new ball must look round
        self.unround = 0                        # not-round frames in a row
        self.forget()

    def forget(self):
        self.count = 0          # frames seen
        self.missed = 0         # frames missing in a row
        self.x = self.radius = 0.0
        self.zone = None        # "left", "centre" or "right"

    def update(self, seen):
        trusted = self.count >= CONFIRM
        self.unround = self.unround + 1 if seen["found"] and not seen["circle"] else 0
        # A new ball must look round. A trusted ball may stop looking round,
        # because it is cut off when it reaches the edge of the picture.
        accepted = (seen["circle"] or trusted or
                    (self.unround_after is not None and self.unround >= self.unround_after))
        if seen["found"] and accepted:
            self.count += 1
            self.missed = 0
            self.x, self.radius = seen["x"], seen["radius"]
            middle = CENTRE_OUT if self.zone == "centre" else CENTRE_IN
            self.zone = ("centre" if abs(self.x) < middle
                         else "left" if self.x < 0 else "right")
        elif trusted and self.missed < GRACE:
            self.missed += 1    # keep the last position for a moment
        else:
            self.forget()

    @property
    def present(self):
        return self.count > 0


class SceneFinder:
    """Order of importance: standing at blue, obstacle, green, blue."""

    def __init__(self, speed=2.0, rng=None):
        self.go_time = GO_CM / speed
        self.rng = rng or random.Random()
        self.side = None            # side we chose for an obstacle straight ahead
        self.avoiding = False
        self.free_since = None      # when the way became free after an obstacle
        self.blue = Ball()
        # Half a green ball at the edge of the picture never looks round. If we
        # waited for that, we would stand still forever, so accept it after a moment.
        self.green = Ball(unround_after=UNROUND)
        self.close = False
        self.last_close = None

    def update(self, seen, now):
        """seen = one camera message, now = when that picture was taken (s)."""
        scene = self._balls(seen, now)
        where = seen["obstacle"]["where"]
        if scene in ("blue_close", "blue_lost"):
            self.avoiding, self.free_since = False, None
            return scene                # we have arrived and stand still: safe

        if where not in ("off", "none"):
            self.avoiding, self.free_since = True, None
            if where == "ahead":        # as with green: any side, but keep it
                self.side = self.side or self.rng.choice(("left", "right"))
            else:
                self.side = where
            return "obstacle_" + self.side
        self.side = None

        if scene.startswith("green_"):
            self.free_since = None
            return scene
        if self.avoiding:
            # Nothing in front any more: go there. Blue would pull us straight
            # back to the obstacle, so do not look at it for a moment.
            if self.free_since is None:
                self.free_since = now
            if now - self.free_since < self.go_time:
                return "go_past"
            self.avoiding, self.free_since = False, None
        return scene

    def _balls(self, seen, now):
        self.blue.update(seen["blue"])
        self.green.update(seen["green"])

        # Green always wins; blue is then not even shown to the brain.
        if self.green.present:
            self.close, self.last_close = False, None
            return "green_" + self.green.zone
        if seen["green"]["found"]:
            return "green_unsure"       # green but not round (yet): do not walk

        # Very close to blue: stop. Any shape counts, since a near ball is cut off.
        limit = CLOSE_OUT if self.close else CLOSE_IN
        blue = seen["blue"]
        if blue["found"]:
            self.close = blue["radius"] >= limit
        elif not self.blue.present:
            self.close = False
        if self.close:
            self.last_close = now
            return "blue_close"

        if (self.blue.count < CONFIRM and self.last_close is not None
                and now - self.last_close < WAIT_AFTER_CLOSE):
            # It was right in front of us a moment ago. One glimpse of it further
            # away is not enough to start walking; wait until it is trusted again.
            return "blue_lost"
        self.last_close = None
        return "blue_" + self.blue.zone if self.blue.present else "nothing"
