"""Finds obstacles in the camera picture: anything that is not floor, in our way.

The idea and the colour comparison are the teammate's FloorModel
(flydog_integrated_v1.py): learn the colour of the clear floor when the program
starts; later, everything with another colour is "not floor". It never knows what
a thing is, so a chair leg and a box are both just "an obstacle".

It must also STAND on the floor. Tape, a cable or a stain lies flat, so in the
picture it is a low stripe, while a box rises towards the horizon. The first lab
pictures (25 December) had false alarms from a strip of tape and a dark line.

New here is WHERE we look. The camera is low and looks straight ahead, so the
nearer a thing stands on the floor, the lower its foot is in the picture. We only
look at the piece of floor the robot is about to walk on:

        picture                 seen from above
    |            |              +--------+
    |____________|  horizon     |  path  |  35 cm long
    |   /~~~~\\   |              |        |  24 cm wide
    |  / path \\  |              +--------+
    | /        \\ |                robot

A wall 1 m away is therefore not an obstacle yet.
"""
import cv2
import numpy as np

# Geometry of the picture (320 x 240). ROUGH: the camera is about 11 cm high and
# looks level. The clear-floor recordings of 17 December fit a horizon near row 120.
WIDTH, HEIGHT = 320, 240
HORIZON = 120          # row
CAMERA_CM = 11.0       # height of the camera
FOCAL = 230.0          # pixels, same viewing angle as in tests/simulate.py

NEAR_CM = 35.0         # something in the path nearer than this is an obstacle
NEAR_HALF_CM = 12.0    # half the width of the path (the robot is about 15 cm wide)
CLEAR_CM = 45.0        # once there is an obstacle, a bigger path must be free
CLEAR_HALF_CM = 17.0
BOTTOM = 232           # ignore the last rows, the edge of the picture is unreliable

MIN_PIXELS = 150       # not-floor pixels in the path that count as an obstacle
MIN_BLOB = 120         # smaller spots are dirt or noise
SIDE = 0.2             # how much more must be on one side to call it that side

LEARN_FRAMES = 10
LEARN_BOX = (190, 225, 112, 208)    # rows, columns: the floor 24 to 36 cm ahead
MAX_THRESHOLD = 40.0
FOLLOW_LIGHT = 0.3     # how fast (per picture) the floor colour follows the light.
                       # In the lab the camera's own exposure moved the floor
                       # brightness between 153 and 219 within a minute
BRIGHTER, DARKER = 0.4, 0.2     # brightness counts less than colour, shadows least
STANDING = 0.35        # a thing 4 cm high fills 0.35 of the way from its foot to
                       # the horizon (4 / 11 cm, at any distance); lower = flat


def row_of(cm):
    """Picture row where the floor is `cm` in front of the camera."""
    return HORIZON + CAMERA_CM * FOCAL / cm


def path_mask(length_cm, half_cm):
    """True for the pixels that show the floor in our path."""
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]
    half = (rows - HORIZON) * half_cm / CAMERA_CM
    return ((rows >= row_of(length_cm)) & (rows < BOTTOM)
            & (np.abs(columns - WIDTH / 2) <= half))


class Floor:
    def __init__(self):
        self.near = path_mask(NEAR_CM, NEAR_HALF_CM)
        self.clear = path_mask(CLEAR_CM, CLEAR_HALF_CM)
        self.samples = []
        self.colour = self.threshold = None
        self.blocked = False
        self.found = np.zeros((HEIGHT, WIDTH), bool)    # not floor, in the last picture

    @staticmethod
    def _lab(small):
        if small.shape != (HEIGHT, WIDTH, 3):
            raise ValueError("unexpected picture size %r" % (small.shape,))
        return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    @staticmethod
    def _difference(pixels, colour):
        delta = pixels - colour
        delta[..., 0] *= np.where(delta[..., 0] > 0, BRIGHTER, DARKER)
        return np.sqrt(np.sum(delta * delta, axis=-1))

    @property
    def ready(self):
        return self.colour is not None

    def learn(self, small):
        """Show it LEARN_FRAMES pictures of clear floor. True when it is done."""
        top, bottom, left, right = LEARN_BOX
        self.samples.append(self._lab(small)[top:bottom, left:right].reshape(-1, 3))
        if len(self.samples) < LEARN_FRAMES:
            return False
        pixels = np.concatenate(self.samples)
        self.samples = []
        colour = np.median(pixels, axis=0)
        threshold = max(12.0, float(np.percentile(self._difference(pixels, colour), 95)) + 8)
        if threshold > MAX_THRESHOLD:
            raise RuntimeError("the floor in front of the robot is not one colour. "
                               "Clear it, or start somewhere else")
        self.colour, self.threshold = colour, threshold
        return True

    def not_floor(self, lab, balls):
        """Picture with 1 where we do not see floor. balls = [(x, y, radius)] in pixels."""
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        mask[HORIZON:] = self._difference(lab[HORIZON:], self.colour) > self.threshold
        for x, y, radius in balls:      # the brain already handles balls
            cv2.circle(mask, (int(x), int(y)), int(radius * 1.4 + 3), 0, -1)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        big = stats[:, cv2.CC_STAT_AREA] >= MIN_BLOB
        big[0] = False                  # label 0 is the background
        return big[labels]

    @staticmethod
    def standing(found, area):
        """Keep only the columns of `found` where something in `area` stands upright."""
        run = np.zeros(WIDTH, int)          # not-floor pixels in a row, going down
        upright = np.zeros(WIDTH, bool)
        for row in range(HORIZON, BOTTOM):
            run = np.where(found[row], run + 1, 0)
            upright |= area[row] & (run >= STANDING * (row - HORIZON + 1))
        return found & upright

    def look(self, small, balls=()):
        """Returns dict(where=..., pixels=...).

        where: "none", or the side of the picture with more obstacle: "left",
        "right", or "ahead" if both sides have about the same.
        """
        lab = self._lab(small)
        found = self.found = self.not_floor(lab, balls)
        path = self.clear if self.blocked else self.near
        pixels = int(np.count_nonzero(self.standing(found, path) & path))
        self.blocked = pixels >= MIN_PIXELS
        self._follow_light(lab)
        if not self.blocked:
            return dict(where="none", pixels=pixels)
        # Compare everything near, also beside the path, to turn to the emptier side.
        rows = slice(int(row_of(CLEAR_CM)), BOTTOM)
        near = np.zeros((HEIGHT, WIDTH), bool)
        near[rows] = True
        found = self.standing(found, near)
        left = np.count_nonzero(found[rows, :WIDTH // 2])
        right = np.count_nonzero(found[rows, WIDTH // 2:])
        balance = (right - left) / max(1, left + right)
        where = "ahead" if abs(balance) < SIDE else "right" if balance > 0 else "left"
        return dict(where=where, pixels=pixels)

    def explain(self, small):
        """The last picture, and again with "not floor" in red and our path in yellow."""
        image = small.copy()
        image[self.found] = (0, 0, 255)
        outline = cv2.findContours(self.near.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)[-2]
        return np.hstack([small, cv2.drawContours(image, outline, -1, (0, 255, 255), 1)])

    def _follow_light(self, lab):
        """Follow the colour of what still looks like floor right in front of us.

        Only pixels that pass as floor count, so a white cabinet is never learned.
        """
        top, bottom, left, right = LEARN_BOX
        pixels = lab[top:bottom, left:right].reshape(-1, 3)
        pixels = pixels[self._difference(pixels.copy(), self.colour) <= self.threshold]
        if len(pixels) > 500:
            self.colour = self.colour + FOLLOW_LIGHT * (np.median(pixels, axis=0) - self.colour)
