"""The whole chain with a pretend robot: drawn camera picture -> ball detector
-> brain_loop.py with the REAL fly brain -> motor guard -> pretend robot, which
really moves in a pretend room, so the next picture depends on the last command.

    python3 tests/simulate.py --engine ~/flydog/LIF-neuron-model-engine

Needs numpy, opencv and the built engine. Takes about four minutes. The room, the
ball size and the camera angle are guesses that give the 28 cm stop distance
measured in trial I09; walking is perfect here, unlike on the real robot. The
floor has one colour, so this does not prove that the real floor is recognised.
"""
import argparse
import csv
import math
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import robot_loop  # noqa: E402

BALL_CM = 2.5
HALF_VIEW = 0.695      # tangent of half the camera's viewing angle
COLOURS = {"blue": (200, 60, 20), "green": (40, 170, 40)}
CAMERA_CM = 11.0       # height of the camera
NOSE = 10.0            # cm from the middle of the robot to the camera
BODY = (11.0, 7.5)     # half the length and half the width of the robot

# name: (balls as {colour: (ahead cm, left cm)}, seconds, walking speed, boxes)
# A box is (ahead cm, left cm, length, width, height). Seen from the camera at the start.
SCENARIOS = {
    "nothing": ({}, 4, 2),
    "wander": ({}, 20, 6),                  # with --wander
    "blue_left": ({"blue": (45, 18)}, 11, 4),
    "blue_right": ({"blue": (45, -18)}, 11, 4),
    "blue_left_fast": ({"blue": (80, 30)}, 11, 10),
    "blue_centre": ({"blue": (45, 0)}, 7, 4),
    "green_left": ({"green": (45, 12)}, 7, 2),
    "green_right": ({"green": (45, -12)}, 7, 2),
    "green_centre": ({"green": (45, 0)}, 9, 2),
    "both_same_side": ({"blue": (45, 20), "green": (45, 12)}, 7, 2),
    "both_opposite": ({"blue": (45, -12), "green": (45, 12)}, 17, 2),
    "brain_dies": ({}, 5, 2),
    "leg_left": ({}, 14, 4, [(45, 5, 3, 3, 45)]),
    "leg_right": ({}, 14, 4, [(45, -5, 3, 3, 45)]),
    "box_ahead": ({}, 18, 4, [(55, 0, 20, 20, 15)]),
    "fast_box": ({}, 9, 10, [(75, 0, 20, 20, 15)]),
    "corner": ({}, 26, 4, [(60, 0, 4, 120, 50), (0, 45, 120, 4, 50)]),
    "chair_before_blue": ({"blue": (95, -8)}, 45, 4, [(45, 4, 3, 3, 45)]),
    "chair_left_green_right": ({"green": (50, -14)}, 24, 4, [(40, 9, 8, 8, 45)]),
}


class Room:
    """Is both the camera and the actuator that the motor guard drives."""

    def __init__(self, balls, boxes=()):
        self.balls, self.boxes = balls, boxes
        self.x, self.y, self.heading = -NOSE, 0.0, 0.0  # middle; rad, positive = left
        self.nearest = math.inf                         # cm between body and boxes
        self.speed = self.yaw = 0.0
        self.updated = time.monotonic()
        self.lock = threading.Lock()
        self.commands = []

    def _advance(self):
        now = time.monotonic()
        dt, self.updated = now - self.updated, now
        self.heading += self.yaw * dt
        self.x += self.speed * math.cos(self.heading) * dt
        self.y += self.speed * math.sin(self.heading) * dt
        for box in self.boxes:
            ahead, left = self._from_robot(*self._outline(box))
            gap = np.hypot(np.maximum(0, np.abs(ahead) - BODY[0]),
                           np.maximum(0, np.abs(left) - BODY[1]))
            self.nearest = min(self.nearest, float(gap.min()))

    @staticmethod
    def _outline(box):
        """Points around the foot of a box, 1 cm apart or less."""
        ahead, left, length, width, _ = box
        t = np.linspace(-0.5, 0.5, 121)
        side = np.full_like(t, 0.5)
        return (ahead + length * np.concatenate([t, t, side, -side]),
                left + width * np.concatenate([side, -side, t, t]))

    def _from_robot(self, x, y):
        dx, dy = x - self.x, y - self.y
        c, s = math.cos(self.heading), math.sin(self.heading)
        return dx * c + dy * s, -dx * s + dy * c

    def move(self, x, yaw):
        with self.lock:
            self._advance()
            self.speed, self.yaw = x, yaw
            self.commands.append((time.monotonic(), x, yaw))

    def stop(self):
        self.move(0.0, 0.0)

    def view(self, colour):
        """(distance ahead, distance to the left) of a ball, seen by the camera."""
        ahead, left = self._from_robot(*self.balls[colour])
        return ahead - NOSE, left

    def draw(self):
        """What the camera sees: wall above the horizon, floor below it."""
        image = np.full((480, 640, 3), 150, np.uint8)
        image[:240] = (90, 110, 120)
        things = [(self.view(c)[0], c) for c in self.balls]
        for box in self.boxes:
            ahead, left = self._from_robot(*self._outline(box))
            things.append((float(ahead.min()) - NOSE, (ahead - NOSE, left, box[4])))
        for distance, thing in sorted(things, key=lambda t: -t[0]):
            if isinstance(thing, str):
                ahead, left = self.view(thing)
                if ahead > 1:
                    scale = 320 / (ahead * HALF_VIEW)
                    cv2.circle(image, (int(320 - left * scale),
                                       int(240 + (CAMERA_CM - BALL_CM) * scale)),
                               int(BALL_CM * scale), COLOURS[thing], -1)
                continue
            ahead, left, height = thing
            keep = ahead > 1
            if not keep.any():
                continue
            scale = 320 / (ahead[keep] * HALF_VIEW)
            x = 320 - left[keep] * scale
            points = np.concatenate([np.stack([x, 240 + CAMERA_CM * scale], 1),
                                     np.stack([x, 240 + (CAMERA_CM - height) * scale], 1)])
            hull = cv2.convexHull(np.clip(points, -5000, 5000).astype(np.int32))
            cv2.fillConvexPoly(image, hull, (40, 50, 60))
        return image

    def take(self):
        with self.lock:
            self._advance()
            return self.draw(), time.monotonic()


def run(name, engine, python, port, folder):
    balls, seconds, speed, *boxes = SCENARIOS[name]
    brain = subprocess.Popen([python, str(ROOT / "brain_loop.py"), "--engine", engine,
                              "--speed", str(speed), "--csv", str(folder / "brain.csv"),
                              "--see-port", str(port), "--move-port", str(port + 1)]
                             + (["--wander"] if name == "wander" else []),
                             stdout=subprocess.PIPE, text=True)
    try:
        for line in brain.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError("brain_loop.py did not start")
        room = Room(balls, *boxes)
        if name == "brain_dies":
            threading.Timer(2.0, brain.kill).start()
        args = SimpleNamespace(duration=seconds, obstacles=True, csv=str(folder / "robot.csv"),
                               see_port=port, move_port=port + 1)
        code = robot_loop.loop(room, robot_loop.GuardedMotors(room), args)
    finally:
        if brain.poll() is None:
            brain.send_signal(signal.SIGTERM)
        brain.communicate(timeout=10)
    with open(folder / "brain.csv") as f:
        brain_rows = list(csv.DictReader(f))
    with open(folder / "robot.csv") as f:
        robot_rows = list(csv.DictReader(f))
    return room, code, brain_rows, robot_rows


def check(name, room, code, brain_rows, robot_rows):
    def expect(what, ok):
        if not ok:
            raise AssertionError(name + ": " + what)
    moves = [(float(r["x_cms"]), float(r["yaw_rads"])) for r in robot_rows]
    turns = {math.copysign(1, yaw) for _, yaw in moves if yaw}
    expect("commands arrived", len(moves) > 5)
    expect("every command accepted once moving",
           all(r["accepted"] == "1" for r in robot_rows if float(r["x_cms"]) or float(r["yaw_rads"])))
    expect("ends standing still", room.speed == room.yaw == 0)
    if name == "brain_dies":
        expect("guard noticed", code == 2)
        expect("walked before", any(x for x, _ in moves))
        last = [t for t, x, _ in room.commands if x][-1]
        expect("stopped within 1 s", room.commands[-1][0] - last < 1.0)
        return
    expect("guard never tripped", code == 0)
    if name == "nothing":
        expect("only walks straight", set(moves) == {(2.0, 0.0)})
    if name == "wander":
        expect("never stops walking", {x for x, _ in moves} == {6.0})
        expect("changes direction", any(yaw for _, yaw in moves))
        expect("the logs say so", all(r["why"].startswith("wander")
                                      for r in brain_rows + robot_rows if r["why"]))
    if name.startswith("blue"):
        ahead, left = room.view("blue")
        expect("stopped near blue (%.0f cm)" % math.hypot(ahead, left),
               20 < math.hypot(ahead, left) < 32 and moves[-1] == (0, 0))
        expect("facing blue", abs(left / ahead) < 0.35 * HALF_VIEW)
        if name != "blue_centre":
            expect("walked while turning", any(x and yaw for x, yaw in moves))
            side = 1 if name.startswith("blue_left") else -1
            expect("turned to the correct side first",
                   math.copysign(1, [yaw for _, yaw in moves if yaw][0]) == side)
    if room.boxes:
        spots = [r for r in brain_rows if r["scene"].startswith("obstacle")]
        print("   nearest to an obstacle: %.0f cm" % room.nearest)
        expect("saw the obstacle", spots)
        expect("never touched it", room.nearest > 2)
        expect("never walks towards it", all(float(r["x_cms"]) == 0 for r in spots))
        expect("found a free way", any(r["scene"] == "go_past" for r in brain_rows))
        first = [float(r["yaw_rads"]) for r in spots if float(r["yaw_rads"])][0]
        if name == "leg_left":
            expect("turned right", first < 0)
        if name == "leg_right":
            expect("turned left", first > 0)
        if name == "chair_before_blue":
            expect("reached blue in the end", brain_rows[-1]["scene"] == "blue_close")
        if name == "chair_left_green_right":
            turns = []
            for r in brain_rows:        # until the way is free for the first time
                if r["scene"] == "go_past":
                    break
                turns.append(float(r["yaw_rads"]))
            expect("turned one way only", len({t for t in turns if t}) == 1)
            seen = [r for r in brain_rows if r["scene"].startswith("green")]
            expect("never walks when it sees green", all(float(r["x_cms"]) == 0 for r in seen))
        return
    if "green" in room.balls:
        seen = [r for r in brain_rows if r["scene"].startswith("green")]
        expect("never walks when it sees green", all(float(r["x_cms"]) == 0 for r in seen))
        during = {math.copysign(1, float(r["yaw_rads"])) for r in seen if float(r["yaw_rads"])}
        if name == "both_opposite":     # weaves past green, then reaches blue
            expect("reached blue in the end", brain_rows[-1]["scene"] == "blue_close")
            return
        expect("turns one way only", len(during) == 1)
        if name != "green_centre":
            expect("away from green", during == {1.0 if name == "green_right" else -1.0})
        if name.startswith("green"):
            expect("green out of the way in the end", brain_rows[-1]["scene"] == "nothing")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--python", default=sys.executable, help="Python that has the engine")
    parser.add_argument("--only", choices=SCENARIOS)
    parser.add_argument("--port", type=int, default=16001)
    parser.add_argument("--keep", help="folder for the logs")
    args = parser.parse_args()
    failed = 0
    with tempfile.TemporaryDirectory() as temporary:
        for name in [args.only] if args.only else SCENARIOS:
            folder = Path(args.keep or temporary) / name
            folder.mkdir(parents=True)
            print("\n=== " + name, flush=True)
            result = run(name, args.engine, args.python, args.port, folder)
            try:
                check(name, *result)
                verdict = "PASS"
            except AssertionError as error:
                failed, verdict = failed + 1, "FAIL " + str(error)
            brain = [float(r["brain_ms"]) for r in result[2]]
            ages = [float(r["command_age_ms"]) for r in result[3]]
            print("%s  (brain max %.0f ms, picture to motor max %.0f ms)"
                  % (verdict, max(brain), max(ages)), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
