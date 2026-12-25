"""The whole chain with a pretend robot: drawn camera picture -> ball detector
-> brain_loop.py with the REAL fly brain -> motor guard -> pretend robot, which
really moves in a pretend room, so the next picture depends on the last command.

    python3 tests/simulate.py --engine ~/flydog/LIF-neuron-model-engine

Needs numpy, opencv and the built engine. Takes about a minute and a half. The room, the
ball size and the camera angle are guesses that give the 28 cm stop distance
measured in trial I09; walking is perfect here, unlike on the real robot.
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

# name: (balls as {colour: (ahead cm, left cm)}, seconds, walking speed)
SCENARIOS = {
    "nothing": ({}, 4, 2),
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
}


class Room:
    """Is both the camera and the actuator that the motor guard drives."""

    def __init__(self, balls):
        self.balls = balls
        self.x = self.y = self.heading = 0.0       # cm, cm, rad (positive = left)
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

    def move(self, x, yaw):
        with self.lock:
            self._advance()
            self.speed, self.yaw = x, yaw
            self.commands.append((time.monotonic(), x, yaw))

    def stop(self):
        self.move(0.0, 0.0)

    def view(self, colour):
        """(distance ahead, distance to the left) of a ball, seen by the robot."""
        dx, dy = self.balls[colour][0] - self.x, self.balls[colour][1] - self.y
        c, s = math.cos(self.heading), math.sin(self.heading)
        return dx * c + dy * s, -dx * s + dy * c

    def take(self):
        with self.lock:
            self._advance()
            image = np.full((480, 640, 3), 150, np.uint8)
            views = [(self.view(c), c) for c in self.balls]
        for (ahead, left), colour in sorted(views, reverse=True):
            if ahead > 1:
                scale = 320 / (ahead * HALF_VIEW)
                cv2.circle(image, (int(320 - left * scale), 280), int(BALL_CM * scale),
                           COLOURS[colour], -1)
        return image, time.monotonic()


def run(name, engine, python, port, folder):
    balls, seconds, speed = SCENARIOS[name]
    brain = subprocess.Popen([python, str(ROOT / "brain_loop.py"), "--engine", engine,
                              "--speed", str(speed), "--csv", str(folder / "brain.csv"),
                              "--see-port", str(port), "--move-port", str(port + 1)],
                             stdout=subprocess.PIPE, text=True)
    try:
        for line in brain.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError("brain_loop.py did not start")
        room = Room(balls)
        if name == "brain_dies":
            threading.Timer(2.0, brain.kill).start()
        args = SimpleNamespace(duration=seconds, csv=str(folder / "robot.csv"),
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
