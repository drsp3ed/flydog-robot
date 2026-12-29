#!/usr/bin/env python3
"""Runs on the Pi HOST: camera message in, fly brain, movement command out.

    python3 brain_loop.py

It has no access to the motors. It only sends "how to move" to robot_loop.py,
which passes it through the motor guard. Stop it with Ctrl+C.
"""
import argparse
import csv
import datetime
import select
import signal
import socket
import time

import messages
from after_brain import SPEED, Decider, Wanderer
from before_brain import STIMULUS, SceneFinder
from log_file import may_write

FIELDS = ["time_s", "seq", "blue_x", "blue_radius", "green_x", "green_radius",
          "obstacle", "obstacle_pixels", "scene",
          "left_hz", "right_hz", "x_cms", "yaw_rads", "why",
          "picture_age_ms", "brain_ms", "total_ms", "sent"]


class Pilot:
    """One camera message in, one movement out. All decisions are in here."""

    def __init__(self, brain, speed=SPEED, rng=None, wander=False):
        self.brain, self.speed, self.rng = brain, speed, rng
        self.wander = wander
        self.restart()

    def restart(self):
        self.finder = SceneFinder(self.speed, self.rng)
        self.decider = Decider(self.speed, rng=self.rng)
        self.wanderer = Wanderer(self.speed, rng=self.rng) if self.wander else None
        self.brain.restart()

    def step(self, seen):
        scene = self.finder.update(seen, seen["observed"])
        left = right = diff = None
        brain_ms = 0.0
        if scene in STIMULUS:
            left, right, brain_ms = self.brain.run(STIMULUS[scene])
            diff = right - left
        move = self.decider.decide(scene, diff)
        if self.wanderer:
            if scene == "nothing":
                move = self.wanderer.decide(seen["observed"])
            else:
                self.wanderer.reset()
        return scene, left, right, brain_ms, move

    def settle(self, scene):
        """In scenes without the brain, let it calm down AFTER we have answered."""
        if scene not in STIMULUS:
            self.brain.run(None)


def loop(pilot, args, clock=time.monotonic):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", args.see_port))
    sock.setblocking(False)
    robot = ("127.0.0.1", args.move_port)
    session, last_seq, last_line = None, -1, None
    began = clock()
    with open(args.csv, "w", newline="") as handle:
        log = csv.DictWriter(handle, FIELDS)
        log.writeheader()
        print("READY: waiting for the camera. Log: " + args.csv, flush=True)
        try:
            while True:
                select.select([sock], [], [], 1.0)
                seen, bad = messages.newest(sock, messages.read_seen)
                if bad:
                    print("ignored %d unreadable message(s)" % bad, flush=True)
                if seen is None:
                    continue
                age = clock() - seen["observed"]
                if not 0 <= age < messages.MAX_AGE:
                    continue
                if seen["session"] != session:      # robot_loop.py was started again
                    session, last_seq = seen["session"], -1
                    pilot.restart()
                    print("new robot session", flush=True)
                if seen["seq"] <= last_seq:
                    continue
                last_seq = seen["seq"]

                scene, left, right, brain_ms, move = pilot.step(seen)

                total = clock() - seen["observed"]
                sent = total < messages.MAX_AGE     # too old: say nothing
                if sent:
                    sock.sendto(messages.pack(dict(
                        version=messages.VERSION, session=session, seq=seen["seq"],
                        observed=seen["observed"], x_cms=move.x_cms,
                        yaw_rads=move.yaw_rads, why=move.why)), robot)
                pilot.settle(scene)

                row = dict(time_s=round(clock() - began, 3), seq=seen["seq"], scene=scene,
                           obstacle=seen["obstacle"]["where"],
                           obstacle_pixels=seen["obstacle"]["pixels"],
                           left_hz=left, right_hz=right, x_cms=move.x_cms,
                           yaw_rads=move.yaw_rads, why=move.why,
                           picture_age_ms=round(age * 1000, 1),
                           brain_ms=round(brain_ms, 1), total_ms=round(total * 1000, 1),
                           sent=int(sent))
                for colour in ("blue", "green"):
                    if seen[colour]["found"]:
                        row[colour + "_x"] = round(seen[colour]["x"], 3)
                        row[colour + "_radius"] = round(seen[colour]["radius"], 4)
                log.writerow(row)
                handle.flush()
                line = "%-13s -> %s" % (scene, move.why)
                if line != last_line:
                    pair = "DNp04" if scene.startswith("obstacle_") else "DNa02"
                    spikes = "" if left is None else "  %s L/R %.0f/%.0f Hz" % (pair, left, right)
                    print("%6.1fs  %s%s" % (row["time_s"], line, spikes), flush=True)
                    last_line = line
        except KeyboardInterrupt:
            print("stopped")
        finally:
            sock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", default="~/flydog/LIF-neuron-model-engine",
                        help="folder of the engine repo")
    parser.add_argument("--speed", type=float, default=SPEED, help="walking speed, cm/s")
    parser.add_argument("--wander", action="store_true",
                        help="with nothing in view, change direction now and then")
    parser.add_argument("--csv", default="brain_" +
                        datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")
    parser.add_argument("--see-port", type=int, default=messages.SEE_PORT)
    parser.add_argument("--move-port", type=int, default=messages.MOVE_PORT)
    args = parser.parse_args()
    if not 0 < args.speed <= messages.MAX_SPEED:
        parser.error("speed must be above 0 and at most %g cm/s" % messages.MAX_SPEED)
    if not may_write(args.csv):
        return 1

    def terminated(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminated)

    from fly_brain import FlyBrain
    print("loading the brain...", flush=True)
    loop(Pilot(FlyBrain(args.engine), args.speed, wander=args.wander), args)


if __name__ == "__main__":
    raise SystemExit(main())
