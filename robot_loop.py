#!/usr/bin/env python3
"""Runs in the ROBOT CONTAINER (ROS): camera out to the brain, commands back in.

    python3 robot_loop.py --duration 60

Normally the motors are FAKE: commands go through the real checks of the motor
guard, but the guard drives a pretend robot that just remembers the last command.

With --live THE ROBOT MOVES. Only do that after the checklist in README.md, with
somebody next to the robot. It learns the floor colour at the start, so the floor
in front of it must be clear then. It does not see table edges or stairs or table legs.
"""
import argparse
import csv
import datetime
import math
import queue
import select
import signal
import socket
import threading
import time
import uuid

import guarded_motor_receiver_v3 as guard
import messages
from log_file import may_write

LIVE_SECONDS = 10.0    # default length of a live run
MAX_LIVE_SECONDS = 120.0
LEARN_SECONDS = 10.0   # give up if the floor is not learned by then
WRITER_SECONDS = 5.0   # how long we wait at the end for the files
MAX_PICTURES = 30      # saved per run
PERIOD = 0.2           # s between pictures (5 per second)
FIELDS = ["time_s", "seq", "x_cms", "yaw_rads", "why", "command_age_ms", "accepted", "guard"]


class RosCamera:
    """Newest picture from the ROS camera topic, with the time it was taken."""

    def __init__(self, topic):
        import rospy
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image
        self.rospy, self.bridge = rospy, CvBridge()
        self.lock, self.latest = threading.Lock(), None
        self.last_stamp = 0.0
        rospy.init_node("flydog_robot_loop", anonymous=True, disable_signals=True)
        self.sub = rospy.Subscriber(topic, Image, self._picture,
                                    queue_size=1, buff_size=2 ** 24)

    def _picture(self, msg):
        # Monotonic time first: any delay then makes the picture look older, not newer.
        received = time.monotonic()
        stamp = msg.header.stamp.to_sec()
        age = self.rospy.Time.now().to_sec() - stamp
        if not stamp or not math.isfinite(age) or not 0 <= age < messages.MAX_AGE:
            return
        with self.lock:
            if stamp > self.last_stamp:
                self.last_stamp = stamp
                self.latest = (msg, received - age)

    def take(self):
        """(picture, time taken), or None if there is nothing new."""
        with self.lock:
            packet, self.latest = self.latest, None
        if packet is None:
            return None
        return self.bridge.imgmsg_to_cv2(packet[0], "bgr8"), packet[1]

    def close(self):
        self.sub.unregister()


class GuardedMotors:
    """The guard's own checks and its 0.75 s timeout, around a fake actuator."""

    def __init__(self, actuator=None):
        self.actuator = actuator or guard.FakeActuator()
        self.receiver = guard.Receiver(self.actuator, threaded=True)
        self.session = None

    def command(self, seq, observed, x_cms, yaw_rads):
        if self.session is None:
            if x_cms == 0 and yaw_rads == 0:
                return False            # already standing still
            self.session = self.receiver.arm()      # once; never re-arms by itself
        return self.receiver.submit(self.session, seq, observed, x_cms, yaw_rads)

    @property
    def tripped(self):
        """True when the guard has stopped the robot because something was wrong."""
        return self.session is not None and not self.receiver.armed

    def close(self):
        self.receiver.close()


class Writer:
    """Does everything slow (files, terminal) in a second thread.

    An SD card or an SSH connection can block for a second now and then. If that
    happens in the main loop, no command reaches the guard and it stops the robot.
    """

    def __init__(self):
        self.jobs = queue.Queue()
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                job()
            except Exception as error:      # a full disk must not stop the robot
                print("could not save: %s" % error, flush=True)

    def do(self, job, *args, **kwargs):
        self.jobs.put(lambda: job(*args, **kwargs))

    def say(self, text):
        self.do(print, text, flush=True)

    def close(self):
        """Finish what is waiting. Call it only when the robot stands still."""
        self.jobs.put(None)
        self.thread.join(WRITER_SECONDS)


class Pauses:
    """Remembers why no command was sent for a while, to explain a guard stop."""

    def __init__(self, now):
        self.last_pass = self.last_picture = now
        self.passes, self.gaps = [], []     # (when, how long)

    def loop_pass(self, now):
        self.passes.append((now, now - self.last_pass))
        self.last_pass = now

    def picture(self, now, observed):
        self.gaps.append((now, observed - self.last_picture))
        self.last_picture = observed

    def explain(self, now, seconds=2.0):
        def longest(items):
            return max([length for when, length in items if now - when < seconds] or [0.0])
        self.loop_pass(now)
        return ("In the last %g s: longest pause of this program %.2f s, longest time between "
                "camera pictures %.2f s, newest picture %.2f s old."
                % (seconds, longest(self.passes[-1000:]), longest(self.gaps[-50:]),
                   now - self.last_picture))


class Album:
    """Saves the first picture and every new obstacle, to see WHY it turned."""

    def __init__(self, csv_name, writer):
        self.writer = writer
        self.name = csv_name[:-4] if csv_name.endswith(".csv") else csv_name
        self.count, self.last = 0, None

    def add(self, floor, small, where):
        new = self.last is None or (where != "none" and self.last == "none")
        self.last = where
        if new and self.count < MAX_PICTURES:
            import cv2
            self.writer.do(cv2.imwrite, "%s_%02d_%s.jpg" % (self.name, self.count, where),
                           floor.explain(small), [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.count += 1


def see(detector, image, floor=None, album=None):
    """One camera message: both balls, and what is in our way."""
    results, small, _ = detector.detect(image)
    if floor is None:
        obstacle = dict(where="off", pixels=0)
    else:
        balls = [((d.x + 1) * small.shape[1] / 2, (d.y + 1) * small.shape[0] / 2, d.radius_px)
                 for colour, d in results.items()
                 if colour in ("blue", "green") and d.found and d.is_circle]
        obstacle = floor.look(small, balls)
        if album:
            album.add(floor, small, obstacle["where"])
    seen = {colour: dict(found=bool(d.found), circle=bool(d.found and d.is_circle),
                         x=max(-1.0, min(1.0, float(d.x))) if d.found else 0.0,
                         radius=min(1.0, float(d.radius)) if d.found else 0.0)
            for colour, d in results.items() if colour in ("blue", "green")}
    return dict(seen, obstacle=obstacle)


def learn_floor(camera, detector):
    """Before anything moves: look at the clear floor for a moment."""
    from floor import LEARN_BOX, Floor
    floor, limit = Floor(), time.monotonic() + LEARN_SECONDS
    top, _, left, right = LEARN_BOX
    print("learning the floor colour: keep the floor in front of the robot clear", flush=True)
    while not floor.ready:
        if time.monotonic() > limit:
            raise RuntimeError("no camera pictures of a clear floor within %g s" % LEARN_SECONDS)
        packet = camera.take()
        if packet is None:
            time.sleep(0.01)
            continue
        results, small, _ = detector.detect(packet[0])
        if any(d.found and (d.y + 1) * small.shape[0] / 2 + d.radius_px > top
               and left - d.radius_px < (d.x + 1) * small.shape[1] / 2 < right + d.radius_px
               for d in results.values()):
            floor.samples = []          # a ball lies on the piece we learn from
            continue
        floor.learn(small)
    print("floor learned (colour %s, threshold %.0f)"
          % (floor.colour.round().astype(int).tolist(), floor.threshold), flush=True)
    return floor


def loop(camera, motors, args):
    """Returns 0 after a normal run, 2 if the guard had to stop the robot."""
    from ball_vision import BallDetector
    detector = BallDetector()
    try:
        floor = learn_floor(camera, detector) if args.obstacles else None
    except RuntimeError as error:
        print("NOT STARTED, nothing moved: %s" % error, flush=True)
        motors.close()
        return 2
    writer = Writer()
    album = Album(args.csv, writer)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", args.move_port))
    sock.setblocking(False)
    brain = ("127.0.0.1", args.see_port)
    session, seq, last_command, last_why = uuid.uuid4().hex, 0, -1, None
    began = next_picture = time.monotonic()
    pauses = Pauses(began)
    code = 0
    with open(args.csv, "w", newline="") as handle:
        log = csv.DictWriter(handle, FIELDS)
        log.writeheader()
        print(("LIVE: THE ROBOT WILL MOVE. Log: " if getattr(args, "live", False) else
               "FAKE MOTORS: the robot will not move. Log: ") + args.csv, flush=True)
        try:
            while time.monotonic() - began < args.duration:
                now = time.monotonic()
                pauses.loop_pass(now)
                if now >= next_picture:
                    packet = camera.take()
                    if packet is not None:
                        next_picture = now + PERIOD
                        image, observed = packet
                        pauses.picture(now, observed)
                        seen = see(detector, image, floor, album)
                        sock.sendto(messages.pack(dict(
                            version=messages.VERSION, session=session, seq=seq,
                            observed=observed, **seen)), brain)
                        seq += 1

                select.select([sock], [], [], 0.01)
                move, bad = messages.newest(sock, messages.read_move)
                if bad:
                    writer.say("ignored %d unreadable command(s)" % bad)
                if move and move["session"] == session and move["seq"] > last_command:
                    last_command = move["seq"]
                    age = time.monotonic() - move["observed"]
                    ok = motors.command(move["seq"], move["observed"],
                                        move["x_cms"], move["yaw_rads"])
                    writer.do(log.writerow, dict(time_s=round(time.monotonic() - began, 3),
                                        seq=move["seq"], x_cms=move["x_cms"],
                                        yaw_rads=move["yaw_rads"], why=move.get("why", ""),
                                        command_age_ms=round(age * 1000, 1),
                                        accepted=int(ok), guard=motors.receiver.reason))
                    writer.do(handle.flush)
                    if move.get("why") != last_why:
                        last_why = move.get("why")
                        writer.say("%6.1fs  %s  (%.1f cm/s, %+.2f rad/s)" % (
                            time.monotonic() - began, last_why,
                            move["x_cms"], move["yaw_rads"]))
                if motors.tripped:
                    writer.say("GUARD STOPPED THE ROBOT: %s. Start again to continue.\n%s"
                               % (motors.receiver.reason, pauses.explain(time.monotonic())))
                    code = 2
                    break
        except KeyboardInterrupt:
            print("stopped")
        except RuntimeError as error:
            print("STOPPED BY A PROBLEM: %s" % error, flush=True)
            code = 2
        finally:
            motors.close()
            sock.close()
            writer.close()
    print("Finished: %d pictures sent, last command answered picture %d"
          % (seq, last_command), flush=True)
    return code


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="REAL MOTORS: the robot moves")
    parser.add_argument("--duration", type=float,
                        help="seconds (default 60, or %g with --live)" % LIVE_SECONDS)
    parser.add_argument("--topic", default="/usb_cam/image_raw")
    parser.add_argument("--no-obstacles", dest="obstacles", action="store_false",
                        help="do not look for obstacles, only for balls")
    parser.add_argument("--config", default="hsv_config.json", help="ball colour settings")
    parser.add_argument("--csv", default="robot_" +
                        datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")
    parser.add_argument("--see-port", type=int, default=messages.SEE_PORT)
    parser.add_argument("--move-port", type=int, default=messages.MOVE_PORT)
    args = parser.parse_args(argv)
    if args.duration is None:
        args.duration = LIVE_SECONDS if args.live else 60.0
    if not 0 < args.duration or (args.live and args.duration > MAX_LIVE_SECONDS):
        parser.error("--duration must be above 0, and at most %g with --live" % MAX_LIVE_SECONDS)
    return args


def main():
    args = arguments()
    if not may_write(args.csv):     # before the camera and the guard are touched
        return 1

    # Ctrl+C, kill and a closed terminal all stop the robot properly. After the
    # first one, ignore the rest, so that a second Ctrl+C cannot interrupt that.
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def terminated(*_):
        for number in signals:
            signal.signal(number, signal.SIG_IGN)
        raise KeyboardInterrupt
    for number in signals:
        signal.signal(number, terminated)

    import cv2
    from ball_vision import load_config
    cv2.setNumThreads(1)        # leave the processor to the brain
    print("ball colours: " + (args.config if load_config(args.config) else "defaults"))
    camera = RosCamera(args.topic)
    try:
        if args.live:
            from ros_motors import RealMotors
            try:
                motors = RealMotors()
            except Exception as error:
                print("NOT STARTED, nothing moved: %s" % error, flush=True)
                return 2
        else:
            motors = GuardedMotors()
        return loop(camera, motors, args)
    finally:
        camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
