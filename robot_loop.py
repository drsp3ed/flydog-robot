#!/usr/bin/env python3
"""Runs in the ROBOT CONTAINER (ROS): camera out to the brain, commands back in.

    python3 robot_loop.py --duration 60

FAKE MOTORS ONLY. Commands go through the real checks of the motor guard, but
the guard drives a pretend robot that just remembers the last command. This
file contains no code that can reach the real motors.
"""
import argparse
import csv
import datetime
import math
import select
import signal
import socket
import threading
import time
import uuid

import guarded_motor_receiver_v3 as guard
import messages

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


def see(detector, image):
    results = detector.detect(image)[0]
    return {colour: dict(found=bool(d.found), circle=bool(d.found and d.is_circle),
                         x=max(-1.0, min(1.0, float(d.x))) if d.found else 0.0,
                         radius=min(1.0, float(d.radius)) if d.found else 0.0)
            for colour, d in results.items() if colour in ("blue", "green")}


def loop(camera, motors, args):
    """Returns 0 after a normal run, 2 if the guard had to stop the robot."""
    from ball_vision import BallDetector
    detector = BallDetector()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", args.move_port))
    sock.setblocking(False)
    brain = ("127.0.0.1", args.see_port)
    session, seq, last_command, last_why = uuid.uuid4().hex, 0, -1, None
    began = next_picture = time.monotonic()
    code = 0
    with open(args.csv, "x", newline="") as handle:
        log = csv.DictWriter(handle, FIELDS)
        log.writeheader()
        print("FAKE MOTORS: the robot will not move. Log: " + args.csv, flush=True)
        try:
            while time.monotonic() - began < args.duration:
                now = time.monotonic()
                if now >= next_picture:
                    packet = camera.take()
                    if packet is not None:
                        next_picture = now + PERIOD
                        image, observed = packet
                        seen = see(detector, image)
                        sock.sendto(messages.pack(dict(
                            version=messages.VERSION, session=session, seq=seq,
                            observed=observed, **seen)), brain)
                        seq += 1

                select.select([sock], [], [], 0.01)
                move, bad = messages.newest(sock, messages.read_move)
                if bad:
                    print("ignored %d unreadable command(s)" % bad, flush=True)
                if move and move["session"] == session and move["seq"] > last_command:
                    last_command = move["seq"]
                    age = time.monotonic() - move["observed"]
                    ok = motors.command(move["seq"], move["observed"],
                                        move["x_cms"], move["yaw_rads"])
                    log.writerow(dict(time_s=round(time.monotonic() - began, 3),
                                      seq=move["seq"], x_cms=move["x_cms"],
                                      yaw_rads=move["yaw_rads"], why=move.get("why", ""),
                                      command_age_ms=round(age * 1000, 1),
                                      accepted=int(ok), guard=motors.receiver.reason))
                    handle.flush()
                    if move.get("why") != last_why:
                        last_why = move.get("why")
                        print("%6.1fs  %s  (%.1f cm/s, %+.2f rad/s)" % (
                            time.monotonic() - began, last_why,
                            move["x_cms"], move["yaw_rads"]), flush=True)
                if motors.tripped:
                    print("GUARD STOPPED THE ROBOT: %s. Start again to continue."
                          % motors.receiver.reason, flush=True)
                    code = 2
                    break
        except KeyboardInterrupt:
            print("stopped")
        finally:
            motors.close()
            sock.close()
    print("Finished: %d pictures sent, last command answered picture %d"
          % (seq, last_command), flush=True)
    return code


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration", type=float, default=60.0, help="seconds")
    parser.add_argument("--topic", default="/usb_cam/image_raw")
    parser.add_argument("--config", default="hsv_config.json", help="ball colour settings")
    parser.add_argument("--csv", default="robot_" +
                        datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")
    parser.add_argument("--see-port", type=int, default=messages.SEE_PORT)
    parser.add_argument("--move-port", type=int, default=messages.MOVE_PORT)
    return parser.parse_args(argv)


def main():
    args = arguments()

    def terminated(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminated)

    import cv2
    from ball_vision import load_config
    cv2.setNumThreads(1)        # leave the processor to the brain
    print("ball colours: " + (args.config if load_config(args.config) else "defaults"))
    camera = RosCamera(args.topic)
    try:
        return loop(camera, GuardedMotors(), args)
    finally:
        camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
