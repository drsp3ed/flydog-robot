"""Checks the --live code against the real rules of guard V3, with a pretend ROS.

The pretend ROS passes our messages to the guard's own Receiver and
StampedIngress, which drive a fake actuator. No motors, no ROS, no robot.

    python3 tests/test_ros_motors.py
"""
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import guarded_motor_receiver_v3 as guard  # noqa: E402
import messages  # noqa: E402
import robot_loop  # noqa: E402
import ros_motors  # noqa: E402

NODE = "/" + guard.NODE


class Stamp(float):
    def to_sec(self):
        return float(self)


class Ros:
    """The guard's arm/status services and its command topic, as in run_live()."""

    def __init__(self):
        self.actuator = guard.FakeActuator()
        self.moves = []
        move = self.actuator.move
        self.actuator.move = lambda x, yaw: (self.moves.append((round(x, 6), yaw)), move(x, yaw))
        self.receiver = guard.Receiver(self.actuator, threaded=True)
        self.ingress = guard.StampedIngress(self.receiver)
        self.homed, self.build, self.timeout = True, guard.BUILD, guard.TIMEOUT
        self.publishers, self.nodes = [], [NODE]
        self.owners = [dict(pid=1, script="guarded_motor_receiver_v3.py")]
        self.hang = self.refuse_disarm = False
        self.count = 0

    def service(self, name, _kind):
        def call(on=None):
            if self.hang:
                time.sleep(5)
            if name.endswith("/status"):
                return NS(success=True, message=json.dumps(dict(
                    self.receiver.status(), build=self.build, homed=self.homed)))
            self.ingress.reset()
            if on:
                return NS(success=True, message=json.dumps(dict(
                    session=self.receiver.arm(), timeout_s=self.timeout, topic=guard.TOPIC)))
            if not self.refuse_disarm:
                self.receiver.disarm()
            return NS(success=True, message="disarmed")
        return call

    def publish(self, message):
        self.count += 1
        message.header.seq = self.count         # real rospy overwrites it as well
        self.ingress.accept(message, time.time(), time.monotonic())

    def modules(self):
        def twist():
            zero = lambda: NS(x=0.0, y=0.0, z=0.0)  # noqa: E731
            return NS(header=NS(seq=0, stamp=None, frame_id=""),
                      twist=NS(linear=zero(), angular=zero()))
        publisher = NS(publish=self.publish, get_num_connections=lambda: 1,
                       unregister=lambda: None)
        rospy = NS(ServiceProxy=self.service, Publisher=lambda *a, **k: publisher,
                   Time=NS(now=lambda: Stamp(time.time()), from_sec=Stamp))
        state = [[(guard.TOPIC, self.publishers)] if self.publishers else [],
                 [(guard.TOPIC, self.nodes)] if self.nodes else [], []]
        return {"rospy": rospy,
                "rosgraph": NS(Master=lambda name: NS(getSystemState=lambda: state)),
                "geometry_msgs": types.ModuleType("geometry_msgs"),
                "geometry_msgs.msg": NS(TwistStamped=twist),
                "std_srvs": types.ModuleType("std_srvs"),
                "std_srvs.srv": NS(SetBool=None, Trigger=None)}


class Live(unittest.TestCase):
    def setUp(self):
        self.ros = Ros()
        self.addCleanup(self.ros.receiver.close)

    def motors(self):
        with mock.patch.dict(sys.modules, self.ros.modules()), mock.patch.object(
                guard, "hardware_owner_processes", lambda: self.ros.owners):
            motors = ros_motors.RealMotors()
        self.addCleanup(motors.close)
        return motors

    def test_drive_then_disarm(self):
        motors = self.motors()
        self.assertFalse(motors.command(0, time.monotonic(), 0.0, 0.0))
        self.assertFalse(self.ros.receiver.armed)       # a stop does not arm
        for seq, (x, yaw) in enumerate([(0.0, 0.25), (2.0, -0.25), (10.0, 0.0)], 1):
            time.sleep(0.01)                            # the first move may be a turn
            self.assertTrue(motors.command(seq, time.monotonic(), x, yaw))
            self.assertEqual(self.ros.moves[-1], (x, yaw))
        motors.close()
        self.assertTrue(motors.disarmed)
        self.assertFalse(self.ros.receiver.armed)
        self.assertEqual(self.ros.actuator.command, (0.0, 0.0))
        self.assertFalse(motors.command(9, time.monotonic(), 2.0, 0.0))

    def test_picture_age_reaches_the_guard(self):
        motors = self.motors()
        observed = time.monotonic() - 0.3
        motors.command(1, observed, 2.0, 0.0)
        self.assertAlmostEqual(self.ros.receiver.last_observed, observed, delta=0.02)
        self.assertFalse(motors.command(2, time.monotonic() - 0.8, 2.0, 0.0))

    def test_silence_stops_the_robot_and_never_rearms(self):
        motors = self.motors()
        motors.command(1, time.monotonic(), 2.0, 0.0)
        time.sleep(1.5)
        self.assertEqual(self.ros.actuator.command, (0.0, 0.0))
        self.assertTrue(motors.tripped)
        self.assertEqual(motors.receiver.reason, "COMMAND_TIMEOUT")
        self.assertFalse(motors.command(2, time.monotonic(), 2.0, 0.0))
        self.assertFalse(self.ros.receiver.armed)

    def test_refuses_to_start(self):
        for name, value in (("homed", False), ("build", "guarded_receiver_v2_status_1"),
                            ("nodes", []), ("nodes", [NODE, "/puppy_control"]),
                            ("publishers", ["/other"]), ("owners", []),
                            ("owners", [dict(pid=1, script="guarded_motor_receiver_v2.py")])):
            before = getattr(self.ros, name)
            setattr(self.ros, name, value)
            with self.assertRaises(RuntimeError, msg=name):
                self.motors()
            setattr(self.ros, name, before)
        self.ros.receiver.arm()
        with self.assertRaises(RuntimeError):
            self.motors()
        self.assertEqual(self.ros.moves, [])

    def test_other_timeout_is_refused_and_disarmed(self):
        self.ros.timeout = 0.5
        motors = self.motors()
        with self.assertRaises(RuntimeError):
            motors.command(1, time.monotonic(), 2.0, 0.0)
        motors.close()
        self.assertFalse(self.ros.receiver.armed)
        self.assertEqual(self.ros.moves, [])

    def test_unconfirmed_stop_is_reported(self):
        motors = self.motors()
        motors.command(1, time.monotonic(), 2.0, 0.0)
        self.ros.refuse_disarm = True
        motors.close()
        self.assertFalse(motors.disarmed)

    def test_hanging_guard(self):
        self.ros.hang = True
        with self.assertRaises(RuntimeError):
            self.motors()

    def test_whole_loop(self):
        """Camera picture -> robot_loop -> pretend brain -> real guard rules."""
        import numpy as np
        picture = np.full((480, 640, 3), 150, np.uint8)
        camera = NS(take=lambda: (picture, time.monotonic()))
        import socket
        brain = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        brain.bind(("127.0.0.1", 17011))
        brain.settimeout(3)

        def think():
            for _ in range(5):                  # answers five times, then "crashes"
                seen = messages.read_seen(brain.recv(8192))
                brain.sendto(messages.pack(dict(
                    version=messages.VERSION, session=seen["session"], seq=seen["seq"],
                    observed=seen["observed"], x_cms=2.0, yaw_rads=0.25, why="t")),
                    ("127.0.0.1", 17012))
        thread = threading.Thread(target=think)
        thread.start()
        with tempfile.TemporaryDirectory() as folder:
            args = robot_loop.arguments(["--live", "--csv", folder + "/r.csv",
                                         "--see-port", "17011", "--move-port", "17012"])
            self.assertEqual(args.duration, 10)
            motors = self.motors()
            self.assertEqual(robot_loop.loop(camera, motors, args), 2)
        thread.join()
        brain.close()
        self.assertEqual(self.ros.moves, [(2.0, 0.25)] * 5)
        self.assertTrue(motors.disarmed)

    def test_live_is_never_the_default(self):
        self.assertFalse(robot_loop.arguments([]).live)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            robot_loop.arguments(["--live", "--duration", "121"])


if __name__ == "__main__":
    unittest.main()
