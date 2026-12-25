"""Talks to the REAL motor guard over ROS. Used only by `robot_loop.py --live`.

The guard is its own program (guarded_motor_receiver_v3.py --live) and the only
one that touches the motors. We ask it for permission ("arm"), send it stamped
commands, and tell it to stop at the end ("disarm"). If this program crashes,
the guard stops the robot by itself after 0.75 s.

Follows RosTransport in the teammate's obstacle_controller_guarded_v2.py.
"""
import json
import threading
import time
from types import SimpleNamespace

import guarded_motor_receiver_v3 as guard
import messages

GUARD_SCRIPT = "guarded_motor_receiver_v3.py"
CALL_LIMIT = 1.0       # s we wait for an answer from the guard
CHECK_EVERY = 0.5      # s between "are you still fine?" questions


def with_limit(call, limit=CALL_LIMIT):
    """Run call(), but give up after `limit` s: ROS services can hang forever."""
    result = {}

    def work():
        try:
            result["value"] = call()
        except Exception as error:
            result["error"] = error
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(limit)
    if thread.is_alive():
        raise RuntimeError("the guard did not answer within %g s" % limit)
    if "error" in result:
        raise result["error"]
    return result["value"]


class RealMotors:
    """Same interface as GuardedMotors in robot_loop.py, but the robot moves.

    Create it after the ROS node exists. Raises RuntimeError if the guard is
    not exactly in the state we expect; nothing has moved by then.
    """

    def __init__(self):
        import rosgraph
        import rospy
        from geometry_msgs.msg import TwistStamped
        from std_srvs.srv import SetBool, Trigger
        self.rospy, self.twist = rospy, TwistStamped
        self.arm_service = lambda on: rospy.ServiceProxy(
            "/" + guard.NODE + "/arm", SetBool)(on)
        self.status_service = lambda: rospy.ServiceProxy(
            "/" + guard.NODE + "/status", Trigger)()
        self.session = None
        self.tried_to_arm = self.closed = self.disarmed = False
        self.receiver = SimpleNamespace(reason="NOT_ARMED")     # for the log
        self.problem = None

        graph = rosgraph.Master("/flydog_robot_loop_check").getSystemState()
        if guard.active_receiver_nodes(graph) != ["/" + guard.NODE]:
            raise RuntimeError("exactly one motor program must run: the guard. Found: %s"
                               % (guard.active_receiver_nodes(graph) or "none"))
        if any(topic == guard.TOPIC and owners for topic, owners in graph[0]):
            raise RuntimeError("another program is already sending commands to the guard")
        scripts = [owner["script"] for owner in guard.hardware_owner_processes()]
        if scripts != [GUARD_SCRIPT]:
            raise RuntimeError("the guard must be %s, found: %s"
                               % (GUARD_SCRIPT, scripts or "none"))
        status = self._status()
        if status["armed"] or not status["homed"]:
            raise RuntimeError("the guard must be homed and disarmed: %s" % status)
        self._check_healthy(status)

        self.publisher = rospy.Publisher(guard.TOPIC, TwistStamped, queue_size=1, latch=False)
        limit = time.monotonic() + 4
        while self.publisher.get_num_connections() != 1:
            if time.monotonic() > limit:
                self.publisher.unregister()
                raise RuntimeError("could not connect to the guard")
            time.sleep(0.02)
        self.finished = threading.Event()
        self.watcher = threading.Thread(target=self._watch, daemon=True)
        self.watcher.start()

    def _status(self):
        return json.loads(with_limit(self.status_service).message)

    @staticmethod
    def _check_healthy(status):
        if (status["build"] != guard.BUILD or status["stop_error"] is not None
                or status["watchdog_thread_running"] is not True):
            raise RuntimeError("the guard is not healthy: %s" % status)

    def _watch(self):
        """Ask the guard regularly whether it is still armed and healthy."""
        while not self.finished.wait(CHECK_EVERY):
            if self.session is None:
                continue
            try:
                status = self._status()
                self._check_healthy(status)
                self.receiver.reason = status["reason"]
                if not status["armed"]:
                    self.problem = status["reason"]
            except Exception as error:
                self.problem = "%s: %s" % (type(error).__name__, error)
            if self.problem:
                self.receiver.reason = self.problem
                return

    def _arm(self):
        self.tried_to_arm = True            # once; never re-arms by itself
        answer = with_limit(lambda: self.arm_service(True))
        if not answer.success:
            raise RuntimeError("the guard refused to arm: " + answer.message)
        data = json.loads(answer.message)
        if data["topic"] != guard.TOPIC or data["timeout_s"] != guard.TIMEOUT:
            raise RuntimeError("the guard uses other settings: " + answer.message)
        self.session = data["session"]
        self.receiver.reason = "ARMED"

    def command(self, seq, observed, x_cms, yaw_rads):
        """Send one command. True = sent (the guard still checks it itself)."""
        if self.closed or self.problem:
            return False
        if self.session is None:
            if x_cms == 0 and yaw_rads == 0:
                return False                # already standing still
            if self.tried_to_arm:
                return False
            self._arm()
        # ROS time first, monotonic second: any delay in between makes the
        # picture look older to the guard, never fresher than it is.
        ros_now = self.rospy.Time.now().to_sec()
        age = time.monotonic() - observed
        if not 0 <= age < messages.MAX_AGE:
            return False                    # too old; the guard's timeout takes over
        message = self.twist()
        message.header.seq = seq
        message.header.stamp = self.rospy.Time.from_sec(ros_now - age)
        message.header.frame_id = self.session
        message.twist.linear.x = x_cms / 100.0      # ROS uses m/s
        message.twist.angular.z = yaw_rads
        self.publisher.publish(message)
        return True

    @property
    def tripped(self):
        return self.problem is not None

    def close(self):
        """Stop and disarm. Says loudly if the guard does not confirm it."""
        if self.closed:
            return
        self.closed = True
        self.finished.set()
        if self.tried_to_arm:
            for _ in range(3):
                try:
                    answer = with_limit(lambda: self.arm_service(False))
                    status = self._status()
                    if (answer.success and not status["armed"]
                            and status["stop_error"] is None):
                        self.disarmed = True
                        break
                except Exception as error:
                    print("disarm failed: %s" % error, flush=True)
            print("Guard confirmed: robot stopped and disarmed." if self.disarmed else
                  "STOP NOT CONFIRMED. USE THE PHYSICAL STOP IF THE ROBOT MOVES.", flush=True)
        self.publisher.unregister()
