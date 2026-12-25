"""Checks RosCamera and main() against a pretend rospy, since ROS is only on the robot.

    python3 tests/test_ros_camera.py
"""
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import robot_loop  # noqa: E402

handler = []


def message(age):
    stamp = time.time() - age
    return types.SimpleNamespace(header=types.SimpleNamespace(
        stamp=types.SimpleNamespace(to_sec=lambda: stamp)))


def subscriber(topic, kind, callback, **_):
    handler.append(callback)
    return types.SimpleNamespace(unregister=handler.clear)


rospy = types.SimpleNamespace(
    init_node=lambda *a, **k: None, Subscriber=subscriber,
    Time=types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_sec=time.time)))
picture = np.full((480, 640, 3), 150, np.uint8)
bridge = types.SimpleNamespace(
    CvBridge=lambda: types.SimpleNamespace(imgmsg_to_cv2=lambda msg, encoding: picture))
modules = {"rospy": rospy, "cv_bridge": bridge, "sensor_msgs": types.ModuleType("sensor_msgs"),
           "sensor_msgs.msg": types.SimpleNamespace(Image=object)}

with mock.patch.dict(sys.modules, modules):
    camera = robot_loop.RosCamera("/topic")
    assert camera.take() is None
    handler[0](message(0.1))
    image, observed = camera.take()
    assert 0.09 < time.monotonic() - observed < 0.15
    assert camera.take() is None, "the same picture must not be used twice"
    handler[0](message(0.9))
    assert camera.take() is None, "too old"
    handler[0](message(-1))
    assert camera.take() is None, "from the future"
    camera.close()

    running = True

    def feed():
        while running:
            if handler:
                handler[0](message(0.03))
            time.sleep(1 / 30)
    thread = threading.Thread(target=feed)
    thread.start()
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(
            sys, "argv", ["robot_loop.py", "--duration", "1.5", "--csv", folder + "/r.csv",
                          "--see-port", "17001", "--move-port", "17002"]):
        assert robot_loop.main() == 0       # no brain running: no commands, no movement
    running = False
    thread.join()
print("PASS")
