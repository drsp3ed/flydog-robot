"""The two small messages that travel between the robot container and the Pi host.

    robot_loop.py (container)  -- what the camera sees -->  brain_loop.py (host)
    robot_loop.py (container)  <-- how to move -----------  brain_loop.py (host)

Both are JSON over UDP on 127.0.0.1. "observed" is the moment the camera took
the picture, on the Pi's monotonic clock (host and container share it). It is
copied from the first message into the second, so everybody can see how old the
picture behind a command is.
"""
import json
import math

VERSION = 3            # 1: the older neural_perception.py, 2: no obstacles
SEE_PORT = 15001       # container -> host
MOVE_PORT = 15002      # host -> container
MAX_AGE = 0.75         # s, same as the motor guard
MAX_SPEED = 10.0       # cm/s, same as the motor guard
MAX_YAW = 0.25         # rad/s, same as the motor guard


OBSTACLE = ("off", "none", "left", "right", "ahead")   # "off" = nobody is looking


def _number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("bad number: %r" % (value,))
    return float(value)


def _header(message):
    if message["version"] != VERSION:
        raise ValueError("wrong message version: %r" % (message["version"],))
    if type(message["session"]) is not str or not message["session"]:
        raise ValueError("bad session")
    if type(message["seq"]) is not int or message["seq"] < 0:
        raise ValueError("bad seq")
    _number(message["observed"], 0, float(1 << 53))


def _read(data, check):
    """Bytes -> checked message. Anything wrong with it becomes a ValueError."""
    try:
        message = json.loads(data.decode())
        _header(message)
        check(message)
        return message
    except (KeyError, TypeError, UnicodeDecodeError) as error:
        raise ValueError("bad message: %r" % (error,))


def _check_seen(message):
    for colour in ("blue", "green"):
        ball = message[colour]
        if type(ball["found"]) is not bool or type(ball["circle"]) is not bool:
            raise ValueError("bad ball")
        _number(ball["x"], -1, 1)
        _number(ball["radius"], 0, 1)
    if message["obstacle"]["where"] not in OBSTACLE:
        raise ValueError("bad obstacle")
    _number(message["obstacle"]["pixels"], 0, 320 * 240)


def _check_move(message):
    _number(message["x_cms"], 0, MAX_SPEED)
    _number(message["yaw_rads"], -MAX_YAW, MAX_YAW)


def pack(message):
    return json.dumps(message, allow_nan=False).encode()


def read_seen(data):
    return _read(data, _check_seen)


def read_move(data):
    return _read(data, _check_move)


def newest(sock, read):
    """Empty the socket; return (newest good message or None, how many were bad).

    Old pictures are useless, so if several are waiting only the last one counts.
    """
    best, bad = None, 0
    while True:
        try:
            data = sock.recv(8192)
        except (BlockingIOError, InterruptedError):
            return best, bad
        try:
            best = read(data)
        except ValueError:
            bad += 1
