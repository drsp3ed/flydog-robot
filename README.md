# FlyDog robot code

Connects the camera to the fly brain, and the fly brain to the motors.
The brain engine itself lives in its own repo, `LIF-neuron-model-engine`.

**By default the motors are fake.** Only `robot_loop.py --live` moves the real robot;
read [Real motors](#real-motors) first. The brain has steered the real robot at
2 cm/s since 25 December 2026; higher speeds are only tested in simulation.

## How one picture becomes one movement

This happens 5 times per second:

1. **`robot_loop.py`** (robot container) takes a camera picture. `ball_vision.py`
   finds the blue and the green ball: where they are (x from -1 = left to +1 = right)
   and how big they look. It sends this to the Pi host.
2. **`before_brain.py`** (host) turns it into one *scene*, such as `blue_left`.
   If both balls are visible, blue is dropped here.
3. **`fly_brain.py`** (host) stimulates the eye neurons for that scene and runs
   0.1 s of brain time: LC10a for blue, LC16 for green, only on the ball's side.
4. **`after_brain.py`** (host) counts the spikes of the two DNa02 neurons.
   More spikes on the left = turn left, more on the right = turn right.
   It then chooses walking and turning.
5. **`guarded_motor_receiver_v3.py`** (container) checks the command. It refuses
   anything too fast, backwards or too old, and stops the robot if no fresh
   command arrives for 0.75 s.

`brain_loop.py` runs steps 2 to 4 on the host. `messages.py` describes the two
messages between host and container.

## What the robot does

| It sees | Who decides | Movement |
|---|---|---|
| nothing | code | walk straight |
| blue in the middle | code | walk straight |
| blue on a side | **brain** | walk and turn towards it |
| blue very close | code | stop |
| green on a side | **brain** | turn away on the spot |
| green in the middle | code | turn to a random side, and keep that side |
| both balls | as for green alone | as for green alone |

Details that are easy to miss:

- **First frame ignored.** After a scene change the brain still holds a bit of the
  old scene, so its first answer is not used. Until then: blue walks straight,
  green stands still.
- **How sure the brain must be.** Blue: 12 Hz difference in one frame. Green is
  weaker, so its difference is averaged since the scene changed and must reach 8 Hz.
- **Flicker.** A ball seen for 2 frames may vanish for 2 frames before we believe it is gone.
- **Edge of the middle.** The middle starts at |x| < 0.15 and ends at |x| > 0.20,
  so the scene does not jump back and forth at the border.
- **Blue vanishes right in front of us:** stand still for 2 s, then walk again.
  One glimpse of it further away does not count; it must be seen twice.
- **Green that is not round** (cut off by the picture edge, or not a ball at all):
  stop at once, and after 3 frames avoid it like a green ball.
- **Obstacles are not handled.** Use a clear floor.

The numbers are at the top of `before_brain.py` and `after_brain.py`.

## Run it on the Pi (fake motors)

The camera must be running. Copy the files into the container first, on the Pi host:

    docker cp ~/flydog/flydog-robot puppypi:/home/ubuntu/share/tmp/

Terminal 1, on the host, with the Python that runs the engine:

    cd ~/flydog/flydog-robot
    python3 brain_loop.py

Wait for `READY`. Terminal 2, in the container, (`docker exec -it puppypi bash`):

    source /opt/ros/noetic/setup.bash
    source /home/ubuntu/puppypi/devel/setup.bash
    cd /home/ubuntu/share/tmp/flydog-robot
    python3 robot_loop.py --duration 60

If you have tuned ball colours, add `--config /path/to/hsv_config.json`.
Hold a ball in front of the camera and read the decisions. Both programs write a
CSV log (`brain_*.csv`, `robot_*.csv`). `total_ms` in the brain log is the time
from picture to command; it must stay under 750.

If you see `GUARD STOPPED THE ROBOT: COMMAND_TIMEOUT`, no fresh command came for
0.75 s. The guard never restarts by itself: start `robot_loop.py` again.

## Tests

    python3 tests/test_logic.py         # rules of both layers, no brain needed
    python3 tests/test_ros_camera.py    # camera code with a pretend ROS
    python3 tests/test_ros_motors.py    # --live code with a pretend ROS, no motors
    python3 guarded_motor_receiver_v3.py --self-test
    python3 tests/simulate.py --engine ~/flydog/LIF-neuron-model-engine

The last one runs everything with the real brain and a pretend robot in a pretend room.

## Real motors

`robot_loop.py --live` uses `ros_motors.py` to talk to the real guard, which is a
separate program. The guard's V3 is the teammate's V2 with three changes: walking and
turning together is allowed, the timeout is 0.75 s instead of 0.5 s, and the walking
limit is 10 cm/s instead of 4 cm/s.

`guard.sh` stops the stock motor program and starts the guard, and puts everything
back afterwards. Only one program may own the motors, so never start either by hand.

**Every time:**

1. Use a clear, level floor. Somebody stands next to the robot, ready to use the
   physical stop. **It does not see obstacles or table edges.** Put the gamepad away.
2. In the container, in this folder, while somebody **holds the robot with its feet free**:

       bash guard.sh start
       bash guard.sh home

   The status must say `homed: true`, `armed: false` and `stop_error: null`.
3. Put the robot on the floor. On the host: `python3 brain_loop.py`, wait for `READY`.
4. In the container: `python3 robot_loop.py --live --duration 5`
5. When you are done, hold the robot with its feet free again: `bash guard.sh restore`

**The first time, in this order.** Go on only if the step before was right:

1. No ball, 5 s: it walks straight (about 10 cm) and stops.
2. Blue on the left: it must turn **left** while walking. If it turns right, stop
   testing: the sign of the turn is wrong.
3. Blue on the right, then green left, then green right.

**Speed.** The robot walks at 2 cm/s unless you start the brain with another speed,
for example `python3 brain_loop.py --speed 4`. The limit is 10 cm/s
(the robot's manual allows 20). Go up in steps
(4, then 6), because the faster it walks, the further it goes before it stops: at
10 cm/s it can still walk 7.5 cm if the guard has to stop it after 0.75 s.

To stop early: Ctrl+C in the `robot_loop.py` terminal, or `bash guard.sh stop`
in another one. If that does not work at once, use the physical stop.

A live run lasts 10 s unless you give `--duration` (at most 120). Ctrl+C stops the
robot. At the end it must print `Guard confirmed: robot stopped and disarmed.`
If it prints `STOP NOT CONFIRMED`, use the physical stop.

If the SSH connection drops, the program in the container may keep running until
`--duration` is over. The robot stops within 0.75 s if the camera, `robot_loop.py`
or `brain_loop.py` stops working. The guard cannot help if it crashes itself.
