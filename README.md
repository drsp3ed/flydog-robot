# FlyDog robot code 2.0

Connects the camera to the fly brain, and the fly brain to the motors.
The brain engine itself lives in its own repo, `LIF-neuron-model-engine`.

**By default the motors are fake.** Only `robot_loop.py --live` moves the real robot;
read [Real motors](#real-motors) first. The brain has steered the real robot at
2 cm/s since 25 December 2026; higher speeds are only tested in simulation.

## How one picture becomes one movement

This happens 5 times per second:

1. **`robot_loop.py`** (robot container) takes a camera picture. `ball_vision.py`
   finds the blue and the green ball: where they are (x from -1 = left to +1 = right)
   and how big they look. `floor.py` checks whether the floor we are about to walk
   on is free. It sends this to the Pi host.
2. **`before_brain.py`** (host) turns it into one *scene*, such as `blue_left`.
   If both balls are visible, blue is dropped here. An obstacle comes before both.
3. **`fly_brain.py`** (host) stimulates the eye neurons for that scene and runs
   0.1 s of brain time: LC10a for blue, LC16 for green, LC4 for an obstacle, only
   on the side where the thing is.
4. **`after_brain.py`** (host) counts the spikes of the two DNa02 neurons.
   More spikes on the left = turn left, more on the right = turn right.
   For an obstacle it listens to the alarm neurons DNp04 instead: the one on the
   side of the danger fires, and the robot turns to the other side.
   It then chooses walking and turning.
5. **`guarded_motor_receiver_v3.py`** (container) checks the command. It refuses
   anything too fast, backwards or too old, and stops the robot if no fresh
   command arrives for 0.75 s.

`brain_loop.py` runs steps 2 to 4 on the host. `messages.py` describes the two
messages between host and container.

## What the robot does

| It sees | Who decides | Movement |
|---|---|---|
| nothing | code | walk straight (with `--wander`: see below) |
| blue in the middle | code | walk straight |
| blue on a side | **brain** | walk and turn towards it |
| blue very close | code | stop |
| green on a side | **brain** | turn away on the spot |
| green in the middle | code | turn to a random side, and keep that side |
| both balls | as for green alone | as for green alone |
| obstacle in the way | **brain** | turn away on the spot until the way is free, then go there |
| very close to blue, and an obstacle | code | stop: we have arrived |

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

**Obstacles:**

- **What is an obstacle?** Anything that does not have the colour of the floor and
  stands in our path: 24 cm wide and 35 cm long. Flat things (tape, a cable, anything
  under about 4 cm) are ignored. The floor colour is learned
  at the start of every run, so **the floor in front of the robot must be clear then.**
  Balls do not count.
- **Which side?** The side with more obstacle. If it is straight ahead: a random side.
  LC4 is stimulated on that side.
- **Then go there.** When a bigger path (34 x 45 cm) is free, it walks 40 cm straight
  and ignores blue. Otherwise blue would pull it back into the chair, which the
  camera can no longer see: it is blind for the last 20 cm.
  If blue is out of the picture after that, the robot does not search for it.
- **One direction only.** From the first obstacle until it has walked past, it keeps
  turning the same way, also if green or a second obstacle appears. Otherwise it
  would swing between a chair and a green ball for ever. While green is visible it
  never walks. After 40 s of turning without a free way it stops.
- **It cannot see** things of the same colour as the floor, table edges, stairs, or
  something beside or behind it. A sudden change of light can look like an obstacle.

The numbers are at the top of `before_brain.py`, `after_brain.py` and `floor.py`.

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
At the start the robot must look at clear floor, until it prints `floor learned`.
Then hold a ball or a box in front of the camera and read the decisions. Every new
obstacle is saved as a picture (`robot_*.jpg`): left what the camera saw, right the
same with red = not floor, yellow = our path.
`--no-obstacles` switches this off and only looks for balls. Both programs write a
CSV log (`brain_*.csv`, `robot_*.csv`). `total_ms` in the brain log is the time
from picture to command; it must stay under 750. If the file given with `--csv`
already exists, the program asks first (y/n) before it overwrites it.

If you see `GUARD STOPPED THE ROBOT: COMMAND_TIMEOUT`, no fresh command came for
0.75 s. The guard never restarts by itself: start `robot_loop.py` again.
The line below it says whether this program was stuck or the camera sent no pictures.

## Tests

    python3 tests/test_logic.py         # rules of both layers, no brain needed
    python3 tests/test_floor.py         # finds obstacles in drawn pictures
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
   physical stop. **It does not see table edges, and it can miss obstacles.** Put the gamepad away.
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
4. No ball, a box 60 cm ahead and a bit to the left, `--duration 30`: it must stop
   about 30 cm before the box, turn **right**, and walk past it. Then a box on the right.

**Wandering.** With `python3 brain_loop.py --wander` the robot does not walk
straight for ever when it sees nothing: every 3 to 6 seconds it changes direction by
a random angle of up to 30 degrees to either side, while walking on. A ball or an
obstacle ends that at once. In the CSV logs the `why` column then says
`wander, straight` or, for example, `wander, turn left 17 degrees`. The angle is what
was asked for; the real one is not measured. This is plain code, not the brain.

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
