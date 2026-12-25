#!/usr/bin/env python3
"""FlyDog receiver candidate. Default/self-test/audit modes have NO motor access.

V3 = the reviewed V2 with three changes the team asked for on 24 and 25 December 2026:
  1. walking forward and turning at the same time is allowed
  2. the timeout is 0.75 s instead of 0.5 s
  3. the walking limit is 10 cm/s instead of 4 cm/s
Every other check is the same as in V2. V2 itself is not modified.

  python3 guarded_motor_receiver_v3.py --self-test
  python3 guarded_motor_receiver_v3.py --audit-source /path/to/puppy.py

Only --live imports ROS and the vendor SDK. Do not use --live during dry-run
verification. Hardware startup executes the stock posture/servo initialization;
it requires a supported robot and an independent physical stop. Startup refuses
a registered stock receiver. The original source and launch files are never
written. Live support is a candidate pending on-robot validation, not a certified
safety device; receiver death, OS failure and blocking SDK calls are not covered.

Live input: /flydog/guarded_velocity, geometry_msgs/TwistStamped, SI units.
header.frame_id must contain the session returned by the private arm service.
header.seq and stamp must increase. Source age must remain below 0.75 seconds.
Forward limit 0.10 m/s; yaw limit 0.25 rad/s, alone or while walking; no reverse.
The independent receiver timer uses monotonic time, not ROS simulation time.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import site
import sys
import threading
import time
from types import SimpleNamespace
import uuid

TIMEOUT = .75
TICK = .02
NODE = 'puppy_control_guarded'
TOPIC = '/flydog/guarded_velocity'
KNOWN_SOURCE_SHA256 = 'a091d1fd0b1a1e23b668f54837aa11d3bd800028dc3b79c6e782534bb5763966'
DEFAULT_SOURCE = '/home/ubuntu/puppypi/src/puppy_control/scripts/puppy.py'
BUILD = 'guarded_receiver_v3_status_2'


def dependency_report():
    """Locate prerequisites and import pure math packages, never the motor SDK."""
    required = ('numpy', 'transforms3d', 'rospy', 'arm_kinematics',
                'ros_robot_controller', 'geometry_msgs', 'sensor_msgs',
                'std_msgs', 'std_srvs', 'puppy_control')
    found = {}
    for name in required:
        try:
            spec = importlib.util.find_spec(name)
            found[name] = str(spec.origin) if spec is not None else None
        except (ImportError, ValueError):
            found[name] = None
    import_errors = {}
    for name in ('numpy', 'transforms3d'):
        if found[name] is not None:
            try:
                importlib.import_module(name)
            except Exception as error:
                import_errors[name] = type(error).__name__+': '+str(error)
    return dict(mode='software dependency check; motor SDK not imported',
                python=sys.executable, user_site=site.getusersitepackages(),
                modules=found, import_errors=import_errors,
                missing=[name for name, origin in found.items()
                         if origin is None or name in import_errors])


class Receiver:
    """Single owner, expiring source observations, serialized actuator access."""
    def __init__(self, actuator, clock=time.monotonic, threaded=False):
        self.actuator = actuator
        self.clock = clock
        self.lock = threading.RLock()
        self.armed = False
        self.closed = False
        self.session = None
        self.reason = 'DISARMED'
        self.stop_error = None
        self.deadline = None
        self.last_observed = None
        self.last_sequence = -1
        self.accepted_nonzero_requests = 0
        self.last_stop_requested = None
        self.last_stop_completed = None
        self.timeout_stop_requested_age_ms = None
        self.timeout_stop_completed_age_ms = None
        self.stop_event = threading.Event()
        self.thread = None
        with self.lock:
            self._safe_stop()
        if threaded:
            self.thread = threading.Thread(target=self._watch, daemon=True)
            self.thread.start()

    def _safe_stop(self):
        try:
            self.last_stop_requested = self.clock()
            self.last_stop_completed = None
            self.actuator.stop()
            self.last_stop_completed = self.clock()
            self.stop_error = None
            return True
        except Exception as error:
            self.stop_error = type(error).__name__+': '+str(error)
            self.reason = 'ACTUATOR_STOP_FAILED'
            self.armed = False
            return False

    def _trip(self, reason):
        self.armed = False
        self.session = None
        self.deadline = None
        self.reason = reason
        success = self._safe_stop()
        self.timeout_stop_requested_age_ms = None
        self.timeout_stop_completed_age_ms = None
        if reason == 'COMMAND_TIMEOUT' and self.last_observed is not None and success:
            self.timeout_stop_requested_age_ms = (self.last_stop_requested-self.last_observed)*1000
            self.timeout_stop_completed_age_ms = (self.last_stop_completed-self.last_observed)*1000

    def arm(self):
        with self.lock:
            if self.closed or not self._safe_stop():
                return None
            now = self.clock()
            if not math.isfinite(now):
                self._trip('INVALID_CLOCK')
                return None
            self.armed = True
            self.session = uuid.uuid4().hex
            self.last_sequence = -1
            self.last_observed = None
            self.accepted_nonzero_requests = 0
            self.timeout_stop_requested_age_ms = None
            self.timeout_stop_completed_age_ms = None
            self.deadline = now+TIMEOUT
            self.reason = 'ARMED_WAITING_FOR_FRESH_REQUEST'
            return self.session

    def disarm(self, reason='DISARMED'):
        with self.lock:
            self._trip(reason)

    def _expire(self, now):
        if not math.isfinite(now):
            self._trip('INVALID_CLOCK')
        elif self.armed and now >= self.deadline:
            self._trip('COMMAND_TIMEOUT')
        elif self.armed and self.last_observed is not None and now < self.last_observed:
            self._trip('INVALID_CLOCK')

    def submit(self, session, sequence, observed, x_cms, yaw_rads):
        with self.lock:
            now = self.clock()
            self._expire(now)
            if self.closed or not self.armed:
                return False
            try:
                valid = (session == self.session and type(sequence) is int
                         and 0 <= sequence <= 0xffffffff
                         and all(math.isfinite(v) for v in (observed, x_cms, yaw_rads))
                         and 0 <= now-observed < TIMEOUT
                         and 0 <= x_cms <= 10 and abs(yaw_rads) <= .25)
            except (TypeError, ValueError):
                valid = False
            if not valid:
                self._trip('INVALID_REQUEST')
                return False
            if (sequence <= self.last_sequence or
                    (self.last_observed is not None and observed <= self.last_observed)):
                self._trip('REPLAYED_OR_REORDERED_REQUEST')
                return False
            self.last_sequence = sequence
            self.last_observed = observed
            self.deadline = observed+TIMEOUT
            try:
                if x_cms == 0 and yaw_rads == 0:
                    self.actuator.stop()
                else:
                    self.actuator.move(x_cms, yaw_rads)
                    self.accepted_nonzero_requests += 1
            except Exception:
                self._trip('ACTUATOR_COMMAND_FAILED')
                return False
            self.reason = 'FRESH_REQUEST'
            return True

    def poll(self):
        with self.lock:
            self._expire(self.clock())
            if self.stop_error:
                self._safe_stop()

    def status(self):
        with self.lock:
            return dict(armed=self.armed, reason=self.reason, stop_error=self.stop_error,
                        last_sequence=self.last_sequence,
                        accepted_nonzero_requests=self.accepted_nonzero_requests,
                        watchdog_thread_running=self.thread is not None and self.thread.is_alive(),
                        timeout_stop_requested_age_ms=self.timeout_stop_requested_age_ms,
                        timeout_stop_completed_age_ms=self.timeout_stop_completed_age_ms)

    def _watch(self):
        while not self.stop_event.wait(TICK):
            try:
                self.poll()
            except Exception:
                with self.lock:
                    self._trip('WATCHDOG_ERROR')

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self._trip('CLOSED')
        self.stop_event.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(1)


class FakeActuator:
    """All self-tests use only this object or a mock of the vendor callback."""
    def __init__(self):
        self.command = (0., 0.)
        self.stopped = threading.Event()
        self.stopped_at = None

    def move(self, x, yaw):
        self.command = (x, yaw)
        self.stopped.clear()

    def stop(self):
        self.command = (0., 0.)
        self.stopped_at = time.monotonic()
        self.stopped.set()


class StampedIngress:
    """Validate the ROS-shaped message without importing ROS or the vendor SDK."""
    def __init__(self, receiver):
        self.receiver = receiver
        self.last_stamp = None

    def reset(self):
        self.last_stamp = None

    def accept(self, message, now_ros, received_mono):
        receiver = self.receiver
        with receiver.lock:
            if not receiver.armed:
                return False
            try:
                stamp = message.header.stamp.to_sec()
                age = now_ros-stamp
                twist = message.twist
                other = (twist.linear.y, twist.linear.z, twist.angular.x, twist.angular.y)
                valid = (math.isfinite(stamp) and stamp > 0 and math.isfinite(age)
                         and 0 <= age < TIMEOUT and all(value == 0 for value in other)
                         and (self.last_stamp is None or stamp > self.last_stamp))
            except (TypeError, ValueError, AttributeError):
                valid = False
            if not valid:
                receiver.disarm('INVALID_OR_REPEATED_SOURCE_STAMP')
                return False
            # received_mono must be sampled BEFORE reading ROS time. Cached ROS
            # age must never renew an old request if this callback gets delayed.
            observed = received_mono-age
            if receiver.submit(message.header.frame_id, message.header.seq, observed,
                               twist.linear.x*100., twist.angular.z):
                self.last_stamp = stamp
                return True
            return False


def fake_sender(connection, session):
    sequence = 0
    try:
        while True:
            connection.send((session, sequence, time.monotonic(), 4., 0.))
            sequence += 1
            time.sleep(.1)
    except (OSError, EOFError):
        pass


def sender_death_test():
    """Receiver timer continues while a separate sender is forcibly killed."""
    context = mp.get_context('spawn')
    incoming, outgoing = context.Pipe(duplex=False)
    actuator = FakeActuator()
    receiver = Receiver(actuator, threaded=True)
    child = None
    try:
        # Start the child before arming to exclude interpreter startup delay.
        child = context.Process(target=fake_sender, args=(outgoing, 'test-session'))
        child.start()
        outgoing.close()
        if not incoming.poll(8):
            raise AssertionError('Synthetic sender did not start')
        first = incoming.recv()
        session = receiver.arm()
        if session is None:
            raise AssertionError('Could not arm mock receiver')
        # The fake source must echo the receiver's new session. Its process is
        # only a producer; rebinding the test tuple does not refresh its time.
        packet = (session,)+first[1:]
        if not receiver.submit(*packet):
            raise AssertionError('Fresh synthetic request rejected')
        observed = packet[2]
        child.terminate()
        child.join(1)
        # No receiver disarm on EOF: its own timer must expire the old command.
        if not actuator.stopped.wait(1):
            raise AssertionError('Receiver did not stop after sender death')
        elapsed = actuator.stopped_at-observed
        if not TIMEOUT <= elapsed <= TIMEOUT+.2 or receiver.status()['armed']:
            raise AssertionError('Receiver timeout check failed: '+str(elapsed))
        if receiver.status()['reason'] != 'COMMAND_TIMEOUT':
            raise AssertionError('STOP did not come from receiver timeout')
        return dict(result='PASS', seconds_since_source_observation_at_stop=round(elapsed, 4),
                    reason=receiver.status()['reason'], scope='simulated actuator only')
    finally:
        receiver.close()
        if child is not None:
            if child.is_alive():
                child.terminate()
            child.join(1)
            if child.is_alive():
                child.kill()
                child.join(1)
        incoming.close()


def self_test():
    passed = []
    def check(name, result):
        if not result:
            raise AssertionError(name)
        passed.append(name)
    clock = SimpleNamespace(now=10.)
    actuator = FakeActuator()
    receiver = Receiver(actuator, clock=lambda: clock.now)
    check('startup_disarmed_zero', not receiver.armed and actuator.command == (0., 0.))
    check('disarmed_rejects_motion', not receiver.submit('x', 0, 10., 4., 0.))
    session = receiver.arm()
    check('arm_does_not_move', session is not None and actuator.command == (0., 0.))
    check('fresh_forward', receiver.submit(session, 0, 10., 4., 0.) and actuator.command == (4., 0.))
    clock.now = 10.749
    receiver.poll()
    check('valid_before_deadline', receiver.armed and actuator.command == (4., 0.))
    clock.now = 10.75
    receiver.poll()
    check('expires_at_750ms', not receiver.armed and actuator.command == (0., 0.))
    check('new_packet_cannot_auto_rearm', not receiver.submit(session, 1, 10.75, 4., 0.))
    new_session = receiver.arm()
    check('explicit_rearm_uses_new_session', new_session is not None and new_session != session)
    check('fresh_turn', receiver.submit(new_session, 0, 10.75, 0., .25) and actuator.command == (0., .25))
    clock.now = 10.8
    check('walk_and_turn_at_the_limits', receiver.submit(new_session, 1, 10.8, 10., -.25) and actuator.command == (10., -.25))
    clock.now = 10.85
    check('explicit_stop_immediate', receiver.submit(new_session, 2, 10.85, 0., 0.) and actuator.command == (0., 0.))
    receiver.close()
    check('closed_cannot_arm', receiver.arm() is None)
    for name, value in [
        ('wrong_session', ('wrong', 0, 20., 4., 0.)),
        ('old_observation', (None, 0, 19.25, 4., 0.)),
        ('future_observation', (None, 0, 20.01, 4., 0.)),
        ('nan_observation', (None, 0, float('nan'), 4., 0.)),
        ('negative_speed', (None, 0, 20., -1., 0.)),
        ('speed_limit', (None, 0, 20., 10.1, 0.)),
        ('yaw_limit', (None, 0, 20., 0., .26)),
        ('mixed_speed_limit', (None, 0, 20., 10.1, .25)),
        ('mixed_yaw_limit', (None, 0, 20., 4., .26)),
        ('mixed_reverse_turn', (None, 0, 20., -1., .25)),
        ('boolean_sequence', (None, True, 20., 4., 0.)),
    ]:
        actuator = FakeActuator()
        receiver = Receiver(actuator, clock=lambda: 20.)
        session = receiver.arm()
        packet = ((session if value[0] is None else value[0]),)+value[1:]
        check(name, not receiver.submit(*packet) and not receiver.armed and actuator.command == (0., 0.))
        receiver.close()
    for name, sequence, observed in [('duplicate_sequence', 0, 20.1), ('repeated_observation', 1, 20.)]:
        clock = SimpleNamespace(now=20.)
        actuator = FakeActuator()
        receiver = Receiver(actuator, clock=lambda: clock.now)
        session = receiver.arm()
        receiver.submit(session, 0, 20., 4., 0.)
        clock.now = 20.1
        check(name, not receiver.submit(session, sequence, observed, 4., 0.) and not receiver.armed)
        receiver.close()
    actuator = FakeActuator()
    clock = SimpleNamespace(now=30.)
    receiver = Receiver(actuator, clock=lambda: clock.now)
    receiver.arm()
    clock.now = 30.75
    receiver.poll()
    check('no_first_request_timeout', not receiver.armed and receiver.reason == 'COMMAND_TIMEOUT')
    receiver.close()
    return dict(logic_checks_passed=len(passed), checks=passed,
                sender_death_test=sender_death_test(),
                scope='no ROS imports, no hardware access; physical stopping unverified')


def prepare_source(path):
    """Read/compile an in-memory copy; never execute imports during auditing."""
    source = Path(path).read_text(encoding='utf-8-sig')
    canonical = '\n'.join(line.rstrip() for line in source.splitlines()).strip()+'\n'
    fingerprint = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    if fingerprint != KNOWN_SOURCE_SHA256:
        raise RuntimeError('Vendor source differs from reviewed version; refusing hardware load. '
                           'Canonical SHA256: '+fingerprint)
    tree = ast.parse(source)
    driver = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'PUPPY')
    constructor = next(node for node in driver.body if isinstance(node, ast.FunctionDef) and node.name == '__init__')
    removed = {'Subscriber': [], 'Service': []}
    retained = []
    for node in constructor.body:
        call = node.value if isinstance(node, ast.Expr) else None
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == 'rospy'
                and call.func.attr in removed):
            removed[call.func.attr].append(ast.get_source_segment(source, call.args[0]))
        else:
            retained.append(node)
    if len(removed['Subscriber']) != 10 or len(removed['Service']) != 5:
        raise RuntimeError('Unexpected vendor registration layout')
    constructor.body = retained
    renamed = 0
    root = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ROS_NODE_NAME' for t in node.targets):
            node.value = ast.Constant(value=NODE)
            renamed += 1
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__'):
            continue  # Do not execute the stock entry point or its empty cleanup.
        root.append(node)
    if renamed != 1:
        raise RuntimeError('Could not isolate vendor ROS node name')
    tree.body = root
    ast.fix_missing_locations(tree)
    compiled = compile(tree, str(path), 'exec')
    report = dict(source=str(Path(path).resolve()), canonical_sha256=fingerprint,
                  original_file_written=False, source_matches_reviewed_version=True,
                  removed_motion_subscriptions=removed['Subscriber'],
                  removed_original_services=removed['Service'], guarded_node=NODE,
                  guarded_input=TOPIC, input_type='geometry_msgs/TwistStamped')
    return compiled, report, tree


class DriverActuator:
    def __init__(self, driver, message_type):
        self.driver = driver
        self.message_type = message_type

    def move(self, x, yaw):
        self.driver.VelocityFun(self.message_type(x=x, y=0., yaw_rate=yaw))

    def stop(self):
        self.driver.VelocityFun(self.message_type(x=0., y=0., yaw_rate=0.))


class HardwareLifetime:
    """Stop, then end the SDK before allowing a different hardware owner."""
    def __init__(self, driver, receiver):
        self.driver = driver
        self.receiver = receiver
        self.lock = threading.Lock()
        self.closed = False

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.receiver.close()
            try:
                self.driver.puppy.end()
            except Exception as error:
                print('SDK end failed: '+str(error)+'. Use the physical stop if movement continues.', flush=True)


def vendor_callback_test(tree):
    """Execute only two reviewed methods with fake SDK/globals, never imports."""
    original_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PUPPY')
    methods = [copy.deepcopy(n) for n in original_class.body
               if isinstance(n, ast.FunctionDef) and n.name in ('stance', 'VelocityFun')]
    if len(methods) != 2:
        raise RuntimeError('Missing reviewed vendor callback methods')
    stub_class = ast.ClassDef(name='PUPPY', bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.Module(body=[stub_class], type_ignores=[])
    ast.fix_missing_locations(module)
    class SDK:
        def __init__(self):
            self.calls = []
        def move(self, **values):
            self.calls.append(('move', values))
        def move_stop(self, **values):
            self.calls.append(('stop', values))
        def stance_config(self, *args):
            pass
    namespace = dict(np=SimpleNamespace(array=lambda value: value, radians=math.radians),
        rospy=SimpleNamespace(logdebug=lambda *args: None),
        PuppyPose=dict(stance_x=0, stance_y=0, height=-10, x_shift=-.5, pitch=0, roll=0))
    exec(compile(module, '<reviewed-methods-with-fake-sdk>', 'exec'), namespace)
    driver = namespace['PUPPY'].__new__(namespace['PUPPY'])
    driver.puppy = SDK()
    actuator = DriverActuator(driver, SimpleNamespace)
    clock = SimpleNamespace(now=1.)
    receiver = Receiver(actuator, clock=lambda: clock.now)
    session = receiver.arm()
    assert receiver.submit(session, 0, 1., 4., 0.)
    assert driver.puppy.calls[-1] == ('move', dict(x=4., y=0., yaw_rate=0.))
    clock.now = 1.75
    receiver.poll()
    assert driver.puppy.calls[-1][0] == 'stop' and receiver.reason == 'COMMAND_TIMEOUT'
    assert not receiver.submit(session, 1, 1.75, 4., 0.)
    receiver.close()
    return dict(result='PASS', exercised='reviewed VelocityFun with fake SDK',
                checks=['forward_calls_move', 'timeout_calls_move_stop', 'timeout_stays_disarmed'],
                hardware_access=False)


def active_receiver_nodes(system_state):
    nodes = set()
    for group in system_state:
        for topic, owners in group:
            for owner in owners:
                if owner.rsplit('/', 1)[-1] in ('puppy_control', NODE):
                    nodes.add(owner)
    # Also reject a renamed stock receiver subscribing to its usual velocity input.
    for topic, owners in system_state[1]:
        if topic in ('/puppy_control/velocity', '/puppy_control/velocity/autogait', '/puppy_control/velocity_move'):
            nodes.update(owners)
    return sorted(nodes)


def hardware_owner_processes(proc_root=Path('/proc'), own_pid=None):
    """Read process command lines; catch SDK owners after ROS deregistration.

    Report only matching script names/PIDs, never unrelated command arguments.
    This check covers the known stock script and these guarded receivers.
    """
    if not proc_root.is_dir():
        raise RuntimeError('Hardware ownership check requires Linux /proc')
    own_pid = os.getpid() if own_pid is None else own_pid
    found = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue
        try:
            arguments = [x.decode('utf-8', 'replace') for x in
                         (entry/'cmdline').read_bytes().split(b'\0') if x]
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            raise RuntimeError('Cannot inspect process '+entry.name+'; refusing hardware startup')
        script = next((Path(arg).name for arg in arguments if arg.endswith('.py')), '')
        if (script == 'puppy.py' or
                (script.startswith('guarded_motor_receiver_v') and '--live' in arguments)):
            found.append(dict(pid=int(entry.name), script=script))
    return found


def run_live(path):
    # This branch alone may touch hardware. Source validation and graph checks
    # precede importing any vendor module or constructing an actuator.
    compiled, report, _ = prepare_source(path)
    dependencies = dependency_report()
    if dependencies['missing']:
        raise RuntimeError('Software prerequisites missing; no hardware initialization: '
                           +', '.join(dependencies['missing']))
    import rosgraph
    busy = active_receiver_nodes(rosgraph.Master('/flydog_receiver_preflight').getSystemState())
    if busy:
        raise RuntimeError('Refusing hardware startup: another motor receiver is registered: '+', '.join(busy))
    owners = hardware_owner_processes()
    if owners:
        raise RuntimeError('Refusing hardware startup: motor process still exists: '+json.dumps(owners))
    print('LIVE HARDWARE INITIALIZATION: stock posture/servo startup will execute.', flush=True)
    import rospy
    from geometry_msgs.msg import TwistStamped
    from std_srvs.srv import Empty, EmptyResponse, SetBool, SetBoolResponse, Trigger, TriggerResponse
    from puppy_control.msg import Velocity
    rospy.set_param('/'+NODE+'/joint_state_pub_topic', False)
    rospy.set_param('/'+NODE+'/joint_state_controller_pub_topic', True)
    namespace = dict(__name__='flydog_guarded_vendor', __file__=str(path))
    exec(compiled, namespace)
    driver = namespace['PUPPY'].__new__(namespace['PUPPY'])
    try:
        driver.__init__()
    except BaseException:
        if hasattr(driver, 'puppy'):
            try:
                driver.puppy.move_stop(servo_run_time=100)
            except Exception:
                pass
            try:
                driver.puppy.end()
            except Exception:
                pass
        raise
    receiver = Receiver(DriverActuator(driver, Velocity), threaded=True)
    lifetime = HardwareLifetime(driver, receiver)
    state = dict(homed=False)
    ingress = StampedIngress(receiver)
    def arm(request):
        with receiver.lock:
            ingress.reset()
            if not request.data:
                receiver.disarm()
                return SetBoolResponse(True, 'disarmed')
            if not state['homed']:
                return SetBoolResponse(False, 'Explicit guarded go_home required before arming')
            session = receiver.arm()
            if session is None:
                return SetBoolResponse(False, json.dumps(receiver.status()))
            return SetBoolResponse(True, json.dumps(dict(session=session, timeout_s=TIMEOUT,
                topic=TOPIC, units='linear m/s; angular rad/s')))
    def home(request):
        with receiver.lock:
            if receiver.closed:
                raise rospy.ServiceException('Receiver is closing')
            if receiver.armed:
                raise rospy.ServiceException('Disarm before changing posture')
            receiver.disarm('HOMING')
            state['homed'] = False
            driver.go_home()
            state['homed'] = True
            return EmptyResponse()
    def request(message):
        with receiver.lock:
            received = time.monotonic()
            now_ros = rospy.Time.now().to_sec()
            ingress.accept(message, now_ros, received)
    def status(request):
        with receiver.lock:
            result = receiver.status()
            result.update(build=BUILD, homed=state['homed'])
            return TriggerResponse(True, json.dumps(result))
    subscriber = arm_service = home_service = status_service = None
    try:
        subscriber = rospy.Subscriber(TOPIC, TwistStamped, request, queue_size=1, buff_size=65536)
        arm_service = rospy.Service('/'+NODE+'/arm', SetBool, arm)
        home_service = rospy.Service('/'+NODE+'/go_home', Empty, home)
        status_service = rospy.Service('/'+NODE+'/status', Trigger, status)
        rospy.on_shutdown(lifetime.close)
        print('Guarded receiver initialized DISARMED. Original movement inputs are absent.', flush=True)
        print(json.dumps(report, indent=2), flush=True)
        driver.pub()
    finally:
        lifetime.close()
        if subscriber is not None:
            subscriber.unregister()
        if arm_service is not None:
            arm_service.shutdown()
        if home_service is not None:
            home_service.shutdown()
        if status_service is not None:
            status_service.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--audit-source', type=Path, help='read-only audit; mock SDK only')
    mode.add_argument('--live', action='store_true', help='REAL hardware initialization; not part of dry-run verification')
    mode.add_argument('--check-owners', action='store_true', help='read-only Linux process ownership check; no ROS/SDK imports')
    mode.add_argument('--check-dependencies', action='store_true', help='read-only prerequisite discovery; no SDK import')
    parser.add_argument('--source', type=Path, default=Path(DEFAULT_SOURCE), help='reviewed vendor source for live mode')
    args = parser.parse_args()
    if args.check_dependencies:
        report = dependency_report()
        print(json.dumps(report, indent=2))
        return 1 if report['missing'] else 0
    if args.check_owners:
        owners = hardware_owner_processes()
        print(json.dumps(dict(hardware_owner_processes=owners), indent=2))
        return 1 if owners else 0
    if args.audit_source:
        _, report, tree = prepare_source(args.audit_source)
        report['mode'] = 'read-only source audit; no ROS imports or hardware access'
        report['vendor_callback_mock_test'] = vendor_callback_test(tree)
        print(json.dumps(report, indent=2))
    elif args.live:
        run_live(args.source)
    else:
        print(json.dumps(self_test(), indent=2))
    return 0


if __name__ == '__main__':
    mp.freeze_support()
    raise SystemExit(main())
