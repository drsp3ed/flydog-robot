"""Fast checks of both layers and the messages. No brain, camera or robot.

    python3 tests/test_logic.py
"""
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import messages  # noqa: E402
from after_brain import SPEED, YAW, Decider  # noqa: E402
from before_brain import STIMULUS, SceneFinder  # noqa: E402
from brain_loop import Pilot  # noqa: E402
from log_file import may_write  # noqa: E402


def ball(x=None, radius=0.03, circle=True):
    if x is None:
        return dict(found=False, circle=False, x=0.0, radius=0.0)
    return dict(found=True, circle=circle, x=x, radius=radius)


def scenes(frames):
    finder = SceneFinder()
    return [finder.update(dict(blue=b, green=g, obstacle=way()), i * 0.2)
            for i, (b, g) in enumerate(frames)]


NO = ball()


def way(where="none"):
    return dict(where=where, pixels=0 if where in ("none", "off") else 500)


class Before(unittest.TestCase):
    def test_places(self):
        for x, zone in ((-0.8, "left"), (-0.16, "left"), (-0.1, "centre"),
                        (0.1, "centre"), (0.16, "right"), (0.8, "right")):
            self.assertEqual(scenes([(ball(x), NO)]), ["blue_" + zone])
            self.assertEqual(scenes([(NO, ball(x))]), ["green_" + zone])
        self.assertEqual(scenes([(NO, NO)]), ["nothing"])

    def test_green_wins_even_over_close_blue(self):
        self.assertEqual(scenes([(ball(-0.5), ball(0.5))]), ["green_right"])
        self.assertEqual(scenes([(ball(0, 0.1), ball(0.5))]), ["green_right"])

    def test_no_flicker_at_edge_of_middle(self):
        self.assertEqual(scenes([(ball(x), NO) for x in (0.14, 0.16, 0.14, 0.19, 0.21)]),
                         ["blue_centre"] * 4 + ["blue_right"])

    def test_close(self):
        self.assertEqual(scenes([(ball(0, r), NO) for r in (0.05, 0.063, 0.06, 0.056)]),
                         ["blue_centre", "blue_close", "blue_close", "blue_centre"])
        # A very near ball that is cut off (not round) also stops us.
        self.assertEqual(scenes([(ball(0, 0.2, circle=False), NO)]), ["blue_close"])

    def test_close_then_vanished_waits_two_seconds(self):
        got = scenes([(ball(0, 0.07), NO)] * 3 + [(NO, NO)] * 14)
        self.assertNotIn("nothing", got[:13])
        self.assertEqual(got[-1], "nothing")

    def test_close_then_flickering_does_not_walk(self):
        """Seen on the Pi on 25 December: close, gone, one glimpse, gone."""
        self.assertEqual(scenes([(ball(0, 0.07), NO), (NO, NO), (ball(0.3), NO), (NO, NO)]),
                         ["blue_close"] + ["blue_lost"] * 3)
        # Really moved away: go after it at once if it never vanished, or on the
        # second sighting if it did.
        self.assertEqual(scenes([(ball(0, 0.07), NO)] * 2 + [(ball(0.3), NO)])[-1], "blue_right")
        self.assertEqual(scenes([(ball(0, 0.07), NO), (NO, NO)] + [(ball(0.3), NO)] * 2)[-1],
                         "blue_right")

    def test_one_missed_frame_is_forgiven(self):
        self.assertEqual(scenes([(NO, ball(-0.5))] * 2 + [(NO, NO)] + [(NO, ball(-0.5))]),
                         ["green_left"] * 4)
        self.assertEqual(scenes([(NO, ball(-0.5))] * 2 + [(NO, NO)] * 3)[-1], "nothing")

    def test_single_flash_is_dropped_at_once(self):
        self.assertEqual(scenes([(ball(0.5), NO), (NO, NO)]), ["blue_right", "nothing"])

    def test_not_round(self):
        # Not-round green: stop at once, then avoid it instead of waiting forever.
        self.assertEqual(scenes([(NO, ball(0.9, circle=False))] * 4),
                         ["green_unsure"] * 2 + ["green_right"] * 2)
        self.assertEqual(scenes([(ball(0.5, circle=False), NO)]), ["nothing"])
        cut = scenes([(NO, ball(0.7))] * 2 + [(NO, ball(0.9, circle=False))])
        self.assertEqual(cut[-1], "green_right")


class After(unittest.TestCase):
    def run_scene(self, scene, diffs, decider=None):
        decider = decider or Decider(rng=random.Random(0))
        return [tuple(decider.decide(scene, d))[:2] for d in diffs]

    def test_blue_walks_while_turning(self):
        self.assertEqual(self.run_scene("blue_left", [-90, -90, 0]),
                         [(SPEED, 0), (SPEED, YAW), (SPEED, YAW)])
        self.assertEqual(self.run_scene("blue_right", [90, 12])[-1], (SPEED, -YAW))
        self.assertEqual(self.run_scene("blue_right", [90, 11.9])[-1], (SPEED, 0))

    def test_green_turns_on_the_spot_or_waits(self):
        # first frame ignored; then the average 0, 5, 10 passes 8 Hz
        self.assertEqual(self.run_scene("green_left", [-200, 0, 10, 20]),
                         [(0, 0), (0, 0), (0, 0), (0, -YAW)])
        self.assertEqual(self.run_scene("green_right", [0, -20])[-1], (0, YAW))

    def test_green_centre_random_side_then_held(self):
        sides = set()
        for seed in range(20):
            decider = Decider(rng=random.Random(seed))
            got = self.run_scene("green_centre", [None] * 10, decider)
            self.assertEqual(len(set(got)), 1)
            self.assertEqual(got[0][0], 0)
            sides.add(got[0][1])
            # The ball slides to the side: keep turning while the brain decides.
            side = "green_right" if got[0][1] > 0 else "green_left"
            self.assertEqual(self.run_scene(side, [0, 0], decider), [got[0]] * 2)
        self.assertEqual(sides, {YAW, -YAW})

    def test_green_changing_sides_drops_old_turn(self):
        decider = Decider()
        self.assertEqual(self.run_scene("green_left", [0, 30], decider)[-1], (0, -YAW))
        self.assertEqual(self.run_scene("green_right", [30, -30], decider), [(0, 0), (0, YAW)])

    def test_blue_turn_never_leaks_into_green(self):
        decider = Decider()
        self.run_scene("blue_left", [-90, -90], decider)
        self.assertEqual(self.run_scene("green_left", [-90], decider), [(0, 0)])

    def test_skipped_brain_scenes(self):
        self.assertEqual(self.run_scene("nothing", [None]), [(SPEED, 0)])
        self.assertEqual(self.run_scene("blue_centre", [None]), [(SPEED, 0)])
        for scene in ("blue_close", "blue_lost", "green_unsure"):
            self.assertEqual(self.run_scene(scene, [None]), [(0, 0)])


class PerfectBrain:
    def restart(self):
        self.calls = []

    def run(self, stimulus):
        self.calls.append(stimulus)
        side = {("LC10a", "left"): (90, 0), ("LC10a", "right"): (0, 90),
                ("LC16", "left"): (0, 20), ("LC16", "right"): (20, 0),
                ("LC4", "left"): (90, 0), ("LC4", "right"): (0, 90), None: (0, 0)}
        return side[stimulus] + (1.0,)


class Together(unittest.TestCase):
    def test_random_scenes_obey_the_rules(self):
        """20,000 random frames: green never walks, limits always hold."""
        rng, brain = random.Random(3), PerfectBrain()
        pilot = Pilot(brain, rng=rng)
        seen = dict(blue=NO, green=NO, obstacle=way())
        for i in range(20000):
            if rng.random() < 0.3:
                seen = {c: ball(rng.uniform(-1, 1), rng.uniform(0.01, 0.1), rng.random() < 0.9)
                        if rng.random() < 0.5 else NO for c in ("blue", "green")}
                seen["obstacle"] = way(rng.choice(("none", "none", "left", "right", "ahead")))
            before = len(brain.calls)
            scene, _, _, _, move = pilot.step(dict(seen, observed=i * 0.2))
            self.assertEqual(len(brain.calls) - before, int(scene in STIMULUS))
            self.assertTrue(0 <= move.x_cms <= 10 and abs(move.yaw_rads) <= 0.25)
            if seen["green"]["found"]:
                self.assertEqual(move.x_cms, 0)
            if seen["obstacle"]["where"] != "none":
                self.assertEqual(move.x_cms, 0)
            if scene == "green_left" and not pilot.decider.avoiding:
                self.assertTrue(move.yaw_rads <= 0 or pilot.decider.frames < 2)
            if scene == "blue_close":
                self.assertEqual(move[:2], (0, 0))


class Obstacles(unittest.TestCase):
    """Whole rules (both layers) with a brain that always answers correctly."""

    def drive(self, frames, speed=2.0, seed=0):
        """frames = [(where, blue, green)], returns [(scene, x_cms, yaw)]."""
        pilot = Pilot(PerfectBrain(), speed, random.Random(seed))
        got = []
        for i, (where, blue, green) in enumerate(frames):
            scene, _, _, _, move = pilot.step(
                dict(blue=blue, green=green, obstacle=way(where), observed=i * 0.2))
            got.append((scene, move.x_cms, move.yaw_rads))
        return got

    def test_turns_away_at_once(self):
        self.assertEqual(self.drive([("left", NO, NO)]), [("obstacle_left", 0, -YAW)])
        self.assertEqual(self.drive([("right", NO, NO)]), [("obstacle_right", 0, YAW)])

    def test_ahead_random_side_then_kept(self):
        sides = set()
        for seed in range(20):
            got = self.drive([("ahead", NO, NO)] * 5, seed=seed)
            self.assertEqual(len(set(got)), 1)
            sides.add(got[0][2])
        self.assertEqual(sides, {YAW, -YAW})

    def test_goes_where_it_is_free_and_ignores_blue_there(self):
        blue = ball(-0.5)
        got = self.drive([("none", blue, NO)] * 3 + [("left", blue, NO)] * 3
                         + [("none", blue, NO)] * 110)
        self.assertEqual(got[2], ("blue_left", 2, YAW))
        self.assertEqual(got[3:6], [("obstacle_left", 0, -YAW)] * 3)
        self.assertEqual(set(got[6:105]), {("go_past", 2, 0)})      # 40 cm at 2 cm/s
        self.assertEqual(got[-1], ("blue_left", 2, YAW))

    def test_same_direction_until_past(self):
        # The other wall of a corner must not send us back.
        got = self.drive([("left", NO, NO)] * 2 + [("right", NO, NO)] * 2
                         + [("none", NO, NO)] * 5 + [("right", NO, NO)])
        self.assertEqual([got[i][1:] for i in (0, 3, 5, 9)],
                         [(0, -YAW), (0, -YAW), (2, 0), (0, -YAW)])
        # Long past it, a new obstacle is a new decision.
        got = self.drive([("left", NO, NO)] + [("none", NO, NO)] * 110 + [("right", NO, NO)])
        self.assertEqual(got[-1][1:], (0, YAW))

    def test_chair_left_green_right(self):
        green = ball(0.5)
        got = self.drive([("left", NO, green)] * 3 + [("none", NO, green)] * 3
                         + [("none", NO, ball(-0.5))] * 3 + [("none", NO, NO)] * 5)
        self.assertEqual({g[1:] for g in got[:9]}, {(0, -YAW)})     # one way only
        self.assertEqual(got[-1], ("go_past", 2, 0))

    def test_green_first_then_obstacle(self):
        green = ball(0.5)       # already turning left, chair on the left
        got = self.drive([("none", NO, green)] * 3 + [("left", NO, green)] * 3)
        self.assertEqual({g[1:] for g in got[2:]}, {(0, YAW)})

    def test_standing_at_blue_wins(self):
        self.assertEqual(self.drive([("ahead", ball(0, 0.07), NO)]), [("blue_close", 0, 0)])

    def test_gives_up_when_there_is_no_way_out(self):
        got = self.drive([("left", NO, NO)] * 210)
        self.assertEqual(got[199][1:], (0, -YAW))
        self.assertEqual(got[-1][1:], (0, 0))


class Messages(unittest.TestCase):
    good = dict(version=3, session="s", seq=1, observed=1.0, blue=NO, green=NO,
                obstacle=way())

    def test_seen(self):
        self.assertEqual(messages.read_seen(messages.pack(self.good)), self.good)
        for change in (dict(version=1), dict(seq=-1), dict(seq=True), dict(session=""),
                       dict(blue=ball(2.0)), dict(green={}), dict(observed="now"),
                       dict(obstacle=way("up")), dict(obstacle={}), dict(obstacle=None)):
            with self.assertRaises(ValueError):
                messages.read_seen(messages.pack(dict(self.good, **change)))
        for data in (b"", b"\xff", b"[]", b'{"version": 3}'):
            with self.assertRaises(ValueError):
                messages.read_seen(data)

    def test_move(self):
        good = dict(version=3, session="s", seq=1, observed=1.0, x_cms=2.0, yaw_rads=0.25)
        self.assertEqual(messages.read_move(messages.pack(good)), good)
        for change in (dict(x_cms=-1), dict(x_cms=10.1), dict(yaw_rads=0.3), dict(x_cms=True)):
            with self.assertRaises(ValueError):
                messages.read_move(messages.pack(dict(good, **change)))
        with self.assertRaises(ValueError):
            messages.read_move(b'{"version":3,"session":"s","seq":1,"observed":1.0,'
                               b'"x_cms":NaN,"yaw_rads":0}')


class Wander(unittest.TestCase):
    class Brain:
        def restart(self):
            pass

        def run(self, stimulus):
            return 0.0, 200.0, 1.0      # always "right"

    def walk(self, frames, wander, seed=1):
        pilot = Pilot(self.Brain(), 6.0, random.Random(seed), wander=wander)
        return [pilot.step(dict(blue=b, green=NO, obstacle=way(w), observed=100 + i * 0.2))[4]
                for i, (b, w) in enumerate(frames)]

    def test_off_by_default(self):
        self.assertFalse(Pilot(self.Brain()).wander)
        self.assertEqual({tuple(m) for m in self.walk([(NO, "none")] * 300, False)},
                         {(6.0, 0.0, "walk straight")})

    def test_turns_now_and_then(self):
        both = set()
        for seed in range(20):
            moves = self.walk([(NO, "none")] * 300, True, seed)     # one minute
            runs = []
            for move in moves:
                self.assertEqual(move.x_cms, 6.0)                   # never stops
                self.assertTrue(move.why.startswith("wander"))
                if runs and runs[-1][0] == move:
                    runs[-1][1] += 1
                else:
                    runs.append([move, 1])
            for move, frames in runs[:-1]:
                if move.yaw_rads == 0:
                    self.assertTrue(3.0 <= frames * 0.2 <= 6.3)
                else:
                    both.add(move.yaw_rads)
                    done = math.degrees(YAW * frames * 0.2)
                    asked = float(move.why.split()[-2])
                    self.assertLessEqual(asked, 30)
                    self.assertTrue(-0.6 <= done - asked <= 3.5, (done, asked))
            self.assertGreaterEqual(len(runs), 10)
        self.assertEqual(both, {YAW, -YAW})

    def test_ball_and_obstacle_interrupt_at_once(self):
        empty = self.walk([(NO, "none")] * 60, True)
        turning = next(i for i, m in enumerate(empty) if m.yaw_rads)
        before = [(NO, "none")] * (turning + 1)
        for thing in ((ball(0.0), "none"), (ball(0.5), "none"), (NO, "right")):
            frames = before + [thing] * 5
            with_it, without = self.walk(frames, True), self.walk(frames, False)
            self.assertTrue(with_it[turning].yaw_rads)
            self.assertEqual(with_it[turning + 1:], without[turning + 1:])
        after = self.walk(before + [(ball(0.0), "none")] * 5 + [(NO, "none")] * 20, True)
        self.assertEqual(after[-1].why, "wander, straight")         # starts afresh


class Overwrite(unittest.TestCase):
    def test_question(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "T01_1.csv"
            self.assertTrue(may_write(str(path), ask=None))         # new: no question
            path.write_text("good run")
            for answers, result in ((["y"], True), (["", "what", "Yes "], True), (["n"], False)):
                left = list(answers)
                self.assertEqual(may_write(str(path), ask=lambda _: left.pop(0)), result)
                self.assertEqual(left, [])

    def test_no_keeps_the_file_and_stops_both_programs(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "T01_1.csv"
            path.write_text("good run")
            for program in ("brain_loop.py", "robot_loop.py"):
                for typed in ("n\n", ""):
                    done = subprocess.run([sys.executable, str(root / program), "--csv", str(path)],
                                          input=typed, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, universal_newlines=True, timeout=20)
                    self.assertEqual((done.returncode, done.stderr), (1, ""))
                    self.assertIn("NOT STARTED", done.stdout)
                    self.assertNotIn("loading the brain", done.stdout)
                    self.assertEqual(path.read_text(), "good run")


if __name__ == "__main__":
    unittest.main()
