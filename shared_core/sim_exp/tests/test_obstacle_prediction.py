"""Check obstacle prediction endpoints and collision detection without ROS."""

import ast
from bisect import bisect_left
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


SIM_DIR = Path(__file__).resolve().parents[1]


def load_definitions(filename, names, namespace):
    path = SIM_DIR / filename
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    body = [
        node for node in parsed.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)


class GazeboObsReaderRangeTests(unittest.TestCase):
    def setUp(self):
        namespace = {
            "np": np, "ModelStates": object,
            "rospy": SimpleNamespace(Subscriber=lambda *args: None),
        }
        load_definitions("detectmove.py", {"Config", "GazeboObsReader"}, namespace)
        self.config = namespace["Config"]()
        self.config.trajectory_times = (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4)
        self.reader = namespace["GazeboObsReader"](self.config)

    @staticmethod
    def message(positions, velocities=None, names=None):
        if velocities is None:
            velocities = [(0.0, 0.0)] * len(positions)
        return SimpleNamespace(
            name=names if names is not None else [
                "obstacle_{}".format(i) for i in range(len(positions))],
            pose=[SimpleNamespace(position=SimpleNamespace(x=x, y=y))
                  for x, y in positions],
            twist=[SimpleNamespace(linear=SimpleNamespace(x=vx, y=vy))
                   for vx, vy in velocities],
        )

    def test_boundary_is_kept_and_farther_obstacles_are_removed_around_robot(self):
        self.config.x, self.config.y = 10.0, -7.0
        offsets = [(4.99, 0.0), (5.0, 0.0), (-5.0, 0.0), (0.0, 5.0),
                   (0.0, -5.0), (3.0, 4.0), (3.0, 4.0001), (4.0, 4.0),
                   (5.0001, 0.0), (0.0, -5.0001), (0.0, 0.0)]
        positions = [(self.config.x + dx, self.config.y + dy) for dx, dy in offsets]
        names = ["obstacle_{}".format(i) for i in range(len(offsets) - 1)] + ["limo"]
        self.reader.callback(self.message(positions, names=names))
        np.testing.assert_array_equal(self.reader.obs_info[:, :2], positions[:6])
        np.testing.assert_array_equal(self.reader.obs_info[:, 5], np.arange(6))
        self.assertEqual(self.reader.moving_future.shape, (6, 7, 2))

    def test_filter_follows_robot_position_and_predictions_follow_retained_obstacle(self):
        message = self.message([(6.0, 0.0), (2.0, 0.0)],
                               [(-0.5, 0.2), (0.5, -0.1)])
        self.reader.callback(message)
        np.testing.assert_array_equal(self.reader.obs_info[:, :2], [[2.0, 0.0]])

        self.config.x = 10.0
        self.reader.callback(message)
        np.testing.assert_array_equal(self.reader.obs_info[:, :2], [[6.0, 0.0]])
        times = np.asarray(self.config.trajectory_times)
        np.testing.assert_allclose(self.reader.moving_future[0, :, 0], 6.0 - 0.5 * times)
        np.testing.assert_allclose(self.reader.moving_future[0, :, 1], 0.2 * times)

    def test_filtering_all_obstacles_clears_previous_predictions(self):
        self.reader.callback(self.message([(2.0, 0.0)]))
        self.assertEqual(self.reader.moving_future.shape[0], 1)
        self.reader.callback(self.message([(5.0001, 0.0), (20.0, 0.0)]))
        self.assertEqual(self.reader.obs_info.shape, (0, 6))
        self.assertEqual(self.reader.moving_future.shape, (0, 1, 2))


class ObstaclePredictionTests(unittest.TestCase):
    def setUp(self):
        self.namespace = {
            "np": np, "math": math, "bisect_left": bisect_left,
            "rospy": SimpleNamespace(Rate=lambda hz: None),
            "Twist": lambda: SimpleNamespace(
                linear=SimpleNamespace(x=0.0), angular=SimpleNamespace(z=0.0)
            ),
        }
        load_definitions("dwa_simwaffi_midpoint.py", {
            "Config", "motion_midpoint", "prepare_linear_motion",
            "calc_trajectory_midpoint_vw", "calc_obstacle_cost",
        }, self.namespace)
        load_definitions("detectmove.py", {"GazeboObsReader"}, self.namespace)
        self.config = self.namespace["Config"]()
        self.reader = object.__new__(self.namespace["GazeboObsReader"])
        self.reader.config = self.config
        self.reader.moving_future = None
        self.reader.obs_info = np.empty((0, 6))

    def score(self, trajectory, obstacles=None):
        if obstacles is None:
            obstacles = (np.empty(0), np.empty(0))
        return self.namespace["calc_obstacle_cost"](
            trajectory, obstacles, self.config, self.reader
        )

    def test_collision_at_seventh_point_is_rejected(self):
        self.reader.obs_info = np.array([[2.65, 0.0, -1.0, 0.0, 0.15, 0.0]])
        self.reader.moving_future = self.reader.predict_future(self.reader.obs_info)
        trajectory = self.namespace["calc_trajectory_midpoint_vw"](
            np.zeros(5), 0.0, 0.0, self.config
        )
        self.assertEqual(trajectory.shape[0], 7)
        self.assertEqual(self.reader.moving_future.shape, (1, 7, 2))
        np.testing.assert_allclose(self.reader.moving_future[0, -1], [0.25, 0.0])

        self.assertEqual(self.score(trajectory), float("-inf"))
        # Earlier samples are safe; the seventh point exposes the collision.
        self.reader.moving_future = self.reader.moving_future[:, :-1]
        self.assertTrue(np.isfinite(self.score(trajectory)))

    def test_static_clearance_is_normalized_and_rejects_contact(self):
        trajectory = np.zeros((3, 5))
        self.assertAlmostEqual(self.score(
            trajectory, (np.array([0.71]), np.array([0.0]))
        ), (0.71 - self.config.robot_radius) / (
            self.config.maxdect - self.config.robot_radius
        ))
        self.assertEqual(self.score(
            trajectory, (np.array([self.config.robot_radius_static]), np.array([0.0]))
        ), float("-inf"))
        self.assertEqual(self.score(
            trajectory, (np.array([5.0]), np.array([0.0]))
        ), 1.0)

    def test_moving_clearance_uses_matching_times_and_obstacle_radius(self):
        trajectory = np.zeros((3, 5))
        trajectory[:, 0] = [0.0, 1.0, 2.0]
        self.reader.moving_future = np.array([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
        self.reader.obs_info = np.array([[1.0, 0.0, 1.0, 0.0, 0.15, 0.0]])
        # Paths overlap spatially, but remain one metre apart at each instant.
        self.assertAlmostEqual(self.score(trajectory), (
            0.85 - self.config.robot_radius
        ) / (self.config.maxdect - self.config.robot_radius))

    def test_moving_clearance_uses_each_obstacles_radius(self):
        trajectory = np.zeros((2, 5))
        self.reader.moving_future = np.array([[[1.0, 0.0]] * 2, [[1.2, 0.0]] * 2])
        self.reader.obs_info = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.1, 0.0],
            [1.2, 0.0, 0.0, 0.0, 0.6, 1.0],
        ])
        self.assertAlmostEqual(self.score(trajectory), (
            0.6 - self.config.robot_radius
        ) / (self.config.maxdect - self.config.robot_radius))

    def test_moving_initial_sample_does_not_affect_collision_or_score(self):
        self.config.robot_radius = 0.25
        trajectory = np.zeros((2, 5))
        self.reader.moving_future = np.array([[[0.5, 0.0], [1.0, 0.0]]])
        self.reader.obs_info = np.array([[0.5, 0.0, 0.0, 0.0, 0.25, 0.0]])
        expected = (0.75 - 0.25) / (self.config.maxdect - 0.25)
        # Current contact must neither reject the path nor lower its score.
        self.assertAlmostEqual(self.score(trajectory), expected)
        self.reader.moving_future[0, 0, 0] = 0.85
        self.assertAlmostEqual(self.score(trajectory), expected)
        # The same contact at the first future sample must still be rejected.
        self.reader.moving_future[0, 1, 0] = 0.5
        self.assertEqual(self.score(trajectory), float("-inf"))

    def test_static_initial_sample_is_also_skipped(self):
        trajectory = np.zeros((2, 5))
        trajectory[1, 0] = 3.0
        self.assertEqual(self.score(
            trajectory, (np.array([0.0]), np.array([0.0]))
        ), 1.0)

    def test_static_and_moving_distances_share_one_minimum(self):
        trajectory = np.zeros((2, 5))
        obstacles = (np.array([0.7]), np.array([0.0]))
        self.reader.obs_info = np.array([[1.0, 0.0, 0.0, 0.0, 0.15, 0.0]])
        self.reader.moving_future = np.array([[[1.0, 0.0], [1.0, 0.0]]])
        denominator = self.config.maxdect - self.config.robot_radius
        self.assertAlmostEqual(self.score(trajectory, obstacles), (
            0.7 - self.config.robot_radius
        ) / denominator)
        self.reader.moving_future[0, 1, 0] = 0.75
        self.assertAlmostEqual(self.score(trajectory, obstacles), (
            0.6 - self.config.robot_radius
        ) / denominator)

    def test_missing_or_longer_moving_prediction_is_handled(self):
        trajectory = np.zeros((2, 5))
        for future in (None, np.empty((0, 1, 2)), np.empty((1, 0, 2)),
                       np.zeros((1, 1, 2))):
            with self.subTest(future=future):
                self.reader.moving_future = future
                self.assertEqual(self.score(trajectory), 1.0)
                # Missing future samples must not skip static obstacles.
                self.assertEqual(self.score(trajectory, (
                    np.array([self.config.robot_radius_static]), np.array([0.0])
                )), float("-inf"))
        # The extra obstacle sample lies beyond the robot prediction horizon.
        self.reader.moving_future = np.array([[[3.0, 0.0], [3.0, 0.0], [0.0, 0.0]]])
        self.reader.obs_info = np.array([[3.0, 0.0, 0.0, 0.0, 0.15, 0.0]])
        self.assertEqual(self.score(trajectory), 1.0)
        self.assertEqual(self.score(trajectory[:1]), 1.0)

    def test_legacy_controller_keeps_uniform_time_alignment(self):
        namespace = self.namespace.copy()
        load_definitions("dwa_simwaffi.py", {
            "Config", "motion", "calc_trajectory", "calc_obstacle_cost",
        }, namespace)
        config = namespace["Config"]()
        self.reader.config = config
        self.reader.obs_info = np.array([[10.0, 0.0, 1.0, 0.0, 0.15, 0.0]])
        self.reader.moving_future = self.reader.predict_future(self.reader.obs_info)
        trajectory = namespace["calc_trajectory"](
            np.array([0.0, 0.0, 0.0, 1.0, 0.0]), 1.0, 0.0, config
        )
        # Preserve the legacy prediction grid: 13 samples from 0 to 4.8 s.
        self.assertEqual(self.reader.moving_future.shape, (1, 13, 2))
        np.testing.assert_allclose(
            self.reader.moving_future[0, :, 0] - 10.0, trajectory[:13, 0],
            atol=1e-12,
        )
        self.assertTrue(np.isfinite(namespace["calc_obstacle_cost"](
            trajectory, (np.empty(0), np.empty(0)), config, self.reader
        )))

    def test_dttc_skips_initial_contact_and_keeps_future_collision_times(self):
        namespace = self.namespace.copy()
        load_definitions("dwa_simwaffi_new_midpoint_dttc.py", {
            "Config", "calc_obstacle_ttc",
        }, namespace)
        config = namespace["Config"]()
        score = namespace["calc_obstacle_ttc"]
        trajectory = np.zeros((3, 5))
        future = np.array([[[0.0, 0.0], [3.0, 0.0], [3.0, 0.0]]])

        # Only current contact exists: there is no unsafe future sample.
        self.assertEqual(score(trajectory, future, config), config.predict_time + 1.0)
        self.assertEqual(score(
            trajectory[:1], future[:, :1], config
        ), config.predict_time + 1.0)

        future[0, 1] = [0.0, 0.0]
        self.assertEqual(score(trajectory, future, config), config.trajectory_times[1])
        future[0, 1] = [3.0, 0.0]
        future[0, 2] = [0.0, 0.0]
        self.assertEqual(score(trajectory, future, config), config.trajectory_times[2])

    def test_dttc_controller_detects_collision_at_its_own_endpoint(self):
        namespace = self.namespace.copy()
        load_definitions("dwa_simwaffi_new_midpoint_dttc.py", {
            "Config", "motion_midpoint", "prepare_linear_motion",
            "calc_trajectory_midpoint_vw", "calc_obstacle_ttc",
        }, namespace)
        config = namespace["Config"]()
        self.reader.config = config
        # Put the first contact at the configured endpoint, independent of
        # changes to the controller's prediction horizon.
        obs_info = np.array([[config.predict_time + 0.2, 0.0, -1.0, 0.0,
                              config.obs_radius, 0.0]])
        future = self.reader.predict_future(obs_info)
        trajectory = namespace["calc_trajectory_midpoint_vw"](
            np.zeros(5), 0.0, 0.0, config
        )
        self.assertEqual(trajectory.shape[0], len(config.trajectory_times))
        self.assertEqual(future.shape, (1, len(config.trajectory_times), 2))
        self.assertEqual(namespace["calc_obstacle_ttc"](
            trajectory, future, config
        ), config.predict_time)


if __name__ == "__main__":
    unittest.main()
