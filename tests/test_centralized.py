"""Tests for last semester's centralized planner."""
import os
import sys
import unittest

import pytest

pytest.importorskip("tkinter")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "centralized"))

from main import SolidTrackPlanner, evaluate_fitness  # noqa: E402

RIGHT, DOWN = (1, 0), (0, 1)


def cells(path):
    """(robot cell, box cell, time) for each state of a planned path."""
    return [(robot, box, t) for robot, _, box, t in path]


class DeliveryPlannerTest(unittest.TestCase):
    def setUp(self):
        self.planner = SolidTrackPlanner(12, 12)

    def test_straight_push_reaches_goal(self):
        path = self.planner.plan_coordinated_route((0, 0), RIGHT, (1, 0), (3, 0), {})
        self.assertEqual(cells(path), [((0, 0), (1, 0), 0), ((1, 0), (2, 0), 1), ((2, 0), (3, 0), 2)])

    def test_turns_in_place_before_pushing_in_a_new_direction(self):
        path = self.planner.plan_coordinated_route((1, 0), RIGHT, (1, 1), (1, 3), {})
        self.assertEqual(path[-1][2], (1, 3))
        self.assertEqual(path[1][:3], ((1, 0), DOWN, (1, 1)))  # turn, then push down

    def test_waits_for_a_cell_reserved_by_another_robot(self):
        reservations = {(2, 0, 1): "other"}  # another robot occupies (2, 0) at t = 1
        path = self.planner.plan_coordinated_route((0, 0), RIGHT, (1, 0), (3, 0), reservations)
        self.assertEqual(path[1][0], (0, 0))  # the robot waits one tick
        self.assertEqual(path[-1][2], (3, 0))
        for robot, box, t in cells(path):
            self.assertNotIn((*robot, t), reservations)
            self.assertNotIn((*box, t), reservations)

    def test_no_route_returns_empty_path(self):
        # The box sits in a corner and can never be pushed towards the goal.
        self.assertEqual(self.planner.plan_coordinated_route((10, 11), RIGHT, (11, 11), (5, 5), {}), [])


class ParkingPlannerTest(unittest.TestCase):
    def test_avoids_head_on_swap(self):
        planner = SolidTrackPlanner(12, 12)
        # another robot moves (1, 0) -> (0, 0) between t = 0 and t = 1
        reservations = {(1, 0, 0, 0, 0): "other"}
        path = planner.plan_cooperative_escape((0, 0), RIGHT, (2, 0), (9, 9), 0, reservations)
        self.assertEqual(path[-1][0], (2, 0))
        self.assertEqual(path[1][0], (0, 0))  # cannot enter (1, 0) during the swap


class FitnessTest(unittest.TestCase):
    def test_counts_moves_waits_and_turns(self):
        path = [((0, 0), RIGHT, None, 0), ((0, 0), RIGHT, None, 1), ((0, 0), DOWN, None, 2), ((0, 1), DOWN, None, 3)]
        report = evaluate_fitness(path, ideal_distance=1)
        self.assertEqual((report["moves"], report["waits"], report["turns"]), (1, 1, 1))
        self.assertEqual(report["score"], 1000 - (10 + 2 + 25))
