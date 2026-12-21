"""Tests for the grid swarm with shared perception."""

import math

import numpy as np
import pytest

from gridswarm import SCENARIOS, Bot, Mode, SimConfig, Status
from gridswarm.camera import DepthCamera
from gridswarm.config import CameraConfig
from gridswarm.geometry import Action, measurement_to_cell, range_bearing, turns_to_see
from gridswarm.knowledge import KnowledgeBase, Report
from gridswarm.planner import plan
from gridswarm.world import GridWorld

E, N, W, S = 0, 1, 2, 3


# ---------------------------------------------------------------- geometry
class TestMeasurementToCell:
    def test_straight_ahead(self):
        # 1.0 m straight ahead at 10 cm per cell = 10 cells east.
        assert measurement_to_cell((0, 0), E, 1.0, 0.0, 0.1) == (10, 0)

    def test_heading_rotates_measurement(self):
        assert measurement_to_cell((5, 5), N, 1.0, 0.0, 0.1) == (5, 15)
        assert measurement_to_cell((5, 5), S, 0.3, 0.0, 0.1) == (5, 2)

    def test_bearing_left_is_counter_clockwise(self):
        # Facing east, 90 degrees to the left is north.
        assert measurement_to_cell((0, 0), E, 0.5, math.pi / 2, 0.1) == (0, 5)

    def test_round_trip(self):
        for target in [(7, 3), (-4, 9), (12, -6), (1, 1)]:
            for h in range(4):
                r, b = range_bearing((2, 2), h, target, 0.1)
                assert measurement_to_cell((2, 2), h, r, b, 0.1) == target

    def test_small_noise_rounds_to_same_cell(self):
        r, b = range_bearing((0, 0), E, (10, 4), 0.1)
        assert measurement_to_cell((0, 0), E, r + 0.03, b + math.radians(1), 0.1) == (10, 4)

    def test_turns_to_see(self):
        # Target behind: two turns. Target to the left: one turn, facing north.
        assert turns_to_see((0, 0), E, (-10, 0), 0.1, 100, 2.5) == (2, W)
        assert turns_to_see((0, 0), E, (0, 10), 0.1, 100, 2.5) == (1, N)
        assert turns_to_see((0, 0), E, (5, 0), 0.1, 100, 2.5) == (0, E)
        assert turns_to_see((0, 0), E, (100, 0), 0.1, 100, 2.5) is None  # out of range


# ------------------------------------------------------------------ camera
class TestDepthCamera:
    def _cam(self):
        return DepthCamera(CameraConfig(range_sigma_m=0, range_sigma_quad=0, bearing_sigma_deg=0),
                           np.random.default_rng(0))

    def test_sees_box_in_front(self):
        w = GridWorld(20, 20)
        w.add_box("red", (10, 5))
        w.add_bot("A", (5, 5), E)
        dets = [d for d in self._cam().capture(w, "A").detections if d.kind == "box"]
        assert len(dets) == 1 and dets[0].object_id == "red"
        assert dets[0].range_m == pytest.approx(0.5)

    def test_wall_blocks_view(self):
        w = GridWorld(20, 20)
        w.add_box("red", (10, 5))
        w.add_wall((8, 0), (8, 19))
        w.add_bot("A", (5, 5), E)
        assert not [d for d in self._cam().capture(w, "A").detections if d.kind == "box"]

    def test_box_behind_not_seen(self):
        w = GridWorld(20, 20)
        w.add_box("red", (2, 5))
        w.add_bot("A", (5, 5), E)
        assert not [d for d in self._cam().capture(w, "A").detections if d.kind == "box"]

    def test_depth_ray_hits_wall(self):
        w = GridWorld(20, 20)
        w.add_wall((8, 0), (8, 19))
        w.add_bot("A", (5, 5), E)
        frame = self._cam().capture(w, "A")
        centre = frame.rays[len(frame.rays) // 2]
        assert centre.hit and 0.2 <= centre.range_m <= 0.3


# --------------------------------------------------------------- knowledge
def rep(src, present=True, cell=(5, 5), tick=1, oid="red"):
    return Report(oid, src, present, cell, tick)


class TestKnowledgeVoting:
    def test_unknown(self):
        assert KnowledgeBase("C").belief("red").status == Status.UNKNOWN

    def test_single_other_source_is_only_reported(self):
        kb = KnowledgeBase("C")
        kb.add(rep("A"))
        assert kb.belief("red").status == Status.REPORTED

    def test_own_sighting_confirms(self):
        kb = KnowledgeBase("C")
        kb.add(rep("C"))
        assert kb.belief("red").status == Status.CONFIRMED

    def test_two_agreeing_sources_confirm(self):
        kb = KnowledgeBase("C")
        kb.add(rep("A", cell=(5, 5)))
        kb.add(rep("B", cell=(6, 5)))  # one cell off: within tolerance
        b = kb.belief("red")
        assert b.status == Status.CONFIRMED and b.supporters == ("A", "B")

    def test_one_vs_one_is_disputed(self):
        kb = KnowledgeBase("C")
        kb.add(rep("A"))
        kb.add(rep("B", present=False))
        assert kb.belief("red").status == Status.DISPUTED

    def test_two_vs_one_rejects(self):
        kb = KnowledgeBase("C")
        kb.add(rep("A"))
        kb.add(rep("B", present=False))
        kb.add(rep("C", present=False))
        assert kb.belief("red").status == Status.REJECTED

    def test_two_vs_one_confirms(self):
        kb = KnowledgeBase("C")
        kb.add(rep("A"))
        kb.add(rep("B"))
        kb.add(rep("C", present=False))
        assert kb.belief("red").status == Status.CONFIRMED

    def test_conflicting_locations_are_disputed(self):
        kb = KnowledgeBase("C")
        kb.add(rep("A", cell=(5, 5)))
        kb.add(rep("B", cell=(15, 5)))
        assert kb.belief("red").status == Status.DISPUTED

    def test_negative_elsewhere_does_not_count(self):
        kb = KnowledgeBase("C")
        kb.add(rep("A", cell=(5, 5)))
        kb.add(rep("B", present=False, cell=(15, 15)))
        assert kb.belief("red").status == Status.REPORTED

    def test_latest_report_per_source_wins(self):
        kb = KnowledgeBase("C")
        kb.add(rep("A", tick=1))
        kb.add(rep("A", present=False, tick=5))
        assert not kb.add(rep("A", present=True, tick=3))  # older, ignored
        assert kb.belief("red").status == Status.REJECTED


# ---------------------------------------------------------------- planner
def test_planner_counts_turns_and_avoids_walls():
    walls = {(2, y) for y in range(0, 4)}
    acts = plan((0, 0), E, {(4, 0)}, lambda c: c in walls or not (0 <= c[0] < 6 and 0 <= c[1] < 6))
    assert acts is not None
    cell, h = (0, 0), E
    from gridswarm.geometry import apply_turn, step
    for a in acts:
        if a == Action.FORWARD:
            cell = step(cell, h)
            assert cell not in walls
        else:
            h = apply_turn(h, a)
    assert cell == (4, 0)


# ------------------------------------------------------------- end to end
class TestScenarios:
    def test_hidden_goal_reached_via_shared_and_verified_info(self):
        sim = SCENARIOS["hidden_goal"]()
        sim.run(300)
        A, B, C = (sim.bot(x) for x in "ABC")
        assert sim.goals_reached()
        assert sim.odometry_ok() and sim.world.bumps == 0
        texts = [t for _, who, t in sim.events]
        # C asked for a second look, B did the look, and only then C went.
        assert any("asking for a second look at red" in t for t in texts)
        assert any("C asked me to confirm red" in t for _, _, t in B.events)
        assert not any("asked me to confirm red" in t for _, _, t in A.events)  # A already reported it
        confirm_tick = next(t for t, who, txt in sim.events if who == "C" and txt.startswith("belief red: confirmed"))
        own_sight_tick = next(t for t, who, txt in sim.events if who == "C" and txt.startswith("I see red"))
        assert confirm_tick < own_sight_tick  # C trusted the team before it could see red itself
        assert C.mode == Mode.DONE

    def test_phantom_is_rejected_by_majority(self):
        sim = SCENARIOS["phantom"]()
        sim.run(120, stop_when_done=False)
        for b in sim.bots:
            assert b.kb.belief("green").status == Status.REJECTED, b.id
        assert sim.bot("C").mode != Mode.DONE
        texts = [t for _, who, t in sim.events if who == "C"]
        assert any("driving over to check myself" in t for t in texts)

    def test_works_with_sensor_noise_and_misses(self):
        cfg = SimConfig(seed=3)
        cfg.camera.miss_prob = 0.1
        cfg.camera.range_sigma_m = 0.02
        sim = SCENARIOS["hidden_goal"](cfg)
        sim.run(400)
        assert sim.goals_reached()
        assert sim.odometry_ok()

    def test_bots_never_read_ground_truth(self):
        # A bot only exposes the decentralized interface.
        sim = SCENARIOS["hidden_goal"]()
        for b in sim.bots:
            assert not any(isinstance(v, GridWorld) for v in vars(b).values())
