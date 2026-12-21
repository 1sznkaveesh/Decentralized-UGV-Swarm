"""Tests for collective box delivery."""

import pytest

from gridswarm.allocation import Allocator
from gridswarm.benchmark import one_box_per_bot_plan, optimal_plan, run_plan
from gridswarm.delivery_scenarios import (DELIVERY_SCENARIOS, delivery_config, make_delivery, random_scenario)
from gridswarm.energy import EnergyModel
from gridswarm.geometry import Action
from gridswarm.pushing import ArenaRules, Segment, job_precedence, plan_box_route
from gridswarm.world import GridWorld

E, N, W, S = 0, 1, 2, 3


# ------------------------------------------------------------ physics / energy
class TestWorldPushing:
    def _world(self):
        w = GridWorld(10, 10, 0.2)
        w.add_box("R", (4, 4), goal=(6, 4))
        w.add_bot("A", (3, 4), E)
        return w

    def test_energy_per_action(self):
        w = self._world()
        assert w.apply("A", Action.TURN_LEFT) and w.energy["A"] == 0.5
        assert w.apply("A", Action.WAIT) and w.energy["A"] == 0.5
        w.apply("A", Action.TURN_RIGHT)
        assert w.apply("A", Action.FORWARD)          # pushes R from (4,4) to (5,4)
        assert w.boxes["R"].cell == (5, 4) and w.bodies["A"].cell == (4, 4)
        assert w.energy["A"] == pytest.approx(0.5 + 0.5 + 1.5)

    def test_delivered_box_is_locked(self):
        w = self._world()
        w.apply("A", Action.FORWARD)
        w.apply("A", Action.FORWARD)
        assert w.boxes["R"].delivered
        assert not w.apply("A", Action.FORWARD)      # cannot push it off its goal
        assert w.boxes["R"].cell == (6, 4)

    def test_cannot_push_two_boxes(self):
        w = self._world()
        w.add_box("G", (5, 4))
        assert not w.apply("A", Action.FORWARD)
        assert w.boxes["R"].cell == (4, 4)


# ------------------------------------------------------------------- routes
class TestRoutes:
    rules = ArenaRules(10, 10, [(5, 5)])

    def test_edges_and_corners_are_dead(self):
        assert self.rules.is_dead_for_box((0, 4)) and self.rules.is_dead_for_box((4, 9))
        assert not self.rules.is_dead_for_box((1, 1))
        corner = ArenaRules(10, 10, [(4, 5), (5, 4)])
        assert corner.is_dead_for_box((4, 4))         # walls on two sides

    def test_route_splits_at_turns(self):
        segs = plan_box_route(self.rules, "R", (2, 2), (7, 7), [], [], EnergyModel())
        assert len(segs) == 2 and segs[0].end == segs[1].start
        assert segs[-1].end == (7, 7)
        assert {s.heading for s in segs} == {E, N}

    def test_route_never_uses_edge_cells(self):
        segs = plan_box_route(self.rules, "R", (1, 1), (8, 8), [], [], EnergyModel())
        for s in segs:
            for c in s.cells():
                assert not self.rules.is_edge(c)

    def test_route_avoids_other_boxes(self):
        segs = plan_box_route(self.rules, "R", (2, 4), (7, 4), [(4, 4)], [], EnergyModel())
        assert segs and all((4, 4) not in s.cells() for s in segs)

    def test_scenario_rejects_goal_on_edge(self):
        with pytest.raises(ValueError, match="edge"):
            make_delivery(delivery_config(), [("A", (0, 0), N)], {"R": ((3, 3), (0, 5))})


# ---------------------------------------------------------------- job order
class TestJobOrder:
    def test_box_steps_in_order(self):
        r = [Segment("R", 0, (2, 2), E, 3), Segment("R", 1, (5, 2), N, 3)]
        preds, ok = job_precedence({"R": r})
        assert ok and preds == {"R0": set(), "R1": {"R0"}}

    def test_route_through_another_goal_goes_first(self):
        # R is pushed east through (4, 3); B's single job ends on its goal (4, 3).
        routes = {"R": [Segment("R", 0, (2, 3), E, 4)], "B": [Segment("B", 0, (4, 5), S, 2)]}
        preds, ok = job_precedence(routes)
        assert ok and "R0" in preds["B0"]       # R passes before B arrives

    def test_box_in_the_way_moves_first(self):
        # B sits on R's route at (4, 3); B's job pushes it away north.
        routes = {"R": [Segment("R", 0, (2, 3), E, 4)], "B": [Segment("B", 0, (4, 3), N, 2)]}
        preds, ok = job_precedence(routes)
        assert ok and "B0" in preds["R0"]

    def test_box_resting_between_steps(self):
        # B goes (4,1)->(4,3), waits there, then (4,3)->(7,3). R passes (4,3) going north.
        routes = {"B": [Segment("B", 0, (4, 1), N, 2), Segment("B", 1, (4, 3), E, 3)],
                  "R": [Segment("R", 0, (4, 5), S, 3)]}
        preds, ok = job_precedence(routes)
        assert ok
        assert "B1" in preds["R0"] or "R0" in preds["B0"]   # R waits for B to move on, or goes first

    def test_unorderable_routes_are_flagged(self):
        # B ends on (4,5) after passing (4,4); G ends on (4,4) after passing (4,5).
        # Each must go before the other: no order works.
        routes = {"B": [Segment("B", 0, (4, 3), N, 2)], "G": [Segment("G", 0, (4, 6), S, 2)]}
        _, ok = job_precedence(routes)
        assert not ok

    def test_every_random_layout_gets_orderable_routes(self):
        for seed in range(60):
            b0 = random_scenario(seed).bots[0]
            _, ok = job_precedence(b0.routes)
            assert ok, seed
            for box, route in b0.routes.items():
                assert route or b0.box_cells[box] == b0.goals[box], (seed, box)

    def test_boxed_in_box_routes_through_a_box_that_moves_first(self):
        # Blue at (5,6) is boxed in by green (4,6), red (5,5) and the pillar.
        bots, boxes = [("A", (5, 4), E), ("B", (5, 7), S), ("C", (8, 5), E)], \
            {"R": ((5, 5), (3, 6)), "G": ((4, 6), (3, 1)), "B": ((5, 6), (5, 1))}
        sim = make_delivery(delivery_config(), bots, boxes, [(5, 3)])
        b0 = sim.bots[0]
        assert b0.routes["B"]
        assert b0.precedence()["B0"] & {"G0", "R0"}
        sim.run(800)
        assert sim.goals_reached()


# --------------------------------------------------------------- allocation
class TestAllocator:
    def _setup(self):
        jobs = {s.job_id: s for s in [Segment("R", 0, (2, 2), E, 3), Segment("R", 1, (5, 2), N, 3),
                                      Segment("G", 0, (6, 6), W, 2)]}
        rules, energy = ArenaRules(10, 10), EnergyModel()
        from gridswarm.pushing import travel

        def cost(pose, seg):
            r = travel(rules, pose, seg.stand, {seg.start}, energy)
            return None if r is None else r[0] + 1.5 * seg.length
        return jobs, cost

    def test_best_order_keeps_box_steps_in_order(self):
        jobs, cost = self._setup()
        a = Allocator("A")
        a.set_precedence(jobs)
        _, order = a.best_order(["R1", "G0", "R0"], jobs, ((0, 0), E), cost)
        assert order.index("R0") < order.index("R1")

    def test_detects_waiting_loop(self):
        jobs, _ = self._setup()
        a = Allocator("A")
        a.set_precedence(jobs)             # only "R0 before R1"
        a.receive("B", 1, {"R1": (1.0, 1), "G0": (1.0, 1)}, [], ["R1", "G0"])   # B: R1 first, then G0
        assert a.creates_wait_loop(["G0", "R0"], jobs)       # I'd do G0 before R0 -> loop
        assert not a.creates_wait_loop(["R0", "G0"], jobs)

    def test_alone_takes_every_job(self):
        jobs, cost = self._setup()
        a = Allocator("A")
        a.update(jobs, ((1, 2), E), cost, tick=1)
        assert set(a.path) == set(jobs)

    def test_newest_claim_wins(self):
        jobs, cost = self._setup()
        a = Allocator("A")
        a.update(jobs, ((1, 2), E), cost, tick=1)
        a.receive("B", 2, {"G0": (3.0, 2)}, [], ["G0"])   # B took G0 at tick 2
        assert a.owner("G0") == "B"
        a.update(jobs, ((1, 2), E), cost, tick=3)
        assert "G0" not in a.path

    def test_started_job_cannot_be_taken(self):
        jobs, cost = self._setup()
        a = Allocator("A")
        a.update(jobs, ((1, 2), E), cost, tick=1)
        a.lock("R0", 1)
        a.receive("B", 2, {"R0": (0.0, 2)}, [], ["R0"])
        assert a.owner("R0") == "A"

    def test_takes_over_only_if_team_saves(self):
        """B sits next to G0; A (far away) holds it. B takes it over; A would not take it back."""
        jobs, cost = self._setup()
        poses = {"A": ((1, 2), E), "B": ((7, 6), W)}
        a, b = Allocator("A"), Allocator("B")
        for me, other in ((a, b), (b, a)):
            me.pose_of = lambda agent, poses=poses: poses[agent]
            me.team = lambda: ["A", "B"]
        a.path, a.since = ["R0", "R1", "G0"], {"R0": 1, "R1": 1, "G0": 1}
        b.receive("A", 1, a.my_claims(), [], a.path)
        b.update(jobs, poses["B"], cost, tick=2)
        assert b.path == ["G0"]
        a.receive("B", 2, b.my_claims(), [], b.path)
        a.update(jobs, poses["A"], cost, tick=3)
        assert "G0" not in a.path and set(a.path) == {"R0", "R1"}


    def test_unclaimed_job_goes_to_cheapest_bot(self):
        jobs, cost = self._setup()
        poses = {"A": ((1, 2), E), "B": ((7, 6), W)}
        a, b = Allocator("A"), Allocator("B")
        for me in (a, b):
            me.pose_of = lambda agent: poses[agent]
            me.team = lambda: ["A", "B"]
        a.update(jobs, poses["A"], cost, tick=1)
        assert "G0" not in a.path              # B is next to G0, so A leaves it for B
        b.receive("A", 1, a.my_claims(), [], a.path)
        b.update(jobs, poses["B"], cost, tick=2)
        assert "G0" in b.path

    def test_settled_plans_never_wait_in_a_loop(self):
        for name in ("spread", "relay", "cluster"):
            sim = DELIVERY_SCENARIOS[name]()
            while sim.tick < 60 and not all(bot.alloc.committed for bot in sim.bots):
                sim.step()
            for bot in sim.bots:
                assert not bot.alloc.creates_wait_loop(bot.alloc.path, bot.jobs()), (name, bot.id)


# ------------------------------------------------------------ moving around
def test_idle_bot_gets_out_of_the_pushers_way():
    # C stands on the line R must be pushed along; A is the natural pusher.
    sim = make_delivery(delivery_config(), [("A", (1, 4), E), ("B", (9, 9), S), ("C", (5, 4), N)],
                        {"R": ((2, 4), (7, 4))})
    sim.run(200)
    assert sim.goals_reached()
    assert sim.world.bumps == 0


def test_head_on_in_a_corridor_does_not_livelock():
    sim = DELIVERY_SCENARIOS["spread"]()
    sim.run(600)
    assert sim.goals_reached()
    assert sum("making way" in text for _, _, text in sim.events) < 10


# --------------------------------------------------------------- end to end
@pytest.mark.parametrize("name", list(DELIVERY_SCENARIOS))
def test_scenarios_deliver_every_box(name):
    sim = DELIVERY_SCENARIOS[name]()
    sim.run(600)
    assert sim.goals_reached(), name
    assert sim.world.dead_cell_violations == 0
    assert sim.odometry_ok()


def test_relay_uses_handovers_and_beats_one_box_per_bot():
    make = DELIVERY_SCENARIOS["relay"]
    probe = make()
    b0 = probe.bots[0]
    poses = {b.id: (b.cell, b.heading) for b in probe.bots}
    best = optimal_plan(b0.rules, b0.energy, poses, dict(b0.box_cells), b0.goals)
    one = one_box_per_bot_plan(b0.rules, b0.energy, poses, dict(b0.box_cells), b0.goals)
    assert best.estimate <= one.estimate
    bidding = run_plan(make, None)
    assert bidding["delivered"] and bidding["handovers"] >= 1
    assert bidding["energy"] < run_plan(make, one.plan)["energy"]


def test_cameras_correct_a_misplaced_box():
    sim = DELIVERY_SCENARIOS["misplaced"]()
    sim.run(600)
    assert sim.goals_reached()
    assert any("camera: G is at (5, 6)" in text for _, _, text in sim.events)


def test_one_bot_sees_the_box_and_the_others_hear_it():
    sim = DELIVERY_SCENARIOS["hidden_box"]()
    sim.run(600)
    assert sim.goals_reached() and sim.world.bumps == 0
    seers = {who for _, who, text in sim.events if text.startswith("camera: R is at (4, 8)")}
    heard = {who for _, who, text in sim.events if text.startswith("radio: B says R is at (4, 8)")}
    assert seers == {"B"} and heard == {"A", "C"}


def test_a_lost_box_is_announced_searched_for_and_found():
    sim = DELIVERY_SCENARIOS["lost_box"]()
    sim.run(600)
    assert sim.goals_reached() and sim.world.bumps == 0
    texts = [text for _, _, text in sim.events]
    assert any("R is not at (7, 5): it is missing" in t for t in texts)
    assert sum("says R is not at (7, 5): help search" in t for t in texts) == 2
    assert any(t.startswith("camera: found R at (4, 2)") for t in texts)


def test_nobody_pushes_a_box_it_cannot_see():
    # The bots are told R is at (4,4) but it is not anywhere near there.
    sim = make_delivery(delivery_config(), [("A", (1, 4), E), ("B", (9, 9), S), ("C", (9, 0), N)],
                        {"R": ((4, 4), (7, 4))}, actual_boxes={"R": (4, 7)})
    sim.run(400)
    assert sim.goals_reached()
    assert sim.world.boxes["R"].cell == (7, 4)
    sim.step()
    sim.step()      # let the last radio message arrive
    assert all(b.box_cells["R"] == (7, 4) for b in sim.bots)


def test_a_jammed_push_marks_the_cell_for_everyone():
    # G really sits right behind R, hidden by R from the pusher's camera.
    sim = DELIVERY_SCENARIOS["jammed_box"]()
    sim.run(600)
    assert sim.goals_reached()
    assert sim.world.bumps == 1                     # the jam itself, felt once
    texts = [text for _, _, text in sim.events]
    assert any("push jammed: something I can't see is at (3, 4)" in t for t in texts)
    assert sum("something unseen blocks (3, 4)" in t for t in texts) == 2
    assert any(t.startswith("camera: found G at (3, 4)") for t in texts)
    assert all(not b.unknown for b in sim.bots)    # explained once G was identified there


def test_central_baselines_are_valid_plans():
    for name in ("relay", "cluster", "spread"):
        probe = DELIVERY_SCENARIOS[name]()
        b0 = probe.bots[0]
        poses = {b.id: (b.cell, b.heading) for b in probe.bots}
        best = optimal_plan(b0.rules, b0.energy, poses, dict(b0.box_cells), b0.goals)
        one = one_box_per_bot_plan(b0.rules, b0.energy, poses, dict(b0.box_cells), b0.goals)
        assert best.plan and one.plan
        assert best.estimate <= one.estimate
        assert run_plan(DELIVERY_SCENARIOS[name], best.plan)["delivered"]
        assert run_plan(DELIVERY_SCENARIOS[name], one.plan)["delivered"]


def test_bidding_beats_one_box_per_bot_on_the_benchmark_scenarios():
    for name in ("relay", "cluster", "spread"):
        make = DELIVERY_SCENARIOS[name]
        probe = make()
        b0 = probe.bots[0]
        poses = {b.id: (b.cell, b.heading) for b in probe.bots}
        one = one_box_per_bot_plan(b0.rules, b0.energy, poses, dict(b0.box_cells), b0.goals)
        assert run_plan(make, None)["energy"] < run_plan(make, one.plan)["energy"], name


@pytest.mark.parametrize("seed", range(12))
def test_random_layouts_deliver(seed):
    sim = random_scenario(seed)
    sim.run(800)
    assert sim.goals_reached(), f"seed {seed}"
    assert sim.world.dead_cell_violations == 0


@pytest.mark.parametrize("name", ["relay", "spread", "misplaced", "lost_box", "hidden_box"])
def test_survives_noise_and_lost_messages(name):
    cfg = delivery_config()
    cfg.camera.miss_prob = 0.1
    cfg.camera.range_sigma_m = 0.02
    cfg.comms.drop_prob = 0.3
    sim = DELIVERY_SCENARIOS[name](cfg)
    sim.run(800)
    assert sim.goals_reached()
    assert sim.world.dead_cell_violations == 0


@pytest.mark.parametrize("n_bots", [2, 4, 5])
def test_two_to_five_bots_deliver(n_bots):
    for seed in range(4):
        sim = random_scenario(seed, n_bots=n_bots)
        assert len(sim.bots) == n_bots
        sim.run(800)
        assert sim.goals_reached(), f"{n_bots} bots, seed {seed}"
        assert sim.world.bumps == 0 and sim.world.dead_cell_violations == 0


@pytest.mark.parametrize("n_bots", [2, 5])
def test_one_box_per_bot_covers_every_box_with_any_team_size(n_bots):
    probe = random_scenario(1, n_bots=n_bots)
    b0 = probe.bots[0]
    poses = {b.id: (b.cell, b.heading) for b in probe.bots}
    one = one_box_per_bot_plan(b0.rules, b0.energy, poses, dict(b0.box_cells), b0.goals)
    planned = {j for js in one.plan.values() for j in js}
    assert planned == {s.job_id for r in b0.routes.values() for s in r}     # every job of every box
    boxes_per_bot = [len({j[0] for j in js}) for js in one.plan.values() if js]
    assert max(boxes_per_bot) == (2 if n_bots == 2 else 1)


def _noisy(seed):
    cfg = delivery_config()
    cfg.seed = seed
    cfg.camera.miss_prob = 0.1
    cfg.camera.range_sigma_m = 0.02
    cfg.comms.drop_prob = 0.2
    return cfg


# Recovery behaviours that only show up in particular random layouts (found by sweeping).
@pytest.mark.parametrize("misplace, noise, n_bots, seed, behaviour", [
    (2, False, 3, 55, "routes were blocking each other"),     # joint re-plan
    (2, False, 3, 51, "would trap a box"),                    # trap check mid-push
    (2, True, 3, 28, "breaking a circular wait"),             # safety net for lost messages
    (1, False, 5, 27, "parked box is on my start cell"),
    (2, False, 3, 34, "another box blocks the push"),
])
def test_recovery_behaviours(misplace, noise, n_bots, seed, behaviour):
    cfg = _noisy(seed) if noise else delivery_config()
    sim = random_scenario(seed, cfg, misplace=misplace, n_bots=n_bots)
    sim.run(800)
    assert any(behaviour in text for _, _, text in sim.events)
    assert sim.goals_reached() and sim.world.dead_cell_violations == 0


def test_depth_reading_stops_a_drive_into_a_box_the_detector_missed():
    # The detector missed R right in front of A; without the depth check A pushed R onto the edge.
    sim = random_scenario(34, _noisy(34), misplace=1, n_bots=5)
    sim.run(800)
    assert sim.goals_reached() and sim.world.dead_cell_violations == 0 and sim.world.bumps == 0
