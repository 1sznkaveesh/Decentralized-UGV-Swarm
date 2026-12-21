# Development Log

## 2026-11-01 to 2026-11-03: Earlier platforms (removed)

- Audited last semester's centralized system (`main.py`).
- Built a MuJoCo 3D platform: one differential-drive UGV, stereo perception, then three independent robots.
- Moved to a continuous 2D simulator with decentralized control, reactive collision avoidance, auction-based task allocation and configurable communication.
- Both platforms were replaced by `gridswarm/` on 2026-12-21. Their code and the full log of this period are in commit `6b7d515`.

## 2026-12-21: Platform replaced by `gridswarm/` (grid + shared perception)

The goal is now a decentralized swarm on a line-following grid (10 cm cells) where bots share depth-camera observations and verify each other's reports. Basic rule-based logic comes first; MARL comes later. (This exploration simulation was removed on 2026-12-22.)

- Added `gridswarm/` (world, depth camera, broadcast comms, voting knowledge base, evidence-score occupancy map, turn-aware A*, bot, sim, pygame viewer), `scripts/demo_grid_swarm.py` and `tests/test_gridswarm.py` (25 tests).
- Removed the MuJoCo platform (`simulation/`, `robots/`), the continuous 2D platform (`sim2d/`, `controllers/`, `tasks/`, `communication/`, `benchmarks/`, `baselines/`), their tests, scripts and configs, and the outdated status and architecture docs. All of it is preserved in commit `6b7d515`.
- Known limitation: a depth ray grazing a wall corner can still mark one cell beside it as a wall.


## 2026-12-21: Collective box delivery

Three bots push R, G and B boxes onto the goals of the same colour with the least total energy (drive 1, push 1.5, turn 0.5, wait 0), on a 10x10 grid of 20 cm cells. There is no central planner. Spec, decisions and results: `docs/spec.md`; design decisions: `docs/adr/0002-*.md`, `docs/adr/0003-*.md`.

- **Added:**
  - `gridswarm/energy.py`
  - `gridswarm/pushing.py`: box routes, jobs, "before" rules
  - `gridswarm/allocation.py`: trading with exact team costs
  - `gridswarm/delivery_bot.py`
  - `gridswarm/delivery_scenarios.py`: relay, cluster, spread, misplaced, and random layouts
  - `gridswarm/benchmark.py`: central optimum, one box per bot, executing plans
  - `scripts/demo_delivery.py`: viewer or headless
  - `scripts/benchmark_delivery.py`: per-scenario tables, `--random N`
  - `tests/test_delivery.py`
- **Changed:**
  - `world.py`: pushing, energy accounting, goals, dead-cell count
  - `comms.py`: CLAIMS, BOX_MOVED and ROUTE messages
  - `config.py`: `DeliveryConfig`
  - `sim.py`: delivery completion, total energy
  - `viewer.py`: delivery layer showing goals, jobs with their holders, believed box positions, and energy per bot
- **How the allocation evolved:**
  1. CBBA-style bidding oscillated.
  2. Trading on single-job bids got stuck in local optima, and whole-box bids oscillated.
  3. Exact team-cost trading always settles.
- **Execution problems found and fixed:**
  - Boxes were pushed into each other's waiting cells; fixed with "before" rules.
  - Waiting loops; fixed by checking loop-freedom on every claim and order.
  - Head-on and alternating make-way livelocks; fixed with a strict yield rank.
  - Lost messages left stale box tables; fixed with full-state heartbeats.
- **Results:**
  - 100 random layouts: all delivered. Mean energy: bidding 48.6, central optimum executed 47.5, one box per bot 53.9. Bidding is better than one box per bot in 82 layouts and worse in 13.
  - With noise and up to 30% packet loss, every run delivered.
- **Tests:** 73 passing (exploration and delivery).

## 2026-12-21: Radio made visible; boxes that are not where the bots were told

- **Viewer:** every bot's camera rays; a table of where each bot thinks each box is next to the real position; a radio feed (each message goes from one bot to all others); lines from the sender to every other bot when news goes out; grid drawn as line-following tracks with everything on the intersections; starts playing.
- **New scenarios:** `lost_box`, `hidden_box`, `jammed_box`; `random_scenario(seed, misplace=k)` and `--misplace K`.
- **Bugs found by misplacing boxes in 200 random layouts, fixed:**
  - A bot pushed an empty cell to the goal and called the box delivered. Now it never pushes a box its camera does not show in front of it; after 3 frames the box is declared missing and idle bots search.
  - A jam on a box hidden behind the pushed box repeated up to 92 times. Now the cell is marked for everyone and routes go around it until a camera identifies it.
  - A bot drove into a box (or bot) its camera already showed in front of it. Now it waits.
  - Two bots entered the same cell in the same tick. The lower broadcast rank now waits; POSE carries the heading after the action.
  - A push ended in a 2x2 trap (two boxes and a pillar) because news of the other box arrived mid-push. The pusher now re-checks and stops.
  - Endless re-planning when routes blocked each other. Now they are re-planned together, never twice from the same information.
  - Lost messages left jobs for a box that was already delivered. Delivered boxes no longer have jobs.
- **Results:** see the spec. All 620 runs delivered; the only bumps without noise are jams on hidden boxes.
- **Tests:** 82 passing.

## 2026-12-22: Cleanup to the decentralized delivery system only; 2 to 5 bots

- **Removed:**
  - the exploration simulation: `bot.py`, `knowledge.py`, `local_map.py`, `scenarios.py`, its demo and its tests (box delivery covers shared perception: camera corrections, missing boxes and jams over the radio);
  - the unused root files `grid.py`, `box.py`, `robot.py` and `planner.py`;
  - `configs/ippo.yaml`, the MuJoCo-era ADR 0001 and the MuJoCo glossary;
  - dead code: verification message types, `BotConfig`, phantom detections, the `allow_push` flag, unused geometry helpers.
  - `gridswarm/planner.py` is gone too; its one used function, `nearest_matching`, moved to `pushing.py`.
- **Kept:** `main.py`, last semester's centralized system, for the comparison.
- **Scaling:** `random_scenario(..., n_bots=N)` and `--bots N` in the demo and the benchmark. 2 to 5 bots deliver every box (see the spec).
- **Bug fixed:** the one-box-per-bot baseline produced no plan with more bots than boxes, and left a box out with fewer. Now every box is assigned whole to one bot, and with fewer bots some carry two. 3-bot results are unchanged.
- **Viewer:** coordinate numbers on all four sides.
- **Audit (coverage and dead-code scan):**
  - Bug: bots never read "job started" from claims (a `(bid, since)` pair was compared with `LOCKED`), so they relied on POSE alone. Fixed. Same results without message loss; lower energy with loss.
  - Bug: with camera noise, the object detector could miss a box straight ahead and the bot drove into it, pushing it unseen (once onto the edge, 5 bots). The straight-ahead depth reading now stops the drive too.
  - Removed dead code: `SwarmSim.bot`, `DeliveryBot.describe`, an unused message counter, unused `PlanResult` fields, `delivery_config` overrides, and two impossible "no camera frame" branches.
  - Development log: the MuJoCo and 2D platform history condensed to a summary (full text in commit `6b7d515`).
- **Sweep:** 2 to 5 bots x 0 to 2 misplaced boxes x noise on and off, 1440 runs: 1437 delivered, no box on a dead cell. The 3 misses are one layout; see the spec's known limits.
- **Tests:** 68 passing. The 25 exploration tests were removed; 11 were added: scaling, the baseline with any team size, the depth check, and the recovery behaviours that only particular layouts reach (joint re-plan, trap check, circular wait, parked boxes).
