# Spec: Collective box delivery (3 bots, 3 boxes, 3 goals)

Status: resolved (implemented 2026-12-21; next step is RL, see the end)

## Goal

Bots push coloured boxes onto the goals of the same colour, using the least **total energy** for the whole team. There is no central planner: bots split the work among themselves. A box may be handed over partway, and one bot may deliver several boxes.

## Decisions (2026-12-21)

| Topic | Decision |
|---|---|
| Energy | drive 1 per cell, push 1.5 per cell, 90° turn 0.5, wait 0. Minimise the total; break ties on finish time |
| Matching | each box has exactly one goal, of the same colour (R→R, G→G, B→B). That rule is all the bots are told |
| Knowledge | box and goal positions are given to every bot at start-up; cameras keep checking them |
| Goals | floor markers that bots can drive over. A box on its goal is delivered and locked |
| Pushing | one bot per box, push only, never two boxes in a row |
| Dead cells | a box may never be on an edge cell or in a corner formed by obstacles. Scenarios with a box or goal on an edge are rejected |
| Allocation | decentralized bidding |
| Arena | 10x10 cells of 0.2 m |

## Design (as built)

Code: `gridswarm/pushing.py`, `gridswarm/allocation.py`, `gridswarm/delivery_bot.py`. Decisions with reasons: `docs/adr/0002-*.md`, `docs/adr/0003-*.md`.

1. **Box routes.** Every bot computes the same route for each box from the same data: the cheapest series of pushes from box to goal. Changing push direction costs the pusher's walk around the box. Routes keep off other goals and off cells where other boxes will wait, if they can. A box that is boxed in may be routed through a box that will be pushed away first.
2. **Jobs.** Each route is split at its turns into straight segments. Each segment is a job: stand behind the box, push N cells one way. Handovers can only happen at turns: in the middle of a straight run, pushing on (1.5 per cell) is always cheaper than another bot driving over.
3. **"Before" rules.** A box waits at its start, between its segments, and on its goal. If another box's job needs one of those cells, the two jobs get an order (`job_precedence`). Example: "green's second push must happen before blue's first push". Every bot derives the same rules from the same routes.
4. **Trading.** Each bot holds an ordered list of jobs and broadcasts its claims, its order and its pose. Because every bot uses the same energy model, any bot can compute any other bot's cost exactly.
   - An unclaimed job goes to the bot that can add it most cheaply.
   - On its turn, a bot takes one job, or all remaining steps of one box, from their holders if the team total drops by more than 0.5.
   - The newest claim wins a job. A started job is locked.
   - A bot's order respects the "before" rules. No claim or order may make bots wait on each other in a loop.
   - Every trade lowers the team total, so trading stops. In practice it takes about 10 ticks; there is a 40-tick cap.
5. **Execution.**
   - A bot starts a job when its box is in place and every job before it is done. Until then it waits at the job's start (waiting is free).
   - Before acting on a box, the pusher checks it is still where expected. While pushing it reserves the box's remaining line and dead-reckons the box. Box moves are broadcast with versions.
   - Cameras check the boxes that nobody is pushing. A sighting must repeat in 2 frames before it corrects a box position, which then triggers a re-plan.
   - A bot waits for a passing bot. If a bot is in its way, it asks it to make way. The blocking bot moves only for a higher-ranked bot: pushing beats driving to a job, which beats having no job, and then the lower id wins. It moves to the cheapest cell off the asking bot's line. Where two push lines cross, the lower id goes first.
   - Every claims heartbeat carries the sender's box positions and routes with versions, so lost messages get repaired.
   - Safety nets: a circular wait, or a wait of 80 ticks, makes a bot do a job it can start right now.
6. **Outside benchmark, never used by the bots** (`gridswarm/benchmark.py`):
   - optimal: a central brute force over every split and order of the same jobs;
   - one box per bot: like last semester's centralized system, each bot delivers one whole box, with the matching chosen centrally;
   - every plan is also executed in the simulator.

## Results (2026-12-21)

`python3 scripts/benchmark_delivery.py`, energy:

| scenario  | optimal estimate | optimal executed | one box per bot | bidding |
|-----------|------------------|------------------|-----------------|---------|
| relay     | 46.5 | 47.5 | 57.0 | **47.5** (3 handovers) |
| cluster   | 57.5 | 57.5 | 67.0 | **61.0** |
| spread    | 79.5 | 79.5 | 93.5 | **84.5** |
| misplaced | –    | –    | –    | **52.0** (camera corrects G) |

`python3 scripts/benchmark_delivery.py --random 100`:
- All 100 layouts delivered.
- Bidding used less energy than one box per bot in 82, more in 13, and the same in 5.
- Mean energy: optimal estimate 46.0, optimal executed 47.5, one box per bot 53.9, bidding 48.6.
- 0 bumps and 0 boxes on dead cells.

`--random 40 --noise` (10% detection misses, range noise, 10% packet loss):
- All 40 delivered.
- Bidding used less energy than one box per bot in 31, more in 7, and the same in 2.
- Mean energy: bidding 50.5, optimal executed 52.8, one box per bot 56.1.

With 10%, 20% and 30% packet loss on the named scenarios plus 4 random ones, all 120 runs delivered.

## Known limits

- Bidding still uses more energy than one box per bot in 13 of 100 random layouts. The trades are single jobs or whole boxes; swaps between bots, and moves of a few jobs at once, are not tried.
- The energy estimate ignores waiting order and other bots' bodies. Execution costs about 2 more energy than the plan on average, from detours and making way.
- Routes are fixed per box (one cheapest route). Planning routes and allocation together could do better.
- Box and goal positions must be known at start-up. Cameras only correct them.

## Next: reinforcement learning

The rule-based backend is the baseline and the environment. RL candidates, in the order they would pay off:
1. **Trading policy**: learn which trades to propose (MAPPO/QMIX over the claims state) instead of the greedy exact-cost rule.
2. **Execution policy**: learn waiting, making way and detours (the 2-energy execution gap).
3. **Scaling**: 2 to 5 bots and more boxes, where exact ordering (DP over subsets) gets expensive.

Rewards: minus energy, with a bonus per delivered box. The metrics already exist: energy, ticks, handovers, bumps and messages.
