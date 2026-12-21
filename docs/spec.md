# Spec: Collective box delivery (3 boxes, 3 goals, 2 to 5 bots)

Status: resolved (implemented 2026-12-21, scaling to 2–5 bots added 2026-12-22)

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
   - Cameras check the boxes that nobody is pushing. A sighting must repeat in 2 frames before it corrects a box position, which then triggers a re-plan and a broadcast, so the bots that cannot see the box learn it by radio.
   - A bot never drives into a box its camera shows right in front of it, even on the first frame. The straight-ahead depth reading counts too, so a box the object detector misses still stops it.
   - A bot never pushes a box it cannot see in front of it. After 3 frames without it, the box is declared missing: its jobs are dropped, everyone is told, and every bot without a job searches (turns a full circle, then tries the next lookout spot) until a camera finds it.
   - A push that does not move the box has jammed on something the box hides. The pusher marks that cell as an obstacle for everyone and the routes are re-planned around it. The mark clears when a camera identifies a box there.
   - When news about other boxes arrives during a push, the pusher checks that finishing the push leaves every box a route. Push-only boxes can lock each other in, e.g. two boxes and a pillar in a 2x2 square. If finishing the push would trap a box, the pusher stops and the route is re-planned.
   - If the remaining routes can no longer be ordered (each box waits for another), all boxes nobody is pushing are re-planned together. A bot never re-plans a box twice from the same information.
   - When two bots could enter the same cell in the same tick, the one with the lower broadcast rank waits. POSE carries the heading after the bot's action, so a bot that just turned is counted.
   - A bot waits for a passing bot. If a bot is in its way, it asks it to make way. The blocking bot moves only for a higher-ranked bot: pushing beats driving to a job, which beats having no job, and then the lower id wins. It moves to the cheapest cell off the asking bot's line. Where two push lines cross, the lower id goes first.
   - Every claims heartbeat carries the sender's box positions and routes with versions, so lost messages get repaired.
   - Safety nets: a circular wait, or a wait of 80 ticks, makes a bot do a job it can start right now.
6. **Outside benchmark, never used by the bots** (`gridswarm/benchmark.py`):
   - optimal: a central brute force over every split and order of the same jobs;
   - one box per bot: like last semester's centralized system, each box is delivered whole by one bot (no handovers), with the matching chosen centrally. With fewer bots than boxes, some bots deliver two boxes one after the other;
   - every plan is also executed in the simulator.

## Results (2026-12-21)

`python3 scripts/benchmark_delivery.py`, energy:

| scenario  | optimal estimate | optimal executed | one box per bot | bidding |
|-----------|------------------|------------------|-----------------|---------|
| relay     | 46.5 | 47.5 | 57.0 | **47.5** (3 handovers) |
| cluster   | 57.5 | 57.5 | 67.0 | **61.0** |
| spread    | 79.5 | 79.5 | 93.5 | **84.5** |
| misplaced | –    | –    | –    | **52.0** (camera corrects G) |
| lost_box  | –    | –    | –    | **42.0** (R missing, searched for, found) |
| hidden_box| –    | –    | –    | **81.5** (only B sees R; A and C hear it) |
| jammed_box| –    | –    | –    | **56.0** (push jams on hidden G, 1 bump) |

`python3 scripts/benchmark_delivery.py --random 100`:
- All 100 layouts delivered.
- Bidding used less energy than one box per bot in 82, more in 13, and the same in 5.
- Mean energy: optimal estimate 46.0, optimal executed 47.5, one box per bot 53.8, bidding 48.6.
- 0 bumps and 0 boxes on dead cells.

`--random 40 --noise` (10% detection misses, range noise, 10% packet loss):
- All 40 delivered.
- Bidding used less energy than one box per bot in 32, more in 7, and the same in 1.
- Mean energy: bidding 50.1, optimal executed 49.5, one box per bot 55.5.

Scaling (`--random 50 --bots N`, the same 50 layouts with 2 to 5 bots):

| bots | delivered | optimal executed | one box per bot | bidding | handovers | bumps | mean ticks |
|---|---|---|---|---|---|---|---|
| 2 | 50/50 | 50.6 | 53.0 | **51.7** | 28 | 0 | 48 |
| 3 | 50/50 | 48.8 | 55.3 | **50.0** | 43 | 0 | 45 |
| 4 | 50/50 | 47.8 | 52.6 | **47.9** | 65 | 0 | 40 |
| 5 | 50/50 | 46.3 | 51.3 | **47.4** | 84 | 0 | 40 |

More bots means more handovers, less energy and a faster finish. With 3 boxes the gains flatten out after 4 bots.

With 10%, 20% and 30% packet loss on the named scenarios plus 4 random ones, all 120 runs delivered.

Boxes not where the bots were told (`random_scenario(seed, misplace=k)`, `--misplace K` in the demo), for every team size, without and with noise (10% detection misses, range noise, 20% packet loss), 60 layouts each, 1440 runs:

| bots | misplaced | noise | delivered | bumps | mean energy |
|---|---|---|---|---|---|
| 2 | 0 | no / yes | 60 / 60 | 0 / 0 | 51.1 / 51.3 |
| 2 | 1 | no / yes | 60 / 60 | 2 / 1 | 55.2 / 56.2 |
| 2 | 2 | no / yes | 59 / 59 | 0 / 2 | 55.2 / 56.5 |
| 3 | 0 | no / yes | 60 / 60 | 0 / 0 | 49.4 / 50.4 |
| 3 | 1 | no / yes | 60 / 60 | 1 / 2 | 54.7 / 56.9 |
| 3 | 2 | no / yes | 60 / 60 | 0 / 1 | 54.0 / 55.3 |
| 4 | 0 | no / yes | 60 / 60 | 0 / 1 | 47.4 / 49.0 |
| 4 | 1 | no / yes | 60 / 60 | 1 / 3 | 51.9 / 53.9 |
| 4 | 2 | no / yes | 60 / 59 | 0 / 0 | 52.5 / 51.7 |
| 5 | 0 | no / yes | 60 / 60 | 0 / 1 | 46.8 / 47.8 |
| 5 | 1 | no / yes | 60 / 60 | 1 / 1 | 51.5 / 53.8 |
| 5 | 2 | no / yes | 60 / 60 | 0 / 3 | 50.4 / 53.1 |

No box ever ended on a dead cell. The bumps are pushes that jam on a box hidden behind the pushed one, and, with noise, rare collisions after lost messages. The 3 undelivered runs are the same layout (seed 51, 2 boxes misplaced); see the known limits.

## Known limits

- Bidding still uses more energy than one box per bot in 13 of 100 random layouts. The trades are single jobs or whole boxes; swaps between bots, and moves of a few jobs at once, are not tried.
- The energy estimate ignores waiting order and other bots' bodies. Execution costs about 2 more energy than the plan on average, from detours and making way.
- Routes are fixed per box (one cheapest route). Planning routes and allocation together could do better.
- Each bot computes every bot's exact costs (ordering by DP over subsets). That is fast for 3 boxes and up to 5 bots; many more jobs would need an approximation.
- Box and goal positions are given at start-up. Cameras correct them, and a missing box is searched for, but there is no exploration of an unknown arena.
- A box hidden behind the box being pushed can only be found by jamming into it (one bump).
- A box hidden where the pusher's own box blocks its camera can complete a locked 2x2 block (three boxes and a pillar) that no push can undo. Seen in 3 of 1440 runs, all one layout with 2 boxes misplaced (seed 51). Avoiding it would need a "look before you lock" check by another bot.
