# Glossary

**Cell / heading**
: The arena is a grid of line crossings; a bot sits on a cell (x, y): column x from the left, row y from the bottom, facing E, N, W or S. Actions: forward one cell, turn 90° left or right, wait. Bots localise by counting along the lines (odometry), never from the simulator.

**Depth camera**
: Gives range and bearing to what a bot sees; the bot converts them to a cell itself (`measurement_to_cell`).

**Belief**
: A bot's own picture of where each box is. It starts from the positions given at start-up and is corrected by the bot's camera (a sighting must repeat in 2 frames) and by the radio (newest version wins). Bots act only on their beliefs, never on the true world.

**Energy**
: Cost of an action: drive 1 per cell, push 1.5 per cell, 90° turn 0.5, wait 0. The delivery goal is the least total energy for the team.

**Goal**
: A floor marker a box must end on, one per box, same colour (R→R, G→G, B→B). Bots can drive over goals. A box on its goal is **delivered** and locked.

**Dead cell**
: A cell a box may never be pushed onto: the arena edge, or a corner made by obstacles (the box could never be pushed out).

**Route**
: The cheapest series of pushes taking a box to its goal. Every bot computes the same routes from the same data. Re-planned routes carry a version; the newest wins.

**Job (segment)**
: One straight part of a route: stand behind the box, push it N cells one way. Named box + index, e.g. `G1` is green's second push.

**Handover**
: A job done by a different bot than the box's previous job: one bot leaves the box at a turn, another continues.

**"Before" rule**
: An order between two jobs, e.g. "G1 before B0", because one box would otherwise be pushed into a cell where another box is waiting (`job_precedence`). Steps of the same box are always in order.

**Claim / bid**
: A bot's announcement that it holds a job, with the energy it would save by dropping it (bid) and when it took it. The newest claim wins; a job a bot has started is **locked**.

**Trade (take-over)**
: A bot takes a job, or all remaining steps of a box, from the bots holding them, only if the team's total energy drops (by more than 0.5).

**Waiting loop**
: Bots each waiting for a job another of them will only do later, so nobody can start. Trading never picks orders that form one.

**Settled / committed**
: Trading has stopped changing (a full round of turns with no change); bots commit to their jobs and start moving. Jobs that appear later (after a re-plan) are still picked up.

**Make way**
: A bot blocked by another bot asks it to move. The blocking bot steps aside to the cheapest cell off the asking bot's line, but only for a higher-ranked bot (pushing > driving to a job > no job, then lower id).

**Radio**
: The broadcast channel. All bots are identical, and every message reaches every other bot (unless it is lost). POSE goes out every tick; CLAIMS go out on every change and as a heartbeat carrying the sender's whole picture; BOX_MOVED and ROUTE go out as news.

**Missing box**
: A box that is not where the bots believe it is. The pusher finds this out when its camera does not show the box in front of it for 3 frames. The box's jobs are dropped and every bot without a job searches for it until a camera sees it.

**Jam / unseen cell**
: A push that does not move the box: something the box hides from the pusher's camera is behind it. That cell becomes an obstacle for every bot until a camera identifies a box there.

**Trap**
: Boxes that can only be pushed can lock each other in (two boxes and a pillar in a 2x2 square). A pusher that learns new box positions mid-push stops if finishing would trap a box.

**One box per bot**
: The benchmark baseline in the style of last semester's centralized system: each box is delivered whole by one bot, with the matching chosen centrally. There are no handovers. With fewer bots than boxes, some bots deliver two.
