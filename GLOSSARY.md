# Glossary

## Grid swarm (`gridswarm/`)

**Cell / heading**
: The arena is a grid; a bot sits on a cell (x east, y north) facing E, N, W or S. Actions: forward one cell, turn 90° left or right, wait. Bots localise by counting along the lines (odometry), never from the simulator.

**Depth camera**
: Gives range and bearing to what a bot sees; the bot converts them to a cell itself (`measurement_to_cell`).

**Belief / report / confirmation** (exploration)
: What a bot thinks is at a cell, built from its own sightings and other bots' reports. A single report is confirmed by a second bot turning to look; conflicting reports are settled by more looks and a vote.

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
: The benchmark baseline in the style of last semester's centralized system: each bot delivers one whole box, with the matching chosen centrally. There are no handovers.

---

The sections below describe the MuJoCo platform that was removed in commit `f8bca1b` (kept for history and for the hardware parameters).

## Core Concepts

**UGV (Unmanned Ground Vehicle)**
: A differential-drive mobile robot with two independently actuated wheels and a passive caster for stability.

**Differential Drive**
: A drive configuration where turning is achieved by rotating the left and right wheels at different speeds. Linear velocity `v = (v_r + v_l) / 2`, angular velocity `ω = (v_r - v_l) / L` where `L` is wheel separation.

**CTDE (Centralized Training, Decentralized Execution)**
: A MARL paradigm where training uses global information (centralized critic) but deployed actors receive only local observations.

**Local Occupancy Grid**
: A robot-centric 2D grid representing obstacle occupancy in the robot's local frame. Size 32×32 cells at 0.05 m/cell = 1.6×1.6 m field of view.

**Stereo Baseline**
: The distance between the optical centers of the left and right cameras. Configured as 0.10 m.

**Wheel Odometry**
: Dead-reckoning position estimate computed by integrating wheel encoder measurements through the differential-drive kinematic model.

**EKF (Extended Kalman Filter)**
: State estimator fusing wheel odometry (prediction) with IMU measurements (correction) for pose estimation.

## Coordinate Frames

**World Frame**
: Fixed inertial frame. Origin at arena center. Z up.

**Robot Base Frame**
: Attached to chassis center. X forward, Y left, Z up. Origin at ground level.

**Camera Frame**
: Attached to each camera optical center. X right, Y down, Z forward (OpenCV convention).

## Physical Parameters

**Wheel Radius (r)**
: 0.05 m. Relates wheel angular velocity to linear velocity: `v_wheel = r * ω_wheel`.

**Wheel Separation (L)**
: 0.25 m. Distance between drive wheel centers.

**Chassis Footprint**
: 0.30 × 0.25 m (length × width). Bounding box for collision.

**Caster Offset**
: [0, -0.15, -0.05] m in robot frame (behind and below chassis center).

## Sensor Definitions

**IMU (Inertial Measurement Unit)**
: Accelerometer (linear acceleration + gravity) + Gyroscope (angular velocity). Mounted at chassis center, 0.10 m above ground.

**Wheel Encoder**
: Joint position and velocity sensor on each drive wheel hinge joint.

**Ground Truth**
: Perfect state from MuJoCo (root_pos, root_quat, root_linvel, root_angvel). FOR EVALUATION ONLY - never used by policy.

**Contact Sensor (Bumper)**
: Touch sensor at front, rear, left, right of chassis.

## Simulation Terms

**Physics Timestep**
: 0.005 s (200 Hz). MuJoCo integration step.

**Control Timestep**
: 0.05 s (20 Hz). Policy action frequency.

**Camera Timestep**
: 0.1 s (10 Hz). Stereo rendering frequency.

**Velocity Actuator**
: MuJoCo actuator applying force `f = kv * (ctrl - velocity)`. Used for wheel velocity control.

**Offscreen Rendering**
: Headless GPU/CPU rendering without display. Required for training on headless servers.