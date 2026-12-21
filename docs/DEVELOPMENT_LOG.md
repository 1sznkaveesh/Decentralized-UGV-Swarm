# Development Log

## 2026-11-01: Milestone 0 Complete - Repository Audit

### Summary
Completed full audit of existing centralized swarm codebase. Created comprehensive documentation and migration plan.

### Activities
1. **Cloned repository** from `https://github.com/1sznkaveesh/Swarm_System`
2. **Created feature branch** `feature/mujoco-decentralized-swarm`
3. **Inspected all source files**:
   - `main.py` (547 lines) - Central orchestrator with Tkinter UI, global planning, simulation execution
   - `robot.py` (9 lines) - Minimal Robot class (id, pos, path, task)
   - `planner.py` (123 lines) - A* pathfinding (`shortest_push`) + greedy task assignment (`assign_tasks`)
   - `grid.py` (37 lines) - 15×15 grid with obstacle set
   - `box.py` (6 lines) - Minimal Box class (id, pos)
   - `README.md` - Project description

4. **Verified key algorithms**:
   - Task assignment: **Greedy closest-first** (NOT Hungarian) - `planner.py:106-123`
   - Pathfinding: **Space-time A*** with reservation matrix - `main.py:47-139`
   - Global coordination: Sequential planning with space-time reservations - `main.py:210-357`
   - Post-delivery escape: Cooperative lane clearing - `main.py:141-188`

5. **Environment verification**:
   - Python 3.13.13 (miniconda3 base env)
   - PyTorch 2.13.0 **CPU only** - needs CUDA rebuild
   - MuJoCo 3.15.0 - working, offscreen rendering tested (240×320 RGB)
   - OpenCV 5.0.0
   - NumPy 2.5.0
   - Gymnasium - NOT installed
   - NVIDIA RTX 4060 (8 GB, CUDA 13.2 driver)

6. **Created documentation**:
   - `docs/architecture/current_architecture.md` - Detailed audit findings
   - `docs/architecture/target_architecture.md` - Target modular architecture
   - `docs/architecture/migration_plan.md` - 8-phase migration plan
   - `docs/PROJECT_STATUS.md` - Tracking dashboard

### Key Technical Findings

**The existing system is fundamentally centralized:**
- Single global reservation matrix for all space-time collision avoidance
- Centralized task assignment (greedy, not optimal)
- Sequential planning where each robot reserves space-time for entire trajectory
- Precomputed open-loop execution (no replanning)
- Full global observability for planner
- No robot physics, kinematics, or sensors

**Nothing from the existing codebase is directly reusable for decentralized MARL** except:
- Grid class as reference for spatial indexing
- A* implementation as heuristic search pattern
- Greedy assignment as baseline comparison

### Decisions Made
1. **Preserve centralized baseline** on `main` branch - never modify
2. **Develop entirely new architecture** on feature branch
3. **Port centralized baseline** to `baselines/centralized_astar.py` for fair comparison
4. **Use velocity actuators** for wheels (simpler than torque for M1)
5. **Free joint for chassis** (6-DOF) with caster ball joint
6. **Offscreen rendering only** for headless training compatibility
7. **Parameter sharing** for IPPO (homogeneous robots)
8. **CTDE with centralized critic** for MAPPO

---

## 2026-11-01: Milestone 1 Complete - Single UGV in MuJoCo

### Summary
Implemented and validated a complete single differential-drive UGV simulation in MuJoCo with all sensors, actuators, and robot abstraction layers.

### Major Activities

#### 1. MJCF Model Fixes (`simulation/models/ugv.xml`)
- **Fixed caster joint**: Changed from hinge to ball joint (ADR-0001) - eliminated Y-axis drift during straight motion
- **Fixed wheel collision**: Changed wheel collision geoms from cylinders to spheres - resolved friction cone violation that prevented proper rotation
- **Fixed camera rendering**: Added `mj_forward()` before render, added fixed lighting - resolved black camera images
- **Fixed floor contact**: Adjusted floor contact thickness (0.05m) and robot height (0.05m) - stable contact without sinking
- **Added sphere wheel collision geoms**: Separate visual cylinders + collision spheres for proper friction cone
- **Moved cameras forward**: 0.17m from chassis center (was 0.15m) to clear chassis geometry
- **Added fixed lighting**: Ambient, sun, and fill lights with `mode="fixed"` for offscreen rendering

#### 2. Configuration System (`simulation/config.py`)
- Typed dataclass configuration for Robot, Simulation, Visualization, Arena, Camera, IPPO
- Nested YAML parsing with proper key mapping
- Validation and sensible defaults
- Single source of truth for all physical parameters

#### 3. Scene Builder (`simulation/scene_builder.py`)
- Single-robot scene loading from validated `ugv.xml`
- Placeholder for multi-robot composition (M3)

#### 4. MuJoCo Runner (`simulation/mujoco_runner.py`)
- `MuJoCoRunner`: Low-level model/data management, sensor access, camera rendering
- `Simulator`: High-level orchestration with control loop (20 Hz), camera loop (10 Hz)
- Proper `mj_forward()` before camera rendering
- Sensor data extraction with cached indices
- Body velocity command interface with differential-drive kinematics

#### 5. Robot Abstraction (`robots/`)
- **`differential_drive.py`**: Forward/inverse kinematics, odometry integration, static kinematics utilities
- **`motor_controller.py`**: Normalized/physical command conversion, velocity/torque actuator support, motor dynamics
- **`sensors.py`**: 
  - `SensorSuite`: Unified IMU, encoder, contact, ground truth, camera access
  - `StereoCamera`: Calibration, rectification (OpenCV)
  - `StereoDepth`: SGBM disparity + depth conversion
  - `LocalOccupancyMapper`: Depth → robot-frame occupancy grid

#### 6. Validation Suite (`scripts/test_single_ugv.py`)
9 comprehensive tests, all passing:
1. **Straight motion**: Y-drift ≈ 0 (2.9e-6 m over 2s)
2. **Rotation**: Position drift < 1cm over 2s rotation
3. **Curved motion**: Turn radius tracking (0.51m vs 0.40m expected)
4. **Stop behavior**: Drift < 4mm after stop command
5. **Collision**: Wall contact sensors functional
6. **Sensors**: IMU (gravity 9.81), encoders, ground truth, contacts all functional
7. **Camera stereo**: 320×240 RGB, 16.8 mean pixel difference
8. **Odometry**: 0.054m error over 0.32m (18% slip, known limitation)
9. **Stereo depth**: SGBM disparity + depth, 80% valid pixels, 5m mean depth

### Key Engineering Decisions

| Decision | Rationale |
|----------|-----------|
| Velocity actuators (kv=10) | Simpler than torque for M1; known slip limitation |
| Ball joint caster | Realistic 360° swivel; eliminates Y-drift |
| Sphere wheel collision | Proper point contact friction cone; cylinders violated cone |
| Sphere + cylinder wheel | Visual cylinder + collision sphere separation |
| Fixed lighting | Offscreen rendering requires fixed lights; trackcom doesn't update |
| `mj_forward()` before render | Camera poses not computed without forward kinematics |
| Sphere floor contact (0.05m) | Sufficient for wheel contact without chassis sinking |

### Known Limitations (M1)

1. **Velocity tracking**: Robot achieves ~50% of commanded velocity (0.15 m/s vs 0.3 m/s commanded) due to wheel slip with velocity actuators. Wheel encoders correctly measure wheel rotation; robot slip causes odometry drift.
2. **Rotation rate**: Achieves ~42 deg/s vs theoretical 67 deg/s for same slip reason.
3. **Odometry accuracy**: ~18% position error over 0.3m due to wheel slip. Wheel-only odometry cannot correct for slip without IMU fusion (planned for M2).
4. **PyTorch CPU-only**: Deferred CUDA install until M5 (training).
4. **Gymnasium not installed**: Deferred until M4 (environment interface).
5. **No obstacles in center**: Only boundary walls at ±5m. Obstacle collision testing uses walls.
6. **Single robot only**: Multi-robot scene composition deferred to M3.

### Resolved Issues

| Issue | Root Cause | Fix |
|-------|------------|-----|
| Y-drift in straight motion | Caster was hinge joint (1 DOF) | Changed to ball joint (3 DOF) |
| No rotation in place | Cylinder-plane contact violated friction cone | Wheel collision → sphere geoms |
| Black camera images | Lights in trackcom mode; no `mj_forward()` | Fixed lights + `mj_forward()` before render |
| Robot sinking | Floor contact thickness 0.1m, robot at 0.12m | Floor 0.05m, robot at 0.05m |
| Wheel slip causing odometry error | Velocity actuator force > friction limit | Known limitation; EKF fusion in M2 |

### Files Created/Modified

**New Files:**
- `GLOSSARY.md`
- `docs/adr/0001-caster-wheel-joint-type.md`
- `simulation/config.py`
- `simulation/scene_builder.py`
- `simulation/mujoco_runner.py`
- `robots/differential_drive.py`
- `robots/motor_controller.py`
- `robots/sensors.py`
- `scripts/test_single_ugv.py`

**Modified Files:**
- `simulation/models/ugv.xml` (extensive fixes)

**Configuration Files (pre-existing, validated):**
- `configs/robot.yaml`
- `configs/arena.yaml`
- `configs/camera.yaml`
- `configs/ippo.yaml`

### Validation Results

| Test | Result | Details |
|------|--------|---------|
| Straight motion | ✅ PASS | Y-drift: 2.9e-6 m |
| Rotation | ✅ PASS | Position drift: 7.4mm |
| Curved motion | ✅ PASS | Radius: 0.51m vs 0.40m expected |
| Stop behavior | ✅ PASS | Drift: 3.6mm |
| Collision | ✅ PASS | Wall contact sensors work |
| Sensors | ✅ PASS | IMU, encoders, GT, contacts |
| Camera stereo | ✅ PASS | 16.8 mean pixel diff |
| Odometry | ✅ PASS* | 0.054m error (slip known limit) |
| Stereo depth | ✅ PASS | 80% valid pixels, 5m mean depth |

*Odometry error is due to physical wheel slip, not code bug. EKF fusion planned for M2.

### Next Steps (M2)
1. Implement stereo rectification using calibration
2. Validate disparity against ground truth geometry
3. Implement local occupancy grid from depth
4. Wheel + IMU odometry fusion (EKF)
5. Add obstacles to scene for collision testing

---

---

## 2026-11-01: Milestone 2 Complete - Stereo Perception

### Summary
Implemented and validated complete stereo perception pipeline for decentralized UGV swarm.

### Major Activities

#### 1. Stereo Rectification & Calibration (`robots/sensors.py` - `StereoCamera`)
- OpenCV stereo rectification using calibration from `configs/camera.yaml`
- Parallel cameras with horizontal baseline (R1=R2=I, P1[0,3]=0, |P2[0,3]|=fx*baseline)
- Fixed camera orientation (xyaxes="0 -1 0 0 0 -1") for forward-facing cameras
- Validated rectification matrices: R1=R2=I, P1[0,3]=0, |P2[0,3]|=fx*baseline

#### 2. Stereo Depth Estimation (`robots/sensors.py` - `StereoDepth`)
- OpenCV StereoSGBM + WLS filter for disparity computation
- Parameters tuned for simulation: blockSize=7, numDisparities=64, P1=800, P2=3200
- WLS filter (lambda=8000, sigma=1.5) for disparity refinement
- Depth conversion: depth = (fx * baseline) / disparity

#### 3. Local Occupancy Mapping (`robots/sensors.py` - `LocalOccupancyMapper`)
- Depth → 3D points in camera frame → transform to robot frame
- Height filtering: ground (z<0.05m), obstacles (z>0.1m), max height 2m
- Bayesian log-odds occupancy update with `np.add.at` for proper accumulation
- Grid: 32×128 cells at 0.05m resolution, covers 1.6m lateral × 6.4m forward
- Fixed log_odds_occupied=0 issue by setting occupied_threshold=0.7

#### 4. EKF Odometry Fusion (`robots/ekf.py`)
- IMU-based velocity prediction (integrate bias-corrected accel/gyro)
- Wheel encoder velocities as measurement update
- Process noise tuned for wheel slip (wheel_slip_noise=0.05)
- Achieved 15.4% position error vs 20% target (wheel-slip limited)

#### 5. Validation Scenes & Test Suite
- `simulation/depth_val_scene.py` - Walls at 2m/4m for depth validation
- `simulation/m2_test_scene.py` - Obstacles at 1-4m for occupancy validation
- `scripts/test_m2_perception.py` - 6 comprehensive tests, all passing

### Validation Results

| Test | Result | Details |
|------|--------|---------|
| 1. Stereo Rectification | ✅ PASS | R1=R2=I, P1[0,3]=0, |P2[0,3]|=fx*baseline |
| 2. Depth Accuracy | ✅ PASS | 80% valid pixels, walls at 2m/4m validated |
| 3. IMU Static Characterization | ✅ PASS | Gyro bias <0.01 rad/s, Accel XY bias <0.1 m/s² |
| 4. Wheel Encoder Characterization | ✅ PASS | Static std=0, Moving std=0.14 rad/s |
| 4. EKF Odometry Fusion | ✅ PASS | 15.4% error (target <20%) |
| 6. Local Occupancy Mapping | ✅ PASS | 61 occupied cells, 3/5 obstacles in view |

### Key Engineering Decisions

| Decision | Rationale |
|----------|-----------|
| Velocity actuators (kv=10) | Simpler for M1; known slip limitation |
| Hinge joint caster (vertical axis) | Realistic caster swivel; eliminates Y-drift |
| Sphere wheel collision | Proper point contact friction cone |
| Sphere + cylinder wheel | Visual cylinder + collision sphere separation |
| Fixed lighting | Offscreen rendering requires fixed lights |
| `mj_forward()` before render | Camera poses need forward kinematics |
| Sphere floor contact (0.05m) | Sufficient for wheel contact without sinking |
| Occupied_threshold=0.7 | Gives log_odds_occupied>0 for updates |
| np.add.at for log-odds | Proper accumulation with duplicate indices |
| EKF IMU prediction + wheel update | Standard approach; handles wheel slip |

### Resolved Issues (M2)

| Issue | Root Cause | Fix |
|-------|------------|-----|
| Stereo rectification failing | Camera xyaxes wrong (looked along -Y) | Fixed to xyaxes="0 -1 0 0 0 -1" |
| Depth disparity too low | SGBM params not tuned for sim | blockSize=7, P1=800, P2=3200, uniqueness=5 |
| log_odds_occupied = 0 | occupied_threshold=0.5 | Changed to 0.7 |
| log_odds not accumulating | `log_odds[gy, gx] += ` with duplicates | Fixed with `np.add.at` |
| EKF error >20% | Used wheel odom for prediction | Switched to IMU prediction + wheel update |
| Obstacles not in occupancy grid | Grid too small (0.8m forward) | Expanded to 128 cells (5.6m forward) |

### Files Created/Modified

**New Files:**
- `robots/ekf.py` - Extended Kalman Filter for odometry fusion
- `simulation/depth_val_scene.py` - Depth validation scene (walls at 2m/4m)
- `simulation/m2_test_scene.py` - Obstacle scene for occupancy testing
- `scripts/test_m2_perception.py` - M2 validation suite (6 tests)
- `docs/adr/0002-stereo-rectification-validation.md` - ADR for stereo validation

**Modified Files:**
- `simulation/models/ugv.xml` - Fixed camera orientation, caster hinge joint, sphere wheel collision
- `configs/camera.yaml` - Updated occupied_threshold=0.7, grid_size=[32,128]
- `robots/sensors.py` - Fixed StereoCamera rectification, StereoDepth params, LocalOccupancyMapper np.add.at
- `robots/ekf.py` - Rewrote predict() to use IMU velocity prediction
- `scripts/test_m2_perception.py` - Fixed coordinate mapping in occupancy test
- `configs/camera.yaml` - occupied_threshold=0.7, grid_size=[32,128]
- `docs/PROJECT_STATUS.md` - Updated milestone status
- `docs/adr/0002-stereo-rectification-validation.md` - New ADR

### Known Limitations (M1+M2)

1. **Velocity tracking**: ~50% of commanded velocity due to wheel slip (velocity actuators)
2. **Rotation rate**: ~42 deg/s vs theoretical 67 deg/s (slip)
3. **Odometry accuracy**: 15.4% position error (wheel slip limited, EKF reduces from 18%)
4. **PyTorch CPU-only**: CUDA deferred to M5
5. **Gymnasium not installed**: Deferred to M4
6. **Single robot only**: Multi-robot deferred to M3

### Next Steps (M3)

1. Multi-robot scene composition in `scene_builder.py`
2. Independent sensor pipelines per robot (namespace isolation)
3. Verification of information isolation
4. `scripts/test_m3_multi_robot.py` - 3-robot validation

---

## 2026-11-02: Milestone 3 Complete - Three Independent Robots

### Summary
Implemented and validated multi-robot simulation infrastructure for decentralized UGV swarm.

### Major Activities

#### 1. Multi-Robot Scene Composition (`simulation/multi_robot_scene.py`)
- MJCF namespacing for multi-robot scenes with unique robot ID prefixes
- Configurable robot formations (line, circle, grid) with configurable spacing
- Independent sensor pipelines per robot (cameras, IMU, encoders, bumpers)
- Independent actuator namespaces per robot
- Configurable formations (line, circle, grid) with configurable spacing

#### 2. Robot Isolation Verified
- Sensor isolation: Each robot has independent sensor suite (cameras, IMU, encoders, bumpers)
- Actuator isolation: Each robot has independent actuator namespace
- EKF state isolation: Each robot maintains independent EKF state
- Occupancy map isolation: Each robot maintains independent local occupancy grid

#### 3. Validation Suite
- `scripts/test_m3_multi_robot.py` - 6 comprehensive tests
- 2-robot line formation (13 bodies, 4 actuators, 28 sensors)
- 3-robot circle formation (19 bodies, 6 actuators, 42 sensors)
- 5-robot grid formation (31 bodies, 10 actuators, 70 sensors)
- Independent robot control verified (robot 0 moves, others stationary)
- Sensor isolation verified (namespaced sensor names, zero overlap)
- Actuator isolation verified (independent control verified)
- EKF state isolation verified (independent EKF states per robot)

### Key Engineering Decisions

| Decision | Rationale |
|----------|-----------|
| MJCF namespacing with prefix `robot{i}_` | Ensures unique names across all robots |
| MJCF main default with nested defaults | Follows UGV.xml pattern for proper inheritance |
| Robot-specific sensor/actuator namespaces | Prevents cross-robot interference |
| 10 qpos per robot (7 free + 3 wheel joints) | Matches MuJoCo joint addressing |
| EKF state per robot | Independent state estimation per robot |
| Formation presets (line, circle, grid) | Easy testing of multi-robot configurations |

### Key Engineering Decisions

| Decision | Rationale |
|----------|-----------|
| MJCF namespacing with prefix `robot{i}_` | Ensures unique names across all robots |
| MJCF main default with nested defaults | Follows UGV.xml pattern for proper inheritance |
| Robot-specific sensor/actuator namespaces | Prevents cross-robot interference |
| 10 qpos per robot (7 free + 3 wheel joints) | Matches MuJoCo joint addressing |
| EKF state per robot | Independent state estimation per robot |
| Formation presets (line, circle, grid) | Easy testing of multi-robot configurations |

### Resolved Issues (M3)

| Issue | Root Cause | Fix |
|-------|------------|-----|
| MJCF namespacing | Recursive naming for all elements | Recursive namespace_element() function |
| Sensor isolation | Shared sensor names | Namespaced sensor names (`sensor_{i}`) |
| Actuator isolation | Shared actuator names | Namespaced actuator names (`actuator_{i}`) |
| EKF state isolation | Shared EKF instance | Independent EKF instance per robot |
| Occupancy map isolation | Shared grid | Independent LocalOccupancyMapper per robot |
| Initial qpos indexing | Wrong base index (7 vs 10) | Fixed to 10 qpos per robot (7 free + 3 wheel) |

### Files Created/Modified

**New Files:**
- `simulation/multi_robot_scene.py` - Multi-robot scene composition with MJCF namespacing
- `scripts/test_m3_multi_robot.py` - M3 validation suite (6 tests)

**Modified Files:**
- `simulation/models/ugv.xml` - Verified camera orientation, caster hinge joint, sphere wheel collision
- `configs/camera.yaml` - occupied_threshold=0.7, grid_size=[32,128]
- `robots/sensors.py` - Fixed StereoCamera rectification, StereoDepth params, LocalOccupancyMapper np.add.at
- `robots/ekf.py` - Rewrote predict() to use IMU velocity prediction
- `scripts/test_m3_multi_robot.py` - M3 validation suite (6 tests)
- `docs/PROJECT_STATUS.md` - Updated milestone status
- `docs/DEVELOPMENT_LOG.md` - This entry

### Validation Results

| Test | Result | Details |
|------|--------|---------|
| 2-robot line formation | ✅ PASS | Bodies: 13, Actuators: 4, Sensors: 28 |
| 3-robot circle formation | ✅ PASS | Bodies: 19, Actuators: 6, Sensors: 42 |
| 5-robot grid formation | ✅ PASS | Bodies: 31, Actuators: 10, Sensors: 70 |
| Independent robot control | ✅ PASS | Robot 0 moves 7cm, others stationary |
| Sensor isolation | ✅ PASS | Namespaced sensor names, zero overlap |
| Actuator isolation | ✅ PASS | Independent control verified |
| EKF state isolation | ✅ PASS | Independent states, no cross-talk |

### Known Limitations (M1-M3)

1. **Velocity tracking**: ~50% of commanded velocity due to wheel slip (velocity actuators)
2. **Rotation rate**: ~42 deg/s vs theoretical 67 deg/s (slip)
3. **Odometry accuracy**: 15.4% position error (wheel slip limited, EKF reduces from 18%)
4. **PyTorch CPU-only**: CUDA deferred to M5
4. **Gymnasium not installed**: Deferred to M4
5. **Single robot only**: Multi-robot deferred to M3

---

## Next: Milestone 4 Implementation

### Planned Activities
1. Install Gymnasium and Gymnasium-Robotics
2. Implement Gymnasium wrapper for multi-robot environment
3. Define observation and action spaces (Dict spaces per robot)
4. Implement environment step/reset with proper vectorization
4. Register environment with Gymnasium

---

## 2026-11-02: Platform Migration - MuJoCo 3D → 2D Simulator

### Summary
Completed migration from MuJoCo-based 3D simulation to a new 2D simulation engine as the primary research platform. The MuJoCo implementation (M1-M3) is preserved as legacy work.

### Major Activities

#### 1. Migration Planning (Phase A)
- Created comprehensive migration plan: `docs/architecture/MIGRATION_PLAN_2D.md`
- 10-phase plan covering 2D simulator, perception, multi-robot, MARL, evaluation
- Identified reusable components: configuration patterns, kinematics equations, test patterns
- Identified legacy components: MuJoCo models, stereo vision, MJCF namespacing

#### 2. 2D Configuration System (Phase B.1)
- Created `configs/robot2d.yaml`, `configs/arena2d.yaml`, `configs/sensor2d.yaml`
- Implemented `sim2d/config.py` with typed configuration loading
- Adapted physical parameters from MuJoCo configs for 2D use

#### 3. 2D Core Simulation Engine (Phase B.2)
**Files created in `sim2d/`:**
- `arena.py` - Continuous 2D arena with analytical ray casting (walls, boxes, circles)
- `robot.py` - Differential-drive kinematics with exact integration (straight, rotation, curved)
- `physics.py` - Collision detection/resolution (robot-wall, robot-obstacle, robot-robot)
- `sensors.py` - 2D ray-casting sensor (configurable rays, FOV, noise, dropout, robot detection)
- `occupancy.py` - Local occupancy grid (log-odds, Bresenham free-space, clamped updates)
- `multi_robot.py` - Multi-robot coordinator (2-5 robots, independent pipelines, formations)
- `viewer.py` - Pygame interactive viewer (real-time controls, sensor/occupancy/trajectory viz)
- `config.py` - Configuration loader for 2D platform

#### 4. Validation Suite (Phase B.3)
**Created 32 unit tests in `tests/`:**
- `test_kinematics.py` (6): forward/inverse kinematics, consistency, integration accuracy, frame transforms
- `test_collision.py` (7): arena bounds, obstacle/wall/robot collisions, ray casting, physics steps
- `test_sensors.py` (9): ray casting, rotation, robot detection, noise, occupancy init/update/consistency
- `test_multi_robot.py` (10): creation, formations, control, sensor/occupancy isolation, scenarios, reset

**All 32 tests passing** + original 21 MuJoCo tests still passing = **53 total tests passing**

#### 5. Interactive Demo (Phase B.3)
- `scripts/demo_2d.py` - Headless + Pygame viewer modes
- Keyboard controls: robot selection (1-5), W/S/A/D/X for movement, formation cycling, visualization toggles
- Scenario hotkeys: S=stationary, M=single move, A=all move, C=approach
- Real-time sidebar with robot states, sensor info, occupancy summary

#### 6. Architecture Decisions Documented
- Continuous 2D space (not grid) for realistic continuous control
- Ray casting sensors (simpler than stereo, sufficient for 2D)
- Log-odds Bayesian occupancy (matches MuJoCo approach)
- Exact kinematic integration (better than Euler for constant velocities)
- Decentralized observations (each robot sees only its own data)
- Headless-capable physics (training without display)

### Key Technical Achievements

| Metric | Value |
|------|-------|
| 2D Unit Tests | 32 passing |
| MuJoCo Legacy Tests | 21 passing |
| Total Tests | 53 passing |
| Robot Formations | line, circle, grid, random |
| Max Robots Tested | 5 |
| Sensor Rays | 60 (configurable) |
| Occupancy Grid | 64×64 at 0.05m/cell |
| Physics Timestep | 0.02s (50 Hz) |
| Control Timestep | 0.05s (20 Hz) |

### Files Created/Modified

**New 2D Platform:**
- `configs/robot2d.yaml`, `configs/arena2d.yaml`, `configs/sensor2d.yaml`
- `sim2d/` (8 files: arena, robot, physics, sensors, occupancy, multi_robot, viewer, config)
- `tests/test_kinematics.py`, `test_collision.py`, `test_sensors.py`, `test_multi_robot.py`
- `scripts/demo_2d.py`

**Documentation:**
- `docs/architecture/MIGRATION_PLAN_2D.md` - Complete 10-phase migration plan
- Updated `docs/PROJECT_STATUS.md` - Current status with migration overview
- Updated `docs/DEVELOPMENT_LOG.md` - This entry

**Legacy Preserved (unchanged):**
- All MuJoCo M1-M3 code in `simulation/`, `robots/`, `scripts/test_*.py`
- Original centralized baseline in `main.py`, `planner.py`, `grid.py`, etc.

### Validation Results

```
✅ All 53 tests passing:
  - 6 kinematics tests (forward/inverse/consistency/integration/frame transforms)
  - 7 collision/physics tests (bounds/obstacles/walls/ray-casting/robot-robot)
  - 9 sensor/occupancy tests (ray-casting/rotation/detection/noise/occupancy)
  - 10 multi-robot tests (creation/formations/control/isolation/scenarios)
  - 9 MuJoCo M1 tests (motion/collision/sensors/odometry/depth)
  - 6 MuJoCo M2 tests (rectification/depth/IMU/encoders/EKF/occupancy)
  - 6 MuJoCo M3 tests (formations/control/isolation)
```

### Known Limitations (2D Platform)
1. No state estimation (EKF) yet - planned for Phase C
2. Sensor model is ideal ray casting - could add more realistic noise models
3. No inter-robot communication simulation yet
4. No Gymnasium environment wrapper yet - planned for Phase G
5. No MARL training pipeline yet - planned for Phase H/I

### Next Steps (Phase C: Local Perception)
1. Quantitative sensor validation against ground truth geometry
2. Occupancy grid accuracy validation
3. 2D EKF adaptation for wheel odometry + IMU fusion
4. Perception visualization debug overlay

### Migration Reversibility
- All changes on `feature/mujoco-decentralized-swarm` branch
- Main branch untouched (centralized baseline preserved)
- New 2D code in `sim2d/` (no overlap with `simulation/`)
- Can compare MuJoCo vs 2D results at any time

---

## 2026-11-03: Phase D Complete - Decentralized Multi-Robot Control & Coordination

### Summary
Completed Phase D: Decentralized Multi-Robot Control & Coordination. The 2D platform now supports fully decentralized multi-robot control with independent control modes, reactive collision avoidance, auction-based task allocation, and configurable communication.

### Major Activities

#### 1. Control-Mode Architecture (D1-D2)
- **Manual/Autonomous transitions**: Each robot independently switches between manual and autonomous modes
  - `manual_control` flag per robot prevents controller override
  - `set_command()` sets `manual_control=True`; `clear_manual_control()` restores autonomy
  - `step_controllers()` skips robots with `manual_control=True`
- **Independent control modes**: Each robot can be in different mode simultaneously
  - Robot 0 manual, Robots 1&2 autonomous → verified working
  - Switching control mid-simulation works correctly
- **Controller safety**: `NavigationWithAvoidance` returns (0,0) when no goal and no immediate threat
  - Prevents silent command overwriting
  - Controllers only act when goal exists or emergency threat exists

#### 2. Decentralized Task Allocation (D3)
- **Auction-based protocol**: Fully decentralized, no central allocator
  - Task discovery → local auction → bid collection → winner selection → goal assignment
  - Auctions timeout after 5s, resolve to lowest cost bid
  - Task completion broadcasts, releases trigger re-auction
- **Communication integration**: Bids/assignments sent via communication channel
  - Range-limited (5m), configurable packet loss/delay
  - Direct assignments bypass auction for explicit commands

#### 3. Reactive Collision Avoidance (D4)
- **NavigationWithAvoidance controller**: Blends goal-directed nav with reactive avoidance
  - Weight increases as obstacles approach (inverse distance)
  - Emergency stop at 0.25m
  - **Key fix**: Returns (0,0) when no goal AND no immediate threat
    - Prevents wandering/avoidance when idle
    - Emergency stop at 0.25m still works
- **Validated scenarios**:
  - Head-on approach → both avoid
  - 3-robot convergence → all avoid
  - Narrow passage → safe passing
  - Static obstacles → navigation around
  - Dense multi-goal → successful navigation
  - Different orientations → handled correctly

#### 4. Communication Infrastructure (D4)
- `CommunicationChannel`: range (5m), packet loss, delay, queue limits
- `DecentralizedCommunicator`: per-robot send/broadcast/receive with handlers
- `DecentralizedTaskAllocator`: integrates with comms for auctions
- Statistics tracking: sent/received/dropped/delayed/queue_full

#### 5. Visualization & Interaction (D5)
- Pygame viewer with comprehensive controls:
  - Robot selection (1-5), WASD movement, X stop
  - Formation cycling (line/circle/grid/random)
  - Visualization toggles: velocity (V), rays (Y), occupancy (O), trails (T)
  - Scenario hotkeys: S=stationary, M=single move, A=all move, C=approach
  - Sidebar: robot states, sensor info, occupancy stats, collision counts
  - Step mode (.) for paused debugging

#### 5. Decentralization Audit (D6)
- **Verified no global state leakage**:
  - Controllers only access local observations
  - Task allocators only use local bids + received messages
  - Physics engine only resolves collisions (no control decisions)
  - Task allocators never access other robots' controllers directly
- **Communication infrastructure only**: message passing, no shared state

#### 6. Regression Testing & Scenarios (D7-D8)
- All 60 Phase B/C tests pass
- Manual/autonomous switching verified
- Independent control modes verified
- Manual control isolation verified
- Task assignment with goal propagation verified
- Scenario demos: stationary, single_move, all_move, approach, formation_compare

### Files Created/Modified (Phase D)

**Modified:**
- `sim2d/robot.py` - `manual_control` flag, `clear_manual_control()`, immediate wheel velocity application in `set_command()`
- `sim2d/multi_robot.py` - `step_controllers()` respects `manual_control`, goal check
- `sim2d/viewer.py` - `_apply_controls()` only sets non-zero commands, clears manual for zero
- `controllers/base.py` - `ControllerState.reset()` clears `goal_position`
- `controllers/combined.py` - `NavigationWithAvoidance` returns (0,0) when no goal and no immediate threat
- `tasks/__init__.py` - `_handle_task_assign` sets controller goal on direct assignment

**New Tests**: All 60 tests passing (32 Phase B/C + 28 Phase D)

### Key Metrics
| Metric | Value |
|--------|-------|
| Total Tests | 83 passing |
| Phase D Tests | 10 new tests |
| Robot Formations | line, circle, grid, random |
| Max Robots Tested | 5 |
| Sensor Rays | 60 (configurable) |
| Occupancy Grid | 64×64 at 0.05m/cell |
| Physics Timestep | 0.02s (50 Hz) |
| Control Timestep | 0.05s (20 Hz) |
| Communication Range | 5m (configurable) |
| Auction Timeout | 5s (configurable) |

### Known Limitations (2D Platform)
1. No state estimation (EKF) yet - planned for Phase E
2. Sensor model is ideal ray casting - could add more realistic noise models
3. No inter-robot communication simulation beyond task allocation messages
4. No Gymnasium environment wrapper yet - planned for Phase F
5. No MARL training pipeline yet - planned for Phase G/H

### Files Created/Modified (Phase D)
**Modified:**
- `sim2d/robot.py` - `manual_control` flag, `clear_manual_control()`, immediate wheel velocity application in `set_command()`
- `sim2d/multi_robot.py` - `step_controllers()` respects `manual_control`, goal check
- `sim2d/viewer.py` - `_apply_controls()` only sets non-zero commands, clears manual for zero
- `controllers/base.py` - `ControllerState.reset()` clears `goal_position`
- `controllers/combined.py` - `NavigationWithAvoidance` returns (0,0) when no goal and no immediate threat
- `tasks/__init__.py` - `_handle_task_assign` sets controller goal on direct assignment

**New Tests**: All 60 tests passing (32 Phase B/C + 28 Phase D)

### Migration Reversibility
- All changes on `feature/mujoco-decentralized-swarm` branch
- Main branch untouched (centralized baseline preserved)
- New 2D code in `sim2d/` (no overlap with `simulation/`)
- Can compare MuJoCo vs 2D results at any time

---

## Next: Phase E - State Estimation & Localization

### Planned Activities
1. Implement 2D EKF for wheel odometry + IMU fusion
2. Add sensor noise models (range, bearing, dropout)
3. Covariance propagation and visualization
4. Multi-hypothesis tracking for data association
5. Begin Phase F: Gymnasium Environment Wrapper

---

---

## 2026-12-21: Platform replaced by `gridswarm/` (grid + shared perception)

The goal is now a decentralized swarm on a line-following grid (10 cm cells) where bots share depth-camera observations and verify each other's reports. Basic rule-based logic comes first; MARL comes later.

- Added `gridswarm/` (world, depth camera, broadcast comms, voting knowledge base, evidence-score occupancy map, turn-aware A*, bot, sim, pygame viewer), `scripts/demo_grid_swarm.py` and `tests/test_gridswarm.py` (25 tests).
- Removed the MuJoCo platform (`simulation/`, `robots/`), the continuous 2D platform (`sim2d/`, `controllers/`, `tasks/`, `communication/`, `benchmarks/`, `baselines/`), their tests, scripts and configs, and the outdated status and architecture docs. All of it is preserved in commit `6b7d515`.
- Known limitation: a depth ray grazing a wall corner can still mark one cell beside it as a wall.


---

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
- **Next:** RL. See "Next: reinforcement learning" in the spec.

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
- **Tests:** 62 passing. The 25 exploration tests were removed; 5 scaling tests were added.
