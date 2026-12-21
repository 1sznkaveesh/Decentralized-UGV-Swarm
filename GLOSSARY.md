# Glossary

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