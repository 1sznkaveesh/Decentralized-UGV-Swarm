# ADR-0001: Caster Wheel Joint Type

## Status
Superseded (2026-12-21): the MuJoCo platform was removed in favour of `gridswarm/` (see commit `f8bca1b`). Kept for history.

## Context
The differential-drive UGV requires a passive caster wheel for stability. The initial MJCF model (ugv.xml) used a hinge joint (rotation around Y-axis only) for the caster wheel.

## Problem
A hinge joint constrains the caster to rotate only around the Y-axis (vertical in the caster's local frame). This prevents the caster from swiveling to align with the direction of motion, causing:
- Lateral forces during turns
- Y-axis drift during straight motion
- Unrealistic physics behavior

## Decision
Change the caster wheel joint from `hinge` to `ball` (3-DOF spherical joint) to allow free rotation in all directions.

## Alternatives Considered
1. **Free joint (6-DOF)**: Allows translation + rotation. Over-constrained for a caster that should stay attached at a fixed offset.
2. **Ball joint (3-DOF)**: Allows rotation only. Correctly models a swivel caster.
3. **Two hinge joints (universal joint)**: More complex, same DOF as ball joint.

## Consequences
- Caster can now align with instantaneous velocity vector
- Eliminates Y-drift during straight motion
- More realistic differential-drive behavior
- Slightly more complex dynamics (3 DOF vs 1 DOF)

## Implementation
In `simulation/models/ugv.xml`:
```xml
<!-- Before -->
<joint name="caster_wheel_joint" type="hinge" axis="0 1 0" .../>

<!-- After -->
<joint name="caster_wheel_joint" type="ball" .../>
```
Remove `axis` attribute (not applicable to ball joint).