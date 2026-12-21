"""
2D Physics Engine for Differential-Drive Robot Simulation

Handles collision detection and resolution between:
- Robot and walls
- Robot and static obstacles (boxes, circles)
- Robot and robot

Uses a simple but effective penetration resolution approach:
1. Detect all collisions
2. Compute penetration depths and normals
3. Resolve by pushing robots apart along collision normals
4. Apply velocity corrections (stop on collision)
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np
from numpy.typing import NDArray

from .arena import Arena2D, Obstacle2D, Wall2D, ObstacleType
from .robot import Robot2D, RobotState2D
from .config import get_config2d, RobotConfig2D


@dataclass
class CollisionResult:
    """Result of a collision check."""
    collided: bool
    penetration_depth: float = 0.0
    normal: NDArray = None          # Normal pointing FROM obstacle TO robot
    contact_point: NDArray = None   # Contact point in world frame
    obstacle_type: str = ""         # 'wall', 'obstacle', 'robot'
    obstacle_index: int = -1        # Index of obstacle/robot
    
    def __post_init__(self):
        if self.normal is None:
            self.normal = np.zeros(2, dtype=np.float32)
        if self.contact_point is None:
            self.contact_point = np.zeros(2, dtype=np.float32)


class PhysicsEngine2D:
    """
    2D Physics engine for multi-robot simulation.
    
    Handles collision detection and resolution for:
    - Circular robots
    - Rectangular/circular static obstacles
    - Arena walls
    """
    
    def __init__(self, arena: Arena2D, config: Optional[RobotConfig2D] = None):
        self.arena = arena
        self.config = config or get_config2d().robot
        self.robot_radius = self.config.collision_radius
        
        # Collision resolution parameters
        self.restitution = 0.0      # Coefficient of restitution (0 = inelastic)
        self.friction = 0.5         # Tangential friction coefficient
        self.max_penetration_resolution = 0.1  # Max correction per step
        
        # Collision tracking
        self.collisions_this_step: List[CollisionResult] = []
        self.total_collisions = 0
    
    def check_robot_wall_collision(self, robot: Robot2D) -> List[CollisionResult]:
        """Check collision between robot and arena walls."""
        collisions = []
        pos = np.array([robot.state.x, robot.state.y])
        
        for i, wall in enumerate(self.arena.walls):
            dist = wall.distance_to_point(pos)
            if dist < self.robot_radius:
                penetration = self.robot_radius - dist
                # Normal points from wall into arena (inward)
                normal = wall.normal.copy()
                contact = pos + normal * (dist - self.robot_radius)
                
                collisions.append(CollisionResult(
                    collided=True,
                    penetration_depth=penetration,
                    normal=normal,
                    contact_point=contact,
                    obstacle_type='wall',
                    obstacle_index=i
                ))
        
        return collisions
    
    def check_robot_obstacle_collision(self, robot: Robot2D) -> List[CollisionResult]:
        """Check collision between robot and static obstacles."""
        collisions = []
        pos = np.array([robot.state.x, robot.state.y])
        
        for i, obs in enumerate(self.arena.obstacles):
            dist = obs.distance_to_point(pos)
            if dist < self.robot_radius:
                penetration = self.robot_radius - dist
                
                # Compute normal from obstacle to robot
                rel = pos - obs.position
                if obs.type == ObstacleType.CIRCLE:
                    norm = np.linalg.norm(rel)
                    if norm > 1e-6:
                        normal = rel / norm
                    else:
                        normal = np.array([1.0, 0.0])  # Arbitrary
                    contact = obs.position + normal * obs.size[0]
                else:  # BOX
                    # Find closest point on box
                    half_w, half_h = obs.size[0] / 2, obs.size[1] / 2
                    closest_x = np.clip(rel[0], -half_w, half_w)
                    closest_y = np.clip(rel[1], -half_h, half_h)
                    closest = obs.position + np.array([closest_x, closest_y])
                    to_robot = pos - closest
                    norm = np.linalg.norm(to_robot)
                    if norm > 1e-6:
                        normal = to_robot / norm
                    else:
                        normal = np.array([1.0, 0.0])
                    contact = closest
                
                collisions.append(CollisionResult(
                    collided=True,
                    penetration_depth=penetration,
                    normal=normal,
                    contact_point=contact,
                    obstacle_type='obstacle',
                    obstacle_index=i
                ))
        
        return collisions
    
    def check_robot_robot_collision(self, robot1: Robot2D, robot2: Robot2D) -> Optional[CollisionResult]:
        """Check collision between two robots."""
        pos1 = np.array([robot1.state.x, robot1.state.y])
        pos2 = np.array([robot2.state.x, robot2.state.y])
        
        rel = pos1 - pos2
        dist = np.linalg.norm(rel)
        combined_radius = robot1.collision_radius + robot2.collision_radius
        
        if dist < combined_radius and dist > 1e-6:
            penetration = combined_radius - dist
            normal = rel / dist
            contact = pos2 + normal * robot2.collision_radius
            
            return CollisionResult(
                collided=True,
                penetration_depth=penetration,
                normal=normal,
                contact_point=contact,
                obstacle_type='robot',
                obstacle_index=robot2.robot_id
            )
        return None
    
    def detect_all_collisions(self, robots: List[Robot2D]) -> List[CollisionResult]:
        """Detect all collisions for all robots."""
        all_collisions = []
        
        # Robot-wall and robot-obstacle
        for robot in robots:
            all_collisions.extend(self.check_robot_wall_collision(robot))
            all_collisions.extend(self.check_robot_obstacle_collision(robot))
        
        # Robot-robot (pairwise)
        for i in range(len(robots)):
            for j in range(i + 1, len(robots)):
                robot_i = robots[i]
                robot_j = robots[j]
                collision = self.check_robot_robot_collision(robot_i, robot_j)
                if collision:
                    all_collisions.append(collision)
                    # Also add reverse collision for robot_j
                    reverse = CollisionResult(
                        collided=True,
                        penetration_depth=collision.penetration_depth,
                        normal=-collision.normal,
                        contact_point=collision.contact_point,
                        obstacle_type='robot',
                        obstacle_index=robot_j.robot_id
                    )
                    all_collisions.append(reverse)
        
        self.collisions_this_step = all_collisions
        self.total_collisions += len([c for c in all_collisions if c.obstacle_type in ['wall', 'obstacle']])
        return all_collisions
    
    def resolve_collisions(self, robots: List[Robot2D], dt: float) -> None:
        """
        Resolve all detected collisions by position correction and velocity damping.
        
        Uses a simple iterative approach:
        1. For each collision, compute required position correction
        2. Apply corrections (averaged if multiple collisions)
        3. Zero out velocity component along collision normal
        """
        if not self.collisions_this_step:
            return
        
        # Group collisions by robot
        robot_corrections: Dict[int, List[Tuple[NDArray, float]]] = {}  # robot_id -> [(normal, penetration)]
        
        for collision in self.collisions_this_step:
            if collision.obstacle_type == 'robot':
                # For robot-robot, both robots get corrections
                # We handle this in the pairwise check, so skip here to avoid double
                continue
            else:
                # Robot-wall or robot-obstacle
                rid = None
                # Find which robot this collision belongs to
                for robot in robots:
                    # We'd need to track this - for now use the contact point proximity
                    pass
        
        # Simpler approach: iterate robots and resolve their collisions
        for robot in robots:
            pos = np.array([robot.state.x, robot.state.y], dtype=np.float32)
            total_correction = np.zeros(2, dtype=np.float32)
            collision_normals = []
            
            # Check this robot's collisions
            for collision in self.collisions_this_step:
                # Check if this collision involves this robot
                robot_pos = np.array([robot.state.x, robot.state.y])
                dist_to_contact = np.linalg.norm(robot_pos - collision.contact_point)
                if dist_to_contact < self.robot_radius + 0.01:  # Close enough
                    correction = collision.normal * min(collision.penetration_depth, 
                                                      self.max_penetration_resolution)
                    total_correction += correction
                    collision_normals.append(collision.normal)
            
            # Apply position correction
            if np.linalg.norm(total_correction) > 1e-6:
                new_pos = pos + total_correction
                # Verify new position is valid
                if not self.arena.point_collision(new_pos, self.robot_radius):
                    robot.state.x = new_pos[0]
                    robot.state.y = new_pos[1]
                else:
                    # Try sliding along walls
                    for normal in collision_normals:
                        # Project correction onto tangent
                        tangent = np.array([-normal[1], normal[0]])
                        slide = tangent * np.dot(total_correction, tangent)
                        test_pos = pos + slide
                        if not self.arena.point_collision(test_pos, self.robot_radius):
                            robot.state.x = test_pos[0]
                            robot.state.y = test_pos[1]
                            break
            
            # Zero velocity component along collision normals (inelastic collision)
            for normal in collision_normals:
                vel = np.array([robot.state.v * np.cos(robot.state.theta),
                               robot.state.v * np.sin(robot.state.theta)])
                vel_normal = np.dot(vel, normal)
                if vel_normal < 0:  # Moving into collision
                    # Remove normal component
                    vel = vel - vel_normal * normal
                    # Update state velocities
                    robot.state.v = np.linalg.norm(vel)
                    if robot.state.v > 1e-6:
                        robot.state.theta = np.arctan2(vel[1], vel[0])
    
    def resolve_robot_robot_collisions(self, robots: List[Robot2D]) -> None:
        """Resolve robot-robot collisions by pushing apart."""
        for i in range(len(robots)):
            for j in range(i + 1, len(robots)):
                collision = self.check_robot_robot_collision(robots[i], robots[j])
                if collision:
                    # Push both robots apart
                    correction = collision.normal * (collision.penetration_depth / 2)
                    
                    # Robot i
                    new_pos_i = np.array([robots[i].state.x, robots[i].state.y]) + correction
                    if not self.arena.point_collision(new_pos_i, robots[i].collision_radius):
                        robots[i].state.x = new_pos_i[0]
                        robots[i].state.y = new_pos_i[1]
                    
                    # Robot j (opposite direction)
                    new_pos_j = np.array([robots[j].state.x, robots[j].state.y]) - correction
                    if not self.arena.point_collision(new_pos_j, robots[j].collision_radius):
                        robots[j].state.x = new_pos_j[0]
                        robots[j].state.y = new_pos_j[1]
                    
                    # Dampen velocities along collision normal
                    self._dampen_relative_velocity(robots[i], robots[j], collision.normal)
    
    def _dampen_relative_velocity(self, robot1: Robot2D, robot2: Robot2D, normal: NDArray):
        """Reduce relative velocity along collision normal."""
        v1 = np.array([robot1.state.v * np.cos(robot1.state.theta),
                       robot1.state.v * np.sin(robot1.state.theta)])
        v2 = np.array([robot2.state.v * np.cos(robot2.state.theta),
                       robot2.state.v * np.sin(robot2.state.theta)])
        
        rel_vel = v1 - v2
        rel_normal_vel = np.dot(rel_vel, normal)
        
        if rel_normal_vel > 0:  # Moving apart
            return
        
        # Inelastic collision - zero relative normal velocity
        # Distribute impulse based on masses (equal for now)
        impulse = -rel_normal_vel * normal * 0.5  # 0.5 each
        
        v1_new = v1 + impulse
        v2_new = v2 - impulse
        
        robot1.state.v = np.linalg.norm(v1_new)
        robot2.state.v = np.linalg.norm(v2_new)
        
        if robot1.state.v > 1e-6:
            robot1.state.theta = np.arctan2(v1_new[1], v1_new[0])
        if robot2.state.v > 1e-6:
            robot2.state.theta = np.arctan2(v2_new[1], v2_new[0])
    
    def step(self, robots: List[Robot2D], dt: float) -> List[CollisionResult]:
        """
        Complete physics step for all robots.
        
        1. Detect collisions
        2. Resolve static collisions (walls, obstacles)
        3. Resolve robot-robot collisions
        4. Return collision list for logging/rewards
        """
        # Detect all collisions
        collisions = self.detect_all_collisions(robots)
        
        # Resolve static collisions
        self.resolve_collisions(robots, dt)
        
        # Re-detect after static resolution (positions changed)
        self.detect_all_collisions(robots)
        
        # Resolve robot-robot collisions
        self.resolve_robot_robot_collisions(robots)
        
        return self.collisions_this_step
    
    def get_collision_count(self, robot_id: int) -> int:
        """Get collision count for a specific robot this step."""
        count = 0
        for c in self.collisions_this_step:
            if c.obstacle_type == 'robot' and c.obstacle_index == robot_id:
                count += 1
            elif c.obstacle_type in ['wall', 'obstacle']:
                # Would need to track which robot - simplified
                pass
        return count


def create_physics_engine(arena: Arena2D) -> PhysicsEngine2D:
    """Factory function to create physics engine with default config."""
    return PhysicsEngine2D(arena)


if __name__ == "__main__":
    # Test physics engine
    from .arena import create_default_arena
    from .robot import create_robot
    
    arena = create_default_arena()
    physics = create_physics_engine(arena)
    
    robot = create_robot(0)
    robot.reset(4.8, 0.0, 0.0)  # Near east wall
    
    print("=== Physics Engine Test ===")
    print(f"Robot at ({robot.state.x}, {robot.state.y})")
    print(f"Distance to east wall: {arena.closest_wall_distance(np.array([robot.state.x, robot.state.y]))}")
    
    # Step towards wall
    robot.set_command(1.0, 0.0)  # Full forward
    for i in range(10):
        robot.step(0.02)
        collisions = physics.step([robot], 0.02)
        print(f"  Step {i}: pos=({robot.state.x:.3f}, {robot.state.y:.3f}), collisions={len(collisions)}")
        if collisions:
            for c in collisions:
                print(f"    Hit {c.obstacle_type} penetration={c.penetration_depth:.4f}")
    
    print("\n=== Physics test complete ===")