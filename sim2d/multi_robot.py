"""
Multi-Robot 2D Simulation Coordinator

Manages multiple independent robots in a shared arena with:
- Independent physical states
- Independent sensor pipelines
- Independent occupancy maps
- Centralized physics stepping for collision resolution
- Formation initialization
- Scenario execution
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Callable, Any
import numpy as np
from numpy.typing import NDArray

from .config import get_config2d, RobotConfig2D, SimulationConfig2D, ArenaConfig2D, SensorConfig2D
from .arena import Arena2D, Obstacle2D, ObstacleType
from .robot import Robot2D, RobotState2D, RobotCommand
from .physics import PhysicsEngine2D, CollisionResult
from .sensors import Sensor2D, SensorReading
from .occupancy import LocalOccupancyGrid2D, create_occupancy_grid

# Phase D: Decentralized control integration
from controllers.base import RobotController, ControllerState
from controllers.factory import ControllerManager, create_controller
from communication import CommunicationChannel, DecentralizedCommunicator, CommunicationConfig, create_communication_system
from tasks import DecentralizedTaskAllocator, Task, TaskStatus


@dataclass
class RobotData:
    """Container for all per-robot data."""
    robot: Robot2D
    sensor: Sensor2D
    occupancy: LocalOccupancyGrid2D
    controller: Optional[RobotController] = None
    communicator: Optional[DecentralizedCommunicator] = None
    task_allocator: Optional[DecentralizedTaskAllocator] = None
    last_reading: Optional[SensorReading] = None
    collision_count: int = 0
    
    def get_observation_dict(self) -> Dict:
        """Get decentralized observation for this robot (for MARL)."""
        obs = {}
        if self.last_reading is not None:
            obs['ranges'] = self.last_reading.ranges.copy()
            obs['angles'] = self.last_reading.angles.copy()
            obs['hit_types'] = self.last_reading.hit_types.copy()
        obs['occupancy'] = self.occupancy.get_probability_grid().copy()
        obs['pose'] = self.robot.get_pose()
        obs['velocity'] = self.robot.get_velocity()
        obs['wheel_velocities'] = self.robot.get_wheel_velocities()
        obs['wheel_positions'] = self.robot.get_wheel_positions()
        obs['collision_count'] = self.collision_count
        return obs


class MultiRobotSim2D:
    """
    Multi-robot 2D simulation coordinator.
    
    Provides:
    - N independent robots with full sensor/perception isolation
    - Shared physics engine for collision resolution
    - Formation initialization
    - Step function for simulation advance
    - Observation collection for decentralized control
    - Decentralized control execution
    - Inter-robot communication
    - Distributed task allocation
    """
    
    def __init__(self, num_robots: int = 3, 
                 formation: str = "line",
                 spacing: float = 1.5,
                 arena: Optional[Arena2D] = None,
                 config_dir: str = "configs",
                 controller_type: str = 'navigation_avoidance',
                 controller_config: Optional[Dict[str, Any]] = None,
                 comm_config: Optional[CommunicationConfig] = None,
                 task_config: Optional[Dict[str, Any]] = None):
        
        self.config_loader = get_config2d(config_dir)
        self.robot_config = self.config_loader.robot
        self.sim_config = self.config_loader.simulation
        self.sensor_config = self.config_loader.sensor
        self.arena_config = self.config_loader.arena
        
        # Arena
        self.arena = arena or Arena2D(self.arena_config)
        
        # Physics
        self.physics = PhysicsEngine2D(self.arena, self.robot_config)
        
        # Robots
        self.num_robots = num_robots
        self.robots: List[RobotData] = []
        self.formation = formation
        self.spacing = spacing
        
        # Timing
        self.dt = self.sim_config.timestep
        self.control_dt = self.sim_config.control_timestep
        self.sensor_dt = self.sim_config.sensor_timestep
        self.current_time = 0.0
        self.step_count = 0
        
        # Control stepping
        self.physics_steps_per_control = int(self.control_dt / self.dt)
        self.control_steps_per_sensor = int(self.sensor_dt / self.control_dt)
        self.steps_since_control = 0
        self.steps_since_sensor = 0
        
        # Decentralized control components
        self.comm_channel: Optional[CommunicationChannel] = None
        
        # Initialize robots with decentralized components
        self._initialize_robots(controller_type='navigation_avoidance', 
                                 controller_config={},
                                 comm_config=CommunicationConfig(),
                                 task_config={})
    
    def _initialize_robots(self, controller_type: str = 'navigation_avoidance',
                           controller_config: Optional[Dict[str, Any]] = None,
                           comm_config: Optional[CommunicationConfig] = None,
                           task_config: Optional[Dict[str, Any]] = None):
        """Create robots and their sensor/occupancy/control pipelines."""
        # Clear existing robots
        self.robots.clear()
        
        # Create communication system
        self.comm_config = comm_config or CommunicationConfig()
        self.comm_channel, communicators = create_communication_system(
            self.num_robots, self.comm_config)
        
        # Get formation poses
        poses = self._get_formation_poses()
        
        controller_config = controller_config or {}
        
        for i in range(self.num_robots):
            x, y, theta = poses[i]
            
            # Create robot
            robot = Robot2D(i, self.robot_config)
            robot.reset(x, y, theta)
            
            # Create sensor
            sensor = Sensor2D(i, self.sensor_config)
            
            # Create occupancy grid
            occupancy = create_occupancy_grid(i, self.sensor_config)
            
            # Create controller
            controller = create_controller('navigation_avoidance', i, {
                'max_linear_vel': 0.8,
                'max_angular_vel': 2.0,
                'control_timestep': self.control_dt,
            })
            
            # Create communicator
            communicator = communicators[i]
            
            # Set up position providers for communicator
            communicator.position_provider = lambda rid=i: np.array([self.robots[rid].robot.state.x, self.robots[rid].robot.state.y])
            communicator.all_positions_provider = lambda: {rid: np.array([rd.robot.state.x, rd.robot.state.y]) for rid, rd in enumerate(self.robots)}
            
            # Create task allocator
            task_allocator = DecentralizedTaskAllocator(
                i, communicators[i],
                lambda rid=i: np.array([self.robots[rid].robot.state.x, self.robots[rid].robot.state.y]),
                {
                    'capabilities': ['navigate'],
                    'auction_timeout': 5.0,
                }
            )
            
            self.robots.append(RobotData(
                robot=robot,
                sensor=sensor,
                occupancy=occupancy,
                controller=controller,
                communicator=communicators[i],
                task_allocator=task_allocator
            ))
            
            # Set controller reference on task allocator
            task_allocator.controller = controller
        
        # Update communicator position providers now that robots exist
        for comm in communicators:
            comm.position_provider = lambda rid=comm.robot_id: np.array([
                self.robots[rid].robot.state.x, self.robots[rid].robot.state.y
            ])
            comm.all_positions_provider = lambda: {
                rid: np.array([rd.robot.state.x, rd.robot.state.y]) 
                for rid, rd in enumerate(self.robots)
            }
    
    def _get_formation_poses(self) -> List[Tuple[float, float, float]]:
        """Generate robot poses for the specified formation."""
        poses = []
        n = self.num_robots
        s = self.spacing
        
        if self.formation == "line":
            for i in range(n):
                x = (i - (n - 1) / 2) * s
                y = 0.0
                theta = 0.0
                poses.append((x, y, theta))
                
        elif self.formation == "circle":
            for i in range(n):
                angle = 2 * np.pi * i / n
                x = s * np.cos(angle)
                y = s * np.sin(angle)
                theta = angle + np.pi  # Face inward
                poses.append((x, y, theta))
                
        elif self.formation == "grid":
            cols = int(np.ceil(np.sqrt(n)))
            rows = int(np.ceil(n / cols))
            for i in range(n):
                row = i // cols
                col = i % cols
                x = (col - (cols - 1) / 2) * s
                y = (row - (rows - 1) / 2) * s
                theta = 0.0
                poses.append((x, y, theta))
                
        elif self.formation == "random":
            for i in range(n):
                # Use arena's random free position
                pos = self.arena.random_free_position(self.robot_config.collision_radius)
                theta = np.random.uniform(-np.pi, np.pi)
                poses.append((pos[0], pos[1], theta))
        
        else:
            # Default: line
            for i in range(n):
                poses.append((i * s, 0.0, 0.0))
        
        return poses
    
    def reconfigure_formation(self, formation: str, spacing: float = None):
        """Reconfigure robots to a new formation."""
        self.formation = formation
        if spacing is not None:
            self.spacing = spacing
        
        poses = self._get_formation_poses()
        for i, robot_data in enumerate(self.robots):
            x, y, theta = poses[i]
            robot_data.robot.reset(x, y, theta)
            robot_data.occupancy.reset()
            robot_data.collision_count = 0
            robot_data.last_reading = None
        
        # Reset physics collision counter
        self.physics.total_collisions = 0
    
    def set_robot_command(self, robot_id: int, linear_vel: float, angular_vel: float, 
                          normalized: bool = True):
        """Set high-level command for a specific robot."""
        if 0 <= robot_id < self.num_robots:
            self.robots[robot_id].robot.set_command(linear_vel, angular_vel, normalized)
    
    def set_robot_wheel_velocities(self, robot_id: int, left_vel: float, right_vel: float):
        """Set low-level wheel velocities for a specific robot."""
        if 0 <= robot_id < self.num_robots:
            self.robots[robot_id].robot.set_wheel_velocities(left_vel, right_vel)
    
    def set_all_commands(self, commands: List[Tuple[float, float]], normalized: bool = True):
        """Set commands for all robots at once."""
        for i, (lin, ang) in enumerate(commands):
            if i < self.num_robots:
                self.set_robot_command(i, lin, ang, normalized)
    
    def step_physics(self) -> List[CollisionResult]:
        """Step physics for all robots (called at physics timestep)."""
        # Step each robot's kinematics
        for robot_data in self.robots:
            robot_data.robot.step(self.dt)
        
        # Resolve collisions
        collisions = self.physics.step([rd.robot for rd in self.robots], self.dt)
        
        # Update collision counts
        for collision in collisions:
            if collision.obstacle_type == 'robot':
                idx = collision.obstacle_index
                if 0 <= idx < self.num_robots:
                    self.robots[idx].collision_count += 1
            # For wall/obstacle, we'd need to track which robot - simplified
        
        return collisions
    
    def step_control(self):
        """Step control for all robots (called at control timestep)."""
        for robot_data in self.robots:
            robot_data.robot.step_with_command(self.control_dt)
    
    def step_sensors(self):
        """Update all robot sensors and occupancy grids (called at sensor timestep)."""
        robot_objects = [rd.robot for rd in self.robots]
        
        for robot_data in self.robots:
            # Get other robots for robot-robot detection
            other_robots = [r for r in robot_objects if r.robot_id != robot_data.robot.robot_id]
            
            # Update sensor
            reading = robot_data.sensor.update(
                robot_data.robot, 
                self.arena, 
                other_robots, 
                self.current_time
            )
            robot_data.last_reading = reading
            
            # Update occupancy grid
            robot_data.occupancy.update_from_sensor(robot_data.robot, reading)
    
    def step_controllers(self):
        """Execute decentralized controllers for all robots (called at control timestep)."""
        if not self.robots or self.robots[0].controller is None:
            return
            
        for robot_data in self.robots:
            if robot_data.controller is None:
                continue
            
            # Allow controller to run even if manual_control was set (controller takes priority)
            # Clear manual_control flag so controller can set commands
            robot_data.robot.manual_control = False
            
            # Get local observation
            obs = robot_data.get_observation_dict()
            
            # Compute action from controller
            linear_vel, angular_vel = robot_data.controller.compute_action(obs)
            
            # Only apply action if controller returned non-zero or robot has a goal
            if linear_vel != 0.0 or angular_vel != 0.0 or robot_data.controller.state.goal_position is not None:
                # Apply action to robot
                robot_data.robot.set_command(linear_vel, angular_vel, normalized=True)
            
            # Update controller stats
            robot_data.controller.update_stats(obs)
    def step_communication(self):
        """Update communication channel and process messages (called at sensor timestep)."""
        if self.comm_channel is None:
            return
            
        # Update channel time
        self.comm_channel.set_time(self.current_time)
        
        # Process delayed messages
        self.comm_channel.update()
        
        # Each robot receives messages and updates task allocator
        for robot_data in self.robots:
            if robot_data.communicator is not None:
                messages = robot_data.communicator.receive()
                # Messages are handled by registered handlers in task allocator
                
            if robot_data.task_allocator is not None:
                robot_data.task_allocator.update(self.current_time)
    
    def step_task_allocation(self):
        """Update task allocators and handle task execution (called at control timestep)."""
        for robot_data in self.robots:
            if robot_data.task_allocator is None:
                continue
                
            # Check for completed tasks
            if robot_data.task_allocator.get_my_tasks():
                for task in robot_data.task_allocator.get_my_tasks():
                    # Check if robot has reached task position
                    obs = robot_data.get_observation_dict()
                    pose = obs.get('pose')
                    if pose is not None and robot_data.task_allocator is not None:
                        pos = np.array(pose[:2])
                        for task in robot_data.task_allocator.get_my_tasks():
                            dist = np.linalg.norm(pos - task.position)
                            # Use a default goal tolerance
                            if dist <= 0.2:
                                robot_data.task_allocator.complete_current_task(task.task_id)
    
    def step(self) -> Dict:
        """
        Complete simulation step (physics timestep).
        
        Handles multi-rate stepping:
        - Physics: every dt
        - Control: every control_dt
        - Sensors: every sensor_dt
        - Controllers: every control_dt
        - Communication: every sensor_dt
        - Task allocation: every control_dt
        """
        # Physics step (always)
        collisions = self.step_physics()
        
        # Control step (periodic)
        self.steps_since_control += 1
        if self.steps_since_control >= self.physics_steps_per_control:
            # Execute decentralized controllers
            self.step_controllers()
            
            # Step task allocation
            self.step_task_allocation()
            
            self.step_control()
            self.steps_since_control = 0
            
            # Sensor step (periodic, at control rate)
            self.steps_since_sensor += 1
            if self.steps_since_sensor >= self.control_steps_per_sensor:
                self.step_sensors()
                
                # Communication update
                self.step_communication()
                
                self.steps_since_sensor = 0
        
        # Update time
        self.current_time += self.dt
        self.step_count += 1
        
        # Return step info
        return {
            'time': self.current_time,
            'step': self.step_count,
            'collisions': len(collisions),
            'collision_details': collisions
        }
    
    def step_with_actions(self, actions: List[Tuple[float, float]]) -> Dict:
        """
        Step simulation with actions applied at control rate.
        
        Actions: List of (linear_vel, angular_vel) normalized [-1, 1]
        """
        # Apply actions (will take effect at next control step)
        self.set_all_commands(actions)
        
        # Step simulation
        return self.step()
    
    def get_decentralized_observations(self) -> List[Dict]:
        """
        Get observations for each robot (decentralized - no global info).
        
        Returns list of observation dicts, one per robot.
        Each robot only sees its own sensor data and occupancy map.
        """
        observations = []
        for robot_data in self.robots:
            observations.append(robot_data.get_observation_dict())
        return observations
    
    def get_robot_state(self, robot_id: int) -> Optional[Dict]:
        """Get full state for a specific robot (for logging/evaluation)."""
        if 0 <= robot_id < self.num_robots:
            rd = self.robots[robot_id]
            return {
                'robot_id': robot_id,
                'pose': rd.robot.get_pose(),
                'velocity': rd.robot.get_velocity(),
                'wheel_velocities': rd.robot.get_wheel_velocities(),
                'wheel_positions': rd.robot.get_wheel_positions(),
                'collision_count': rd.collision_count,
                'trajectory': rd.robot.trajectory.copy(),
            }
        return None
    
    def get_all_robot_states(self) -> List[Dict]:
        """Get states for all robots (for logging/evaluation)."""
        return [self.get_robot_state(i) for i in range(self.num_robots)]
    
    def get_global_state(self) -> Dict:
        """Get global state (for evaluation/centralized baseline ONLY)."""
        return {
            'time': self.current_time,
            'step': self.step_count,
            'robots': self.get_all_robot_states(),
            'arena_bounds': self.arena.get_bounds(),
            'total_collisions': self.physics.total_collisions
        }
    
    def reset(self, formation: str = None, spacing: float = None):
        """Reset simulation to initial state."""
        if formation is not None:
            self.formation = formation
        if spacing is not None:
            self.spacing = spacing
        
        self.current_time = 0.0
        self.step_count = 0
        self.steps_since_control = 0
        self.steps_since_sensor = 0
        
        self._initialize_robots()
        self.physics.total_collisions = 0
    
    def run_scenario(self, scenario: str, duration: float = 10.0) -> List[Dict]:
        """
        Run a predefined demonstration scenario.
        
        Scenarios:
        - 'stationary': All robots stationary in formation
        - 'single_move': Robot 0 moves, others stationary
        - 'all_move': All robots move independently
        - 'approach': Robots move toward center (collision demo)
        - 'formation_compare': Cycle through formations
        
        Returns list of step info dicts.
        """
        history = []
        
        if scenario == 'stationary':
            # All stop
            self.set_all_commands([(0.0, 0.0)] * self.num_robots)
            
        elif scenario == 'single_move':
            # Robot 0 moves forward
            cmds = [(0.0, 0.0)] * self.num_robots
            cmds[0] = (1.0, 0.0)  # Full forward
            self.set_all_commands(cmds)
            
        elif scenario == 'all_move':
            # Each robot different motion
            cmds = []
            for i in range(self.num_robots):
                if i % 3 == 0:
                    cmds.append((1.0, 0.0))      # Forward
                elif i % 3 == 1:
                    cmds.append((0.0, 1.0))      # Rotate left
                else:
                    cmds.append((0.0, -1.0))     # Rotate right
            self.set_all_commands(cmds)
            
        elif scenario == 'approach':
            # All robots move toward center
            cmds = []
            for i in range(self.num_robots):
                robot = self.robots[i].robot
                to_center = np.array([-robot.state.x, -robot.state.y])
                dist = np.linalg.norm(to_center)
                if dist > 0.5:
                    dir_vec = to_center / dist
                    # Simple proportional control toward center
                    angle_to_center = np.arctan2(dir_vec[1], dir_vec[0])
                    heading_error = angle_to_center - robot.state.theta
                    heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
                    cmds.append((0.5, heading_error * 2.0))
                else:
                    cmds.append((0.0, 0.0))
            self.set_all_commands(cmds)
            
        elif scenario == 'formation_compare':
            # This would cycle formations - simplified for now
            pass
        
        # Run for duration
        num_steps = int(duration / self.dt)
        for _ in range(num_steps):
            info = self.step()
            history.append(info)
        
        return history


def create_multi_robot_sim(num_robots: int = 3, formation: str = "line", 
                           spacing: float = 1.5) -> MultiRobotSim2D:
    """Factory function to create multi-robot simulation."""
    return MultiRobotSim2D(num_robots, formation, spacing)


if __name__ == "__main__":
    # Test multi-robot simulation
    print("=== Multi-Robot 2D Simulation Test ===")
    
    # Test 1: 3 robots line formation
    print("\n--- Test 1: 3 robots line formation ---")
    sim = create_multi_robot_sim(3, "line", 1.5)
    print(f"Created {sim.num_robots} robots")
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        print(f"  Robot {i}: ({x:.2f}, {y:.2f}, {np.degrees(th):.1f}°)")
    
    # Test 2: Run stationary scenario
    print("\n--- Test 2: Stationary scenario (1 sec) ---")
    history = sim.run_scenario('stationary', 1.0)
    print(f"Steps: {len(history)}")
    print(f"Final positions:")
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        print(f"  Robot {i}: ({x:.3f}, {y:.3f})")
    
    # Test 3: Single robot moves
    print("\n--- Test 3: Robot 0 moves forward (2 sec) ---")
    sim.reset("line", 1.5)
    history = sim.run_scenario('single_move', 2.0)
    print(f"Final positions:")
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        print(f"  Robot {i}: ({x:.3f}, {y:.3f})")
    
    # Test 4: Sensor and occupancy
    print("\n--- Test 4: Sensor and occupancy ---")
    sim.reset("line", 1.5)
    # Run a few steps to get sensor data
    for _ in range(10):
        sim.step()
    
    for i, rd in enumerate(sim.robots):
        if rd.last_reading:
            hits = np.sum(rd.last_reading.ranges < rd.last_reading.max_range)
            print(f"  Robot {i}: {hits}/{rd.last_reading.num_rays} rays hitting")
            occ_cells = len(rd.occupancy.get_occupied_cells())
            free_cells = len(rd.occupancy.get_free_cells())
            print(f"    Occupancy: {occ_cells} occupied, {free_cells} free cells")
    
    print("\n=== Multi-robot simulation test complete ===")