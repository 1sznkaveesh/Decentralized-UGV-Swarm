"""
Configuration loading for the 2D decentralized UGV swarm simulation.

Loads YAML configuration files and provides typed, validated configuration objects
for the 2D simulation platform.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import yaml
import numpy as np
from pathlib import Path


@dataclass
class RobotConfig2D:
    """Physical robot parameters for 2D simulation from robot2d.yaml"""
    # Differential drive kinematics
    wheel_radius: float = 0.05           # m
    wheel_separation: float = 0.25       # m (distance between drive wheel centers)
    
    # Robot footprint (circle approximation for collision)
    footprint: Tuple[float, float] = (0.30, 0.25)  # m [length, width]
    collision_radius: float = 0.15       # m (max(footprint) / 2)
    
    # Mass properties (for future physics extensions)
    mass: float = 2.0                    # kg
    moment_of_inertia: float = 0.02      # kg*m^2
    
    # Actuation limits
    max_wheel_vel: float = 10.0          # rad/s
    max_wheel_torque: float = 2.0        # Nm
    max_linear_vel: float = 0.5          # m/s (normalized command limit)
    max_angular_vel: float = 2.0         # rad/s (normalized command limit)
    
    # Motor dynamics (first-order approximation)
    motor_time_constant: float = 0.05    # s
    motor_damping: float = 0.1           # Nms/rad
    
    @classmethod
    def from_dict(cls, d: dict) -> 'RobotConfig2D':
        """Create config from dictionary, handling tuple conversion."""
        # Convert lists to tuples for immutable fields
        for key in ['footprint']:
            if key in d and isinstance(d[key], list):
                d[key] = tuple(d[key])
        return cls(**d)


@dataclass
class SimulationConfig2D:
    """Simulation parameters from robot2d.yaml"""
    timestep: float = 0.02               # s (50 Hz physics)
    control_timestep: float = 0.05       # s (20 Hz control)
    sensor_timestep: float = 0.1         # s (10 Hz sensor)
    gravity: float = 9.81                # m/s^2 (unused in 2D but kept for compatibility)
    
    @classmethod
    def from_dict(cls, d: dict) -> 'SimulationConfig2D':
        return cls(**d)


@dataclass
class VisualizationConfig2D:
    """Visualization parameters from robot2d.yaml"""
    robot_color: Tuple[float, float, float] = (0.2, 0.6, 1.0)
    robot_heading_color: Tuple[float, float, float] = (1.0, 1.0, 0.2)
    trajectory_color: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)
    sensor_ray_color: Tuple[float, float, float, float] = (0.2, 1.0, 0.2, 0.5)
    occupancy_grid_alpha: float = 0.7
    arena_bg_color: Tuple[float, float, float] = (0.95, 0.95, 0.95)
    wall_color: Tuple[float, float, float] = (0.4, 0.4, 0.4)
    obstacle_color: Tuple[float, float, float] = (0.6, 0.3, 0.3)
    goal_color: Tuple[float, float, float] = (0.2, 0.8, 0.2)
    
    @classmethod
    def from_dict(cls, d: dict) -> 'VisualizationConfig2D':
        # Convert lists to tuples
        for key in ['robot_color', 'robot_heading_color', 'trajectory_color', 
                    'sensor_ray_color', 'arena_bg_color', 'wall_color', 
                    'obstacle_color', 'goal_color']:
            if key in d and isinstance(d[key], list):
                d[key] = tuple(d[key])
        return cls(**d)


@dataclass
class ArenaConfig2D:
    """Arena/environment configuration from arena2d.yaml"""
    # Floor dimensions
    width: float = 10.0                  # m
    height: float = 10.0                 # m
    
    # Walls
    walls_enabled: bool = True
    walls_thickness: float = 0.1         # m
    
    # Obstacles
    obstacles_default_set: List[dict] = field(default_factory=list)
    obstacles_randomization_enabled: bool = False
    obstacles_randomization_num: int = 10
    obstacles_randomization_types: List[str] = field(default_factory=lambda: ["box", "circle"])
    obstacles_randomization_position_range: Tuple[float, float, float, float] = (-4.0, 4.0, -4.0, 4.0)
    obstacles_randomization_size_range_box: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.3, 0.3), (1.5, 1.5))
    obstacles_randomization_size_range_circle: Tuple[Tuple[float], Tuple[float]] = ((0.15,), (0.5,))
    obstacles_randomization_min_separation: float = 0.5
    obstacles_randomization_min_robot_distance: float = 1.0
    
    # Spawn
    spawn_single_position: Tuple[float, float] = (0.0, 0.0)
    spawn_single_orientation: float = 0.0
    spawn_multi_formation: str = "line"
    spawn_multi_spacing: float = 1.0
    spawn_multi_orientations: str = "forward"
    spawn_multi_positions: List[Tuple[float, float]] = field(default_factory=list)
    
    # Tasks
    task_goal_tolerance: float = 0.2
    task_goal_angle_tolerance: float = 0.2
    task_max_episode_steps: int = 500
    task_spawn_goals_random: bool = True
    task_goal_position_range: Tuple[float, float, float, float] = (-3.0, 3.0, -3.0, 3.0)
    task_min_goal_distance: float = 2.0
    
    # Exploration
    exploration_map_size: Tuple[float, float] = (10.0, 10.0)
    exploration_frontier_threshold: float = 0.5
    exploration_coverage_resolution: float = 0.1
    exploration_max_episode_steps: int = 2000
    
    @classmethod
    def from_dict(cls, d: dict) -> 'ArenaConfig2D':
        """Create config from nested arena2d.yaml dictionary."""
        flat = {}
        
        # Arena dimensions
        flat['width'] = d.get('width', 10.0)
        flat['height'] = d.get('height', 10.0)
        
        # Walls
        walls = d.get('walls', {})
        flat['walls_enabled'] = walls.get('enabled', True)
        flat['walls_thickness'] = walls.get('thickness', 0.1)
        
        # Obstacles
        obstacles = d.get('obstacles', {})
        flat['obstacles_default_set'] = obstacles.get('default_set', [])
        rand = obstacles.get('randomization', {})
        flat['obstacles_randomization_enabled'] = rand.get('enabled', False)
        flat['obstacles_randomization_num'] = rand.get('num_obstacles', 10)
        flat['obstacles_randomization_types'] = rand.get('types', ["box", "circle"])
        flat['obstacles_randomization_position_range'] = tuple(rand.get('position_range', [-4.0, 4.0, -4.0, 4.0]))
        size_range = rand.get('size_range', {})
        box_range = size_range.get('box', [[0.3, 0.3], [1.5, 1.5]])
        flat['obstacles_randomization_size_range_box'] = (tuple(box_range[0]), tuple(box_range[1]))
        circle_range = size_range.get('circle', [[0.15], [0.5]])
        flat['obstacles_randomization_size_range_circle'] = (tuple(circle_range[0]), tuple(circle_range[1]))
        flat['obstacles_randomization_min_separation'] = rand.get('min_separation', 0.5)
        flat['obstacles_randomization_min_robot_distance'] = rand.get('min_robot_distance', 1.0)
        
        # Spawn
        spawn = d.get('spawn', {})
        single = spawn.get('single', {})
        flat['spawn_single_position'] = tuple(single.get('position', [0.0, 0.0]))
        flat['spawn_single_orientation'] = single.get('orientation', 0.0)
        multi = spawn.get('multi', {})
        flat['spawn_multi_formation'] = multi.get('formation', "line")
        flat['spawn_multi_spacing'] = multi.get('spacing', 1.0)
        flat['spawn_multi_orientations'] = multi.get('orientations', "forward")
        flat['spawn_multi_positions'] = [tuple(p) for p in multi.get('positions', [])]
        
        # Tasks
        tasks = d.get('tasks', {})
        nav = tasks.get('navigation', {})
        flat['task_goal_tolerance'] = nav.get('goal_tolerance', 0.2)
        flat['task_goal_angle_tolerance'] = nav.get('goal_angle_tolerance', 0.2)
        flat['task_max_episode_steps'] = nav.get('max_episode_steps', 500)
        flat['task_spawn_goals_random'] = nav.get('spawn_goals_random', True)
        flat['task_goal_position_range'] = tuple(nav.get('goal_position_range', [-3.0, 3.0, -3.0, 3.0]))
        flat['task_min_goal_distance'] = nav.get('min_goal_distance', 2.0)
        
        expl = tasks.get('exploration', {})
        flat['exploration_map_size'] = tuple(expl.get('map_size', [10.0, 10.0]))
        flat['exploration_frontier_threshold'] = expl.get('frontier_threshold', 0.5)
        flat['exploration_coverage_resolution'] = expl.get('coverage_resolution', 0.1)
        flat['exploration_max_episode_steps'] = expl.get('max_episode_steps', 2000)
        
        return cls(**flat)


@dataclass
class SensorConfig2D:
    """2D Range sensor configuration from sensor2d.yaml"""
    # Sensor type
    sensor_type: str = "ray_cast"
    
    # Ray casting parameters
    num_rays: int = 60
    max_range: float = 5.0
    fov: float = 87.0                   # degrees (Intel RealSense D455 depth FOV horizontal)
    
    # Noise model
    noise_enabled: bool = True
    noise_range_std: float = 0.02
    noise_angular_std: float = 0.001
    noise_dropout_prob: float = 0.01
    
    # Detection
    detect_robots: bool = True
    detect_walls: bool = True
    detect_obstacles: bool = True
    robot_detection_radius: float = 0.2
    
    # Ray casting algorithm
    use_analytical: bool = True
    
    # Local Occupancy Mapping
    grid_resolution: float = 0.05
    grid_size: Tuple[int, int] = (64, 64)
    grid_origin: Tuple[float, float] = (-1.6, -1.6)
    log_odds_occupied: float = 0.85
    log_odds_free: float = -0.4
    log_odds_prior: float = 0.0
    clamp_min: float = -5.0
    clamp_max: float = 5.0
    
    # Fusion
    use_ekf: bool = False
    wheel_odom_noise: float = 0.05
    imu_noise: float = 0.01
    
    @classmethod
    def from_dict(cls, d: dict) -> 'SensorConfig2D':
        """Create config from nested sensor2d.yaml dictionary."""
        flat = {}
        
        sensor = d.get('sensor', {})
        flat['sensor_type'] = sensor.get('type', 'ray_cast')
        flat['num_rays'] = sensor.get('num_rays', 60)
        flat['max_range'] = sensor.get('max_range', 5.0)
        flat['fov'] = sensor.get('fov', 270)
        
        noise = sensor.get('noise', {})
        flat['noise_enabled'] = noise.get('enabled', True)
        flat['noise_range_std'] = noise.get('range_std', 0.02)
        flat['noise_angular_std'] = noise.get('angular_std', 0.001)
        flat['noise_dropout_prob'] = noise.get('dropout_prob', 0.01)
        
        flat['detect_robots'] = sensor.get('detect_robots', True)
        flat['detect_walls'] = sensor.get('detect_walls', True)
        flat['detect_obstacles'] = sensor.get('detect_obstacles', True)
        flat['robot_detection_radius'] = sensor.get('robot_detection_radius', 0.2)
        flat['use_analytical'] = sensor.get('use_analytical', True)
        
        # Local mapping
        mapping = d.get('local_mapping', {})
        flat['grid_resolution'] = mapping.get('resolution', 0.05)
        flat['grid_size'] = tuple(mapping.get('grid_size', [64, 64]))
        flat['grid_origin'] = tuple(mapping.get('origin', [-1.6, -1.6]))
        flat['log_odds_occupied'] = mapping.get('log_odds_occupied', 0.85)
        flat['log_odds_free'] = mapping.get('log_odds_free', -0.4)
        flat['log_odds_prior'] = mapping.get('log_odds_prior', 0.0)
        flat['clamp_min'] = mapping.get('clamp_min', -5.0)
        flat['clamp_max'] = mapping.get('clamp_max', 5.0)
        
        # Fusion
        fusion = d.get('fusion', {})
        flat['use_ekf'] = fusion.get('use_ekf', False)
        flat['wheel_odom_noise'] = fusion.get('wheel_odom_noise', 0.05)
        flat['imu_noise'] = fusion.get('imu_noise', 0.01)
        
        return cls(**flat)


class ConfigLoader2D:
    """Loads and validates all 2D configuration files."""
    
    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)
        self._robot_config: Optional[RobotConfig2D] = None
        self._simulation_config: Optional[SimulationConfig2D] = None
        self._visualization_config: Optional[VisualizationConfig2D] = None
        self._arena_config: Optional[ArenaConfig2D] = None
        self._sensor_config: Optional[SensorConfig2D] = None
    
    def load_robot_config(self) -> RobotConfig2D:
        """Load robot physical configuration."""
        if self._robot_config is not None:
            return self._robot_config
        
        path = self.config_dir / "robot2d.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Robot 2D config not found: {path}")
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        robot_data = data.get('robot', {})
        sim_data = data.get('simulation', {})
        vis_data = data.get('visualization', {})
        
        self._robot_config = RobotConfig2D.from_dict(robot_data)
        self._simulation_config = SimulationConfig2D.from_dict(sim_data)
        self._visualization_config = VisualizationConfig2D.from_dict(vis_data)
        
        return self._robot_config
    
    def load_arena_config(self) -> ArenaConfig2D:
        """Load arena/environment configuration."""
        if self._arena_config is not None:
            return self._arena_config
        
        path = self.config_dir / "arena2d.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Arena 2D config not found: {path}")
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        arena_data = data.get('arena', {})
        self._arena_config = ArenaConfig2D.from_dict(arena_data)
        return self._arena_config
    
    def load_sensor_config(self) -> SensorConfig2D:
        """Load sensor configuration."""
        if self._sensor_config is not None:
            return self._sensor_config
        
        path = self.config_dir / "sensor2d.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Sensor 2D config not found: {path}")
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        self._sensor_config = SensorConfig2D.from_dict(data)
        return self._sensor_config
    
    def load_all(self) -> dict:
        """Load all configurations and return as dictionary."""
        return {
            'robot': self.load_robot_config(),
            'simulation': self._simulation_config,
            'visualization': self._visualization_config,
            'arena': self.load_arena_config(),
            'sensor': self.load_sensor_config(),
        }
    
    @property
    def robot(self) -> RobotConfig2D:
        if self._robot_config is None:
            self.load_robot_config()
        return self._robot_config
    
    @property
    def simulation(self) -> SimulationConfig2D:
        if self._simulation_config is None:
            self.load_robot_config()
        return self._simulation_config
    
    @property
    def visualization(self) -> VisualizationConfig2D:
        if self._visualization_config is None:
            self.load_robot_config()
        return self._visualization_config
    
    @property
    def arena(self) -> ArenaConfig2D:
        if self._arena_config is None:
            self.load_arena_config()
        return self._arena_config
    
    @property
    def sensor(self) -> SensorConfig2D:
        if self._sensor_config is None:
            self.load_sensor_config()
        return self._sensor_config


# Global config instance
_config_loader_2d: Optional[ConfigLoader2D] = None


def get_config2d(config_dir: str = "configs") -> ConfigLoader2D:
    """Get global 2D config loader instance."""
    global _config_loader_2d
    if _config_loader_2d is None:
        _config_loader_2d = ConfigLoader2D(config_dir)
    return _config_loader_2d


if __name__ == "__main__":
    # Test configuration loading
    config = get_config2d()
    all_configs = config.load_all()
    
    print("Robot 2D config:")
    print(f"  wheel_radius: {config.robot.wheel_radius}")
    print(f"  wheel_separation: {config.robot.wheel_separation}")
    print(f"  collision_radius: {config.robot.collision_radius}")
    print(f"  max_linear_vel: {config.robot.max_linear_vel}")
    print(f"  max_angular_vel: {config.robot.max_angular_vel}")
    
    print("\nSimulation 2D config:")
    print(f"  timestep: {config.simulation.timestep}")
    print(f"  control_timestep: {config.simulation.control_timestep}")
    
    print("\nArena 2D config:")
    print(f"  width x height: {config.arena.width} x {config.arena.height}")
    print(f"  walls_enabled: {config.arena.walls_enabled}")
    print(f"  default obstacles: {len(config.arena.obstacles_default_set)}")
    
    print("\nSensor 2D config:")
    print(f"  num_rays: {config.sensor.num_rays}")
    print(f"  max_range: {config.sensor.max_range}")
    print(f"  fov: {config.sensor.fov}")
    print(f"  grid_size: {config.sensor.grid_size}")
    print(f"  grid_resolution: {config.sensor.grid_resolution}")
    
    print("\nAll 2D configurations loaded successfully!")