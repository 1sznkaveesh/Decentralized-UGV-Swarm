"""
Configuration loading and validation for the decentralized UGV swarm simulation.

Loads YAML configuration files and provides typed, validated configuration objects.
"""

from dataclasses import dataclass, field
from typing import Optional
import yaml
import numpy as np
from pathlib import Path


@dataclass
class RobotConfig:
    """Physical robot parameters from robot.yaml"""
    # Differential drive kinematics
    wheel_radius: float = 0.05           # m
    wheel_separation: float = 0.25       # m (distance between drive wheel centers)
    wheel_width: float = 0.02            # m (wheel thickness)
    
    # Chassis
    footprint: tuple = (0.30, 0.25)      # m [length, width] - chassis bounding box
    chassis_height: float = 0.10         # m
    chassis_mass: float = 2.0            # kg
    chassis_com: tuple = (0.0, 0.0, 0.05)  # m [x, y, z] center of mass relative to chassis center
    
    # Caster wheel (passive)
    caster_offset: tuple = (0.0, -0.15, -0.05)  # m [x, y, z] relative to chassis center
    caster_radius: float = 0.03          # m
    caster_mass: float = 0.1             # kg
    
    # Wheel properties
    wheel_mass: float = 0.2              # kg per wheel
    wheel_friction: float = 0.8          # dimensionless (MuJoCo friction coefficient)
    wheel_solimp: tuple = (0.9, 0.95, 0.001)  # MuJoCo solver impedance
    wheel_solref: tuple = (0.01, 1.0)    # MuJoCo solver reference
    
    # Actuation limits
    max_wheel_vel: float = 10.0          # rad/s (approx 0.5 m/s linear at radius 0.05)
    max_wheel_torque: float = 2.0        # Nm
    max_linear_vel: float = 0.5          # m/s (normalized command limit)
    max_angular_vel: float = 2.0         # rad/s (normalized command limit)
    
    # Motor dynamics (first-order approximation)
    motor_time_constant: float = 0.05    # s
    motor_damping: float = 0.1           # Nms/rad
    
    # Sensors mounting
    stereo_baseline: float = 0.10        # m (distance between camera centers)
    camera_height: float = 0.08          # m above ground
    camera_forward_offset: float = 0.15  # m forward from chassis center
    camera_lateral_offset: float = 0.05  # m lateral from center (each camera)
    imu_position: tuple = (0.0, 0.0, 0.10)  # m relative to chassis center
    
    @classmethod
    def from_dict(cls, d: dict) -> 'RobotConfig':
        """Create config from dictionary, handling tuple conversion."""
        # Convert lists to tuples for immutable fields
        for key in ['footprint', 'chassis_com', 'caster_offset', 'wheel_solimp', 'wheel_solref', 'imu_position']:
            if key in d and isinstance(d[key], list):
                d[key] = tuple(d[key])
        return cls(**d)


@dataclass
class SimulationConfig:
    """Simulation parameters from robot.yaml"""
    timestep: float = 0.005              # s (200 Hz physics)
    control_timestep: float = 0.05       # s (20 Hz control)
    camera_timestep: float = 0.1         # s (10 Hz camera)
    gravity: tuple = (0.0, 0.0, -9.81)   # m/s^2
    
    # Contact
    contact_margin: float = 0.001        # m
    contact_solimp: tuple = (0.9, 0.95, 0.001)
    contact_solref: tuple = (0.01, 1.0)
    
    @classmethod
    def from_dict(cls, d: dict) -> 'SimulationConfig':
        for key in ['gravity', 'contact_solimp', 'contact_solref']:
            if key in d and isinstance(d[key], list):
                d[key] = tuple(d[key])
        return cls(**d)


@dataclass
class VisualizationConfig:
    """Visualization parameters from robot.yaml"""
    camera_fov: int = 90                 # degrees
    camera_resolution: tuple = (320, 240)  # [width, height]
    near_clip: float = 0.01              # m
    far_clip: float = 10.0               # m
    render_fps: int = 30                 # Hz (for human viewing)
    
    @classmethod
    def from_dict(cls, d: dict) -> 'VisualizationConfig':
        if 'camera_resolution' in d and isinstance(d['camera_resolution'], list):
            d['camera_resolution'] = tuple(d['camera_resolution'])
        return cls(**d)


@dataclass
class ArenaConfig:
    """Arena/environment configuration from arena.yaml"""
    # Floor
    floor_size: tuple = (10.0, 10.0)     # m [width, length]
    floor_thickness: float = 0.1         # m
    floor_friction: float = 0.8
    floor_solimp: tuple = (0.9, 0.95, 0.001)
    floor_solref: tuple = (0.01, 1.0)
    floor_rgba: tuple = (0.9, 0.9, 0.9, 1.0)
    
    # Walls
    walls_height: float = 1.0            # m
    walls_thickness: float = 0.1         # m
    walls_friction: float = 0.8
    walls_rgba: tuple = (0.5, 0.5, 0.5, 1.0)
    walls_enabled: bool = True
    
    # Lighting
    ambient: tuple = (0.4, 0.4, 0.4)
    diffuse: tuple = (0.8, 0.8, 0.8)
    specular: tuple = (0.2, 0.2, 0.2)
    directional_lights: list = field(default_factory=list)
    
    # Obstacles
    obstacles_default_set: list = field(default_factory=list)
    obstacles_randomization_enabled: bool = False
    obstacles_randomization_num: int = 10
    obstacles_randomization_types: list = field(default_factory=lambda: ["box", "cylinder"])
    obstacles_randomization_position_range: tuple = (-4.0, 4.0, -4.0, 4.0)
    obstacles_randomization_size_range_box: tuple = ((0.3, 0.3, 0.3), (1.0, 1.0, 1.0))
    obstacles_randomization_size_range_cylinder: tuple = ((0.15, 0.3), (0.5, 1.5))
    obstacles_randomization_height_range: tuple = (0.2, 1.5)
    obstacles_randomization_min_separation: float = 0.5
    obstacles_randomization_min_robot_distance: float = 1.0
    
    # Spawn
    spawn_single_position: tuple = (0.0, 0.0, 0.1)
    spawn_single_orientation: tuple = (0.0, 0.0, 0.0)
    spawn_multi_formation: str = "line"
    spawn_multi_spacing: float = 1.0
    spawn_multi_orientations: str = "random"
    spawn_multi_positions: list = field(default_factory=list)
    
    # Tasks
    task_goal_tolerance: float = 0.2
    task_goal_angle_tolerance: float = 0.2
    task_max_episode_steps: int = 500
    task_spawn_goals_random: bool = True
    task_goal_position_range: tuple = (-3.0, 3.0, -3.0, 3.0)
    task_min_goal_distance: float = 2.0
    
    @classmethod
    def from_dict(cls, d: dict) -> 'ArenaConfig':
        """Create config from nested arena.yaml dictionary."""
        # Extract nested sections
        floor = d.get('floor', {})
        walls = d.get('walls', {})
        lighting = d.get('lighting', {})
        obstacles = d.get('obstacles', {})
        spawn = d.get('spawn', {})
        tasks = d.get('tasks', {})
        
        # Build flattened dict
        flat = {}
        
        # Floor
        flat['floor_size'] = tuple(floor.get('size', [10, 10]))
        flat['floor_thickness'] = floor.get('thickness', 0.1)
        flat['floor_friction'] = floor.get('friction', 0.8)
        flat['floor_solimp'] = tuple(floor.get('solimp', [0.9, 0.95, 0.001]))
        flat['floor_solref'] = tuple(floor.get('solref', [0.01, 1]))
        flat['floor_rgba'] = tuple(floor.get('rgba', [0.9, 0.9, 0.9, 1.0]))
        
        # Walls
        flat['walls_height'] = walls.get('height', 1.0)
        flat['walls_thickness'] = walls.get('thickness', 0.1)
        flat['walls_friction'] = walls.get('friction', 0.8)
        flat['walls_rgba'] = tuple(walls.get('rgba', [0.5, 0.5, 0.5, 1.0]))
        flat['walls_enabled'] = walls.get('enabled', True)
        
        # Lighting
        flat['ambient'] = tuple(lighting.get('ambient', [0.4, 0.4, 0.4]))
        flat['diffuse'] = tuple(lighting.get('diffuse', [0.8, 0.8, 0.8]))
        flat['specular'] = tuple(lighting.get('specular', [0.2, 0.2, 0.2]))
        directional = lighting.get('directional', [])
        flat['directional_lights'] = directional
        
        # Obstacles
        flat['obstacles_default_set'] = obstacles.get('default_set', [])
        rand = obstacles.get('randomization', {})
        flat['obstacles_randomization_enabled'] = rand.get('enabled', False)
        flat['obstacles_randomization_num'] = rand.get('num_obstacles', 10)
        flat['obstacles_randomization_types'] = rand.get('types', ["box", "cylinder"])
        flat['obstacles_randomization_position_range'] = tuple(rand.get('position_range', [-4, 4, -4, 4]))
        size_range = rand.get('size_range', {})
        flat['obstacles_randomization_size_range_box'] = tuple(size_range.get('box', [[0.3, 0.3, 0.3], [1.0, 1.0, 1.0]]))
        flat['obstacles_randomization_size_range_cylinder'] = tuple(size_range.get('cylinder', [[0.15, 0.3], [0.5, 1.5]]))
        flat['obstacles_randomization_height_range'] = tuple(rand.get('height_range', [0.2, 1.5]))
        flat['obstacles_randomization_min_separation'] = rand.get('min_separation', 0.5)
        flat['obstacles_randomization_min_robot_distance'] = rand.get('min_robot_distance', 1.0)
        
        # Spawn
        single = spawn.get('single', {})
        flat['spawn_single_position'] = tuple(single.get('position', [0, 0, 0.1]))
        flat['spawn_single_orientation'] = tuple(single.get('orientation', [0, 0, 0]))
        multi = spawn.get('multi', {})
        flat['spawn_multi_formation'] = multi.get('formation', "line")
        flat['spawn_multi_spacing'] = multi.get('spacing', 1.0)
        flat['spawn_multi_orientations'] = multi.get('orientations', "random")
        flat['spawn_multi_positions'] = multi.get('positions', [])
        
        # Tasks
        nav = tasks.get('navigation', {})
        flat['task_goal_tolerance'] = nav.get('goal_tolerance', 0.2)
        flat['task_goal_angle_tolerance'] = nav.get('goal_angle_tolerance', 0.2)
        flat['task_max_episode_steps'] = nav.get('max_episode_steps', 500)
        flat['task_spawn_goals_random'] = nav.get('spawn_goals_random', True)
        flat['task_goal_position_range'] = tuple(nav.get('goal_position_range', [-3, 3, -3, 3]))
        flat['task_min_goal_distance'] = nav.get('min_goal_distance', 2.0)
        
        return cls(**flat)


@dataclass
class CameraConfig:
    """Stereo camera configuration from camera.yaml"""
    # Image properties
    resolution: tuple = (320, 240)       # [width, height] pixels
    fps: int = 10                        # Hz
    pixel_format: str = "RGB"            # "RGB", "BGR", "GRAY"
    
    # Lens model (pinhole)
    fov_horizontal: float = 90.0         # degrees
    fov_vertical: float = 67.5           # degrees
    
    # Intrinsics (OpenCV convention)
    fx: float = 200.0
    fy: float = 200.0
    cx: float = 160.0
    cy: float = 120.0
    distortion: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)
    
    # Extrinsics (camera frame to robot base frame)
    left_position: tuple = (0.15, -0.05, 0.08)
    left_rotation: tuple = (0.0, 0.0, 0.0)
    right_position: tuple = (0.15, 0.05, 0.08)
    right_rotation: tuple = (0.0, 0.0, 0.0)
    
    # Baseline
    baseline: float = 0.10               # m
    
    # Stereo Depth Estimation (OpenCV StereoSGBM)
    stereo_depth_min_disparity: int = 0
    stereo_depth_num_disparities: int = 64
    stereo_depth_block_size: int = 5
    stereo_depth_P1: int = 600
    stereo_depth_P2: int = 2400
    stereo_depth_disp12_max_diff: int = 1
    stereo_depth_pre_filter_cap: int = 63
    stereo_depth_uniqueness_ratio: int = 10
    stereo_depth_speckle_window_size: int = 100
    stereo_depth_speckle_range: int = 32
    stereo_depth_mode: str = "SGBM_3WAY"
    stereo_depth_wls_filter: bool = True
    stereo_depth_lambda_wls: float = 8000.0
    stereo_depth_sigma_color: float = 1.5
    stereo_depth_min_depth: float = 0.1
    stereo_depth_max_depth: float = 10.0
    stereo_depth_invalid_disparity_value: int = -1
    
    # Local Occupancy Mapping
    local_mapping_resolution: float = 0.05
    local_mapping_grid_size: tuple = (32, 32)
    local_mapping_origin: tuple = (-0.8, -0.8)
    local_mapping_ground_height_max: float = 0.05
    local_mapping_obstacle_height_min: float = 0.10
    local_mapping_max_height: float = 2.0
    local_mapping_occupied_threshold: float = 0.5
    local_mapping_free_threshold: float = 0.3
    local_mapping_update_rate: float = 0.8
    local_mapping_max_range: float = 5.0
    local_mapping_angular_resolution: float = 0.5
    
    @classmethod
    def from_dict(cls, d: dict) -> 'CameraConfig':
        """Create config from nested camera.yaml dictionary."""
        flat = {}
        
        # Handle top-level stereo_camera keys
        for key in ['resolution', 'fps', 'pixel_format', 'fov_horizontal', 'fov_vertical',
                    'fx', 'fy', 'cx', 'cy', 'distortion', 'baseline']:
            if key in d:
                flat[key] = d[key]
        
        # Handle left/right extrinsics
        if 'left' in d:
            flat['left_position'] = tuple(d['left'].get('position', [0.15, -0.05, 0.08]))
            flat['left_rotation'] = tuple(d['left'].get('rotation', [0.0, 0.0, 0.0]))
        if 'right' in d:
            flat['right_position'] = tuple(d['right'].get('position', [0.15, 0.05, 0.08]))
            flat['right_rotation'] = tuple(d['right'].get('rotation', [0.0, 0.0, 0.0]))
        
        # Stereo depth params (with prefix to avoid conflicts)
        depth_prefix = 'stereo_depth_'
        for key, value in d.items():
            if key.startswith(depth_prefix):
                flat[key] = value
            elif key in ['min_disparity', 'num_disparities', 'block_size', 'P1', 'P2',
                         'disp12_max_diff', 'pre_filter_cap', 'uniqueness_ratio',
                         'speckle_window_size', 'speckle_range', 'mode',
                         'wls_filter', 'lambda_wls', 'sigma_color',
                         'min_depth', 'max_depth', 'invalid_disparity_value']:
                flat[f'{depth_prefix}{key}'] = value
        
        # Local mapping params
        mapping_prefix = 'local_mapping_'
        for key, value in d.items():
            if key.startswith(mapping_prefix):
                flat[key] = value
            elif key in ['resolution', 'grid_size', 'origin', 'ground_height_max',
                         'obstacle_height_min', 'max_height', 'occupied_threshold',
                         'free_threshold', 'update_rate', 'max_range', 'angular_resolution']:
                # These might be under local_mapping
                if 'local_mapping' in d and key in d['local_mapping']:
                    flat[f'{mapping_prefix}{key}'] = d['local_mapping'][key]
        
        # Convert lists to tuples
        for key in ['resolution', 'distortion', 'left_position', 'left_rotation',
                    'right_position', 'right_rotation', 'local_mapping_grid_size',
                    'local_mapping_origin',
                    'obstacles_randomization_size_range_box',
                    'obstacles_randomization_size_range_cylinder']:
            if key in flat and isinstance(flat[key], list):
                flat[key] = tuple(flat[key])
        
        return cls(**flat)


@dataclass
class IPPOConfig:
    """IPPO hyperparameters from ippo.yaml"""
    # Network architecture
    occupancy_encoder_type: str = "cnn"
    occupancy_encoder_input_channels: int = 1
    occupancy_encoder_input_height: int = 32
    occupancy_encoder_input_width: int = 32
    occupancy_encoder_layers: list = field(default_factory=list)
    occupancy_encoder_output_dim: int = 128
    
    vector_encoder_type: str = "mlp"
    vector_encoder_input_dim: int = 7
    vector_encoder_hidden_dims: list = field(default_factory=lambda: [64, 64])
    vector_encoder_activation: str = "relu"
    vector_encoder_output_dim: int = 64
    
    combined_dim: int = 192
    
    actor_head_type: str = "mlp"
    actor_head_input_dim: int = 192
    actor_head_hidden_dims: list = field(default_factory=lambda: [128, 64])
    actor_head_activation: str = "relu"
    actor_head_output_dim: int = 2
    actor_head_output_activation: str = "tanh"
    actor_head_std_parametrization: str = "log_std"
    actor_head_initial_log_std: float = -0.5
    actor_head_min_log_std: float = -2.0
    actor_head_max_log_std: float = 1.0
    
    critic_head_type: str = "mlp"
    critic_head_input_dim: int = 192
    critic_head_hidden_dims: list = field(default_factory=lambda: [128, 64])
    critic_head_activation: str = "relu"
    critic_head_output_dim: int = 1
    critic_head_output_activation: Optional[str] = None
    
    parameter_sharing: bool = True
    
    # Training hyperparameters
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    lr_schedule: str = "linear"
    weight_decay: float = 0.0
    optimizer: str = "adam"
    adam_eps: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    rollout_length: int = 2048
    num_minibatches: int = 32
    ppo_epochs: int = 10
    num_envs: int = 8
    num_steps_per_env: int = 256
    normalize_advantages: bool = True
    normalize_observations: bool = False
    observation_clip: float = 10.0
    reward_clip: float = 10.0
    log_interval: int = 10
    eval_interval: int = 100
    save_interval: int = 500
    target_kl: float = 0.01
    max_kl: float = 0.02
    
    # Exploration
    action_noise: float = 0.1
    noise_decay: float = 0.9999
    min_noise: float = 0.01
    
    # Evaluation
    eval_num_episodes: int = 10
    eval_deterministic: bool = True
    eval_render: bool = False
    
    # Experiment
    experiment_name: str = "ippo_navigation"
    experiment_tags: list = field(default_factory=lambda: ["ippo", "navigation", "single_robot"])
    experiment_notes: str = "Initial IPPO baseline on point-goal navigation"
    experiment_seed: int = 42
    
    @classmethod
    def from_dict(cls, d: dict) -> 'IPPOConfig':
        """Create config from nested ippo.yaml dictionary."""
        flat = {}
        
        # Handle top-level ippo key
        if 'ippo' in d:
            d = d['ippo']
        
        # Network architecture
        if 'network' in d:
            net = d['network']
            if 'occupancy_encoder' in net:
                oe = net['occupancy_encoder']
                flat['occupancy_encoder_type'] = oe.get('type', 'cnn')
                flat['occupancy_encoder_input_channels'] = oe.get('input_channels', 1)
                flat['occupancy_encoder_input_height'] = oe.get('input_height', 32)
                flat['occupancy_encoder_input_width'] = oe.get('input_width', 32)
                flat['occupancy_encoder_layers'] = oe.get('layers', [])
                flat['occupancy_encoder_output_dim'] = oe.get('output_dim', 128)
            if 'vector_encoder' in net:
                ve = net['vector_encoder']
                flat['vector_encoder_type'] = ve.get('type', 'mlp')
                flat['vector_encoder_input_dim'] = ve.get('input_dim', 7)
                flat['vector_encoder_hidden_dims'] = tuple(ve.get('hidden_dims', [64, 64]))
                flat['vector_encoder_activation'] = ve.get('activation', 'relu')
                flat['vector_encoder_output_dim'] = ve.get('output_dim', 64)
            flat['combined_dim'] = net.get('combined_dim', 192)
            if 'actor_head' in net:
                ah = net['actor_head']
                flat['actor_head_type'] = ah.get('type', 'mlp')
                flat['actor_head_input_dim'] = ah.get('input_dim', 192)
                flat['actor_head_hidden_dims'] = tuple(ah.get('hidden_dims', [128, 64]))
                flat['actor_head_activation'] = ah.get('activation', 'relu')
                flat['actor_head_output_dim'] = ah.get('output_dim', 2)
                flat['actor_head_output_activation'] = ah.get('output_activation', 'tanh')
                flat['actor_head_std_parametrization'] = ah.get('std_parametrization', 'log_std')
                flat['actor_head_initial_log_std'] = ah.get('initial_log_std', -0.5)
                flat['actor_head_min_log_std'] = ah.get('min_log_std', -2.0)
                flat['actor_head_max_log_std'] = ah.get('max_log_std', 1.0)
            if 'critic_head' in net:
                ch = net['critic_head']
                flat['critic_head_type'] = ch.get('type', 'mlp')
                flat['critic_head_input_dim'] = ch.get('input_dim', 192)
                flat['critic_head_hidden_dims'] = tuple(ch.get('hidden_dims', [128, 64]))
                flat['critic_head_activation'] = ch.get('activation', 'relu')
                flat['critic_head_output_dim'] = ch.get('output_dim', 1)
                flat['critic_head_output_activation'] = ch.get('output_activation')
        
        # Parameter sharing
        flat['parameter_sharing'] = d.get('parameter_sharing', True)
        
        # Training hyperparameters
        if 'training' in d:
            tr = d['training']
            for k, v in tr.items():
                flat[k] = v
        
        # Exploration
        if 'exploration' in d:
            ex = d['exploration']
            for k, v in ex.items():
                flat[k] = v
        
        # Evaluation
        if 'evaluation' in d:
            ev = d['evaluation']
            # Map YAML keys to dataclass fields
            key_map = {
                'num_episodes': 'eval_num_episodes',
                'deterministic': 'eval_deterministic',
                'render': 'eval_render',
            }
            for k, v in ev.items():
                flat[key_map.get(k, k)] = v
        
        # Experiment
        if 'experiment' in d:
            exp = d['experiment']
            for k, v in exp.items():
                flat[k] = v
        
        # Convert lists to tuples where needed
        for key in ['vector_encoder_hidden_dims', 'actor_head_hidden_dims', 'critic_head_hidden_dims',
                    'experiment_tags', 'occupancy_encoder_layers']:
            if key in flat and isinstance(flat[key], list):
                flat[key] = tuple(flat[key])
        
        return cls(**flat)


class ConfigLoader:
    """Loads and validates all configuration files."""
    
    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)
        self._robot_config: Optional[RobotConfig] = None
        self._simulation_config: Optional[SimulationConfig] = None
        self._visualization_config: Optional[VisualizationConfig] = None
        self._arena_config: Optional[ArenaConfig] = None
        self._camera_config: Optional[CameraConfig] = None
        self._ippo_config: Optional[IPPOConfig] = None
    
    def load_robot_config(self) -> RobotConfig:
        """Load robot physical configuration."""
        if self._robot_config is not None:
            return self._robot_config
        
        path = self.config_dir / "robot.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Robot config not found: {path}")
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        robot_data = data.get('robot', {})
        sim_data = data.get('simulation', {})
        vis_data = data.get('visualization', {})
        
        self._robot_config = RobotConfig.from_dict(robot_data)
        self._simulation_config = SimulationConfig.from_dict(sim_data)
        self._visualization_config = VisualizationConfig.from_dict(vis_data)
        
        return self._robot_config
    
    def load_arena_config(self) -> ArenaConfig:
        """Load arena/environment configuration."""
        if self._arena_config is not None:
            return self._arena_config
        
        path = self.config_dir / "arena.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Arena config not found: {path}")
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        arena_data = data.get('arena', {})
        self._arena_config = ArenaConfig.from_dict(arena_data)
        return self._arena_config
    
    def load_camera_config(self) -> CameraConfig:
        """Load stereo camera configuration."""
        if self._camera_config is not None:
            return self._camera_config
        
        path = self.config_dir / "camera.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Camera config not found: {path}")
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        camera_data = data.get('stereo_camera', {})
        stereo_depth_data = data.get('stereo_depth', {})
        local_mapping_data = data.get('local_mapping', {})
        
        # Merge with prefixes to avoid key conflicts
        merged = {}
        merged.update(camera_data)
        for k, v in stereo_depth_data.items():
            merged[f'stereo_depth_{k}'] = v
        for k, v in local_mapping_data.items():
            merged[f'local_mapping_{k}'] = v
        
        self._camera_config = CameraConfig.from_dict(merged)
        return self._camera_config
    
    def load_ippo_config(self) -> IPPOConfig:
        """Load IPPO training configuration."""
        if self._ippo_config is not None:
            return self._ippo_config
        
        path = self.config_dir / "ippo.yaml"
        if not path.exists():
            raise FileNotFoundError(f"IPPO config not found: {path}")
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        self._ippo_config = IPPOConfig.from_dict(data)
        return self._ippo_config
    
    def load_all(self) -> dict:
        """Load all configurations and return as dictionary."""
        return {
            'robot': self.load_robot_config(),
            'simulation': self._simulation_config,
            'visualization': self._visualization_config,
            'arena': self.load_arena_config(),
            'camera': self.load_camera_config(),
            'ippo': self.load_ippo_config(),
        }
    
    @property
    def robot(self) -> RobotConfig:
        if self._robot_config is None:
            self.load_robot_config()
        return self._robot_config
    
    @property
    def simulation(self) -> SimulationConfig:
        if self._simulation_config is None:
            self.load_robot_config()
        return self._simulation_config
    
    @property
    def visualization(self) -> VisualizationConfig:
        if self._visualization_config is None:
            self.load_robot_config()
        return self._visualization_config
    
    @property
    def arena(self) -> ArenaConfig:
        if self._arena_config is None:
            self.load_arena_config()
        return self._arena_config
    
    @property
    def camera(self) -> CameraConfig:
        if self._camera_config is None:
            self.load_camera_config()
        return self._camera_config
    
    @property
    def ippo(self) -> IPPOConfig:
        if self._ippo_config is None:
            self.load_ippo_config()
        return self._ippo_config


# Global config instance
_config_loader: Optional[ConfigLoader] = None


def get_config(config_dir: str = "configs") -> ConfigLoader:
    """Get global config loader instance."""
    global _config_loader
    if _config_loader is None:
        _config_loader = ConfigLoader(config_dir)
    return _config_loader


if __name__ == "__main__":
    # Test configuration loading
    config = get_config()
    all_configs = config.load_all()
    
    print("Robot config:")
    print(f"  wheel_radius: {config.robot.wheel_radius}")
    print(f"  wheel_separation: {config.robot.wheel_separation}")
    print(f"  max_wheel_vel: {config.robot.max_wheel_vel}")
    print(f"  footprint: {config.robot.footprint}")
    
    print("\nSimulation config:")
    print(f"  timestep: {config.simulation.timestep}")
    print(f"  control_timestep: {config.simulation.control_timestep}")
    print(f"  gravity: {config.simulation.gravity}")
    
    print("\nArena config:")
    print(f"  floor_size: {config.arena.floor_size}")
    print(f"  walls_enabled: {config.arena.walls_enabled}")
    
    print("\nCamera config:")
    print(f"  resolution: {config.camera.resolution}")
    print(f"  baseline: {config.camera.baseline}")
    print(f"  fx: {config.camera.fx}")
    
    print("\nAll configurations loaded successfully!")