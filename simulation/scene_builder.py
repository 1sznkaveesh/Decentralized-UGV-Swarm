"""
Programmatic MuJoCo scene composition for the decentralized UGV swarm.

Uses the validated ugv.xml as base and extends it for multi-robot scenarios.
"""

from typing import List, Optional, Tuple
import mujoco
import numpy as np
from pathlib import Path
import copy

from .config import get_config, RobotConfig, ArenaConfig


def build_single_robot_scene(config_dir: str = "configs",
                              robot_pos: Tuple[float, float, float] = (0.0, 0.0, 0.05),
                              robot_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
                              include_obstacles: bool = True) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """
    Build a scene with a single UGV using the validated ugv.xml.
    
    Args:
        config_dir: Configuration directory
        robot_pos: Initial position [x, y, z] of robot base
        robot_quat: Initial orientation [w, x, y, z] of robot base
        include_obstacles: Whether to include default obstacles
        
    Returns:
        (model, data) ready for simulation
    """
    # Load the validated UGV model (already has floor, walls, lights, one robot)
    model = mujoco.MjModel.from_xml_path("simulation/models/ugv.xml")
    data = mujoco.MjData(model)
    
    # Set robot initial position and orientation
    # The free joint (root) has qpos = [pos_x, pos_y, pos_z, quat_w, quat_x, quat_y, quat_z]
    # qvel = [linvel_x, linvel_y, linvel_z, angvel_x, angvel_y, angvel_z]
    data.qpos[0:3] = robot_pos
    data.qpos[3:7] = robot_quat
    
    # Forward to compute derived quantities
    mujoco.mj_forward(model, data)
    
    # TODO: Add obstacles if include_obstacles and not already in model
    # The ugv.xml doesn't have obstacles by default
    
    return model, data


def build_multi_robot_scene(config_dir: str = "configs",
                             robot_poses: Optional[List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]] = None,
                             num_robots: int = 3,
                             formation: str = "line",
                             spacing: float = 1.5,
                             include_obstacles: bool = True) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """
    Build a scene with multiple UGVs by composing multiple robot models.
    
    For M1, we only need single robot. This is a placeholder for M3.
    
    Args:
        config_dir: Configuration directory
        robot_poses: List of (position, quaternion) for each robot
        num_robots: Number of robots (if robot_poses not provided)
        formation: Formation type ("line", "circle", "grid")
        spacing: Spacing between robots
        include_obstacles: Whether to include default obstacles
        
    Returns:
        (model, data) ready for simulation
    """
    # For M1, we only implement single robot
    # Multi-robot will be implemented in M3 using proper MJCF composition
    if robot_poses is None:
        robot_poses = []
        for i in range(num_robots):
            if formation == "line":
                x = (i - (num_robots - 1) / 2) * spacing
                y = 0.0
            elif formation == "circle":
                angle = 2 * np.pi * i / num_robots
                x = spacing * np.cos(angle)
                y = spacing * np.sin(angle)
            else:
                x = 0.0
                y = 0.0
            robot_poses.append(((x, y, 0.05), (1.0, 0.0, 0.0, 0.0)))
    
    # For now, just return first robot (M1 scope)
    # Full multi-robot implementation in M3
    return build_single_robot_scene(config_dir, robot_poses[0][0], robot_poses[0][1], include_obstacles)


def add_obstacles_to_model(model: mujoco.MjModel, data: mujoco.MjData, 
                           obstacles: List[dict]) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """
    Add obstacles to an existing model by recompiling from modified XML.
    
    This is a placeholder for dynamic obstacle addition.
    For M1, we use the static obstacles from the scene XML.
    """
    # This would require XML manipulation and recompilation
    # Implemented in M3 when we have scene_builder with proper MJCF composition
    raise NotImplementedError("Dynamic obstacle addition will be implemented in M3")


class SceneSpec:
    """Specification for a simulation scene."""
    
    def __init__(self, config_dir: str = "configs"):
        self.config = get_config(config_dir)
        self.robot_config = self.config.robot
        self.arena_config = self.config.arena
    
    def to_xml_string(self, num_robots: int = 1, robot_poses: Optional[List] = None) -> str:
        """Generate complete scene XML as string."""
        # For M1, just return the ugv.xml content
        with open("simulation/models/ugv.xml", 'r') as f:
            return f.read()


if __name__ == "__main__":
    # Test scene building
    print("Building single robot scene...")
    model, data = build_single_robot_scene()
    print(f"Model loaded: nq={model.nq}, nv={model.nv}, nu={model.nu}, nsens={model.nsensor}")
    print(f"Bodies: {[model.body(i).name for i in range(model.nbody)]}")
    print(f"Actuators: {[model.actuator(i).name for i in range(model.nu)]}")
    print(f"Sensors: {[model.sensor(i).name for i in range(model.nsensor)]}")
    print(f"Cameras: {[model.camera(i).name for i in range(model.ncam)]}")
    
    # Test forward
    mujoco.mj_forward(model, data)
    print(f"Robot pos: {data.qpos[:3]}")
    print(f"Camera 0 pos: {data.cam_xpos[0]}")
    print(f"Camera 1 pos: {data.cam_xpos[1]}")
    
    print("\nScene building test passed!")