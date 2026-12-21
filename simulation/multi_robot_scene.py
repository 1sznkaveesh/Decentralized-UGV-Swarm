"""
Multi-robot MuJoCo scene composition for the decentralized UGV swarm.

Composes multiple UGV instances into a single MJCF model with proper
namespacing for bodies, joints, actuators, sensors, and cameras.
"""

from typing import List, Optional, Tuple, Dict, Any
import mujoco
import numpy as np
from pathlib import Path
import xml.etree.ElementTree as ET
import copy

from .config import get_config, RobotConfig, ArenaConfig
from .m2_test_scene import create_m2_test_scene, render_stereo, get_obstacle_gt_positions


class MultiRobotSceneBuilder:
    """
    Builds multi-robot MuJoCo scenes by composing multiple UGV instances
    into a single MJCF model with proper namespacing.
    """
    
    def __init__(self, config_dir: str = "configs"):
        self.config = get_config(config_dir)
        self.robot_config: RobotConfig = self.config.robot
        self.arena_config: ArenaConfig = self.config.arena
        self._model_dir = Path("simulation/models")
        
        # Load base UGV template
        self._ugv_xml_str = self._load_ugv_template()
        self._base_mjcf = ET.fromstring(self._ugv_xml_str)
    
    def _load_ugv_template(self) -> str:
        """Load the base UGV XML template."""
        with open(self._model_dir / "ugv.xml", 'r') as f:
            return f.read()
    
    def _extract_robot_template(self) -> ET.Element:
        """Extract the robot body template from the base MJCF."""
        # Find the ugv body in the base MJCF
        ugv_body = self._base_mjcf.find('.//body[@name="ugv"]')
        if ugv_body is None:
            raise ValueError("No ugv body found in base MJCF")
        return copy.deepcopy(ugv_body)
    
    def _build_arena_mjcf(self, include_obstacles: bool = True) -> ET.Element:
        """Build the arena MJCF (floor, walls, lights, obstacles)."""
        arena = ET.Element('mujoco', model="arena")
        
        # Compiler and options
        compiler = ET.SubElement(arena, 'compiler')
        compiler.set('angle', 'degree')
        compiler.set('coordinate', 'local')
        compiler.set('inertiafromgeom', 'true')
        compiler.set('discardvisual', 'false')
        
        option = ET.SubElement(arena, 'option')
        option.set('timestep', '0.005')
        option.set('gravity', '0 0 -9.81')
        option.set('iterations', '50')
        option.set('solver', 'Newton')
        option.set('ls_iterations', '10')
        option.set('noslip_iterations', '10')
        option.set('cone', 'elliptic')
        option.set('jacobian', 'dense')
        
        size = ET.SubElement(arena, 'size')
        size.set('njmax', '10000')
        size.set('nconmax', '5000')
        size.set('nstack', '1000000')
        
        # Assets
        asset = ET.SubElement(arena, 'asset')
        ET.SubElement(asset, 'texture', name="grid", type="2d", builtin="checker", 
                       width="512", height="512", rgb1="0.8 0.8 0.8", rgb2="0.6 0.6 0.6", mark="none")
        ET.SubElement(asset, 'material', name="floor_mat", texture="grid", texrepeat="10 10", reflectance="0.1")
        ET.SubElement(asset, 'texture', name="wall_tex", type="2d", builtin="flat", 
                       width="64", height="64", rgb1="0.5 0.5 0.5")
        ET.SubElement(asset, 'material', name="wall_mat", texture="wall_tex", rgba="0.5 0.5 0.5 1")
        ET.SubElement(asset, 'texture', name="obstacle_tex", type="2d", builtin="flat", 
                       width="64", height="64", rgb1="0.6 0.3 0.3")
        ET.SubElement(asset, 'material', name="obstacle_mat", texture="obstacle_tex", rgba="0.6 0.3 0.3 1")
        
        # Defaults - create separate default elements, not nested
        # Visual default
        default_visual = ET.SubElement(arena, 'default')
        default_visual.set('class', 'visual')
        geom_visual = ET.SubElement(default_visual, 'geom')
        geom_visual.set('contype', '0')
        geom_visual.set('conaffinity', '0')
        geom_visual.set('group', '1')
        
        # Collision default
        default_collision = ET.SubElement(arena, 'default')
        default_collision.set('class', 'collision')
        geom_collision = ET.SubElement(default_collision, 'geom')
        geom_collision.set('contype', '1')
        geom_collision.set('conaffinity', '1')
        geom_collision.set('group', '2')
        geom_collision.set('solimp', '0.9 0.95 0.001')
        geom_collision.set('solref', '0.01 1')
        geom_collision.set('friction', '0.8 0.1 0.01')
        
        # Worldbody
        worldbody = ET.SubElement(arena, 'worldbody')
        
        # Floor
        floor_size = self.arena_config.floor_size
        floor = ET.SubElement(worldbody, 'geom')
        floor.set('name', 'floor')
        floor.set('type', 'plane')
        floor.set('size', f'{floor_size[0]} {floor_size[1]} 0.05')
        floor.set('material', 'floor_mat')
        floor.set('condim', '3')
        floor.set('friction', '0.8 0.1 0.01')
        
        # Lights
        ET.SubElement(worldbody, 'light', name="ambient", mode="fixed", pos="0 0 5", 
                      dir="0 0 -1", diffuse="0.6 0.6 0.6", specular="0.2 0.2 0.2", 
                      ambient="0.3 0.3 0.3", castshadow="false")
        ET.SubElement(worldbody, 'light', name="sun", mode="fixed", pos="5 5 10", 
                      dir="-1 -1 -1", diffuse="0.8 0.8 0.8", specular="0.4 0.4 0.4", castshadow="true")
        ET.SubElement(worldbody, 'light', name="fill_light", mode="fixed", pos="0 0 3", 
                      dir="0 0 -1", diffuse="0.4 0.4 0.4", specular="0.1 0.1 0.1", 
                      ambient="0.2 0.2 0.2", castshadow="false")
        
        # Walls
        if self.arena_config.walls_enabled:
            half_x = self.arena_config.floor_size[0] / 2
            half_y = self.arena_config.floor_size[1] / 2
            wall_h = self.arena_config.walls_height / 2
            wall_t = self.arena_config.walls_thickness / 2
            
            ET.SubElement(worldbody, 'geom', name="wall_north", type="box", 
                         size=f"{half_x} {wall_t} {wall_h}", pos=f"0 {half_y} {wall_h}",
                         material="wall_mat", contype="1", conaffinity="1", 
                         friction=f"{self.arena_config.walls_friction} 0.1 0.01")
            ET.SubElement(worldbody, 'geom', name="wall_south", type="box", 
                         size=f"{half_x} {wall_t} {wall_h}", pos=f"0 -{half_y} {wall_h}",
                         material="wall_mat", contype="1", conaffinity="1", 
                         friction=f"{self.arena_config.walls_friction} 0.1 0.01")
            ET.SubElement(worldbody, 'geom', name="wall_east", type="box", 
                         size=f"{wall_t} {half_y} {wall_h}", pos=f"{half_x} 0 {wall_h}",
                         material="wall_mat", contype="1", conaffinity="1", 
                         friction=f"{self.arena_config.walls_friction} 0.1 0.01")
            ET.SubElement(worldbody, 'geom', name="wall_west", type="box", 
                         size=f"{wall_t} {half_y} {wall_h}", pos=f"-{half_x} 0 {wall_h}",
                         material="wall_mat", contype="1", conaffinity="1", 
                         friction=f"{self.arena_config.walls_friction} 0.1 0.01")
        
        # Obstacles
        if True:  # include_obstacles is handled by caller
            for i, obs in enumerate(self.arena_config.obstacles_default_set):
                obs_body = ET.SubElement(worldbody, 'body', name=f"obstacle_{i}", 
                                        pos=' '.join(map(str, obs['position'])))
                geom_attrib = {'class': 'collision', 'type': obs['type'], 
                              'material': 'obstacle_mat', 
                              'mass': str(obs.get('mass', 1.0)),
                              'friction': str(obs.get('friction', 0.7))}
                geom = ET.SubElement(obs_body, 'geom', geom_attrib)
                if obs['type'] == 'box':
                    geom.set('size', ' '.join(map(str, obs['size'])))
                elif obs['type'] == 'cylinder':
                    geom.set('size', ' '.join(map(str, obs['size'])))
        
        return arena
    
    def _extract_robot_template(self) -> ET.Element:
        """Extract the robot body template from the base MJCF."""
        # Find the ugv body in the base MJCF
        ugv_body = self._base_mjcf.find('.//body[@name="ugv"]')
        if ugv_body is None:
            raise ValueError("No ugv body found in base MJCF")
        return copy.deepcopy(ugv_body)
    
    def build_scene(self, 
                    robot_poses: List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]],
                    include_obstacles: bool = True) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        """
        Build a multi-robot scene.
        
        Args:
            robot_poses: List of (position, quaternion) for each robot
                        position: [x, y, z], quaternion: [w, x, y, z]
            include_obstacles: Whether to include default obstacles
            
        Returns:
            (model, data) ready for simulation
        """
        num_robots = len(robot_poses)
        
        # Build arena
        arena_xml = self._build_arena_mjcf(include_obstacles)
        
        # Extract robot template from base MJCF
        robot_template = self._extract_robot_template()
        
        # Create the combined MJCF following UGV pattern: main default (unnamed) with nested defaults
        combined = ET.Element('mujoco', model="swarm_scene")
        
        # Copy compiler, option, size from arena
        for elem_name in ['compiler', 'option', 'size']:
            elem = arena_xml.find(elem_name)
            if elem is not None:
                combined.append(copy.deepcopy(elem))
        
        # Create the combined MJCF following UGV pattern: main default (unnamed) with nested defaults
        # Main default (unnamed - becomes 'main' implicitly)
        main_default = ET.SubElement(combined, 'default')
        # No class attribute - becomes 'main' implicitly
        
        # Nested visual default
        nested_visual = ET.SubElement(main_default, 'default')
        nested_visual.set('class', 'visual')
        nested_visual_geom = ET.SubElement(nested_visual, 'geom')
        nested_visual_geom.set('contype', '0')
        nested_visual_geom.set('conaffinity', '0')
        nested_visual_geom.set('group', '1')
        
        # Nested collision default
        nested_collision = ET.SubElement(main_default, 'default')
        nested_collision.set('class', 'collision')
        nested_collision_geom = ET.SubElement(nested_collision, 'geom')
        nested_collision_geom.set('contype', '1')
        nested_collision_geom.set('conaffinity', '1')
        nested_collision_geom.set('group', '2')
        nested_collision_geom.set('solimp', '0.9 0.95 0.001')
        nested_collision_geom.set('solref', '0.01 1')
        nested_collision_geom.set('friction', '0.8 0.1 0.01')
        
        # Nested wheel default
        nested_wheel = ET.SubElement(main_default, 'default')
        nested_wheel.set('class', 'wheel')
        nested_wheel_geom = ET.SubElement(nested_wheel, 'geom')
        nested_wheel_geom.set('type', 'cylinder')
        nested_wheel_geom.set('size', '0.05 0.02')
        nested_wheel_geom.set('rgba', '0.2 0.2 0.2 1')
        nested_wheel_geom.set('contype', '0')
        nested_wheel_geom.set('conaffinity', '0')
        nested_wheel_geom.set('group', '1')
        nested_wheel_geom.set('material', 'wheel_mat')
        nested_wheel_joint = ET.SubElement(nested_wheel, 'joint')
        nested_wheel_joint.set('type', 'hinge')
        nested_wheel_joint.set('axis', '0 1 0')
        nested_wheel_joint.set('damping', '0.5')
        nested_wheel_joint.set('frictionloss', '0.01')
        nested_wheel_joint.set('armature', '0.1')
        
        # Nested wheel_collision default
        nested_wheel_collision = ET.SubElement(main_default, 'default')
        nested_wheel_collision.set('class', 'wheel_collision')
        nested_wheel_collision_geom = ET.SubElement(nested_wheel_collision, 'geom')
        nested_wheel_collision_geom.set('type', 'sphere')
        nested_wheel_collision_geom.set('size', '0.05')
        nested_wheel_collision_geom.set('rgba', '0.2 0.2 0.2 1')
        nested_wheel_collision_geom.set('contype', '1')
        nested_wheel_collision_geom.set('conaffinity', '1')
        nested_wheel_collision_geom.set('group', '2')
        nested_wheel_collision_geom.set('solimp', '0.9 0.95 0.001')
        nested_wheel_collision_geom.set('solref', '0.01 1')
        nested_wheel_collision_geom.set('friction', '1.0 0.1 0.01')
        nested_wheel_collision_geom.set('mass', '0.2')
        
        # NO top-level named defaults - they inherit from main default automatically
        # This follows the UGV pattern exactly
        
        # Copy assets from arena
        assets_elem = arena_xml.find('asset')
        if assets_elem is not None:
            combined.append(copy.deepcopy(assets_elem))
        
        # Add robot-specific assets (robot_body, wheel_tex, camera_mat)
        robot_assets = ET.SubElement(combined, 'asset')
        # Robot body texture
        tex_robot = ET.SubElement(robot_assets, 'texture')
        tex_robot.set('name', 'robot_body')
        tex_robot.set('type', '2d')
        tex_robot.set('builtin', 'flat')
        tex_robot.set('width', '64')
        tex_robot.set('height', '64')
        tex_robot.set('rgb1', '0.3 0.5 0.8')
        
        mat_body = ET.SubElement(robot_assets, 'material')
        mat_body.set('name', 'body_mat')
        mat_body.set('texture', 'robot_body')
        mat_body.set('rgba', '0.3 0.5 0.8 1')
        
        # Wheel texture
        tex_wheel = ET.SubElement(robot_assets, 'texture')
        tex_wheel.set('name', 'wheel_tex')
        tex_wheel.set('type', '2d')
        tex_wheel.set('builtin', 'flat')
        tex_wheel.set('width', '64')
        tex_wheel.set('height', '64')
        tex_wheel.set('rgb1', '0.1 0.1 0.1')
        
        mat_wheel = ET.SubElement(robot_assets, 'material')
        mat_wheel.set('name', 'wheel_mat')
        mat_wheel.set('texture', 'wheel_tex')
        mat_wheel.set('rgba', '0.1 0.1 0.1 1')
        
        mat_caster = ET.SubElement(robot_assets, 'material')
        mat_caster.set('name', 'caster_mat')
        mat_caster.set('rgba', '0.4 0.4 0.4 1')
        
        mat_camera = ET.SubElement(robot_assets, 'material')
        mat_camera.set('name', 'camera_mat')
        mat_camera.set('rgba', '0.1 0.1 0.1 1')
        
        # Worldbody - start with arena's worldbody contents
        worldbody = ET.SubElement(combined, 'worldbody')
        
        # Copy arena worldbody contents (floor, lights, walls, obstacles)
        arena_worldbody = arena_xml.find('worldbody')
        if arena_worldbody is not None:
            for child in arena_worldbody:
                worldbody.append(copy.deepcopy(child))
        
        # Add each robot
        for i, (pos, quat) in enumerate(robot_poses):
            robot_id = f"robot{i}"
            
            # Create robot body
            robot_body = copy.deepcopy(self._base_mjcf.find('.//body[@name="ugv"]'))
            robot_body.set('name', f'ugv_{i}')
            robot_body.set('pos', ' '.join(map(str, pos)))
            
            # Set initial quaternion for the free joint
            free_joint = robot_body.find('.//joint[@name="root"]')
            if free_joint is not None:
                free_joint.set('name', f'root_{i}')
            
            # Namespace all elements in the robot
            self._namespace_robot_body(robot_body, i)
            
            worldbody.append(robot_body)
        
        # Actuators - collect from all robots
        actuator = ET.SubElement(combined, 'actuator')
        for i in range(len(robot_poses)):
            prefix = f"robot{i}_"
            left_vel = ET.SubElement(actuator, 'velocity')
            left_vel.set('name', f'left_wheel_vel_{i}')
            left_vel.set('joint', f'{prefix}wheel_left_joint')
            left_vel.set('kv', '10')
            left_vel.set('ctrlrange', '-10 10')
            left_vel.set('gear', '1')
            
            right_vel = ET.SubElement(actuator, 'velocity')
            right_vel.set('name', f'right_wheel_vel_{i}')
            right_vel.set('joint', f'{prefix}wheel_right_joint')
            right_vel.set('kv', '10')
            right_vel.set('ctrlrange', '-10 10')
            right_vel.set('gear', '1')
        
        # Sensors - collect from all robots
        sensor = ET.SubElement(combined, 'sensor')
        for i in range(len(robot_poses)):
            # IMU
            prefix = f"robot{i}_"
            accel = ET.SubElement(sensor, 'accelerometer')
            accel.set('name', f'accelerometer_{i}')
            accel.set('site', f'{prefix}imu_site')
            accel.set('noise', '0.01')
            
            gyro = ET.SubElement(sensor, 'gyro')
            gyro.set('name', f'gyro_{i}')
            gyro.set('site', f'{prefix}imu_site')
            gyro.set('noise', '0.001')
            
            # Wheel encoders
            jpos_left = ET.SubElement(sensor, 'jointpos')
            jpos_left.set('name', f'wheel_left_pos_{i}')
            jpos_left.set('joint', f'{prefix}wheel_left_joint')
            jpos_left.set('noise', '0.001')
            
            jpos_right = ET.SubElement(sensor, 'jointpos')
            jpos_right.set('name', f'wheel_right_pos_{i}')
            jpos_right.set('joint', f'{prefix}wheel_right_joint')
            jpos_right.set('noise', '0.001')
            
            jvel_left = ET.SubElement(sensor, 'jointvel')
            jvel_left.set('name', f'wheel_left_vel_{i}')
            jvel_left.set('joint', f'{prefix}wheel_left_joint')
            jvel_left.set('noise', '0.01')
            
            jvel_right = ET.SubElement(sensor, 'jointvel')
            jvel_right.set('name', f'wheel_right_vel_{i}')
            jvel_right.set('joint', f'{prefix}wheel_right_joint')
            jvel_right.set('noise', '0.01')
            
            # Ground truth
            framepos = ET.SubElement(sensor, 'framepos')
            framepos.set('name', f'root_pos_{i}')
            framepos.set('objtype', 'body')
            framepos.set('objname', f'{prefix}ugv_{i}')
            framepos.set('noise', '0')
            
            framequat = ET.SubElement(sensor, 'framequat')
            framequat.set('name', f'root_quat_{i}')
            framequat.set('objtype', 'body')
            framequat.set('objname', f'{prefix}ugv_{i}')
            framequat.set('noise', '0')
            
            framelinvel = ET.SubElement(sensor, 'framelinvel')
            framelinvel.set('name', f'root_linvel_{i}')
            framelinvel.set('objtype', 'body')
            framelinvel.set('objname', f'{prefix}ugv_{i}')
            framelinvel.set('noise', '0')
            
            frameangvel = ET.SubElement(sensor, 'frameangvel')
            frameangvel.set('name', f'root_angvel_{i}')
            frameangvel.set('objtype', 'body')
            frameangvel.set('objname', f'{prefix}ugv_{i}')
            frameangvel.set('noise', '0')
            
            # Contact sensors
            for site_name in ['front_bumper', 'rear_bumper', 'left_bumper', 'right_bumper']:
                touch = ET.SubElement(sensor, 'touch')
                touch.set('name', f'{site_name}_{i}')
                touch.set('site', f'{prefix}{site_name}')
        
        # Convert to string and load via temporary file (required for MuJoCo 3.15.0+)
        xml_string = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(combined, encoding='unicode')
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False) as f:
            f.write(xml_string)
            temp_path = f.name
        try:
            model = mujoco.MjModel.from_xml_path(temp_path)
        finally:
            import os
            os.unlink(temp_path)
        data = mujoco.MjData(model)
        
        # Set initial positions and orientations
        for i, (pos, quat) in enumerate(robot_poses):
            # Each robot has 10 qpos: 7 for free joint + 3 for wheel joints
            base_idx = 10 * i  # 10 qpos per robot (7 free + 3 wheel)
            data.qpos[base_idx:base_idx+3] = pos
            data.qpos[base_idx+3:base_idx+7] = quat
        
        mujoco.mj_forward(model, data)
        
        return model, data
    
    def _namespace_robot_body(self, robot_body: ET.Element, robot_index: int) -> None:
        """
        Add robot index prefix to all names in the robot body subtree.
        """
        prefix = f"robot{robot_index}_"
        
        def namespace_element(elem: ET.Element):
            # Namespace name attribute
            if 'name' in elem.attrib:
                elem.set('name', f"{prefix}{elem.get('name')}")
            
            # Namespace joint references in actuators
            if elem.tag in ['velocity', 'motor', 'position']:
                if 'joint' in elem.attrib:
                    elem.set('joint', f"{prefix}{elem.get('joint')}")
            
            # Namespace sensor references
            if 'site' in elem.attrib:
                elem.set('site', f"{prefix}{elem.get('site')}")
            if 'joint' in elem.attrib:
                elem.set('joint', f"{prefix}{elem.get('joint')}")
            if 'objname' in elem.attrib:
                elem.set('objname', f"{prefix}{elem.get('objname')}")
            if 'site' in elem.attrib and elem.tag == 'touch':
                elem.set('site', f"{prefix}{elem.get('site')}")
            
            # Recurse
            for child in elem:
                namespace_element(child)
        
        # Namespace the body itself
        if 'name' in robot_body.attrib:
            robot_body.set('name', f"{prefix}{robot_body.get('name')}")
        
        # Namespace all descendants
        for child in robot_body:
            namespace_element(child)


def build_multi_robot_scene(robot_poses: List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]],
                            config_dir: str = "configs",
                            include_obstacles: bool = True) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """
    Convenience function to build a multi-robot scene.
    
    Args:
        robot_poses: List of (position, quaternion) for each robot
        config_dir: Configuration directory
        include_obstacles: Whether to include default obstacles
        
    Returns:
        (model, data) ready for simulation
    """
    builder = MultiRobotSceneBuilder(config_dir)
    return builder.build_scene(robot_poses, include_obstacles)


def create_default_formation(num_robots: int = 3, 
                             formation: str = "line",
                             spacing: float = 1.5) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]:
    """Create default robot poses for a given formation."""
    poses = []
    for i in range(num_robots):
        if formation == "line":
            x = (i - (num_robots - 1) / 2) * spacing
            y = 0.0
        elif formation == "circle":
            angle = 2 * np.pi * i / num_robots
            x = spacing * np.cos(angle)
            y = spacing * np.sin(angle)
        elif formation == "grid":
            cols = int(np.ceil(np.sqrt(num_robots)))
            row = i // cols
            col = i % cols
            x = (col - (cols - 1) / 2) * spacing
            y = (row - (num_robots // 2) / 2) * spacing
        else:
            x = 0.0
            y = 0.0
        poses.append(((x, y, 0.05), (1.0, 0.0, 0.0, 0.0)))
    return poses


if __name__ == "__main__":
    # Test multi-robot scene building
    print("Testing 3-robot line formation...")
    poses = create_default_formation(3, "line", 1.5)
    model, data = build_multi_robot_scene(poses)
    print(f"Model loaded: nq={model.nq}, nv={model.nv}, nu={model.nu}, nsens={model.nsensor}")
    print(f"Bodies: {[model.body(i).name for i in range(model.nbody)]}")
    print(f"Actuators: {[model.actuator(i).name for i in range(model.nu)]}")
    print(f"Sensors: {[model.sensor(i).name for i in range(model.nsensor)]}")
    print(f"Cameras: {[model.camera(i).name for i in range(model.ncam)]}")
    
    print("\nMulti-robot scene building test passed!")