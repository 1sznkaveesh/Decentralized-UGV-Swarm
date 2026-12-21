"""
M2 Test Scene: Custom MuJoCo scene with obstacles at known distances.

This scene is used for M2 perception validation:
- Stereo rectification (with textured obstacles)
- Depth accuracy (obstacles at known distances)
- Local occupancy mapping
- EKF validation (with obstacles for visual features)
"""

import mujoco
import numpy as np
import cv2
from typing import Tuple, Optional

# Scene XML with obstacles at known distances
M2_TEST_SCENE_XML = '''
<mujoco model="m2_test_scene">
  <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.005" gravity="0 0 -9.81" iterations="50" solver="Newton"/>
  
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.8 0.8 0.8" rgb2="0.6 0.6 0.6"/>
    <material name="floor_mat" texture="grid" texrepeat="10 10" reflectance="0.1"/>
    <texture name="robot_body" type="2d" builtin="flat" width="64" height="64" rgb1="0.3 0.5 0.8"/>
    <material name="body_mat" texture="robot_body" rgba="0.3 0.5 0.8 1"/>
    <material name="wheel_mat" rgba="0.1 0.1 0.1 1"/>
    <texture name="obs_tex" type="2d" builtin="checker" width="64" height="64" rgb1="0.6 0.3 0.3" rgb2="0.8 0.4 0.4"/>
    <material name="obs_mat" texture="obs_tex" texrepeat="4 4" rgba="0.6 0.3 0.3 1"/>
    <texture name="wall_tex" type="2d" builtin="checker" width="64" height="64" rgb1="0.5 0.5 0.5" rgb2="0.3 0.3 0.3"/>
    <material name="wall_mat" texture="wall_tex" texrepeat="4 4" rgba="0.5 0.5 0.5 1"/>
  </asset>
  
  <default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="1"/>
    </default>
    <default class="collision">
      <geom contype="1" conaffinity="1" group="2" solimp="0.9 0.95 0.001" solref="0.01 1" friction="0.8 0.1 0.01"/>
    </default>
    <default class="wheel">
      <geom type="cylinder" size="0.05 0.02" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0" group="1" material="wheel_mat"/>
      <joint type="hinge" axis="0 1 0" damping="0.5" frictionloss="0.01" armature="0.1"/>
    </default>
    <default class="wheel_collision">
      <geom type="sphere" size="0.05" rgba="0.2 0.2 0.2 1" contype="1" conaffinity="1" group="2" solimp="0.9 0.95 0.001" solref="0.01 1" friction="1.0 0.1 0.01" mass="0.2"/>
    </default>
  </default>
  
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.05" material="floor_mat" condim="3" friction="0.8 0.1 0.01"/>
    <light name="ambient" mode="fixed" pos="0 0 5" dir="0 0 -1" diffuse="0.6 0.6 0.6" specular="0.2 0.2 0.2" ambient="0.3 0.3 0.3" castshadow="false"/>
    <light name="sun" mode="fixed" pos="5 5 10" dir="-1 -1 -1" diffuse="0.8 0.8 0.8" specular="0.4 0.4 0.4" castshadow="true"/>
    <light name="fill_light" mode="fixed" pos="0 0 3" dir="0 0 -1" diffuse="0.4 0.4 0.4" specular="0.1 0.1 0.1" ambient="0.2 0.2 0.2" castshadow="false"/>
    
    <!-- Obstacles at known distances from robot (robot at x=0) -->
    <!-- Box at 1m in front -->
    <body name="obstacle_1" pos="1 0 0.25">
      <geom class="collision" type="box" size="0.4 0.4 0.5" material="obs_mat" mass="2.0"/>
    </body>
    
    <!-- Box at 2m in front -->
    <body name="obstacle_2" pos="2 0 0.25">
      <geom class="collision" type="box" size="0.5 0.5 0.5" material="obs_mat" mass="2.0"/>
    </body>
    
    <!-- Cylinder at 3m, offset right -->
    <body name="obstacle_3" pos="3 1 0.25">
      <geom class="collision" type="cylinder" size="0.25 0.5" material="obs_mat" mass="1.0"/>
    </body>
    
    <!-- Box at 4m, offset left -->
    <body name="obstacle_4" pos="4 -1 0.4">
      <geom class="collision" type="box" size="0.4 0.4 0.8" material="obs_mat" mass="2.0"/>
    </body>
    
    <!-- Wall at 5m (arena boundary) -->
    <body name="wall_east" pos="5 0 0.5">
      <geom class="collision" type="box" size="0.05 5 0.5" material="wall_mat" mass="100.0"/>
    </body>
    
    <body name="ugv" pos="0 0 0.05">
      <joint name="root" type="free" limited="false" damping="0.01" armature="0.01"/>
      <geom name="chassis" class="collision" type="box" size="0.15 0.125 0.05" pos="0 0 0.05" mass="2.0" material="body_mat"/>
      <geom name="chassis_visual" class="visual" type="box" size="0.15 0.125 0.05" pos="0 0 0.05" material="body_mat"/>
      
      <body name="wheel_left" pos="0 -0.125 0.05">
        <joint name="wheel_left_joint" class="wheel" pos="0 0 0"/>
        <geom name="wheel_left_visual" class="wheel" pos="0 0 0" material="wheel_mat"/>
        <geom name="wheel_left_collision" class="wheel_collision" pos="0 0 -0.05"/>
      </body>
      
      <body name="wheel_right" pos="0 0.125 0.05">
        <joint name="wheel_right_joint" class="wheel" pos="0 0 0"/>
        <geom name="wheel_right_visual" class="wheel" pos="0 0 0" material="wheel_mat"/>
        <geom name="wheel_right_collision" class="wheel_collision" pos="0 0 -0.05"/>
      </body>
      
      <body name="caster_wheel" pos="-0.15 0 0.05">
        <joint name="caster_wheel_joint" type="ball" damping="0.1" frictionloss="0.01" armature="0.01"/>
        <geom name="caster_wheel_geom" class="collision" type="cylinder" size="0.03 0.015" pos="0 0 0" rgba="0.4 0.4 0.4 1" friction="0.5 0.1 0.01" solimp="0.9 0.95 0.001" solref="0.01 1"/>
      </body>
      
      <body name="camera_left" pos="0.17 -0.05 0.08">
        <camera name="cam_left" mode="fixed" fovy="67.5" pos="0 0 0" xyaxes="0 -1 0 0 0 -1" resolution="320 240"/>
      </body>
      <body name="camera_right" pos="0.17 0.05 0.08">
        <camera name="cam_right" mode="fixed" fovy="67.5" pos="0 0 0" xyaxes="0 -1 0 0 0 -1" resolution="320 240"/>
      </body>
      
      <!-- IMU site for sensors -->
      <site name="imu_site" pos="0 0 0.10" size="0.01" rgba="1 0 0 1" group="3"/>
    </body>
  </worldbody>
  
  <actuator>
    <velocity name="left_wheel_vel" joint="wheel_left_joint" kv="10" ctrlrange="-10 10" gear="1"/>
    <velocity name="right_wheel_vel" joint="wheel_right_joint" kv="10" ctrlrange="-10 10" gear="1"/>
  </actuator>
  
  <sensor>
    <accelerometer name="accelerometer" site="imu_site" noise="0.01"/>
    <gyro name="gyro" site="imu_site" noise="0.001"/>
    <jointpos name="wheel_left_pos" joint="wheel_left_joint" noise="0.001"/>
    <jointpos name="wheel_right_pos" joint="wheel_right_joint" noise="0.001"/>
    <jointvel name="wheel_left_vel" joint="wheel_left_joint" noise="0.01"/>
    <jointvel name="wheel_right_vel" joint="wheel_right_joint" noise="0.01"/>
    <framepos name="root_pos" objtype="body" objname="ugv" noise="0"/>
    <framequat name="root_quat" objtype="body" objname="ugv" noise="0"/>
    <framelinvel name="root_linvel" objtype="body" objname="ugv" noise="0"/>
    <frameangvel name="root_angvel" objtype="body" objname="ugv" noise="0"/>
  </sensor>
</mujoco>
'''

# Known obstacle positions (robot at origin, facing +X)
OBSTACLE_GT = {
    'obstacle_1': {'pos': np.array([1.0, 0.0, 0.25]), 'size': np.array([0.4, 0.4, 0.5]), 'type': 'box', 'distance': 1.0},
    'obstacle_2': {'pos': np.array([2.0, 0.0, 0.25]), 'size': np.array([0.5, 0.5, 0.5]), 'type': 'box', 'distance': 2.0},
    'obstacle_3': {'pos': np.array([3.0, 1.0, 0.25]), 'size': np.array([0.25, 0.5]), 'type': 'cylinder', 'distance': np.sqrt(3**2 + 1**2)},
    'obstacle_4': {'pos': np.array([4.0, -1.0, 0.4]), 'size': np.array([0.4, 0.4, 0.8]), 'type': 'box', 'distance': np.sqrt(4**2 + 1**2)},
    'wall_east': {'pos': np.array([5.0, 0.0, 0.5]), 'size': np.array([0.05, 5.0, 0.5]), 'type': 'box', 'distance': 5.0},
}

def create_m2_test_scene() -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """Create M2 test scene with obstacles at known distances."""
    model = mujoco.MjModel.from_xml_string(M2_TEST_SCENE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def render_stereo(model: mujoco.MjModel, data: mujoco.MjData) -> Tuple[np.ndarray, np.ndarray]:
    """Render stereo camera pair."""
    renderer = mujoco.Renderer(model, height=240, width=320)
    renderer.update_scene(data, camera='cam_left')
    left = renderer.render()
    renderer.update_scene(data, camera='cam_right')
    right = renderer.render()
    return left, right


def get_obstacle_gt_positions() -> dict:
    """Get ground truth obstacle positions in robot frame."""
    return OBSTACLE_GT.copy()


if __name__ == "__main__":
    # Test scene creation
    model, data = create_m2_test_scene()
    print(f"Scene created: nbody={model.nbody}, ngeom={model.ngeom}")
    print(f"Bodies: {[model.body(i).name for i in range(model.nbody)]}")
    
    # Test camera rendering
    left, right = render_stereo(model, data)
    print(f"Left: {left.shape}, mean={np.mean(left):.1f}")
    print(f"Right: {right.shape}, mean={np.mean(right):.1f}")
    
    cv2.imwrite('/tmp/m2_left.png', cv2.cvtColor(left, cv2.COLOR_RGB2BGR))
    cv2.imwrite('/tmp/m2_right.png', cv2.cvtColor(right, cv2.COLOR_RGB2BGR))
    print("Images saved")