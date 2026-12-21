"""
Simple depth validation scene: large textured plane at known distance.
"""

import mujoco
import numpy as np
import cv2
import sys
sys.path.insert(0, '.')

DEPTH_VAL_SCENE_XML = '''
<mujoco model="depth_val">
  <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.005" gravity="0 0 -9.81" iterations="50" solver="Newton"/>
  
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.8 0.8 0.8" rgb2="0.6 0.6 0.6"/>
    <material name="floor_mat" texture="grid" texrepeat="10 10" reflectance="0.1"/>
    <texture name="wall_tex" type="2d" builtin="checker" width="512" height="512" rgb1="0.5 0.5 0.5" rgb2="0.3 0.3 0.3"/>
    <material name="wall_mat" texture="wall_tex" texrepeat="20 20" rgba="0.5 0.5 0.5 1"/>
    <texture name="robot_body" type="2d" builtin="flat" width="64" height="64" rgb1="0.3 0.5 0.8"/>
    <material name="body_mat" texture="robot_body" rgba="0.3 0.5 0.8 1"/>
    <material name="wheel_mat" rgba="0.1 0.1 0.1 1"/>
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
    
    <!-- Large textured wall at 2m distance -->
    <body name="wall_2m" pos="2 0 1">
      <geom class="collision" type="box" size="5 5 0.05" material="wall_mat" mass="0"/>
    </body>
    
    <!-- Large textured wall at 4m distance -->
    <body name="wall_4m" pos="4 0 1">
      <geom class="collision" type="box" size="5 5 0.05" material="wall_mat" mass="0"/>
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

def create_depth_val_scene():
    model = mujoco.MjModel.from_xml_string(DEPTH_VAL_SCENE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def render_stereo(model, data):
    renderer = mujoco.Renderer(model, height=240, width=320)
    renderer.update_scene(data, camera='cam_left')
    left = renderer.render()
    renderer.update_scene(data, camera='cam_right')
    right = renderer.render()
    return left, right


if __name__ == "__main__":
    model, data = create_depth_val_scene()
    
    # Render
    renderer = mujoco.Renderer(model, height=240, width=320)
    renderer.update_scene(data, camera='cam_left')
    left = renderer.render()
    renderer.update_scene(data, camera='cam_right')
    right = renderer.render()
    
    print(f"Left: {left.shape}, mean={np.mean(left):.1f}")
    print(f"Right: {right.shape}, mean={np.mean(right):.1f}")
    
    cv2.imwrite('/tmp/dv_left.png', cv2.cvtColor(left, cv2.COLOR_RGB2BGR))
    cv2.imwrite('/tmp/dv_right.png', cv2.cvtColor(right, cv2.COLOR_RGB2BGR))
    print("Images saved")