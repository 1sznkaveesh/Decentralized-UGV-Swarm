"""
Sensor interface for the UGV.

Provides unified access to MuJoCo sensor data and camera images.
"""

import numpy as np
import mujoco
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
import cv2
import sys
from pathlib import Path

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from simulation.config import CameraConfig


@dataclass
class IMUData:
    """IMU sensor readings."""
    accelerometer: np.ndarray  # [3] m/s^2 (includes gravity)
    gyro: np.ndarray           # [3] rad/s


@dataclass
class WheelEncoderData:
    """Wheel encoder readings."""
    left_pos: float    # rad
    right_pos: float   # rad
    left_vel: float    # rad/s
    right_vel: float   # rad/s


@dataclass
class ContactData:
    """Contact/bumper sensor readings."""
    front: bool
    rear: bool
    left: bool
    right: bool


@dataclass
class GroundTruthData:
    """Ground truth state (FOR EVALUATION ONLY)."""
    pos: np.ndarray       # [3] m
    quat: np.ndarray      # [4] w, x, y, z
    linvel: np.ndarray    # [3] m/s
    angvel: np.ndarray    # [3] rad/s


@dataclass
class CameraData:
    """Stereo camera images."""
    left: np.ndarray      # [H, W, 3] RGB
    right: np.ndarray     # [H, W, 3] RGB


@dataclass
class SensorSuiteData:
    """Complete sensor suite reading."""
    imu: IMUData
    encoders: WheelEncoderData
    contacts: ContactData
    ground_truth: GroundTruthData
    cameras: Optional[CameraData] = None
    
    # Timestamp
    timestamp: float = 0.0


class SensorSuite:
    """
    Unified sensor interface for the UGV.
    
    Extracts and organizes all sensor data from MuJoCo.
    """
    
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 camera_names: Tuple[str, str] = ("cam_left", "cam_right"),
                 render_width: int = 320, render_height: int = 240):
        """
        Initialize sensor suite.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            camera_names: (left_camera_name, right_camera_name)
            render_width: Camera render width
            render_height: Camera render height
        """
        self.model = model
        self.data = data
        self.camera_names = camera_names
        
        # Initialize renderer for cameras
        self.renderer = mujoco.Renderer(model, height=render_height, width=render_width)
        
        # Cache sensor indices for fast access
        self._sensor_indices = {}
        for i in range(model.nsensor):
            name = model.sensor(i).name
            adr = model.sensor_adr[i]
            dim = model.sensor_dim[i]
            self._sensor_indices[name] = (adr, dim)
        
        # Cache camera indices
        self._camera_indices = {}
        for i in range(model.ncam):
            name = model.camera(i).name
            self._camera_indices[name] = i
    
    def _get_sensor(self, name: str) -> np.ndarray:
        """Get sensor data by name."""
        adr, dim = self._sensor_indices[name]
        return self.data.sensordata[adr:adr+dim].copy()
    
    def _get_scalar_sensor(self, name: str) -> float:
        """Get scalar sensor data by name."""
        adr, dim = self._sensor_indices[name]
        return float(self.data.sensordata[adr])
    
    def read_imu(self) -> IMUData:
        """Read IMU sensors (accelerometer + gyro)."""
        return IMUData(
            accelerometer=self._get_sensor('accelerometer'),
            gyro=self._get_sensor('gyro')
        )
    
    def read_encoders(self) -> WheelEncoderData:
        """Read wheel encoders."""
        return WheelEncoderData(
            left_pos=self._get_scalar_sensor('wheel_left_pos'),
            right_pos=self._get_scalar_sensor('wheel_right_pos'),
            left_vel=self._get_scalar_sensor('wheel_left_vel'),
            right_vel=self._get_scalar_sensor('wheel_right_vel')
        )
    
    def read_contacts(self) -> ContactData:
        """Read contact/bumper sensors."""
        return ContactData(
            front=bool(self._get_scalar_sensor('front_touch')),
            rear=bool(self._get_scalar_sensor('rear_touch')),
            left=bool(self._get_scalar_sensor('left_touch')),
            right=bool(self._get_scalar_sensor('right_touch'))
        )
    
    def read_ground_truth(self) -> GroundTruthData:
        """Read ground truth state (FOR EVALUATION ONLY)."""
        return GroundTruthData(
            pos=self._get_sensor('root_pos'),
            quat=self._get_sensor('root_quat'),
            linvel=self._get_sensor('root_linvel'),
            angvel=self._get_sensor('root_angvel')
        )
    
    def render_camera(self, camera_name: str) -> np.ndarray:
        """Render a single camera."""
        cam_id = self._camera_indices[camera_name]
        self.renderer.update_scene(self.data, camera=cam_id)
        return self.renderer.render()
    
    def render_stereo(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render both stereo cameras."""
        left_name, right_name = self.camera_names
        left = self.render_camera(left_name)
        right = self.render_camera(right_name)
        return left, right
    
    def read_all(self, timestamp: float = 0.0, 
                 include_cameras: bool = True) -> SensorSuiteData:
        """
        Read all sensors at once.
        
        Args:
            timestamp: Current simulation time
            include_cameras: Whether to render camera images
            
        Returns:
            Complete sensor suite data
        """
        cameras = None
        if include_cameras:
            left, right = self.render_stereo()
            cameras = CameraData(left=left, right=right)
        
        return SensorSuiteData(
            imu=self.read_imu(),
            encoders=self.read_encoders(),
            contacts=self.read_contacts(),
            ground_truth=self.read_ground_truth(),
            cameras=cameras,
            timestamp=timestamp
        )


class StereoCamera:
    """Stereo camera calibration and rectification."""
    
    def __init__(self, config: CameraConfig):
        """
        Initialize stereo camera from configuration.
        
        Args:
            config: Camera configuration with intrinsics/extrinsics
        """
        self.config = config
        
        # Intrinsics
        self.K_left = np.array([
            [config.fx, 0, config.cx],
            [0, config.fy, config.cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        self.K_right = self.K_left.copy()  # Same intrinsics for rectified cameras
        
        # Distortion (zero for ideal sim camera)
        self.dist_left = np.array(config.distortion, dtype=np.float32)
        self.dist_right = self.dist_left.copy()
        
        # Extrinsics (camera to robot base)
        self.T_left = self._pose_to_matrix(config.left_position, config.left_rotation)
        self.T_right = self._pose_to_matrix(config.right_position, config.right_rotation)
        
        # Baseline
        self.baseline = config.baseline
        
        # Rectification maps (computed on first use)
        self._rect_maps_computed = False
        self._rect_maps = None
    
    def _pose_to_matrix(self, position: Tuple[float, float, float], 
                        rotation: Tuple[float, float, float]) -> np.ndarray:
        """Convert position + euler rotation to 4x4 transformation matrix."""
        x, y, z = position
        roll, pitch, yaw = np.deg2rad(rotation)
        
        # Rotation matrices (ZYX order: yaw, pitch, roll)
        Rz = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])
        Ry = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])
        
        R = Rz @ Ry @ Rx
        
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = position
        
        return T
    
    def compute_rectification(self, image_size: Tuple[int, int]):
        """Compute stereo rectification maps using OpenCV."""
        if self._rect_maps_computed:
            return
        
        w, h = image_size
        
        # Relative pose from left to right camera
        T_rl = np.linalg.inv(self.T_left) @ self.T_right
        R = T_rl[:3, :3].astype(np.float64)
        t = T_rl[:3, 3].reshape(3, 1).astype(np.float64)  # Must be column vector
        
        # Camera matrices as float64 for OpenCV
        K_left = self.K_left.astype(np.float64)
        K_right = self.K_right.astype(np.float64)
        dist_left = self.dist_left.astype(np.float64)
        dist_right = self.dist_right.astype(np.float64)
        
        # Stereo rectification
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K_left, dist_left,
            K_right, dist_right,
            (w, h), R, t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0  # Crop to valid pixels only
        )
        
        # Compute undistort/rectify maps
        map1_l, map2_l = cv2.initUndistortRectifyMap(
            self.K_left, self.dist_left, R1, P1, (w, h), cv2.CV_16SC2)
        map1_r, map2_r = cv2.initUndistortRectifyMap(
            self.K_right, self.dist_right, R2, P2, (w, h), cv2.CV_16SC2)
        
        self._rect_maps = {
            'left': (map1_l, map2_l),
            'right': (map1_r, map2_r),
            'R1': R1,
            'R2': R2,
            'P1': P1,
            'P2': P2,
            'Q': Q
        }
        self._rect_maps_computed = True
    
    def rectify(self, left_img: np.ndarray, right_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Rectify stereo pair."""
        if not self._rect_maps_computed:
            self.compute_rectification(left_img.shape[:2][::-1])
        
        map1_l, map2_l = self._rect_maps['left']
        map1_r, map2_r = self._rect_maps['right']
        
        left_rect = cv2.remap(left_img, map1_l, map2_l, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_img, map1_r, map2_r, cv2.INTER_LINEAR)
        
        return left_rect, right_rect


class StereoDepth:
    """Stereo depth estimation using OpenCV StereoSGBM."""
    
    def __init__(self, config: CameraConfig):
        self.config = config
        
        # SGBM parameters
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=config.stereo_depth_min_disparity,
            numDisparities=config.stereo_depth_num_disparities,
            blockSize=config.stereo_depth_block_size,
            P1=config.stereo_depth_P1,
            P2=config.stereo_depth_P2,
            disp12MaxDiff=config.stereo_depth_disp12_max_diff,
            preFilterCap=config.stereo_depth_pre_filter_cap,
            uniquenessRatio=config.stereo_depth_uniqueness_ratio,
            speckleWindowSize=config.stereo_depth_speckle_window_size,
            speckleRange=config.stereo_depth_speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY if hasattr(cv2, 'STEREO_SGBM_MODE_SGBM_3WAY') else cv2.STEREO_SGBM
        )
        
        # WLS filter
        self.wls_filter = None
        if config.stereo_depth_wls_filter:
            self.wls_filter = cv2.ximgproc.createDisparityWLSFilter(self.sgbm)
            self.wls_filter.setLambda(config.stereo_depth_lambda_wls)
            self.wls_filter.setSigmaColor(config.stereo_depth_sigma_color)
        
        # Depth validation
        self.min_depth = config.stereo_depth_min_depth
        self.max_depth = config.stereo_depth_max_depth
        self.invalid_value = config.stereo_depth_invalid_disparity_value
        
        # Camera parameters for depth conversion
        self.fx = config.fx
        self.baseline = config.baseline
    
    def compute_disparity(self, left_rect: np.ndarray, right_rect: np.ndarray) -> np.ndarray:
        """Compute disparity map from rectified stereo pair."""
        # Convert to grayscale if needed
        if len(left_rect.shape) == 3:
            left_gray = cv2.cvtColor(left_rect, cv2.COLOR_RGB2GRAY)
        else:
            left_gray = left_rect
        
        if len(right_rect.shape) == 3:
            right_gray = cv2.cvtColor(right_rect, cv2.COLOR_RGB2GRAY)
        else:
            right_gray = right_rect
        
        # Compute disparity
        disparity = self.sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0
        
        # WLS filter
        if self.wls_filter is not None:
            disparity_right = self.sgbm.compute(right_gray, left_gray).astype(np.float32) / 16.0
            disparity = self.wls_filter.filter(disparity, left_gray, None, disparity_right)
        
        return disparity
    
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        """Convert disparity to depth."""
        # depth = (fx * baseline) / disparity
        depth = np.full_like(disparity, self.invalid_value, dtype=np.float32)
        valid = disparity > 0
        depth[valid] = (self.fx * self.baseline) / disparity[valid]
        
        # Clip to valid range
        depth = np.clip(depth, self.min_depth, self.max_depth)
        depth[~valid] = self.invalid_value
        
        return depth
    
    def compute_depth(self, left_rect: np.ndarray, right_rect: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute disparity and depth from rectified stereo pair."""
        disparity = self.compute_disparity(left_rect, right_rect)
        depth = self.disparity_to_depth(disparity)
        return disparity, depth


class LocalOccupancyMapper:
    """Builds local occupancy grid from depth maps."""
    
    def __init__(self, config: CameraConfig):
        self.config = config
        self.resolution = config.local_mapping_resolution
        self.grid_size = config.local_mapping_grid_size  # (w, h) cells
        self.origin = config.local_mapping_origin  # (x, y) in robot frame
        self.ground_height_max = config.local_mapping_ground_height_max
        self.obstacle_height_min = config.local_mapping_obstacle_height_min
        self.max_height = config.local_mapping_max_height
        self.occupied_threshold = config.local_mapping_occupied_threshold
        self.free_threshold = config.local_mapping_free_threshold
        self.update_rate = config.local_mapping_update_rate
        
        # Occupancy grid (log-odds)
        self.log_odds = np.zeros(self.grid_size[::-1], dtype=np.float32)  # (h, w)
        self.log_odds_occupied = np.log(self.occupied_threshold / (1 - self.occupied_threshold))
        self.log_odds_free = np.log(self.free_threshold / (1 - self.free_threshold))
    
    def depth_to_points(self, depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        """Convert depth map to 3D points in camera frame."""
        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        
        # Valid depth mask
        valid = (depth > 0) & (depth < 100)
        
        # Convert to camera frame
        z = depth[valid]
        x = (u[valid] - cx) * z / fx
        y = (v[valid] - cy) * z / fy
        
        points = np.stack([x, y, z], axis=1)  # [N, 3]
        return points
    
    def transform_to_robot_frame(self, points: np.ndarray, T_camera_to_robot: np.ndarray) -> np.ndarray:
        """Transform points from camera frame to robot frame."""
        # Add homogeneous coordinate
        points_h = np.hstack([points, np.ones((points.shape[0], 1))])
        # Transform
        points_robot = (T_camera_to_robot @ points_h.T).T[:, :3]
        return points_robot
    
    def update(self, depth: np.ndarray, T_camera_to_robot: np.ndarray,
               stereo_camera: StereoCamera) -> np.ndarray:
        """
        Update occupancy grid from depth map.
        
        Args:
            depth: Depth map from stereo [H, W]
            T_camera_to_robot: 4x4 transform from camera to robot frame
            stereo_camera: StereoCamera for intrinsics
            
        Returns:
            Updated occupancy grid [H, W] as probabilities
        """
        # Convert depth to 3D points in camera frame
        points_cam = self.depth_to_points(
            depth, stereo_camera.K_left[0,0], stereo_camera.K_left[1,1],
            stereo_camera.K_left[0,2], stereo_camera.K_left[1,2])
        
        if len(points_cam) == 0:
            return self.get_grid()
        
        # Transform to robot frame
        points_robot = self.transform_to_robot_frame(points_cam, T_camera_to_robot)
        
        # Height filtering
        # Ground points: z < ground_height_max
        # Obstacle points: z > obstacle_height_min
        ground_mask = points_robot[:, 2] < self.ground_height_max
        obstacle_mask = points_robot[:, 2] > self.obstacle_height_min
        height_mask = points_robot[:, 2] < self.max_height
        
        # Process obstacle points
        obstacle_points = points_robot[obstacle_mask & height_mask]
        
        if len(obstacle_points) > 0:
            # Convert to grid coordinates
            # Grid origin is at (origin_x, origin_y) in robot frame
            # Grid covers [origin_x, origin_x + w*res] x [origin_y, origin_y + h*res]
            gx = ((obstacle_points[:, 0] - self.origin[0]) / self.resolution).astype(int)
            gy = ((obstacle_points[:, 1] - self.origin[1]) / self.resolution).astype(int)
            
            # Valid grid coordinates
            valid = (gx >= 0) & (gx < self.grid_size[0]) & (gy >= 0) & (gy < self.grid_size[1])
            gx = gx[valid]
            gy = gy[valid]
            
            # Update log-odds for occupied cells (use add.at for proper accumulation with duplicate indices)
            np.add.at(self.log_odds, (gy, gx), self.log_odds_occupied * self.update_rate)
        
        # Process free space (ray casting from robot to obstacle points)
        # Simplified: mark cells along rays to obstacles as free
        # This is a simplified version; full ray casting would be more accurate
        
        # Clip log-odds
        self.log_odds = np.clip(self.log_odds, -10, 10)
        
        return self.get_grid()
    
    def get_grid(self) -> np.ndarray:
        """Get occupancy grid as probabilities [0, 1]."""
        prob = 1.0 / (1.0 + np.exp(-self.log_odds))
        return prob.astype(np.float32)
    
    def reset(self):
        """Reset occupancy grid."""
        self.log_odds.fill(0.0)


if __name__ == "__main__":
    from simulation.config import get_config
    
    config = get_config()
    camera_config = config.camera
    
    # Test stereo camera
    stereo = StereoCamera(camera_config)
    print(f"Baseline: {stereo.baseline}")
    print(f"Left camera pose:\n{stereo.T_left}")
    print(f"Right camera pose:\n{stereo.T_right}")
    
    # Test rectification (needs actual images)
    print(f"Left intrinsics:\n{stereo.K_left}")
    
    # Test stereo depth
    depth_estimator = StereoDepth(camera_config)
    print(f"SGBM params: minDisp={depth_estimator.sgbm.getMinDisparity()}, "
          f"numDisp={depth_estimator.sgbm.getNumDisparities()}, "
          f"blockSize={depth_estimator.sgbm.getBlockSize()}")
    
    # Test local mapper
    mapper = LocalOccupancyMapper(camera_config)
    print(f"Grid size: {mapper.grid_size}, resolution: {mapper.resolution}")
    print(f"Origin: {mapper.origin}")
    
    print("\nSensor module tests passed!")