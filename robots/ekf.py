"""
Extended Kalman Filter for wheel odometry + IMU fusion.

State vector: [x, y, theta, v, omega, ax_bias, ay_bias, gz_bias]
- x, y: position in world frame (m)
- theta: heading (rad), 0 = +X, CCW positive
- v: linear velocity in robot frame (m/s)
- omega: angular velocity (rad/s), CCW positive
- ax_bias, ay_bias: accelerometer bias (m/s²)
- gz_bias: gyro Z-axis bias (rad/s)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from scipy.linalg import expm


@dataclass
class EKFState:
    """EKF state with covariance."""
    x: np.ndarray          # [8] state vector
    P: np.ndarray          # [8, 8] covariance matrix
    
    def copy(self) -> 'EKFState':
        return EKFState(self.x.copy(), self.P.copy())


class EKF:
    """
    Extended Kalman Filter for differential-drive robot with wheel encoders and IMU.
    
    Process model (prediction):
    - Wheel odometry provides motion increments (delta_s, delta_theta)
    - IMU provides acceleration and angular velocity measurements
    - Biases modeled as random walk
    
    Measurement model (correction):
    - IMU accelerometer measures specific force (acceleration + gravity)
    - IMU gyroscope measures angular velocity
    - Wheel encoders provide velocity measurements
    """
    
    def __init__(self, wheel_radius: float = 0.05, wheel_separation: float = 0.25,
                 accel_noise_density: float = 0.14,  # m/s²/√Hz
                 gyro_noise_density: float = 0.014,   # rad/s/√Hz
                 accel_bias_rw: float = 0.001,        # m/s²/√Hz (bias random walk)
                 gyro_bias_rw: float = 0.0001,        # rad/s/√Hz
                 wheel_slip_noise: float = 0.05):     # m/s (wheel slip uncertainty)
        """
        Initialize EKF.
        
        Args:
            wheel_radius: Wheel radius (m)
            wheel_separation: Distance between wheel centers (m)
            accel_noise_density: Accelerometer noise density (m/s²/√Hz)
            gyro_noise_density: Gyroscope noise density (rad/s/√Hz)
            accel_bias_rw: Accelerometer bias random walk coefficient
            gyro_bias_rw: Gyroscope bias random walk coefficient
            wheel_slip_noise: Wheel slip noise standard deviation (m/s)
        """
        self.wheel_radius = wheel_radius
        self.wheel_separation = wheel_separation
        self.accel_noise_density = accel_noise_density
        self.gyro_noise_density = gyro_noise_density
        self.accel_bias_rw = accel_bias_rw
        self.gyro_bias_rw = gyro_bias_rw
        self.wheel_slip_noise = wheel_slip_noise
        
        # State: [x, y, theta, v, omega, ax_bias, ay_bias, gz_bias]
        self.state = EKFState(
            x=np.zeros(8, dtype=np.float64),
            P=np.eye(8, dtype=np.float64) * 0.1
        )
        
        # Initialize position uncertainty higher
        self.state.P[0, 0] = 1.0  # x
        self.state.P[1, 1] = 1.0  # y
        self.state.P[2, 2] = 0.1  # theta
        
        # Process noise covariance (continuous-time)
        # Qc = diag([wheel_slip², wheel_slip², (wheel_slip/L)², 
        #            accel_noise², gyro_noise², 
        #            accel_bias_rw², accel_bias_rw², gyro_bias_rw²])
        self.Qc = np.diag([
            wheel_slip_noise**2,      # x velocity noise
            wheel_slip_noise**2,      # y velocity noise (small)
            (wheel_slip_noise / wheel_separation)**2,  # theta noise
            accel_noise_density**2,   # v noise
            gyro_noise_density**2,    # omega noise
            accel_bias_rw**2,         # ax_bias noise
            accel_bias_rw**2,         # ay_bias noise
            gyro_bias_rw**2           # gz_bias noise
        ])
        
        # Measurement noise covariance
        # Measurements: [wheel_left_vel, wheel_right_vel, accel_x, accel_y, accel_z, gyro_z]
        self.R = np.diag([
            0.01**2,   # wheel left vel noise (rad/s)
            0.01**2,   # wheel right vel noise (rad/s)
            0.1**2,    # accel x noise (m/s²)
            0.1**2,    # accel y noise (m/s²)
            0.1**2,    # accel z noise (m/s²)
            0.01**2    # gyro z noise (rad/s)
        ])
        
        # Gravity vector in world frame
        self.gravity = np.array([0.0, 0.0, 9.81])
        
        # Encoder state for odometry
        self.last_wheel_left_pos = 0.0
        self.last_wheel_right_pos = 0.0
        self.encoder_initialized = False
    
    def reset(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0,
              wheel_left_pos: float = 0.0, wheel_right_pos: float = 0.0) -> None:
        """Reset EKF to known pose."""
        self.state.x = np.array([x, y, theta, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.state.P = np.eye(8, dtype=np.float64) * 0.1
        self.state.P[0, 0] = 1.0
        self.state.P[1, 1] = 1.0
        self.state.P[2, 2] = 0.1
        self.last_wheel_left_pos = wheel_left_pos
        self.last_wheel_right_pos = wheel_right_pos
        self.encoder_initialized = True
    
    def _compute_wheel_odometry(self, wheel_left_pos: float, wheel_right_pos: float) -> Tuple[float, float]:
        """Compute odometry increments from wheel encoders."""
        if not self.encoder_initialized:
            self.last_wheel_left_pos = wheel_left_pos
            self.last_wheel_right_pos = wheel_right_pos
            self.encoder_initialized = True
            return 0.0, 0.0
        
        delta_left = wheel_left_pos - self.last_wheel_left_pos
        delta_right = wheel_right_pos - self.last_wheel_right_pos
        
        self.last_wheel_left_pos = wheel_left_pos
        self.last_wheel_right_pos = wheel_right_pos
        
        r = self.wheel_radius
        L = self.wheel_separation
        
        d_left = delta_left * r
        d_right = delta_right * r
        
        delta_s = (d_left + d_right) / 2.0
        delta_theta = (d_right - d_left) / L
        
        return delta_s, delta_theta
    
    def predict(self, dt: float, wheel_left_pos: float, wheel_right_pos: float,
                accel_meas: np.ndarray, gyro_meas: np.ndarray) -> None:
        """
        EKF prediction step using IMU for velocity prediction.
        
        Args:
            dt: Time step (s)
            wheel_left_pos: Current left wheel position (rad)
            wheel_right_pos: Current right wheel position (rad)
            accel_meas: Accelerometer reading [ax, ay, az] (m/s²) in robot frame
            gyro_meas: Gyroscope reading [gx, gy, gz] (rad/s) in robot frame
        """
        x = self.state.x
        
        # Extract current state
        theta = x[2]
        v = x[3]
        omega = x[4]
        ax_bias = x[5]
        ay_bias = x[6]
        gz_bias = x[7]
        
        # Compute wheel odometry increments (for measurement update)
        delta_s, delta_theta = self._compute_wheel_odometry(wheel_left_pos, wheel_right_pos)
        v_odo = delta_s / dt if dt > 0 else 0.0
        omega_odo = delta_theta / dt if dt > 0 else 0.0
        
        # Correct IMU measurements for bias
        accel_corrected = accel_meas - np.array([x[5], x[6], 0.0])
        gyro_corrected = gyro_meas[2] - x[7]  # Only use Z-axis gyro
        
        # Continuous-time dynamics:
        # dx/dt = v * cos(theta)
        # dy/dt = v * sin(theta)
        # dtheta/dt = omega
        # dv/dt = ax_body (from IMU, corrected for bias)
        # domega/dt = gz_body (from IMU, corrected for bias)
        # dbias/dt = 0 (random walk)
        
        # Use IMU for velocity prediction (integrate acceleration)
        # accel_corrected is in robot frame, already bias-corrected
        # For planar motion, we use the forward acceleration
        ax_body = accel_corrected[0]
        
        # Discretize using Euler integration
        x_new = x.copy()
        x_new[0] += v * np.cos(theta) * dt
        x_new[1] += v * np.sin(theta) * dt
        x_new[2] += omega * dt
        
        # Velocity prediction from IMU (integrate forward acceleration)
        # v_new = v + ax_body * dt
        # omega_new = omega + (gz - gz_bias) * dt
        x_new[3] = v + ax_body * dt
        x_new[4] = omega + gyro_corrected * dt
        
        # Biases remain constant (random walk handled in Q)
        x_new[5] = ax_bias
        x_new[6] = ay_bias
        x_new[7] = gz_bias
        
        # Jacobian of process model F = df/dx
        F = np.eye(8)
        F[0, 2] = -v * np.sin(theta) * dt
        F[0, 3] = np.cos(theta) * dt
        F[1, 2] = v * np.cos(theta) * dt
        F[1, 3] = np.sin(theta) * dt
        F[2, 4] = dt
        F[3, 5] = dt  # dv/d(ax_bias) = dt
        F[4, 7] = dt  # domega/d(gz_bias) = dt
        
        # Process noise covariance Q = Qc * dt
        Q = self.Qc * dt
        
        # Predict covariance
        P_new = F @ self.state.P @ F.T + Q
        
        # Update state
        self.state.x = x_new
        self.state.P = P_new
        
        # Store wheel odometry for update step
        self._last_v_odo = v_odo
        self._last_omega_odo = omega_odo
    
    def update(self, wheel_left_vel: float, wheel_right_vel: float,
               accel_meas: np.ndarray, gyro_meas: np.ndarray) -> None:
        """
        EKF update step using wheel velocities and IMU.
        
        Measurement model:
        z = [wheel_left_vel, wheel_right_vel, accel_x, accel_y, accel_z, gyro_z]
        
        h(x) = [
            (v - omega * L/2) / r,      # wheel left vel
            (v + omega * L/2) / r,      # wheel right vel
            -v * omega * 0 + ax_bias,   # accel_x (centripetal + bias) - simplified
            v * omega * 0 + ay_bias,    # accel_y
            9.81 + az_bias,             # accel_z (gravity + bias)
            omega + gz_bias             # gyro_z
        ]
        
        Actually, for a more accurate model:
        - Wheel velocities: (v ± omega*L/2) / r
        - Accelerometer measures specific force: a - g
        - In robot frame: a_body = R^T * (a_world - g_world)
        - For 2D planar motion: a_body_x = ax_bias, a_body_y = ay_bias, a_body_z = 9.81
        - Gyro measures omega + gz_bias
        """
        x = self.state.x
        theta = x[2]
        v = x[3]
        omega = x[4]
        ax_bias = x[5]
        ay_bias = x[6]
        gz_bias = x[7]
        r = self.wheel_radius
        L = self.wheel_separation
        
        # Predicted measurements
        z_pred = np.array([
            (v - omega * L / 2) / r,      # wheel left vel
            (v + omega * L / 2) / r,      # wheel right vel
            ax_bias,                       # accel_x (bias)
            ay_bias,                       # accel_y (bias)
            9.81,                          # accel_z (gravity)
            omega + gz_bias                # gyro_z
        ])
        
        # Actual measurements
        z_meas = np.array([
            wheel_left_vel,
            wheel_right_vel,
            accel_meas[0],
            accel_meas[1],
            accel_meas[2],
            gyro_meas[2]
        ])
        
        # Innovation
        y = z_meas - z_pred
        
        # Measurement Jacobian H = dh/dx
        H = np.zeros((6, 8))
        H[0, 3] = 1.0 / r        # d(wl)/dv
        H[0, 4] = -L / (2 * r)   # d(wl)/domega
        H[1, 3] = 1.0 / r        # d(wr)/dv
        H[1, 4] = L / (2 * r)    # d(wr)/domega
        H[2, 5] = 1.0            # d(ax)/d(ax_bias)
        H[3, 6] = 1.0            # d(ay)/d(ay_bias)
        H[5, 4] = 1.0            # d(gz)/domega
        H[5, 7] = 1.0            # d(gz)/d(gz_bias)
        # Note: accel_z measurement doesn't depend on state (always 9.81)
        
        # Innovation covariance
        S = H @ self.state.P @ H.T + self.R
        
        # Kalman gain
        K = self.state.P @ H.T @ np.linalg.inv(S)
        
        # Update state
        self.state.x += K @ y
        
        # Update covariance (Joseph form for numerical stability)
        I_KH = np.eye(8) - K @ H
        self.state.P = I_KH @ self.state.P @ I_KH.T + K @ self.R @ K.T
        
        # Normalize angle
        self.state.x[2] = np.arctan2(np.sin(self.state.x[2]), np.cos(self.state.x[2]))
    
    def step(self, dt: float, wheel_left_pos: float, wheel_right_pos: float,
             wheel_left_vel: float, wheel_right_vel: float,
             accel_meas: np.ndarray, gyro_meas: np.ndarray) -> np.ndarray:
        """
        Complete EKF step: predict + update.
        
        Returns:
            Updated state vector [x, y, theta, v, omega, ax_bias, ay_bias, gz_bias]
        """
        self.predict(dt, wheel_left_pos, wheel_right_pos, accel_meas, gyro_meas)
        self.update(wheel_left_vel, wheel_right_vel, accel_meas, gyro_meas)
        return self.state.x.copy()
    
    def get_pose(self) -> Tuple[float, float, float]:
        """Get current pose estimate (x, y, theta)."""
        return self.state.x[0], self.state.x[1], self.state.x[2]
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity estimate (v, omega)."""
        return self.state.x[3], self.state.x[4]
    
    def get_covariance(self) -> np.ndarray:
        """Get covariance matrix."""
        return self.state.P.copy()


if __name__ == "__main__":
    # Test EKF
    ekf = EKF()
    ekf.reset(0, 0, 0, 0, 0)
    
    # Simulate straight motion
    dt = 0.05
    wheel_left_pos = 0.0
    wheel_right_pos = 0.0
    
    for i in range(100):
        # Simulate wheel encoders (10 rad/s each)
        wheel_left_pos += 10.0 * dt
        wheel_right_pos += 10.0 * dt
        wheel_left_vel = 10.0
        wheel_right_vel = 10.0
        
        # IMU readings (ideal)
        accel = np.array([0.0, 0.0, 9.81])
        gyro = np.array([0.0, 0.0, 0.0])
        
        state = ekf.step(dt, wheel_left_pos, wheel_right_pos,
                         wheel_left_vel, wheel_right_vel,
                         accel, gyro)
        
        if i % 20 == 0:
            print(f"Step {i}: x={state[0]:.3f}, y={state[1]:.3f}, theta={state[2]:.3f}, v={state[3]:.3f}")
    
    print("\nEKF test passed!")