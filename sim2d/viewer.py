"""
Pygame-based Interactive Viewer for 2D Multi-Robot Simulation

Provides real-time visualization of:
- Arena with walls and obstacles
- All robots with orientation and ID
- Sensor rays and detections
- Local occupancy grids
- Trajectories
- Robot selection and control
- Scenario controls
"""

import pygame
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass

from .multi_robot import MultiRobotSim2D, RobotData
from .arena import Arena2D, Obstacle2D, ObstacleType
from .robot import Robot2D
from .sensors import SensorReading
from .occupancy import LocalOccupancyGrid2D
from .config import get_config2d, VisualizationConfig2D


@dataclass
class ViewerConfig:
    """Viewer configuration."""
    window_width: int = 1200
    window_height: int = 900
    arena_width: int = 800
    arena_height: int = 800
    sidebar_width: int = 350
    fps: int = 60
    background_color: Tuple[int, int, int] = (240, 240, 240)
    show_sensor_rays: bool = True
    show_occupancy: bool = False
    show_trajectories: bool = True
    show_robot_ids: bool = True
    show_velocity_vectors: bool = True
    occupancy_alpha: int = 180
    robot_colors: List[Tuple[int, int, int]] = None
    
    def __post_init__(self):
        if self.robot_colors is None:
            self.robot_colors = [
                (50, 150, 255),    # Blue
                (255, 100, 100),   # Red
                (100, 255, 100),   # Green
                (255, 200, 50),    # Yellow
                (200, 100, 255),   # Purple
                (50, 255, 255),    # Cyan
                (255, 150, 50),    # Orange
            ]


class Viewer2D:
    """
    Pygame viewer for 2D multi-robot simulation.
    
    Features:
    - Real-time arena rendering
    - Robot visualization with orientation
    - Sensor ray casting display
    - Occupancy grid overlay
    - Trajectory history
    - Interactive keyboard controls
    - Sidebar with robot info
    """
    
    def __init__(self, sim: MultiRobotSim2D, config: ViewerConfig = None):
        self.sim = sim
        self.config = config or ViewerConfig()
        self.vis_config = get_config2d().visualization
        
        # Pygame setup
        pygame.init()
        self.screen = pygame.display.set_mode(
            (self.config.window_width, self.config.window_height)
        )
        pygame.display.set_caption("2D Multi-Robot Swarm Simulation")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 20)
        self.font_small = pygame.font.Font(None, 16)
        self.font_title = pygame.font.Font(None, 28)
        
        # Coordinate transform: world -> screen
        self._setup_coordinate_transform()
        
        # State
        self.running = True
        self.paused = False
        self.selected_robot = 0
        self.show_sensor_rays = self.config.show_sensor_rays
        self.show_occupancy = self.config.show_occupancy
        self.show_trajectories = self.config.show_trajectories
        self.show_velocities = self.config.show_velocity_vectors
        self.simulation_speed = 1.0
        self.step_mode = False
        self.pending_step = False
        
        # Control inputs per robot
        self.robot_commands = {i: {'linear': 0.0, 'angular': 0.0} 
                               for i in range(sim.num_robots)}
        
        # Callback for custom rendering
        self.custom_draw_callback: Optional[Callable] = None
    
    def _setup_coordinate_transform(self):
        """Setup world-to-screen coordinate transformation."""
        # Arena bounds
        bounds = self.sim.arena.get_bounds()
        self.world_min_x, self.world_max_x = bounds[0], bounds[1]
        self.world_min_y, self.world_max_y = bounds[2], bounds[3]
        
        # Screen arena area (leaving room for sidebar)
        self.arena_screen_x = 50
        self.arena_screen_y = 50
        self.arena_screen_w = self.config.arena_width
        self.arena_screen_h = self.config.arena_height
        
        # World to screen scale
        world_w = self.world_max_x - self.world_min_x
        world_h = self.world_max_y - self.world_min_y
        self.scale = min(self.arena_screen_w / world_w, self.arena_screen_h / world_h) * 0.9
        
        # Center offset
        self.offset_x = self.arena_screen_x + self.arena_screen_w / 2 - (self.world_min_x + self.world_max_x) / 2 * self.scale
        self.offset_y = self.arena_screen_y + self.arena_screen_h / 2 - (self.world_min_y + self.world_max_y) / 2 * self.scale
        
        # Note: screen Y increases downward, world Y increases upward
        # So we flip Y
        self.offset_y = self.arena_screen_y + self.arena_screen_h / 2 + (self.world_min_y + self.world_max_y) / 2 * self.scale
    
    def world_to_screen(self, point: np.ndarray) -> Tuple[int, int]:
        """Convert world coordinates to screen coordinates."""
        sx = int(self.offset_x + point[0] * self.scale)
        sy = int(self.offset_y - point[1] * self.scale)  # Flip Y
        return sx, sy
    
    def world_to_screen_vec(self, vec: np.ndarray) -> Tuple[int, int]:
        """Convert world vector to screen vector (no translation)."""
        sx = int(vec[0] * self.scale)
        sy = int(-vec[1] * self.scale)  # Flip Y
        return sx, sy
    
    def run(self):
        """Main viewer loop."""
        print("\n=== 2D Multi-Robot Simulation Viewer ===")
        print("Controls:")
        print("  SPACE     - Pause/Resume")
        print("  1-5       - Select robot 0-4")
        print("  W/S       - Forward/Backward (selected robot)")
        print("  A/D       - Rotate Left/Right (selected robot)")
        print("  X         - Stop selected robot")
        print("  R         - Reset simulation")
        print("  F         - Cycle formation")
        print("  V         - Toggle velocity vectors")
        print("  Y         - Toggle sensor rays")
        print("  O         - Toggle occupancy grid")
        print("  T         - Toggle trajectories")
        print("  +/-       - Increase/decrease simulation speed")
        print("  STEP      - Single step (when paused)")
        print("  ESC/Q     - Quit")
        print()
        
        while self.running:
            self._handle_events()
            
            if not self.paused or self.pending_step:
                # Step simulation
                self._apply_controls()
                self.sim.step()
                self.pending_step = False
            
            self._render()
            self.clock.tick(self.config.fps)
        
        pygame.quit()
    
    def _handle_events(self):
        """Handle pygame events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                self._handle_keydown(event.key)
            elif event.type == pygame.KEYUP:
                self._handle_keyup(event.key)
    
    def _handle_keydown(self, key):
        """Handle key press."""
        # Robot selection
        if pygame.K_1 <= key <= pygame.K_5:
            idx = key - pygame.K_1
            if idx < self.sim.num_robots:
                self.selected_robot = idx
                print(f"Selected Robot {idx}")
        
        # Robot control (only for selected robot)
        elif key == pygame.K_w:
            self.robot_commands[self.selected_robot]['linear'] = 1.0
        elif key == pygame.K_s:
            self.robot_commands[self.selected_robot]['linear'] = -1.0
        elif key == pygame.K_a:
            self.robot_commands[self.selected_robot]['angular'] = 1.0
        elif key == pygame.K_d:
            self.robot_commands[self.selected_robot]['angular'] = -1.0
        elif key == pygame.K_x:
            self.robot_commands[self.selected_robot]['linear'] = 0.0
            self.robot_commands[self.selected_robot]['angular'] = 0.0
        
        # Simulation controls
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
            print(f"Simulation {'paused' if self.paused else 'resumed'}")
        elif key == pygame.K_r:
            self.sim.reset()
            self._reset_commands()
            print("Simulation reset")
        elif key == pygame.K_f:
            formations = ['line', 'circle', 'grid', 'random']
            idx = formations.index(self.sim.formation) if self.sim.formation in formations else 0
            new_formation = formations[(idx + 1) % len(formations)]
            self.sim.reconfigure_formation(new_formation)
            print(f"Formation: {new_formation}")
        elif key == pygame.K_v:
            self.show_velocities = not self.show_velocities
        elif key == pygame.K_y:
            self.show_sensor_rays = not self.show_sensor_rays
        elif key == pygame.K_o:
            self.show_occupancy = not self.show_occupancy
        elif key == pygame.K_t:
            self.show_trajectories = not self.show_trajectories
        elif key == pygame.K_PLUS or key == pygame.K_EQUALS:
            self.simulation_speed = min(5.0, self.simulation_speed + 0.5)
            print(f"Speed: {self.simulation_speed}x")
        elif key == pygame.K_MINUS:
            self.simulation_speed = max(0.1, self.simulation_speed - 0.5)
            print(f"Speed: {self.simulation_speed}x")
        elif key == pygame.K_PERIOD:
            if self.paused:
                self.pending_step = True
        elif key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
    
    def _handle_keyup(self, key):
        """Handle key release."""
        if key == pygame.K_w or key == pygame.K_s:
            self.robot_commands[self.selected_robot]['linear'] = 0.0
        elif key == pygame.K_a or key == pygame.K_d:
            self.robot_commands[self.selected_robot]['angular'] = 0.0
    
    def _reset_commands(self):
        """Reset all robot commands."""
        for i in self.robot_commands:
            self.robot_commands[i] = {'linear': 0.0, 'angular': 0.0}
    
    def _apply_controls(self):
        """Apply stored commands to simulation."""
        for i, cmd in self.robot_commands.items():
            if i < self.sim.num_robots:
                if cmd['linear'] != 0.0 or cmd['angular'] != 0.0:
                    self.sim.set_robot_command(i, cmd['linear'], cmd['angular'], normalized=True)
                else:
                    self.sim.robots[i].robot.clear_manual_control()
    
    def _render(self):
        """Render everything."""
        self.screen.fill(self.config.background_color)
        
        # Draw arena
        self._draw_arena()
        
        # Draw robots
        self._draw_robots()
        
        # Draw sidebar
        self._draw_sidebar()
        
        # Custom callback
        if self.custom_draw_callback:
            self.custom_draw_callback(self)
        
        pygame.display.flip()
    
    def _draw_arena(self):
        """Draw arena walls and obstacles."""
        # Arena boundary
        bounds = self.sim.arena.get_bounds()
        corners = [
            (bounds[0], bounds[2]),  # bottom-left
            (bounds[1], bounds[2]),  # bottom-right
            (bounds[1], bounds[3]),  # top-right
            (bounds[0], bounds[3]),  # top-left
        ]
        screen_corners = [self.world_to_screen(np.array(c)) for c in corners]
        pygame.draw.lines(self.screen, (100, 100, 100), True, screen_corners, 3)
        
        # Obstacles
        for obs in self.sim.arena.obstacles:
            color = tuple(int(c * 255) for c in obs.color)
            if obs.type == ObstacleType.CIRCLE:
                center = self.world_to_screen(obs.position)
                radius = int(obs.size[0] * self.scale)
                pygame.draw.circle(self.screen, color, center, radius)
                pygame.draw.circle(self.screen, (80, 80, 80), center, radius, 2)
            else:  # BOX
                half_w, half_h = obs.size[0] / 2, obs.size[1] / 2
                corners = [
                    (obs.position[0] - half_w, obs.position[1] - half_h),
                    (obs.position[0] + half_w, obs.position[1] - half_h),
                    (obs.position[0] + half_w, obs.position[1] + half_h),
                    (obs.position[0] - half_w, obs.position[1] + half_h),
                ]
                screen_corners = [self.world_to_screen(np.array(c)) for c in corners]
                pygame.draw.polygon(self.screen, color, screen_corners)
                pygame.draw.lines(self.screen, (80, 80, 80), True, screen_corners, 2)
    
    def _draw_robots(self):
        """Draw all robots with sensors, occupancy, trajectories."""
        for i, robot_data in enumerate(self.sim.robots):
            robot = robot_data.robot
            color = self.config.robot_colors[i % len(self.config.robot_colors)]
            is_selected = (i == self.selected_robot)
            
            # Draw trajectory
            if self.show_trajectories and len(robot.trajectory) > 1:
                traj_screen = [self.world_to_screen(np.array(p)) for p in robot.trajectory]
                # Fade older points
                for j in range(1, len(traj_screen)):
                    alpha = int(100 * j / len(traj_screen))
                    pygame.draw.line(self.screen, (*color[:3], alpha), 
                                   traj_screen[j-1], traj_screen[j], 1)
            
            # Draw occupancy grid (for selected robot only to avoid clutter)
            if self.show_occupancy and is_selected and robot_data.last_reading:
                self._draw_occupancy_overlay(robot_data)
            
            # Draw sensor rays
            if self.show_sensor_rays and robot_data.last_reading:
                self._draw_sensor_rays(robot_data, color, is_selected)
            
            # Draw robot body
            pos = np.array([robot.state.x, robot.state.y])
            screen_pos = self.world_to_screen(pos)
            robot_radius_px = int(robot.collision_radius * self.scale)
            
            # Robot circle
            pygame.draw.circle(self.screen, color, screen_pos, robot_radius_px)
            pygame.draw.circle(self.screen, (50, 50, 50), screen_pos, robot_radius_px, 2)
            
            # Selected highlight
            if is_selected:
                pygame.draw.circle(self.screen, (255, 255, 0), screen_pos, robot_radius_px + 4, 3)
            
            # Heading indicator
            forward = robot.get_forward_vector() * robot.collision_radius * 1.2
            forward_end = pos + forward
            screen_forward = self.world_to_screen(forward_end)
            pygame.draw.line(self.screen, (255, 255, 0), screen_pos, screen_forward, 3)
            
            # Velocity vector
            if self.show_velocities and robot.state.v > 0.01:
                vel_world = np.array([
                    robot.state.v * np.cos(robot.state.theta),
                    robot.state.v * np.sin(robot.state.theta)
                ])
                vel_end = pos + vel_world * 0.5  # Scale for visibility
                screen_vel = self.world_to_screen(vel_end)
                pygame.draw.line(self.screen, (0, 255, 0), screen_pos, screen_vel, 2)
            
            # Robot ID
            if self.config.show_robot_ids:
                id_text = self.font.render(str(i), True, (255, 255, 255))
                text_rect = id_text.get_rect(center=screen_pos)
                self.screen.blit(id_text, text_rect)
    
    def _draw_sensor_rays(self, robot_data: RobotData, color: Tuple[int, int, int], is_selected: bool):
        """Draw sensor rays and hit points."""
        robot = robot_data.robot
        reading = robot_data.last_reading
        
        if reading is None:
            return
        
        robot_pos = np.array([robot.state.x, robot.state.y])
        screen_pos = self.world_to_screen(robot_pos)
        
        # Get ray endpoints in world frame
        endpoints_world = robot_data.sensor.get_ray_endpoints_world_frame(robot, reading)
        
        for i, endpoint in enumerate(endpoints_world):
            if not np.isnan(endpoint[0]):
                screen_end = self.world_to_screen(endpoint)
                hit_type = reading.hit_types[i]
                
                # Color by hit type
                if hit_type == 'wall':
                    ray_color = (200, 50, 50)
                elif hit_type == 'obstacle':
                    ray_color = (200, 150, 50)
                elif hit_type == 'robot':
                    ray_color = (50, 200, 200)
                else:
                    ray_color = (100, 100, 100)  # No hit - max range
                
                # Draw ray (thinner for non-selected)
                width = 2 if is_selected else 1
                alpha = 200 if is_selected else 80
                
                # Draw line
                pygame.draw.line(self.screen, ray_color, screen_pos, screen_end, width)
                
                # Draw hit point
                if hit_type != 'none':
                    pygame.draw.circle(self.screen, ray_color, screen_end, 4)
    
    def _draw_occupancy_overlay(self, robot_data: RobotData):
        """Draw occupancy grid overlay for a robot."""
        robot = robot_data.robot
        grid = robot_data.occupancy
        
        # Get probability grid
        probs = grid.get_probability_grid()
        h, w = probs.shape
        
        # Only draw a subset of cells for performance
        cell_size = max(1, int(grid.resolution * self.scale))
        if cell_size < 2:
            return
        
        # Robot frame to world transform
        robot_pos = np.array([robot.state.x, robot.state.y])
        
        for row in range(0, h, 2):  # Skip every other row
            for col in range(0, w, 2):
                p = probs[row, col]
                if p < 0.3 or p > 0.7:  # Only draw confident cells
                    # Cell center in robot frame
                    cell_center_robot = grid.grid_to_world(row, col)
                    # Transform to world
                    cell_center_world = robot.robot_to_world(cell_center_robot)
                    screen_center = self.world_to_screen(cell_center_world)
                    
                    # Color based on probability
                    if p > 0.7:
                        # Occupied - red
                        r = int(255 * min(1.0, (p - 0.7) / 0.3))
                        c = (r, 50, 50)
                    else:
                        # Free - blue
                        b = int(255 * min(1.0, (0.3 - p) / 0.3))
                        c = (50, 50, b)
                    
                    # Draw small rect
                    rect = pygame.Rect(
                        screen_center[0] - cell_size // 2,
                        screen_center[1] - cell_size // 2,
                        cell_size, cell_size
                    )
                    # Apply alpha
                    s = pygame.Surface((cell_size, cell_size), pygame.SRCALPHA)
                    s.fill((*c, self.config.occupancy_alpha))
                    self.screen.blit(s, rect.topleft)
    
    def _draw_sidebar(self):
        """Draw information sidebar."""
        sidebar_x = self.arena_screen_x + self.arena_screen_w + 20
        sidebar_y = 20
        line_h = 22
        
        # Title
        title = self.font_title.render("Swarm Simulation", True, (50, 50, 50))
        self.screen.blit(title, (sidebar_x, sidebar_y))
        sidebar_y += 35
        
        # Simulation status
        status_color = (200, 50, 50) if self.paused else (50, 150, 50)
        status_text = "PAUSED" if self.paused else "RUNNING"
        status = self.font.render(f"Status: {status_text}", True, status_color)
        self.screen.blit(status, (sidebar_x, sidebar_y))
        sidebar_y += line_h
        
        time_text = self.font.render(f"Time: {self.sim.current_time:.1f}s", True, (50, 50, 50))
        self.screen.blit(time_text, (sidebar_x, sidebar_y))
        sidebar_y += line_h
        
        step_text = self.font.render(f"Step: {self.sim.step_count}", True, (50, 50, 50))
        self.screen.blit(step_text, (sidebar_x, sidebar_y))
        sidebar_y += line_h
        
        speed_text = self.font.render(f"Speed: {self.simulation_speed:.1f}x", True, (50, 50, 50))
        self.screen.blit(speed_text, (sidebar_x, sidebar_y))
        sidebar_y += line_h
        
        coll_text = self.font.render(f"Total Collisions: {self.sim.physics.total_collisions}", True, (50, 50, 50))
        self.screen.blit(coll_text, (sidebar_x, sidebar_y))
        sidebar_y += 30
        
        # Formation info
        form_text = self.font.render(f"Formation: {self.sim.formation}", True, (50, 50, 50))
        self.screen.blit(form_text, (sidebar_x, sidebar_y))
        sidebar_y += line_h
        
        spacing_text = self.font.render(f"Spacing: {self.sim.spacing:.1f}m", True, (50, 50, 50))
        self.screen.blit(spacing_text, (sidebar_x, sidebar_y))
        sidebar_y += 30
        
        # Robot list
        robots_title = self.font.render("Robots:", True, (80, 80, 80))
        self.screen.blit(robots_title, (sidebar_x, sidebar_y))
        sidebar_y += line_h
        
        for i, robot_data in enumerate(self.sim.robots):
            robot = robot_data.robot
            color = self.config.robot_colors[i % len(self.config.robot_colors)]
            
            # Selected indicator
            prefix = "► " if i == self.selected_robot else "  "
            
            # Robot color indicator
            pygame.draw.circle(self.screen, color, (sidebar_x + 8, sidebar_y + 8), 6)
            
            # Robot info
            x, y, th = robot.get_pose()
            v, w = robot.get_velocity()
            
            info1 = f"{prefix}R{i}: ({x:5.2f}, {y:5.2f}) θ={np.degrees(th):5.1f}°"
            info2 = f"      v={v:5.2f} ω={np.degrees(w):5.1f}°/s"
            
            text1 = self.font_small.render(info1, True, (50, 50, 50))
            text2 = self.font_small.render(info2, True, (100, 100, 100))
            self.screen.blit(text1, (sidebar_x + 20, sidebar_y))
            self.screen.blit(text2, (sidebar_x + 20, sidebar_y + 16))
            
            # Collision count
            if robot_data.collision_count > 0:
                coll = self.font_small.render(f"      Collisions: {robot_data.collision_count}", True, (200, 50, 50))
                self.screen.blit(coll, (sidebar_x + 20, sidebar_y + 32))
                sidebar_y += 48
            else:
                sidebar_y += 40
        
        sidebar_y += 10
        
        # Selected robot details
        if self.selected_robot < self.sim.num_robots:
            sel_data = self.sim.robots[self.selected_robot]
            robot = sel_data.robot
            
            detail_title = self.font.render(f"Robot {self.selected_robot} Details:", True, (80, 80, 80))
            self.screen.blit(detail_title, (sidebar_x, sidebar_y))
            sidebar_y += line_h
            
            # Command
            cmd = self.robot_commands[self.selected_robot]
            cmd_text = f"Cmd: v={cmd['linear']:.2f} ω={cmd['angular']:.2f}"
            cmd_surf = self.font_small.render(cmd_text, True, (50, 50, 50))
            self.screen.blit(cmd_surf, (sidebar_x, sidebar_y))
            sidebar_y += line_h
            
            # Wheel velocities
            wl, wr = robot.get_wheel_velocities()
            wheel_text = f"Wheels: L={wl:.1f} R={wr:.1f} rad/s"
            wheel_surf = self.font_small.render(wheel_text, True, (50, 50, 50))
            self.screen.blit(wheel_surf, (sidebar_x, sidebar_y))
            sidebar_y += line_h
            
            # Sensor info
            if sel_data.last_reading:
                reading = sel_data.last_reading
                hits = np.sum(reading.ranges < reading.max_range)
                sensor_text = f"Sensor: {hits}/{reading.num_rays} hits"
                sensor_surf = self.font_small.render(sensor_text, True, (50, 50, 50))
                self.screen.blit(sensor_surf, (sidebar_x, sidebar_y))
                sidebar_y += line_h
                
                # Hit type breakdown
                for ht in ['wall', 'obstacle', 'robot']:
                    cnt = sum(1 for t in reading.hit_types if t == ht)
                    if cnt > 0:
                        ht_text = f"  {ht}: {cnt}"
                        ht_surf = self.font_small.render(ht_text, True, (100, 100, 100))
                        self.screen.blit(ht_surf, (sidebar_x, sidebar_y))
                        sidebar_y += 16
            
            # Occupancy
            occ_cells = len(sel_data.occupancy.get_occupied_cells())
            free_cells = len(sel_data.occupancy.get_free_cells())
            occ_text = f"Occupancy: {occ_cells} occ, {free_cells} free"
            occ_surf = self.font_small.render(occ_text, True, (50, 50, 50))
            self.screen.blit(occ_surf, (sidebar_x, sidebar_y))
            sidebar_y += line_h
        
        # Controls help at bottom
        sidebar_y = self.config.window_height - 200
        help_title = self.font.render("Controls:", True, (100, 100, 100))
        self.screen.blit(help_title, (sidebar_x, sidebar_y))
        sidebar_y += line_h
        
        controls = [
            "SPACE - Pause/Resume",
            "1-5   - Select robot",
            "W/S   - Forward/Back",
            "A/D   - Rotate L/R",
            "X     - Stop",
            "R     - Reset",
            "F     - Cycle formation",
            "V     - Toggle velocity",
            "Y     - Toggle rays",
            "O     - Toggle occupancy",
            "T     - Toggle trails",
            "+/-   - Speed",
            ".     - Step (paused)",
            "ESC   - Quit"
        ]
        
        for ctrl in controls:
            ctrl_surf = self.font_small.render(ctrl, True, (120, 120, 120))
            self.screen.blit(ctrl_surf, (sidebar_x, sidebar_y))
            sidebar_y += 14


def create_viewer(sim: MultiRobotSim2D) -> Viewer2D:
    """Factory function to create viewer."""
    return Viewer2D(sim)


def run_interactive_demo(num_robots: int = 3, formation: str = "line", spacing: float = 1.5):
    """Run interactive demonstration with viewer."""
    sim = create_multi_robot_sim(num_robots, formation, spacing)
    viewer = create_viewer(sim)
    viewer.run()


if __name__ == "__main__":
    # Test viewer (requires display)
    import os
    if 'DISPLAY' not in os.environ and 'WAYLAND_DISPLAY' not in os.environ:
        print("No display available - skipping viewer test")
        print("Run with: python -m sim2d.viewer")
    else:
        run_interactive_demo(3, "line", 1.5)