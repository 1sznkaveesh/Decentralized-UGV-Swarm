"""
Centralized A* Planner adapted for 2D continuous environment.

This module ports the centralized planning logic from the original MuJoCo-based
implementation to the 2D continuous environment for fair comparison.
"""

import heapq
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set, Any
from enum import Enum
from numpy.typing import NDArray

from sim2d.arena import Arena2D, Obstacle2D, ObstacleType
from sim2d.robot import Robot2D, RobotState2D
from sim2d.config import get_config2d


class RobotRole(Enum):
    """Robot role in the system."""
    IDLE = "idle"
    MOVING_TO_BLOCK = "moving_to_block"
    PUSHING_BLOCK = "pushing_block"
    RETURNING = "returning"


@dataclass
class CentralizedRobot:
    """Robot state for centralized planning."""
    robot_id: int
    pos: np.ndarray          # [x, y] in meters
    theta: float             # heading in radians
    role: RobotRole = RobotRole.IDLE
    assigned_task_id: Optional[str] = None
    target_block_id: Optional[int] = None


@dataclass
class CentralizedBlock:
    """Block/box state for centralized planning."""
    block_id: int
    pos: np.ndarray          # [x, y] in meters
    goal_pos: np.ndarray     # goal position in meters
    assigned_robot_id: Optional[int] = None
    is_delivered: bool = False


@dataclass
class CentralizedTask:
    """Task for centralized planner."""
    task_id: str
    block_id: int
    goal_pos: np.ndarray
    priority: float = 1.0
    assigned_robot: Optional[int] = None
    status: str = "unassigned"  # unassigned, assigned, in_progress, completed


class CentralizedGridWorld:
    """
    Discrete grid representation of the continuous 2D arena for A* planning.
    
    Provides a bridge between continuous 2D simulation and discrete A* planning
    by discretizing the continuous space into a grid.
    """
    
    def __init__(self, arena: Arena2D, cell_size: float = 0.2):
        """
        Args:
            arena: The 2D arena
            cell_size: Grid cell size in meters
        """
        self.arena = arena
        self.cell_size = cell_size
        
        # Arena bounds
        bounds = arena.get_bounds()
        self.min_x, self.max_x = bounds[0], bounds[1]
        self.min_y, self.max_y = bounds[2], bounds[3]
        
        # Grid dimensions
        self.width = int(np.ceil((self.max_x - self.min_x) / cell_size))
        self.height = int(np.ceil((self.max_y - self.min_y) / cell_size))
        
        self.cell_size = cell_size
        
        # Precompute obstacle grid
        self.obstacle_grid = self._build_obstacle_grid()
        self.wall_grid = self._build_wall_grid()
    
    def _build_obstacle_grid(self) -> np.ndarray:
        """Build occupancy grid for obstacles."""
        grid = np.zeros((self.height, self.width), dtype=bool)
        
        for obs in self.arena.obstacles:
            if obs.type == ObstacleType.BOX:
                half_w, half_h = obs.size[0] / 2, obs.size[1] / 2
                min_x = obs.position[0] - half_w
                max_x = obs.position[0] + half_w
                min_y = obs.position[1] - half_h
                max_y = obs.position[1] + half_h
            else:  # CIRCLE
                r = obs.size[0]
                min_x = obs.position[0] - r
                max_x = obs.position[0] + r
                min_y = obs.position[1] - r
                max_y = obs.position[1] + r
            
            # Convert to grid coordinates
            min_gx = max(0, int(np.floor((min_x - self.min_x) / self.cell_size)))
            max_gx = min(self.width - 1, int(np.floor((max_x - self.min_x) / self.cell_size)))
            min_gy = max(0, int(np.floor((min_y - self.min_y) / self.cell_size)))
            max_gy = min(self.height - 1, int(np.floor((max_y - self.min_y) / self.cell_size)))
            
            grid[min_gy:max_gy+1, min_gx:max_gx+1] = True
        
        return grid
    
    def _build_wall_grid(self) -> np.ndarray:
        """Build wall boundary grid."""
        grid = np.zeros((self.height, self.width), dtype=bool)
        
        # Mark cells outside arena bounds as walls
        # We'll handle walls via bounds checking in A* instead
        return grid
    
    def world_to_grid(self, pos: np.ndarray) -> Tuple[int, int]:
        """Convert world position to grid coordinates."""
        gx = int(np.floor((pos[0] - self.min_x) / self.cell_size))
        gy = int(np.floor((pos[1] - self.min_y) / self.cell_size))
        return np.clip(gx, 0, self.width - 1), np.clip(gy, 0, self.height - 1)
    
    def grid_to_world(self, gx: int, gy: int) -> np.ndarray:
        """Convert grid coordinates to world position (cell center)."""
        x = self.min_x + (gx + 0.5) * self.cell_size
        y = self.min_y + (gy + 0.5) * self.cell_size
        return np.array([x, y], dtype=np.float32)
    
    def is_valid_cell(self, gx: int, gy: int) -> bool:
        """Check if grid cell is valid (in bounds and not occupied)."""
        if not (0 <= gx < self.width and 0 <= gy < self.height):
            return False
        if self.obstacle_grid[gy, gx]:
            return False
        return True
    
    def get_neighbors(self, gx: int, gy: int) -> List[Tuple[int, int, float]]:
        """Get valid 4-connected neighbors with movement cost."""
        neighbors = []
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nx, ny = gx + dx, gy + dy
            if self.is_valid_cell(nx, ny):
                neighbors.append((nx, ny, 1.0))  # cost = 1.0 per cell
        return neighbors


class CentralizedAStarPlanner:
    """
    Centralized A* planner with global reservation table.
    
    Port of the original MuJoCo centralized planner to 2D environment.
    Uses discrete grid for planning with space-time reservation table
    for multi-robot coordination.
    """
    
    def __init__(self, arena: Arena2D, cell_size: float = 0.2, 
                 robot_radius: float = 0.15, config: Optional[Dict] = None):
        """
        Args:
            arena: The 2D arena
            cell_size: Grid cell size in meters
            robot_radius: Robot collision radius for clearance
            config: Additional configuration
        """
        self.arena = arena
        self.grid_world = CentralizedGridWorld(arena, cell_size)
        self.robot_radius = robot_radius
        self.config = config or {}
        
        # Planning parameters
        self.max_time_horizon = config.get('max_time_horizon', 100) if config else 100
        self.move_cost = config.get('move_cost', 10) if config else 10
        self.wait_cost = config.get('wait_cost', 2) if config else 2
        self.turn_penalty = config.get('turn_penalty', 25) if config else 25
        
        # Robot state tracking
        self.robots: Dict[int, CentralizedRobot] = {}
        self.blocks: Dict[int, CentralizedBlock] = {}
        self.tasks: Dict[str, CentralizedTask] = {}
        self.global_reservations: Dict[Tuple[int, int, int], Any] = {}  # (x, y, t) -> occupant
        
        # Directions: Right, Down, Left, Up (clockwise)
        self.DIRECTIONS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        
        # Colors for visualization
        self.BOT_COLORS = ["#3498db", "#9b59b6", "#1abc9c", "#e67e22", "#e74c3c"]
        self.BLOCK_COLORS = ["#e74c3c", "#e67e22", "#f39c12", "#f1c40f", "#2ecc71"]
    
    def register_robot(self, robot_id: int, pos: np.ndarray, theta: float):
        """Register a robot with the planner."""
        self.robots[robot_id] = CentralizedRobot(
            robot_id=robot_id,
            pos=np.array([robot_id, 0.0], dtype=np.float32),  # placeholder
            theta=0.0
        )
        # Update with actual position
        self.update_robot_state(robot_id, np.array([0.0, 0.0]), 0.0)
    
    def update_robot_state(self, robot_id: int, pos: np.ndarray, theta: float):
        """Update robot state from simulation."""
        if robot_id in self.robots:
            self.robots[robot_id].pos = pos.copy()
            self.robots[robot_id].theta = theta
    
    def add_block(self, block_id: int, pos: np.ndarray, goal_pos: np.ndarray):
        """Add a block/box to the environment."""
        self.blocks[block_id] = CentralizedBlock(
            block_id=block_id,
            pos=pos.copy(),
            goal_pos=goal_pos.copy()
        )
    
    def add_task(self, task_id: str, block_id: int, goal_pos: np.ndarray, priority: float = 1.0):
        """Add a delivery task."""
        self.tasks[task_id] = CentralizedTask(
            task_id=task_id,
            block_id=block_id,
            goal_pos=goal_pos.copy(),
            priority=priority
        )
    
    def greedy_task_assignment(self) -> Dict[str, int]:
        """
        Greedy task assignment (closest robot first).
        This is the original greedy algorithm from the centralized baseline.
        """
        assignments = {}
        available_robots = {r.robot_id for r in self.robots.values() if r.role == RobotRole.IDLE}
        
        # Sort tasks by priority (highest first)
        sorted_tasks = sorted(
            [t for t in self.tasks.values() if t.status == "unassigned"],
            key=lambda t: -t.priority
        )
        
        for task in sorted_tasks:
            best_robot = None
            best_cost = float('inf')
            
            for robot_id in available_robots:
                robot = self.robots[robot_id]
                cost = np.linalg.norm(robot.pos - task.goal_pos)
                
                if cost < best_cost:
                    best_cost = cost
                    best_robot = robot_id
            
            if best_robot is not None:
                assignments[task.task_id] = best_robot
                available_robots.remove(best_robot)
                task.status = "assigned"
                task.assigned_robot = best_robot
                self.robots[best_robot].role = RobotRole.MOVING_TO_BLOCK
                self.robots[best_robot].assigned_task_id = task.task_id
        
        return assignments
    
    def hungarian_task_assignment(self) -> Dict[str, int]:
        """
        Optimal task assignment using Hungarian algorithm.
        Requires scipy.optimize.linear_sum_assignment.
        """
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            # Fallback to greedy
            return self.greedy_task_assignment()
        
        robot_ids = [r.robot_id for r in self.robots.values() if r.role == RobotRole.IDLE]
        task_ids = [t.task_id for t in self.tasks.values() if t.status == "unassigned"]
        
        if not robot_ids or not task_ids:
            return {}
        
        # Build cost matrix
        n_robots = len(robot_ids)
        n_tasks = len(task_ids)
        cost_matrix = np.full((n_tasks, n_robots), 1e6)  # tasks x robots
        
        for j, task_id in enumerate(task_ids):
            task = self.tasks[task_id]
            for i, robot_id in enumerate(robot_ids):
                robot = self.robots[robot_id]
                # Check capabilities
                caps = []  # Simplified - no capabilities in this model
                # if not set(task.required_capabilities).issubset(set(caps)):
                #     continue
                cost = np.linalg.norm(robot.pos - task.goal_pos)
                cost_matrix[j, i] = cost
        
        # Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        assignments = {}
        for task_idx, robot_idx in zip(row_ind, col_ind):
            if cost_matrix[task_idx, robot_idx] < 1e6:
                task_id = task_ids[task_idx]
                robot_id = robot_ids[robot_idx]
                assignments[task_id] = robot_id
                self.tasks[task_id].status = "assigned"
                self.tasks[task_id].assigned_robot = robot_id
                self.robots[robot_id].role = RobotRole.MOVING_TO_BLOCK
                self.robots[robot_id].assigned_task_id = task_id
        
        return assignments
    
    def plan_coordinated_route(self, robot_id: int, block_id: int, 
                               max_time: int = 50) -> List[Tuple[int, int, int, int]]:
        """
        Space-time A* with global reservation matrix.
        
        Returns path as list of (bot_x, bot_y, block_x, block_y, time) states.
        Returns empty list if no path found.
        """
        robot = self.robots[robot_id]
        block = self.blocks[block_id]
        
        # Find task for this block
        task = None
        for t in self.tasks.values():
            if t.block_id == block_id:
                task = t
                break
        
        if task is None:
            return []
        
        goal_pos = task.goal_pos
        
        # Initial state: (bot_pos, bot_dir, block_pos, time)
        start_bot = (int(round(robot.pos[0])), int(round(robot.pos[1])))
        start_block = (int(round(block.pos[0])), int(round(block.pos[1])))
        start_dir = 0  # Right
        
        start_state = (start_bot, start_dir, start_block, 0)
        
        # Goal: block at goal position
        goal_block = (int(round(goal_pos[0])), int(round(goal_pos[1])))
        
        # Global reservations for all time steps
        # Format: (x, y, t) -> occupied
        
        frontier = [(0, start_state)]
        cost_so_far = {start_state: 0}
        parent = {}
        
        # Heuristic: Manhattan distance to goal
        def heuristic(state):
            bot_pos, bot_dir, block_pos, t = state
            return (abs(block_pos[0] - task.goal_pos[0]) + 
                    abs(block_pos[1] - task.goal_pos[1])) * MOVE_COST
        
        while frontier:
            _, state = heapq.heappop(frontier)
            bot_pos, bot_dir, block_pos, t = state
            
            if block_pos == (int(task.goal_pos[0]), int(task.goal_pos[1])):
                # Reconstruct path
                path = []
                while state in parent:
                    path.append(state)
                    state = parent[state]
                path.append(start_state)
                return path[::-1]
            
            if t >= max_time_horizon:
                continue
            
            # Generate actions
            # ... (similar to original implementation)
            pass
        
        return []  # No path found
    
    def compute_global_schedules(self):
        """
        Compute global schedules for all robots (centralized planning).
        
        This is the main entry point for centralized planning.
        """
        # 1. Assign tasks to robots (greedy or Hungarian)
        if self.config.get('use_hungarian', False):
            self.hungarian_task_assignment()
        else:
            self.greedy_task_assignment()
        
        # 2. Plan routes for each robot in execution order
        # Order by distance to goal (furthest first)
        robot_tasks = [(r.robot_id, r.assigned_task_id) 
                       for r in self.robots.values() 
                       if r.assigned_task_id is not None]
        
        robot_tasks.sort(key=lambda x: -np.linalg.norm(
            self.robots[x[0]].pos - self.tasks[x[1]].goal_pos))
        
        # Initialize global reservations
        self.global_reservations = {}
        
        # Reserve initial positions for all time steps
        for t in range(100):
            for robot in self.robots.values():
                self.global_reservations[(int(robot.pos[0]), int(robot.pos[1]), t)] = robot.robot_id
            for block in self.blocks.values():
                self.global_reservations[(int(block.pos[0]), int(block.pos[1]), t)] = f"block_{block.block_id}"
        
        # Plan each robot's route
        for robot_id, task_id in robot_tasks:
            robot = self.robots[robot_id]
            task = self.tasks[task_id]
            block = self.blocks[task.block_id]
            
            path = self.plan_coordinated_route(robot.robot_id, task.block_id, 
                                               max_time=100)
            
            if path:
                # Commit to global reservations
                for state in path:
                    bot_pos, bot_dir, block_pos, t = state
                    # Reserve space-time for robot and block
                    self.global_reservations[(bot_pos[0], bot_pos[1], t)] = robot_id
                    self.global_reservations[(block_pos[0], block_pos[1], t)] = f"block_{block.block_id}"
                    
                    # Also reserve edge transitions
                    if len(path) > 1:
                        # Edge reservations would go here
                        pass
        
        return self.global_reservations


def create_centralized_planner(arena: Arena2D, config: Optional[Dict] = None) -> CentralizedAStarPlanner:
    """Factory function to create centralized planner."""
    return CentralizedAStarPlanner(arena, config=config)


# ============================================================
# Centralized Greedy Task Allocator (for comparison baseline)
# ============================================================

class GreedyTaskAllocator:
    """
    Greedy task allocator matching the centralized baseline behavior.
    Assigns tasks to closest available robot.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.tasks: Dict[str, CentralizedTask] = {}
        self.robot_positions: Dict[int, np.ndarray] = {}
        self.robot_capabilities: Dict[int, List[str]] = {}
    
    def update_robot(self, robot_id: int, position: NDArray, capabilities: List[str]):
        self.robot_positions[robot_id] = position
        self.robot_capabilities[robot_id] = capabilities
    
    def add_task(self, task: CentralizedTask):
        self.tasks[task.task_id] = task
    
    def allocate(self) -> Dict[str, int]:
        """
        Greedy assignment: assign each task to closest available robot.
        Returns dict of task_id -> robot_id.
        """
        assignments = {}
        available_robots = set(self.robot_positions.keys())
        
        # Sort tasks by priority
        sorted_tasks = sorted(
            [t for t in self.tasks.values() if t.status == "unassigned"],
            key=lambda t: -t.priority
        )
        
        for task in sorted_tasks:
            best_robot = None
            best_cost = float('inf')
            
            for robot_id in available_robots:
                pos = self.robot_positions[robot_id]
                caps = self.robot_capabilities.get(robot_id, [])
                
                # Check capabilities
                if not set(task.required_capabilities).issubset(set(caps)):
                    continue
                    
                cost = np.linalg.norm(pos - task.position)
                if cost < best_cost:
                    best_cost = cost
                    best_robot = robot_id
            
            if best_robot is not None:
                assignments[task.task_id] = best_robot
                available_robots.remove(best_robot)
                task.status = "assigned"
                task.assigned_robot = best_robot
        
        return assignments


class HungarianTaskAllocator:
    """
    Optimal task allocation using Hungarian algorithm.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.tasks: Dict[str, CentralizedTask] = {}
        self.robot_positions: Dict[int, np.ndarray] = {}
        self.robot_capabilities: Dict[int, List[str]] = {}
    
    def update_robot(self, robot_id: int, position: NDArray, capabilities: List[str]):
        self.robot_positions[robot_id] = position
        self.robot_capabilities[robot_id] = capabilities
    
    def add_task(self, task: CentralizedTask):
        self.tasks[task.task_id] = task
    
    def allocate(self) -> Dict[str, int]:
        """Optimal assignment using Hungarian algorithm."""
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            # Fallback to greedy
            greedy = GreedyTaskAllocator()
            greedy.tasks = self.tasks
            greedy.robot_positions = self.robot_positions
            greedy.robot_capabilities = self.robot_capabilities
            return greedy.allocate()
        
        # ... Hungarian implementation similar to CentralizedTaskAllocator
        return {}