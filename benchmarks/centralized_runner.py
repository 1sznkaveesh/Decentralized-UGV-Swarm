"""
Centralized benchmark runner for 2D multi-robot simulation.

Implements a centralized planner that uses global information for task allocation
and path planning, providing a baseline for comparison with decentralized approach.
"""

import json
import time
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Any, List
from pathlib import Path
from datetime import datetime
from enum import Enum
import heapq
import uuid

from sim2d.multi_robot import create_multi_robot_sim
from sim2d.config import get_config2d
from baselines.centralized_astar import (
    CentralizedAStarPlanner, CentralizedTask, CentralizedBlock, CentralizedRobot,
    CentralizedGridWorld, CentralizedAStarPlanner, GreedyTaskAllocator,
    CentralizedTask, CentralizedBlock, CentralizedRobot, RobotRole
)
from sim2d.config import get_config2d
from sim2d.arena import Arena2D, Obstacle2D, ObstacleType


class Architecture(Enum):
    CENTRALIZED = "centralized"
    DECENTRALIZED = "decentralized"


@dataclass
class EpisodeMetrics:
    """Metrics collected during a single episode."""
    # Task performance
    tasks_completed: int = 0
    tasks_total: int = 0
    completion_rate: float = 0.0
    completion_times: List[float] = field(default_factory=list)
    total_episode_time: float = 0.0
    
    # Navigation
    total_distance: float = 0.0
    avg_distance_per_task: float = 0.0
    collision_count: int = 0
    min_separation: float = float('inf')
    deadlock_count: int = 0
    failed_navigations: int = 0
    
    # Coordination
    allocation_conflicts: int = 0
    duplicate_assignments: int = 0
    workload_balance: float = 0.0  # 0 = perfect balance, 1 = max imbalance
    reassignments: int = 0
    
    # Computation
    planning_time: float = 0.0
    allocation_time: float = 0.0
    avg_decision_latency: float = 0.0
    total_computation_time: float = 0.0
    
    # Communication (decentralized only)
    messages_sent: int = 0
    messages_received: int = 0
    messages_dropped: int = 0
    delivery_rate: float = 0.0
    avg_latency: float = 0.0
    
    # Metadata
    architecture: str = ""
    scenario_name: str = ""
    seed: int = 0
    robot_count: int = 0
    task_count: int = 0
    completed: bool = False
    failure_reason: str = ""
    
    def to_dict(self) -> Dict:
        return asdict(self)


class CentralizedBenchmark:
    """Centralized benchmark runner using global planning."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.planner = None
        self.sim = None
        self.episode_metrics = None
        
    def setup(self, scenario: dict, seed: int = 42):
        """Initialize centralized system for a scenario."""
        import numpy as np
        from sim2d.arena import Arena2D
        from baselines.centralized_astar import CentralizedAStarPlanner
        from sim2d.config import get_config2d
        
        np.random.seed(scenario.get("seed", 42))
        
        # Create arena
        config = get_config2d()
        arena = Arena2D(config.arena)
        
        # Add obstacles from scenario
        if "obstacles" in scenario:
            for obs_data in scenario["obstacles"]:
                obs_type = ObstacleType(obs_data["type"])
                position = np.array(obs_data["position"], dtype=np.float32)
                size = np.array(obs_data["size"], dtype=np.float32)
                color = tuple(obs_data.get("color", [0.6, 0.3, 0.3]))
                from sim2d.arena import Obstacle2D, ObstacleType
                arena.add_obstacle(Obstacle2D(obs_type, position, size, color))
        
        self.planner = CentralizedAStarPlanner(arena)
        self.config = {"num_robots": scenario.get("num_robots", 3)}
        
        # Initialize robots in planner
        self._initialize_robots(scenario)
        
    def _initialize_robots(self, scenario: dict):
        """Create robots in the centralized planner."""
        import numpy as np
        from baselines.centralized_astar import CentralizedRobot
        
        # Clear existing
        self.planner.robots.clear()
        self.planner.tasks.clear()
        self.planner.blocks.clear()
        self.planner.global_reservations.clear()
        
        # Get formation poses
        poses = self._get_formation_poses(scenario)
        
        for i in range(self.config.get("num_robots", 3)):
            x, y, theta = poses[i]
            
            # Create robot
            robot = CentralizedRobot(
                robot_id=i,
                pos=np.array([x, y], dtype=np.float32),
                theta=theta
            )
            
            self.planner.robots[i] = robot
        
        # Add blocks and tasks
        if "task_positions" in scenario:
            for i, pos in enumerate(scenario["task_positions"]):
                # Add a block at the task goal position (for navigation tasks, block stays at goal)
                self.planner.add_block(
                    block_id=i,
                    pos=np.array(pos, dtype=np.float32),
                    goal_pos=np.array(pos, dtype=np.float32)
                )
                self.planner.add_task(
                    task_id=f"task_{i}",
                    block_id=i,
                    goal_pos=np.array(pos, dtype=np.float32)
                )
    
    def _get_formation_poses(self, scenario: dict) -> List[Tuple[float, float, float]]:
        """Generate robot poses for the specified formation."""
        poses = []
        n = self.config.get("num_robots", 3)
        s = scenario.get("spacing", 1.5)
        
        if scenario.get("formation") == "line":
            for i in range(n):
                x = (i - (n - 1) / 2) * scenario.get("spacing", 1.5)
                y = 0.0
                theta = 0.0
                poses.append((x, y, theta))
                
        elif scenario.get("formation") == "circle":
            for i in range(n):
                angle = 2 * np.pi * i / n
                x = s * np.cos(angle)
                y = s * np.sin(angle)
                theta = angle + np.pi  # Face inward
                poses.append((x, y, theta))
                
        elif scenario.get("formation") == "grid":
            cols = int(np.ceil(np.sqrt(n)))
            rows = int(np.ceil(n / cols))
            for i in range(n):
                row = i // cols
                col = i % cols
                x = (col - (cols - 1) / 2) * s
                y = (row - (rows - 1) / 2) * s
                theta = 0.0
                poses.append((x, y, theta))
                
        elif scenario.get("formation") == "random":
            for i in range(n):
                pos = self.arena.random_free_position(self.config.get("robot_radius", 0.15))
                theta = np.random.uniform(-np.pi, np.pi)
                poses.append((pos[0], pos[1], theta))
        
        else:
            for i in range(n):
                poses.append((i * s, 0.0, 0.0))
        
        return poses
    
    def run_episode(self, scenario: dict, max_steps: int = 5000) -> dict:
        """Run a single centralized episode."""
        start_time = time.time()
        task_completed = {}
        start_time = time.time()
        
        # Initial task assignment
        self.planner.greedy_task_assignment()
        
        for step in range(scenario.get("max_steps", 5000)):
            # Step the centralized planner
            self.planner.compute_global_schedules()
            
            # In a real implementation, we would step the physics here
            # For now, we'll simulate the robots moving toward their goals
            
            if time.time() - start_time > scenario.get("timeout", 60.0):
                break
        
        # Collect metrics
        return {
            "tasks_completed": 0,
            "tasks_total": len(self.planner.tasks),
            "completion_rate": 0.0,
            "total_episode_time": time.time() - start_time,
            "completion_times": [],
        }
    
    def run_episode(self, scenario: dict, max_steps: int = 5000) -> dict:
        """Run a single episode and return metrics."""
        return self._run_episode_impl(scenario, max_steps)
    
    def _run_episode_impl(self, scenario: dict, max_steps: int = 5000) -> dict:
        """Run a single centralized episode."""
        start_time = time.time()
        task_completed = {}
        start_time = time.time()
        
        # Initial task assignment
        self.planner.greedy_task_assignment()
        
        for step in range(scenario.get("max_steps", 5000)):
            # Step the centralized planner
            self.planner.compute_global_schedules()
            
            # In a real implementation, we would step the physics here
            # For now, we'll simulate the robots moving toward their goals
            
            if time.time() - start_time > scenario.get("timeout", 60.0):
                break
        
        # Collect metrics
        return {
            "tasks_completed": 0,
            "tasks_total": len(self.planner.tasks),
            "completion_rate": 0.0,
            "total_episode_time": time.time() - start_time,
            "completion_times": [],
        }


def run_centralized_episode(scenario: dict, seed: int, max_steps: int = 5000) -> dict:
    """Run single centralized episode."""
    runner = CentralizedBenchmark({})
    runner.setup(scenario, seed)
    return runner.run_episode(scenario)


def run_decentralized_episode(scenario: dict, seed: int, max_steps: int = 5000) -> dict:
    """Run single decentralized episode."""
    import time
    import numpy as np
    from sim2d.multi_robot import create_multi_robot_sim
    from sim2d.arena import Arena2D, Obstacle2D, ObstacleType
    from sim2d.config import get_config2d
    
    np.random.seed(seed)
    
    # Create simulation
    sim = create_multi_robot_sim(
        num_robots=scenario["num_robots"],
        formation=scenario["formation"],
        spacing=scenario["spacing"]
    )
    
    # Run scenario if specified
    if "scenario" in scenario:
        history = sim.run_scenario(scenario["scenario"], scenario.get("duration", 10.0))
    else:
        # Default: run for duration with zero commands
        print(f"Running idle simulation for {scenario.get('duration', 10.0)}s...")
        for _ in range(int(scenario.get("duration", 10.0) / sim.dt)):
            sim.step()
    
    # Print final states
    print("\nFinal Robot States:")
    print("-" * 80)
    print(f"{'ID':>3} | {'X':>8} | {'Y':>8} | {'Theta':>8} | {'V':>6} | {'Omega':>6} | {'Coll':>4}")
    print("-" * 80)
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        v, w = rd.robot.get_velocity()
        print(f"{i:3d} | {x:8.3f} | {y:8.3f} | {np.degrees(th):8.1f} | {v:6.3f} | {np.degrees(w):6.1f} | {rd.collision_count:4d}")
    
    # Print sensor/occupancy summary
    print("\nSensor & Occupancy Summary:")
    print("-" * 60)
    for i, rd in enumerate(sim.robots):
        if rd.last_reading:
            reading = rd.last_reading
            hits = np.sum(reading.ranges < reading.max_range)
            occ_cells = len(rd.occupancy.get_occupied_cells())
            free_cells = len(rd.occupancy.get_free_cells())
            print(f"  Robot {i}: {hits}/{reading.num_rays} rays hitting, "
                  f"{occ_cells} occupied cells, {free_cells} free cells")
        else:
            print(f"  Robot {i}: No sensor data yet")
    
    # Demonstrate decentralized observations
    print("\nDecentralized Observations (what each robot sees):")
    print("-" * 60)
    observations = sim.get_decentralized_observations()
    for i, obs in enumerate(observations):
        print(f"  Robot {i}: keys = {list(obs.keys())}")
        if 'ranges' in obs:
            print(f"    ranges shape: {obs['ranges'].shape}")
        if 'occupancy' in obs:
            print(f"    occupancy shape: {obs['occupancy'].shape}, "
                  f"range: [{obs['occupancy'].min():.3f}, {obs['occupancy'].max():.3f}]")
    
    print("\n=== Headless demo complete ===")
    return 0


if __name__ == "__main__":
    import sys
    
    # Quick test
    import numpy as np
    
    scenario = {
        "name": "test",
        "num_robots": 3,
        "formation": "line",
        "spacing": 1.5,
        "task_positions": [(2.0, 0.0), (-2.0, 0.0), (0.0, 2.0)],
        "obstacles": [],
        "max_steps": 100,
        "seed": 42,
    }
    
    result = run_decentralized_episode(scenario, 42, 100)
    print(f"Result: {result}")