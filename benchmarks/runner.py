"""
Benchmark runner for comparing centralized vs decentralized approaches.
"""

import json
import time
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Any, Callable
from pathlib import Path
from datetime import datetime
from enum import Enum
import uuid

from sim2d.multi_robot import MultiRobotSim2D, create_multi_robot_sim
from sim2d.arena import Arena2D, Obstacle2D, ObstacleType
from sim2d.config import get_config2d

# Import scenarios
from benchmarks.scenarios import (
    ALL_SCENARIOS, get_scenario, create_arena_from_scenario, 
    create_scenario_simulation
)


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


@dataclass
class ExperimentConfig:
    """Configuration for a benchmark experiment."""
    scenario_name: str
    architecture: str  # "centralized" or "decentralized"
    num_robots: int
    num_tasks: int
    seed: int
    max_steps: int
    timeout: float
    formation: str
    spacing: float
    task_positions: List[Tuple[float, float]]
    obstacles: List[Dict]
    seed: int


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
    
    # Add tasks
    if "task_positions" in scenario:
        for i, pos in enumerate(scenario["task_positions"]):
            sim.robots[0].task_allocator.discover_task(f"task_{i}", np.array(pos, dtype=np.float32))
    
    # Run
    start_time = time.time()
    task_completed = {}
    start_time = time.time()
    
    for step in range(scenario.get("max_steps", 5000)):
        sim.step()
        
        # Check completions
        for i, rd in enumerate(sim.robots):
            if rd.task_allocator:
                for task in rd.task_allocator.get_my_tasks():
                    if task.task_id not in task_completed:
                        pos = np.array(rd.robot.get_pose()[:2])
                        if np.linalg.norm(pos - task.position) < 0.2:
                            task_completed[task.task_id] = time.time() - start_time
        
        if len(task_completed) >= len(scenario.get("task_positions", [])):
            break
        
        if time.time() - start_time > scenario.get("timeout", 60.0):
            break
    
    # Collect metrics
    return {
        "tasks_completed": len(task_completed),
        "tasks_total": len(scenario.get("task_positions", [])),
        "completion_rate": len(task_completed) / max(1, len(scenario.get("task_positions", []))),
        "total_episode_time": time.time() - start_time,
        "completion_times": list(task_completed.values()),
    }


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
    
    # Add tasks
    if "task_positions" in scenario:
        for i, pos in enumerate(scenario["task_positions"]):
            sim.robots[0].task_allocator.discover_task(f"task_{i}", np.array(pos, dtype=np.float32))
    
    # Run
    start_time = time.time()
    task_completed = {}
    start_time = time.time()
    
    for step in range(scenario.get("max_steps", 5000)):
        sim.step()
        
        # Check completions
        for i, rd in enumerate(sim.robots):
            if rd.task_allocator:
                for task in rd.task_allocator.get_my_tasks():
                    if task.task_id not in task_completed:
                        pos = np.array(rd.robot.get_pose()[:2])
                        if np.linalg.norm(pos - task.position) < 0.2:
                            task_completed[task.task_id] = time.time() - start_time
        
        if len(task_completed) >= len(scenario.get("task_positions", [])):
            break
        
        if time.time() - start_time > scenario.get("timeout", 60.0):
            break
    
    # Collect metrics
    return {
        "tasks_completed": len(task_completed),
        "tasks_total": len(scenario.get("task_positions", [])),
        "completion_rate": len(task_completed) / max(1, len(scenario.get("task_positions", []))),
        "total_episode_time": time.time() - start_time,
        "completion_times": list(task_completed.values()),
    }


def run_centralized_episode(scenario: dict, seed: int, max_steps: int = 5000) -> dict:
    """Run single centralized episode."""
    # TODO: Implement centralized runner
    return {}


if __name__ == "__main__":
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