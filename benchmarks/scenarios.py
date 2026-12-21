"""
Benchmark scenarios for comparing centralized vs decentralized approaches.

Defines reproducible scenarios with fixed seeds for fair comparison.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
from sim2d.arena import Arena2D, Obstacle2D, ObstacleType
from sim2d.multi_robot import MultiRobotSim2D
from baselines.centralized_astar import CentralizedAStarPlanner, CentralizedTask, CentralizedBlock, CentralizedRobot, CentralizedAStarPlanner, GreedyTaskAllocator
from sim2d.multi_robot import MultiRobotSim2D
from sim2d.config import get_config2d
from sim2d.arena import Arena2D, Obstacle2D, ObstacleType
import numpy as np


@dataclass
class ScenarioConfig:
    """Configuration for a benchmark scenario."""
    name: str
    num_robots: int
    formation: str
    spacing: float
    num_tasks: int
    task_positions: List[Tuple[float, float]]
    obstacle_config: Optional[Dict] = None
    max_steps: int = 5000  # max simulation steps
    timeout: float = 60.0  # seconds
    seed: int = 42
    
    
# ============================================================
# SCENARIO A: Simple Task Distribution
# ============================================================

SCENARIO_A = {
    "name": "simple_distribution",
    "description": "Low obstacle density, tasks well distributed",
    "num_robots": 3,
    "formation": "line",
    "spacing": 2.0,
    "num_tasks": 3,
    "task_positions": [(3.0, 0.0), (-3.0, 0.0), (0.0, 3.0)],
    "obstacles": [],
    "max_steps": 3000,
    "timeout": 30.0,
    "seed": 42,
}


# ============================================================
# SCENARIO B: Dense Obstacles
# ============================================================

SCENARIO_B = {
    "name": "dense_obstacles",
    "description": "Dense obstacles, tasks around obstacles",
    "num_robots": 3,
    "formation": "line",
    "spacing": 2.0,
    "num_tasks": 3,
    "task_positions": [(2.5, 0.0), (-2.5, 0.0), (0.0, 2.5)],
    "obstacles": [
        {"type": "box", "position": [1.0, 0.0], "size": [1.0, 1.0]},
        {"type": "box", "position": [-1.0, 0.0], "size": [1.0, 1.0]},
        {"type": "circle", "position": [0.0, 1.5], "size": [0.5]},
        {"type": "circle", "position": [0.0, -1.5], "size": [0.5]},
    ],
    "max_steps": 5000,
    "timeout": 60.0,
    "seed": 42,
}


# ============================================================
# SCENARIO C: Unequal Task Distribution
# ============================================================

SCENARIO_C = {
    "name": "unequal_tasks",
    "description": "Tasks clustered on one side",
    "num_robots": 3,
    "formation": "line",
    "spacing": 2.0,
    "num_tasks": 4,
    "task_positions": [(3.0, 0.0), (3.5, 0.5), (2.5, -0.5), (-3.0, 0.0)],
    "obstacles": [
        {"type": "box", "position": [0.0, 1.5], "size": [2.0, 0.5]},
        {"type": "circle", "position": [-1.5, -1.0], "size": [0.8]},
    ],
    "max_steps": 5000,
    "timeout": 60.0,
    "seed": 42,
}


# ============================================================
# SCENARIO D: Narrow Passage
# ============================================================

SCENARIO_D = {
    "name": "narrow_passage",
    "description": "Robots must navigate through narrow corridor",
    "num_robots": 3,
    "formation": "line",
    "spacing": 1.0,
    "num_tasks": 2,
    "task_positions": [(4.0, 0.0), (-4.0, 0.0)],
    "obstacles": [
        # Create narrow corridor
        {"type": "box", "position": [0.0, 1.5], "size": [5.0, 0.3]},
        {"type": "box", "position": [0.0, -1.5], "size": [5.0, 0.3]},
    ],
    "max_steps": 5000,
    "timeout": 60.0,
    "seed": 42,
}


# ============================================================
# SCENARIO E: Variable Robot Count
# ============================================================

def create_variable_robot_scenario(num_robots: int, base_scenario: dict) -> dict:
    """Create scenario with variable robot count."""
    scenario = base_scenario.copy()
    scenario["num_robots"] = num_robots
    if num_robots == 2:
        scenario["formation"] = "line"
        scenario["spacing"] = 2.0
    elif num_robots == 4:
        scenario["formation"] = "grid"
        scenario["spacing"] = 1.5
    elif num_robots == 5:
        scenario["formation"] = "grid"
        scenario["spacing"] = 1.2
    return scenario


SCENARIO_E_2 = {"name": "e_2_robots", **create_variable_robot_scenario(2, SCENARIO_A)}
SCENARIO_E_4 = {"name": "e_4_robots", **create_variable_robot_scenario(4, SCENARIO_A)}
SCENARIO_E_5 = {"name": "e_5_robots", **create_variable_robot_scenario(5, SCENARIO_A)}


# ============================================================
# SCENARIO F: Variable Task Count
# ============================================================

def create_variable_task_scenario(num_tasks: int, base_scenario: dict) -> dict:
    """Create scenario with variable task count."""
    scenario = base_scenario.copy()
    scenario["num_tasks"] = num_tasks
    # Generate task positions in a circle
    positions = []
    for i in range(num_tasks):
        angle = 2 * np.pi * i / num_tasks
        r = 3.0
        positions.append((r * np.cos(angle), r * np.sin(angle)))
    scenario["task_positions"] = positions
    scenario["num_tasks"] = num_tasks
    return scenario


SCENARIO_F_1 = {"name": "f_1_task", **create_variable_task_scenario(1, SCENARIO_A)}
SCENARIO_F_3 = {"name": "f_3_tasks", **create_variable_task_scenario(3, SCENARIO_A)}
SCENARIO_F_5 = {"name": "f_5_tasks", **create_variable_task_scenario(5, SCENARIO_A)}


# ============================================================
# SCENARIO G: Communication Degradation
# ============================================================

SCENARIO_G_1 = {
    "name": "g_full_comm",
    "description": "Full communication range",
    "base_scenario": SCENARIO_B,
    "comm_range": 10.0,
    "packet_loss": 0.0,
    "delay_mean": 0.0,
}

SCENARIO_G_2 = {
    "name": "g_limited_comm",
    "description": "Limited communication range",
    "base_scenario": SCENARIO_B,
    "comm_range": 2.0,
    "packet_loss": 0.0,
    "delay_mean": 0.0,
}

SCENARIO_G_3 = {
    "name": "g_packet_loss",
    "description": "Packet loss in communication",
    "base_scenario": SCENARIO_B,
    "comm_range": 5.0,
    "packet_loss": 0.2,
    "delay_mean": 0.0,
}

SCENARIO_G_4 = {
    "name": "g_no_comm",
    "description": "No communication",
    "base_scenario": SCENARIO_B,
    "comm_range": 0.0,
    "packet_loss": 1.0,
    "delay_mean": 0.0,
}


# ============================================================
# All Scenarios Registry
# ============================================================

ALL_SCENARIOS = {
    "A_simple": SCENARIO_A,
    "B_dense": SCENARIO_B,
    "C_unequal": SCENARIO_C,
    "D_passage": SCENARIO_D,
    "E_2robots": SCENARIO_E_2,
    "E_4robots": SCENARIO_E_4,
    "E_5robots": SCENARIO_E_5,
    "F_1task": SCENARIO_F_1,
    "F_3tasks": SCENARIO_F_3,
    "F_5tasks": SCENARIO_F_5,
    "G_full_comm": SCENARIO_G_1,
    "G_limited": SCENARIO_G_2,
    "G_loss": SCENARIO_G_3,
    "G_no_comm": SCENARIO_G_4,
}


def get_scenario(name: str) -> dict:
    """Get scenario configuration by name."""
    if name in ALL_SCENARIOS:
        return ALL_SCENARIOS[name].copy()
    
    # Handle parameterized scenarios
    if name.startswith("E_"):
        num = int(name.split("_")[1].replace("robots", ""))
        return create_variable_robot_scenario(num, SCENARIO_A)
    elif name.startswith("F_"):
        num = int(name.split("_")[1].replace("tasks", ""))
        return create_variable_task_scenario(num, SCENARIO_A)
    elif name.startswith("G_"):
        return ALL_SCENARIOS[name].copy()
    
    raise ValueError(f"Unknown scenario: {name}")


def list_scenarios() -> List[str]:
    """List all available scenario names."""
    return list(ALL_SCENARIOS.keys())


def create_arena_from_scenario(scenario: dict) -> Arena2D:
    """Create arena from scenario config."""
    config = get_config2d()
    arena_config = config.arena
    
    # Create arena
    arena = Arena2D(arena_config)
    
    # Add obstacles from scenario
    if "obstacles" in scenario:
        arena.clear_obstacles()
        for obs_data in scenario["obstacles"]:
            obs_type = ObstacleType(obs_data["type"])
            position = np.array(obs_data["position"], dtype=np.float32)
            size = np.array(obs_data["size"], dtype=np.float32)
            color = tuple(obs_data.get("color", [0.6, 0.3, 0.3]))
            
            from sim2d.arena import Obstacle2D, ObstacleType
            arena.add_obstacle(ObstacleType(obs_type), position, size, color)
    
    return arena


def create_scenario_simulation(scenario: dict) -> MultiRobotSim2D:
    """Create a MultiRobotSim2D from scenario config."""
    arena = create_arena_from_scenario(scenario)
    
    sim = MultiRobotSim2D(
        num_robots=scenario["num_robots"],
        formation=scenario["formation"],
        spacing=scenario["spacing"],
        arena=arena
    )
    
    # Add tasks
    if "task_positions" in scenario:
        for i, pos in enumerate(scenario["task_positions"]):
            task_id = f"task_{i}"
            position = np.array(pos, dtype=np.float32)
            sim.robots[0].task_allocator.discover_task(f"task_{i}", position)
    
    return sim