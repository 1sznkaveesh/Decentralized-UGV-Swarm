#!/usr/bin/env python3
"""
Task Queue Demo with GUI - Tasks discovered and completed sequentially.

Each task is discovered only after the previous one is completed.
Shows proper decentralized task queue behavior with GUI.
"""

import sys
import time
import numpy as np

sys.path.insert(0, '/home/kaveesh/Swarm_System')

from sim2d.multi_robot import create_multi_robot_sim
from sim2d.viewer import Viewer2D, ViewerConfig
from controllers.goal_directed import GoalDirectedController


def run_task_queue_gui():
    """Run sequential task queue demo with GUI."""
    
    print("=" * 60)
    print("TASK QUEUE DEMO - GUI Viewer")
    print("=" * 60)
    
    sim = create_multi_robot_sim(num_robots=3, formation='line', spacing=2.0)
    sim.arena.obstacles.clear()
    
    for i, rd in enumerate(sim.robots):
        rd.controller = GoalDirectedController(i, {
            'max_linear_vel': 0.8,
            'max_angular_vel': 2.0,
            'k_v': 1.0,
            'k_omega': 3.0,
            'goal_tolerance': 0.3,
        })
        rd.task_allocator.controller = rd.controller
    
    # Task queue - discovered one at a time
    task_queue = [
        ("task_1", np.array([3.0, 0.0])),
        ("task_2", np.array([-3.0, 0.0])),
        ("task_3", np.array([0.0, 3.0])),
        ("task_4", np.array([0.0, -3.0])),
    ]
    
    print(f"\nRobots: 3 at (-2.0, 0), (0.0, 0), (2.0, 0)")
    print(f"Task queue: {len(task_queue)} tasks (discovered sequentially)")
    
    start_time = time.time()
    completed = {}
    current_task_idx = 0
    
    # Discover first task
    name, pos = task_queue[0]
    sim.robots[0].task_allocator.discover_task(name, pos)
    print(f"\n📡 Discovered {name} at ({pos[0]:.1f}, {pos[1]:.1f})")
    print("🏁 Starting with GUI viewer...")
    print("-" * 60)
    
    # Create viewer
    viewer_config = ViewerConfig(window_width=1200, window_height=900)
    viewer = Viewer2D(sim, config=viewer_config)
    
    def check_completion():
        """Check if current task is completed."""
        nonlocal current_task_idx
        current_task_name = task_queue[current_task_idx][0]
        for i, rd in enumerate(sim.robots):
            if rd.task_allocator:
                for task in rd.task_allocator.get_my_tasks():
                    if task.task_id == current_task_name and task.task_id not in completed:
                        robot_pos = np.array(rd.robot.get_pose()[:2])
                        dist = np.linalg.norm(robot_pos - task.position)
                        if dist < 0.4:
                            elapsed = time.time() - start_time
                            completed[task.task_id] = (i, elapsed, dist)
                            print(f"  ✅ {task.task_id} done by Robot {i} at t={elapsed:.1f}s")
                            
                            # Discover next task
                            current_task_idx += 1
                            if current_task_idx < len(task_queue):
                                next_name, next_pos = task_queue[current_task_idx]
                                sim.robots[0].task_allocator.discover_task(next_name, next_pos)
                                print(f"  📡 Discovered {next_name} at ({next_pos[0]:.1f}, {next_pos[1]:.1f})")
                            else:
                                print(f"\n🎉 ALL TASKS COMPLETED!")
                            break
    
    def print_progress():
        """Print progress."""
        if sim.step_count % 100 == 0 and sim.step_count > 0:
            elapsed = time.time() - start_time
            active = [(i, rd.task_allocator.get_my_tasks()[0].task_id) 
                     for i, rd in enumerate(sim.robots) if rd.task_allocator.get_my_tasks()]
            active_str = ", ".join([f"R{i}:{tid}" for i, tid in active]) or "none"
            print(f"  ⏱️ t={elapsed:.1f}s | Done: {len(completed)}/{len(task_queue)} | Active: {active_str}")
    
    # Override step to add checks
    original_step = sim.step
    def step_with_checks():
        result = original_step()
        check_completion()
        print_progress()
        return result
    sim.step = step_with_checks
    
    # Run viewer
    viewer.run()
    
    # Final results
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Total time: {total_time:.1f}s")
    print(f"Completed: {len(completed)}/{len(task_queue)}")
    
    for task_id, (robot_id, t, dist) in completed.items():
        print(f"  {task_id}: Robot {robot_id} in {t:.1f}s")
    
    print("\nFinal positions:")
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        my_tasks = rd.task_allocator.get_my_tasks()
        status = "idle" if not my_tasks else my_tasks[0].task_id
        print(f"  Robot {i}: ({x:.2f}, {y:.2f}) θ={np.degrees(th):.0f}° - {status}")
    
    print("\n" + "=" * 60)
    return len(completed) == len(task_queue)


if __name__ == "__main__":
    success = run_task_queue_gui()
    sys.exit(0 if success else 1)