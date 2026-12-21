#!/usr/bin/env python3
"""
Simple Task Demo - One task, closest robot completes it.

Shows decentralized task discovery, auction, and completion.
"""

import sys
import time
import numpy as np

sys.path.insert(0, '/home/kaveesh/Swarm_System')

from sim2d.multi_robot import create_multi_robot_sim
from controllers.goal_directed import GoalDirectedController


def run_simple_task_demo():
    """Run a simple single-task completion demo."""
    
    print("=" * 60)
    print("SIMPLE TASK DEMO - Decentralized Task Allocation")
    print("=" * 60)
    
    # Create simulation with 3 robots in line formation
    sim = create_multi_robot_sim(num_robots=3, formation='line', spacing=2.0)
    sim.arena.obstacles.clear()
    
    # Use GoalDirectedController for all robots
    for i, rd in enumerate(sim.robots):
        rd.controller = GoalDirectedController(i, {
            'max_linear_vel': 0.8,
            'max_angular_vel': 2.0,
            'k_v': 1.0,
            'k_omega': 3.0,
            'goal_tolerance': 0.3,
        })
        rd.task_allocator.controller = rd.controller
    
    # Single task at (3, 0) - closest to Robot 2 (at x=2.0)
    task_pos = np.array([3.0, 0.0])
    
    print(f"\nRobots: 3 at positions (-2.0, 0), (0.0, 0), (2.0, 0)")
    print(f"Task: Single task at ({task_pos[0]:.1f}, {task_pos[1]:.1f})")
    print("Expected: Robot 2 (closest) wins auction and completes task")
    
    # Robot 0 discovers task and broadcasts
    print("\n📡 Robot 0 discovering task and broadcasting auction...")
    sim.robots[0].task_allocator.discover_task('task_0', task_pos)
    
    print("🏁 Starting simulation...")
    print("-" * 60)
    
    start_time = time.time()
    completed = False
    winner_robot = None
    max_steps = 1500
    
    for step in range(max_steps):
        sim.step()
        
        # Check completion
        for i, rd in enumerate(sim.robots):
            if rd.task_allocator:
                for task in rd.task_allocator.get_my_tasks():
                    robot_pos = np.array(rd.robot.get_pose()[:2])
                    dist = np.linalg.norm(robot_pos - task.position)
                    if dist < 0.4:
                        elapsed = time.time() - start_time
                        completed = True
                        winner_robot = i
                        print(f"  ✅ Task completed by Robot {i} at t={elapsed:.1f}s (dist={dist:.2f}m)")
                        break
        
        # Progress
        if step % 100 == 0 and step > 0:
            elapsed = time.time() - start_time
            # Show which robot has the task
            for i, rd in enumerate(sim.robots):
                my_tasks = rd.task_allocator.get_my_tasks()
                if my_tasks:
                    x, y, th = rd.robot.get_pose()
                    print(f"  ⏱️ t={elapsed:.1f}s | Robot {i} has task, pos=({x:.2f}, {y:.2f}), θ={np.degrees(th):.0f}°")
        
        if completed:
            break
        
        if time.time() - start_time > 20.0:
            print(f"\n⏱️ Timeout")
            break
    
    # Results
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Total time: {total_time:.1f}s")
    if completed:
        print(f"✅ Task completed by Robot {winner_robot}")
    else:
        print("❌ Task not completed")
    
    print("\nFinal positions:")
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        my_tasks = rd.task_allocator.get_my_tasks()
        status = "idle" if not my_tasks else f"has {my_tasks[0].task_id}"
        print(f"  Robot {i}: ({x:.2f}, {y:.2f}) θ={np.degrees(th):.0f}° - {status}")
    
    print("\n" + "=" * 60)
    return completed


if __name__ == "__main__":
    success = run_simple_task_demo()
    sys.exit(0 if success else 1)