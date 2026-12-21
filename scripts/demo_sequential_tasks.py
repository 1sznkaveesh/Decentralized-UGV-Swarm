#!/usr/bin/env python3
"""
Sequential Tasks Demo - Swarm completes multiple tasks one by one.

Shows decentralized task queue: tasks are discovered, auctioned, and completed sequentially.
"""

import sys
import time
import numpy as np

sys.path.insert(0, '/home/kaveesh/Swarm_System')

from sim2d.multi_robot import create_multi_robot_sim
from controllers.goal_directed import GoalDirectedController


def run_sequential_demo():
    """Run sequential task completion demo."""
    
    print("=" * 60)
    print("SEQUENTIAL TASKS DEMO - Task Queue Completion")
    print("=" * 60)
    
    # Create simulation with 3 robots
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
    
    # Define a sequence of 4 tasks at different locations
    # Robots will bid and complete them one by one
    task_sequence = [
        ("task_A", np.array([3.0, 0.0])),    # Right
        ("task_B", np.array([-3.0, 0.0])),   # Left
        ("task_C", np.array([0.0, 3.0])),    # Top
        ("task_D", np.array([0.0, -3.0])),   # Bottom
    ]
    
    print(f"\nRobots: 3 at (-2.0, 0), (0.0, 0), (2.0, 0)")
    print(f"Task queue: {len(task_sequence)} tasks")
    for name, pos in task_sequence:
        print(f"  {name}: ({pos[0]:.1f}, {pos[1]:.1f})")
    
    # Discover all tasks at once (Robot 0 broadcasts)
    print("\n📡 Robot 0 discovering all tasks...")
    for name, pos in task_sequence:
        sim.robots[0].task_allocator.discover_task(name, pos)
    
    print("🏁 Starting sequential task completion...")
    print("-" * 60)
    
    start_time = time.time()
    completed = {}
    max_steps = 3000
    
    for step in range(max_steps):
        sim.step()
        
        # Check completions
        for i, rd in enumerate(sim.robots):
            if rd.task_allocator:
                for task in rd.task_allocator.get_my_tasks():
                    if task.task_id not in completed:
                        robot_pos = np.array(rd.robot.get_pose()[:2])
                        dist = np.linalg.norm(robot_pos - task.position)
                        if dist < 0.4:
                            elapsed = time.time() - start_time
                            completed[task.task_id] = (i, elapsed, dist)
                            print(f"  ✅ {task.task_id} done by Robot {i} at t={elapsed:.1f}s (dist={dist:.2f}m)")
        
        # Progress
        if step % 150 == 0 and step > 0:
            elapsed = time.time() - start_time
            active = [(i, rd.task_allocator.get_my_tasks()[0].task_id) 
                     for i, rd in enumerate(sim.robots) if rd.task_allocator.get_my_tasks()]
            active_str = ", ".join([f"R{i}:{tid}" for i, tid in active]) or "none"
            print(f"  ⏱️ t={elapsed:.1f}s | Done: {len(completed)}/{len(task_sequence)} | Active: {active_str}")
        
        if len(completed) >= len(task_sequence):
            print(f"\n🎉 ALL {len(task_sequence)} TASKS COMPLETED!")
            break
        
        if time.time() - start_time > 30.0:
            print(f"\n⏱️ Timeout")
            break
    
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Total time: {total_time:.1f}s")
    print(f"Completed: {len(completed)}/{len(task_sequence)}")
    
    for task_id, (robot_id, t, dist) in completed.items():
        print(f"  {task_id}: Robot {robot_id} in {t:.1f}s")
    
    print("\nFinal positions:")
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        my_tasks = rd.task_allocator.get_my_tasks()
        status = "idle" if not my_tasks else my_tasks[0].task_id
        print(f"  Robot {i}: ({x:.2f}, {y:.2f}) θ={np.degrees(th):.0f}° - {status}")
    
    print("\n" + "=" * 60)
    return len(completed) == len(task_sequence)


if __name__ == "__main__":
    success = run_sequential_demo()
    sys.exit(0 if success else 1)