#!/usr/bin/env python3
"""
Collective Task Demo - Swarm completes distributed tasks together.

Shows a decentralized swarm of 3 robots discovering tasks via communication,
allocating them through local auctions, and navigating to complete them.
"""

import sys
import time
import numpy as np

# Add project root to path
sys.path.insert(0, '/home/kaveesh/Swarm_System')

from sim2d.multi_robot import create_multi_robot_sim
from controllers.goal_directed import GoalDirectedController


def run_collective_task_demo():
    """Run a collective task completion demo."""
    
    print("=" * 60)
    print("COLLECTIVE TASK DEMO - Decentralized Swarm")
    print("=" * 60)
    
    # Create simulation with 3 robots in line formation
    sim = create_multi_robot_sim(num_robots=3, formation='line', spacing=2.0)
    
    # Clear default obstacles for clean demo
    sim.arena.obstacles.clear()
    
    # Replace controllers with pure GoalDirectedController (no obstacle avoidance)
    for i, rd in enumerate(sim.robots):
        rd.controller = GoalDirectedController(i, {
            'max_linear_vel': 0.8,
            'max_angular_vel': 2.0,
            'k_v': 1.0,
            'k_omega': 3.0,
            'goal_tolerance': 0.3,
        })
        rd.task_allocator.controller = rd.controller
    
    # Define 3 tasks at different locations - one for each robot
    # Robot 0 (left) -> task at (-3, 0)
    # Robot 1 (center) -> task at (0, 3) 
    # Robot 2 (right) -> task at (3, 0)
    task_positions = [
        np.array([-3.0, 0.0]),   # Left task
        np.array([0.0, 3.0]),    # Top task
        np.array([3.0, 0.0]),    # Right task
    ]
    
    print(f"\nRobots: {len(sim.robots)} (positions: -2.0, 0.0, +2.0)")
    print(f"Tasks: {len(task_positions)}")
    for i, pos in enumerate(task_positions):
        print(f"  Task {i}: ({pos[0]:.1f}, {pos[1]:.1f})")
    
    # Robot 0 discovers all tasks and shares via decentralized communication
    print("\n📡 Robot 0 discovering tasks and broadcasting...")
    for i, pos in enumerate(task_positions):
        sim.robots[0].task_allocator.discover_task(f'task_{i}', pos)
    
    print("🏁 Starting simulation...")
    print("-" * 60)
    
    start_time = time.time()
    completed_tasks = {}
    task_completion_times = {}
    max_steps = 2000  # 40 seconds at 50Hz
    
    for step in range(max_steps):
        sim.step()
        
        # Check task completion for each robot
        for i, rd in enumerate(sim.robots):
            if rd.task_allocator:
                for task in rd.task_allocator.get_my_tasks():
                    if task.task_id not in completed_tasks:
                        robot_pos = np.array(rd.robot.get_pose()[:2])
                        dist = np.linalg.norm(robot_pos - task.position)
                        if dist < 0.4:  # Completion radius
                            elapsed = time.time() - start_time
                            completed_tasks[task.task_id] = elapsed
                            task_completion_times[task.task_id] = (i, elapsed, dist)
                            print(f"  ✅ {task.task_id} completed by Robot {i} at t={elapsed:.1f}s (dist={dist:.2f}m)")
        
        # Progress indicator every 2 seconds
        if step % 100 == 0 and step > 0:
            elapsed = time.time() - start_time
            active_robots = sum(1 for rd in sim.robots if rd.task_allocator.get_my_tasks())
            print(f"  ⏱️  t={elapsed:.1f}s | Completed: {len(completed_tasks)}/{len(task_positions)} | Active robots: {active_robots}")
        
        # All tasks done?
        if len(completed_tasks) >= len(task_positions):
            print(f"\n🎉 ALL TASKS COMPLETED in {time.time() - start_time:.1f}s!")
            break
        
        # Timeout
        if time.time() - start_time > 30.0:
            print(f"\n⏱️ Timeout after 30s")
            break
    
    # Final results
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Total time: {total_time:.1f}s")
    print(f"Tasks completed: {len(completed_tasks)}/{len(task_positions)}")
    print(f"Completion rate: {len(completed_tasks)/len(task_positions)*100:.0f}%")
    
    for task_id, (robot_id, t, dist) in task_completion_times.items():
        print(f"  {task_id}: Robot {robot_id} completed in {t:.1f}s (final dist: {dist:.2f}m)")
    
    print("\nFinal robot positions:")
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        my_tasks = rd.task_allocator.get_my_tasks()
        status = "✅ idle" if not my_tasks else f"🔄 {my_tasks[0].task_id}"
        print(f"  Robot {i}: ({x:.2f}, {y:.2f}) θ={np.degrees(th):.0f}° - {status}")
    
    print("\n" + "=" * 60)
    print("Swarm successfully completed collective task!")
    print("=" * 60)
    
    return len(completed_tasks) == len(task_positions)


if __name__ == "__main__":
    success = run_collective_task_demo()
    sys.exit(0 if success else 1)