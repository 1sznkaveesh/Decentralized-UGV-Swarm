#!/usr/bin/env python3
"""
Collective Task Demo with GUI Viewer - Swarm completes distributed tasks together.

Shows a decentralized swarm of 3 robots discovering tasks via communication,
allocating them through local auctions, and navigating to complete them.
Runs with the interactive GUI viewer.
"""

import sys
import time
import numpy as np

# Add project root to path
sys.path.insert(0, '/home/kaveesh/Swarm_System')

from sim2d.multi_robot import create_multi_robot_sim
from sim2d.viewer import Viewer2D, ViewerConfig
from controllers.goal_directed import GoalDirectedController


def run_collective_task_gui():
    """Run collective task demo with GUI viewer."""
    
    print("=" * 60)
    print("COLLECTIVE TASK DEMO - GUI Viewer")
    print("=" * 60)
    
    # Create simulation with 3 robots in line formation
    sim = create_multi_robot_sim(num_robots=3, formation='line', spacing=2.0)
    
    # Clear default obstacles for clean demo
    sim.arena.obstacles.clear()
    
    # Replace controllers with pure GoalDirectedController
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
    
    print("🏁 Starting simulation with GUI viewer...")
    print("\n" + "=" * 60)
    print("GUI CONTROLS:")
    print("  SPACE     - Pause/Resume")
    print("  1-5       - Select robot 0-4")
    print("  W/S       - Forward/Backward (selected robot)")
    print("  A/D       - Rotate Left/Right (selected robot)")
    print("  X         - Stop selected robot")
    print("  R         - Reset simulation")
    print("  F         - Cycle formation")
    print("  V         - Toggle velocity vectors")
    print("  Y         - Toggle sensor rays (87° FOV)")
    print("  O         - Toggle occupancy grid")
    print("  T         - Toggle trajectories")
    print("  +/-       - Increase/decrease simulation speed")
    print("  STEP      - Single step (when paused)")
    print("  ESC/Q     - Quit")
    print("=" * 60)
    
    # Create viewer
    viewer_config = ViewerConfig(window_width=1200, window_height=900)
    viewer = Viewer2D(sim, config=viewer_config)
    
    # Track completion
    completed_tasks = {}
    task_completion_times = {}
    start_time = time.time()
    running = True
    
    def check_completion():
        """Check if tasks are completed."""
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
    
    def print_progress():
        """Print progress to console."""
        if sim.step_count % 100 == 0 and sim.step_count > 0:
            elapsed = time.time() - start_time
            active_robots = sum(1 for rd in sim.robots if rd.task_allocator.get_my_tasks())
            print(f"  ⏱️  t={elapsed:.1f}s | Completed: {len(completed_tasks)}/{len(task_positions)} | Active robots: {active_robots}")
    
    def check_all_done():
        """Check if all tasks done."""
        return len(completed_tasks) >= len(task_positions)
    
    # Override viewer's step function to add our logic
    original_step = sim.step
    def step_with_checks():
        result = original_step()
        check_completion()
        print_progress()
        return result
    
    sim.step = step_with_checks
    
    # Run viewer (this blocks until window closed)
    viewer.run()
    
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
    return len(completed_tasks) == len(task_positions)


if __name__ == "__main__":
    success = run_collective_task_gui()
    sys.exit(0 if success else 1)