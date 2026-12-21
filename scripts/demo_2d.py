#!/usr/bin/env python3
"""
Interactive 2D Multi-Robot Demonstration

Launches a Pygame-based interactive viewer for the 2D multi-robot simulation.
Allows real-time control of individual robots, sensor inspection, and scenario execution.

Usage:
    python scripts/demo_2d.py [--robots N] [--formation {line,circle,grid,random}] [--spacing S]
    
Controls (in viewer window):
    SPACE           - Pause/Resume simulation
    1-5             - Select robot 0-4
    W/S             - Forward/Backward (selected robot)
    A/D             - Rotate Left/Right (selected robot)
    X               - Stop selected robot
    R               - Reset simulation to formation
    F               - Cycle formation (line/circle/grid/random)
    V               - Toggle velocity vectors
    Y               - Toggle sensor rays
    O               - Toggle occupancy grid overlay
    T               - Toggle trajectory trails
    +/-             - Increase/decrease simulation speed
    . (period)      - Single step (when paused)
    ESC/Q           - Quit

Scenarios (press key during pause):
    S               - Stationary formation
    M               - Single robot moves (robot 0)
    A               - All robots move independently
    C               - Robots approach center (collision demo)
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sim2d.multi_robot import create_multi_robot_sim
from sim2d.viewer import create_viewer, Viewer2D


def main():
    parser = argparse.ArgumentParser(description='2D Multi-Robot Interactive Demo')
    parser.add_argument('--robots', type=int, default=3, choices=[2,3,4,5],
                       help='Number of robots (2-5)')
    parser.add_argument('--formation', choices=['line', 'circle', 'grid', 'random'], 
                       default='line', help='Initial formation')
    parser.add_argument('--spacing', type=float, default=1.5,
                       help='Spacing between robots in meters')
    parser.add_argument('--headless', action='store_true',
                       help='Run headless demo without viewer')
    parser.add_argument('--scenario', choices=['stationary', 'single_move', 'all_move', 'approach'],
                       help='Run specific scenario headless')
    parser.add_argument('--duration', type=float, default=10.0,
                       help='Scenario duration in seconds')
    args = parser.parse_args()
    
    if args.headless:
        return run_headless_demo(args)
    
    # Check for display
    if 'DISPLAY' not in os.environ and 'WAYLAND_DISPLAY' not in os.environ:
        print("No display available. Use --headless for headless mode.")
        print("Or set DISPLAY environment variable (e.g., export DISPLAY=:0)")
        return 1
    
    print("=" * 60)
    print("2D Multi-Robot Interactive Demo")
    print("=" * 60)
    print(f"Robots: {args.robots}")
    print(f"Formation: {args.formation}")
    print(f"Spacing: {args.spacing}m")
    print()
    
    # Create simulation
    sim = create_multi_robot_sim(args.robots, args.formation, args.spacing)
    
    # Create and run viewer
    viewer = create_viewer(sim)
    
    # Add scenario hotkeys
    original_handle_keydown = viewer._handle_keydown
    
    def extended_handle_keydown(key):
        original_handle_keydown(key)
        
        # Scenario hotkeys (only when paused)
        if viewer.paused:
            if key == pygame.K_s:
                print("Scenario: Stationary formation")
                viewer.sim.set_all_commands([(0.0, 0.0)] * viewer.sim.num_robots)
            elif key == pygame.K_m:
                print("Scenario: Robot 0 moves forward")
                cmds = [(0.0, 0.0)] * viewer.sim.num_robots
                cmds[0] = (1.0, 0.0)
                viewer.sim.set_all_commands(cmds)
            elif key == pygame.K_a:
                print("Scenario: All robots move independently")
                cmds = []
                for i in range(viewer.sim.num_robots):
                    if i % 3 == 0:
                        cmds.append((1.0, 0.0))    # Forward
                    elif i % 3 == 1:
                        cmds.append((0.0, 1.0))    # Rotate left
                    else:
                        cmds.append((0.0, -1.0))   # Rotate right
                viewer.sim.set_all_commands(cmds)
            elif key == pygame.K_c:
                print("Scenario: Robots approach center")
                cmds = []
                for i in range(viewer.sim.num_robots):
                    robot = viewer.sim.robots[i].robot
                    to_center = np.array([-robot.state.x, -robot.state.y])
                    dist = np.linalg.norm(to_center)
                    if dist > 0.5:
                        dir_vec = to_center / dist
                        angle_to_center = np.arctan2(dir_vec[1], dir_vec[0])
                        heading_error = angle_to_center - robot.state.theta
                        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
                        cmds.append((0.5, heading_error * 2.0))
                    else:
                        cmds.append((0.0, 0.0))
                viewer.sim.set_all_commands(cmds)
    
    import pygame
    import numpy as np
    viewer._handle_keydown = extended_handle_keydown
    
    try:
        viewer.run()
    except KeyboardInterrupt:
        print("\nDemo interrupted")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


def run_headless_demo(args) -> int:
    """Run headless demonstration without viewer."""
    import numpy as np
    print("=" * 60)
    print("2D Multi-Robot Headless Demo")
    print("=" * 60)
    print(f"Robots: {args.robots}")
    print(f"Formation: {args.formation}")
    print(f"Spacing: {args.spacing}m")
    if args.scenario:
        print(f"Scenario: {args.scenario}")
    print()
    
    # Create simulation
    sim = create_multi_robot_sim(args.robots, args.formation, args.spacing)
    
    # Run scenario if specified
    if args.scenario:
        print(f"Running scenario: {args.scenario} for {args.duration}s...")
        history = sim.run_scenario(args.scenario, args.duration)
        print(f"Completed {len(history)} steps")
    else:
        # Default: run for duration with zero commands
        print(f"Running idle simulation for {args.duration}s...")
        for _ in range(int(args.duration / sim.dt)):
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
    sys.exit(main())