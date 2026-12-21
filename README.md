# Swarm_System

## Decentralized grid swarm (`gridswarm/`)

Bots move on a grid of 10 cm cells, like line followers. Each bot has a depth camera and converts range and bearing into grid cells itself. Every bot broadcasts what it sees. A bot can reach a goal it cannot see when the others tell it where the goal is. A report from a single bot is confirmed by a second bot rotating to look, and conflicting reports are settled by more looks and a majority vote. There is no central planner.

```bash
python3 scripts/demo_grid_swarm.py                      # viewer (SPACE play, N step, 1-3 select bot, M bot's map, TAB scenario)
python3 scripts/demo_grid_swarm.py --scenario phantom   # a false sighting gets voted down
python3 scripts/demo_grid_swarm.py --headless --noise   # event log with sensor noise and packet loss
python3 -m pytest tests
```

## Centralized baseline (original demo)


This project simulates a swarm of autonomous robots that cooperatively transport boxes to predefined goal locations. Each robot is assigned a task based on proximity, computes an optimal box-pushing path using a space-time A* search algorithm, and dynamically avoids collisions with other agents using a global reservation matrix. 

To maximize system throughput, bots prioritize active delivery runs without halting mid-route. Once a block is dropped, the bot evaluates the global timeline to check if its parking spot blocks an upcoming path. If a conflict is detected, it reactively moves the minimum distance necessary to clear the lane; otherwise, it stays parked to conserve energy.

## How to Run

```bash
py main.py
```
### For Demonstration
https://youtu.be/0U6KzOHRwBk
