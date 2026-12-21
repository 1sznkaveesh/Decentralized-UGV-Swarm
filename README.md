# Swarm_System

## Decentralized grid swarm (`gridswarm/`)

Bots move on a grid, like line followers (10 cm cells in the exploration scenarios). Each bot has a depth camera and converts range and bearing into grid cells itself. Every bot broadcasts what it sees. A bot can reach a goal it cannot see when the others tell it where the goal is. A report from a single bot is confirmed by a second bot rotating to look, and conflicting reports are settled by more looks and a majority vote. There is no central planner.

```bash
python3 scripts/demo_grid_swarm.py                      # viewer (SPACE play, N step, 1-3 select bot, M bot's map, TAB scenario)
python3 scripts/demo_grid_swarm.py --scenario phantom   # a false sighting gets voted down
python3 scripts/demo_grid_swarm.py --headless --noise   # event log with sensor noise and packet loss
```

## Box delivery (`gridswarm/`)

Three bots push red, green and blue boxes onto the goals of the same colour, using as little total energy as possible: drive 1 per cell, push 1.5, turn 0.5, wait 0. The arena is 10x10 cells of 20 cm. There is no central planner.

How it works:
- Every bot computes the same push route for each box and splits it at the turns into jobs.
- Bots trade jobs until no trade lowers the team's total energy. Handovers happen, and so does one bot delivering several boxes.
- "Before" rules stop a box being pushed into a cell where another box is waiting.
- All three bots run the same code and every message is a broadcast that every other bot hears.
- Cameras check the box positions. A bot that sees a box somewhere else tells the others.
  A bot never pushes a box it can't see in front of it: if the box isn't there, it announces
  it missing and the idle bots turn around to look for it.
- A push that jams on something hidden behind the box marks that cell for everyone until a camera identifies it.

Spec and results: `docs/spec.md`.

```bash
python3 scripts/demo_delivery.py                          # viewer (SPACE play/pause, N step, TAB next layout)
python3 scripts/demo_delivery.py --scenario lost_box      # radio: a box is missing, the bots search for it
python3 scripts/demo_delivery.py --random 7               # a random layout
python3 scripts/demo_delivery.py --random 7 --misplace 2  # 2 boxes are not where the bots were told
python3 scripts/demo_delivery.py --headless --noise       # event log with sensor noise and 20% packet loss
python3 scripts/benchmark_delivery.py                     # bidding vs central optimum vs one box per bot
python3 scripts/benchmark_delivery.py --random 100        # summary over 100 random layouts
```

On 100 random layouts, bidding delivers every box. It averages 48.6 energy, against 47.5 for the central optimum and 53.9 for one box per bot.

Tests for both: `python3 -m pytest tests`.

## Centralized baseline (original demo)


This project simulates a swarm of autonomous robots that cooperatively transport boxes to predefined goal locations. Each robot is assigned a task based on proximity, computes an optimal box-pushing path using a space-time A* search algorithm, and dynamically avoids collisions with other agents using a global reservation matrix. 

To maximize system throughput, bots prioritize active delivery runs without halting mid-route. Once a block is dropped, the bot evaluates the global timeline to check if its parking spot blocks an upcoming path. If a conflict is detected, it reactively moves the minimum distance necessary to clear the lane; otherwise, it stays parked to conserve energy.

## How to Run

```bash
py main.py
```
### For Demonstration
https://youtu.be/0U6KzOHRwBk
