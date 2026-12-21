# Swarm_System

A decentralized robot swarm that delivers boxes on a line-following grid. Bots push red, green and blue boxes onto the goals of the same colour, using as little total energy as possible. There is no central planner: every bot runs the same code, sees with its own depth camera, and broadcasts what it knows to every other bot.

## How it works

- **Arena:** 10x10 crossings of a line grid, 20 cm apart. A position is (x, y): x is the column from the left and y the row from the bottom, both 0 to 9. Boxes and goals are never on the edge.
- **Energy:** drive 1 per cell, push 1.5, 90° turn 0.5, wait 0.
- **Routes and jobs:** every bot computes the same push route for each box and splits it at the turns into jobs.
- **Trading:** bots trade jobs until no trade lowers the team's total energy. Handovers happen, and so does one bot delivering several boxes. "Before" rules stop a box being pushed into a cell where another box is waiting.
- **Radio:** every message is a broadcast that every other bot hears.
- **Beliefs:** each bot keeps its own picture of where the boxes are. It starts from the given positions and is corrected by its camera and by the radio.
  - A bot never pushes a box it can't see in front of it. If the box isn't there, the bot announces it missing and the idle bots search for it.
  - A push that jams on something hidden behind the box marks that cell for everyone until a camera identifies it.
- **Team size:** works with 2 to 5 bots.

Spec and results: `docs/spec.md`. Design decisions: `docs/adr/`. Terms: `GLOSSARY.md`.

## Run

```bash
pip install -r requirements.txt

python scripts/demo_delivery.py                           # viewer: SPACE play/pause, N step, 1-9 bot, TAB next layout
python scripts/demo_delivery.py --scenario lost_box       # a box is missing; the bots search for it
python scripts/demo_delivery.py --random 7                # a random layout
python scripts/demo_delivery.py --random 7 --misplace 2   # 2 boxes are not where the bots were told
python scripts/demo_delivery.py --random 7 --bots 5       # 5 bots
python scripts/demo_delivery.py --headless --noise        # event log with sensor noise and 20% packet loss

python scripts/benchmark_delivery.py                      # bidding vs central optimum vs one box per bot
python scripts/benchmark_delivery.py --random 100         # summary over 100 random layouts
python scripts/benchmark_delivery.py --random 50 --bots 5 # scaling

python -m pytest tests
```

## Results

| | delivered | mean energy |
|---|---|---|
| Central optimum (computed outside the bots, for comparison) | 100/100 | 47.5 |
| **Decentralized bidding** | **100/100** | **48.6** |
| One box per bot (last semester's centralized style) | 100/100 | 53.8 |

These are 100 random layouts with 3 bots, with 0 bumps and 0 boxes on dead cells. Every box is also delivered with 2 to 5 bots, with camera noise, and with up to 30% of radio messages lost.

When boxes are not where the bots were told, 1437 of 1440 runs deliver every box. The 3 misses are one layout where a hidden box completes a locked 2x2 block. The full tables are in the spec.

## Code

| File | What it does |
|---|---|
| `gridswarm/world.py` | Ground truth: grid, boxes, bots, pushing, energy. Only the simulator and cameras read it |
| `gridswarm/camera.py` | Depth camera: 100° view, 2.5 m range, occlusion, optional noise |
| `gridswarm/comms.py` | Broadcast radio with latency and optional message loss |
| `gridswarm/pushing.py` | Box routes, jobs, "before" rules, energy-weighted path planning |
| `gridswarm/allocation.py` | Job trading with exact team costs |
| `gridswarm/delivery_bot.py` | The bot: beliefs, radio, trading, driving, pushing, recovery |
| `gridswarm/sim.py` | Tick loop: look, listen, decide, then everyone moves at once |
| `gridswarm/delivery_scenarios.py` | Named and random layouts |
| `gridswarm/benchmark.py` | Central plans used only for comparison |
| `gridswarm/viewer.py` | Pygame viewer |

## Centralized baseline (last semester)

`main.py` is last semester's centralized system: a Tkinter demo where one planner assigns boxes by proximity and routes every bot with space-time A* and a global reservation table. Run it with `python main.py`. Video: https://youtu.be/0U6KzOHRwBk
