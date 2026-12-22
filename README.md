# Decentralized UGV Swarm

Robots push coloured boxes onto the goals of the same colour, using as little total energy as possible. There is no central planner. Every robot runs the same code, sees through its own depth camera, and tells the others by radio what it knows.

![Three bots delivering three boxes](docs/demo.gif)

*Bots A, B and C (circles) push boxes R, G and B (small squares) onto their goals (large squares). Each arrow is a push still to be done, labelled with the job and the bot that will do it.*

## Setup

You need Python 3.10 to 3.13. (`pygame` has no ready-made package for 3.14 yet.)

```bash
git clone https://github.com/1sznkaveesh/Decentralized-UGV-Swarm.git
cd Decentralized-UGV-Swarm
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                 # all tests should pass
```

On Ubuntu or Debian, if `venv` or Tkinter is missing: `sudo apt install python3-venv python3-tk`.

## Run it

```bash
python scripts/demo_delivery.py                           # watch the bots work
python scripts/demo_delivery.py --scenario lost_box       # search for a missing box
python scripts/demo_delivery.py --random 7 --bots 5       # random layout, 5 bots
python scripts/demo_delivery.py --random 7 --misplace 2   # 2 boxes misplaced
python scripts/demo_delivery.py --headless --noise        # text only, with noise
python scripts/benchmark_delivery.py --random 100         # against central plans
```

Keys: `SPACE` play/pause, `N` one step, `1`-`9` select a bot, `+`/`-` speed, `R` restart, `TAB` next scenario, `ESC` quit.

## The rules

- The arena is a 10x10 grid of line crossings, 20 cm apart. A position is (x, y): column from the left, row from the bottom.
- Each tick a bot drives one cell forward, turns 90°, or waits. Energy: drive 1, push 1.5, turn 0.5, wait 0.
- Boxes can only be pushed, one at a time, and never onto the edge, because nobody could push them back.
- All bots are told where the boxes and goals are. That can be wrong, so their cameras keep checking.

## The code

Start with [docs/how_it_works.md](docs/how_it_works.md), then read the files in this order:

| File in `gridswarm/` | What it does |
|---|---|
| `sim.py` | One tick: listen, look, decide, then all bots move at once |
| `world.py` | The real arena. Only the simulator and the cameras see it, never the bots |
| `delivery_bot.py` | A bot: choosing a move, working on a job |
| `bot_memory.py` | What a bot knows, from its camera and the radio |
| `bot_routes.py` | A bot's routes and jobs, and when to plan again |
| `bot_driving.py` | Driving, and who goes first when bots meet |
| `allocation.py` | How bots trade jobs |
| `pushing.py` | Planning: driving paths, push routes, the order of jobs |
| `camera.py`, `comms.py`, `energy.py`, `geometry.py`, `config.py` | Depth camera, radio, energy costs, grid maths, settings |
| `delivery_scenarios.py`, `benchmark.py`, `viewer.py` | Layouts, central plans to compare with, the window |

## Results

Average over 100 random layouts with 3 bots:

| | Boxes delivered | Energy |
|---|---|---|
| Best central plan | all | 47.5 |
| **This swarm** | **all** | **48.6** |
| One box per bot, no handovers | all | 53.8 |

More bots, noise, wrong box positions and known limits: [docs/results.md](docs/results.md).

## Last semester's version

[`centralized/`](centralized) is the earlier system, where one planner controls every robot. Run it with `python centralized/main.py`.
