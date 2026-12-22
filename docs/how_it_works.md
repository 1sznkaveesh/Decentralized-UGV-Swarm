# How it works

## One tick

`SwarmSim.step()` does the same for every bot: deliver its radio messages, take a camera frame, and ask it for one move. Then all moves happen at once. A bot never reads the real arena. It only knows its start position, what it was told, what its camera shows and what it hears.

## From boxes to jobs

Every bot plans the cheapest push route for every box. They all use the same data and the same planner, so they get the same routes.

A route is cut where the box turns. Each straight piece is a **job**: stand behind the box and push it N cells. `G1` is the second job of the green box. Another bot can only take over at a turn, because on a straight line it is always cheaper to keep pushing.

Boxes can get in each other's way, so some jobs must wait for others. If red's path crosses the spot where green is parked, green must move first. `job_precedence` in `pushing.py` finds these **"before" rules** from the routes, so again every bot gets the same answer.

## Trading jobs

Each bot broadcasts the jobs it holds, their order, and its position. All bots use the same energy costs, so any bot can work out what a job would cost any other bot. Bots take turns, and on its turn a bot can:

1. **Claim** a job nobody holds, if it is the cheapest bot for it.
2. **Take over** a job, or all remaining jobs of a box, if the team's total energy drops by more than 0.5.

Every take-over makes the total smaller, so trading always ends, usually within about 10 ticks. Then the bots start to move.

In the `relay` scenario (the animation in the README), this gives three handovers and 47.5 energy. With one box per bot it takes 57.

## Doing a job

A bot drives behind the box, waits until the box is there and all earlier jobs are done, then pushes. Waiting is free, so bots wait rather than take detours.

When bots meet, the more important one goes first: pushing, then driving to a job, then no job, and then the lower letter. The other one steps aside.

## When something is wrong

| What happens | What the bots do |
|---|---|
| The camera shows a box somewhere else, two frames in a row | Correct the position, tell everyone, plan again |
| The box to push is not there | Report it missing. Bots without a job turn and look for it |
| A push doesn't move the box | Something hidden is behind it. Mark that cell as blocked for everyone, plan around it |
| Pushing on would lock a box in for good | Stop and plan again |
| Radio messages get lost | Every bot repeats all it knows at least every 5 ticks, and newer information replaces older |

## Why it is built this way

We tried simpler ways to share out the jobs first:

- **All bots bid at the same time:** they kept swapping the same jobs forever. Now they take turns.
- **Bid on single jobs only:** trading ended, but often on a poor plan that no single swap could improve. Now a bot can also take all remaining jobs of a box.
- **Plan each box on its own:** boxes were pushed into spots where others were waiting, which cost up to 30 extra energy. The "before" rules prevent this.

## Try it yourself

**Make a layout.** Headings are 0 = east, 1 = north, 2 = west, 3 = south.

```python
from gridswarm import make_delivery

sim = make_delivery(None,                                   # None = default settings
                    bots=[("A", (0, 4), 0), ("B", (9, 5), 2)],
                    boxes={"R": ((2, 4), (7, 6)),            # box: (start, goal)
                           "G": ((5, 2), (3, 7))},
                    obstacles=[(4, 5)])
sim.run()
print(sim.goals_reached(), sim.total_energy)
for tick, bot, text in sim.events:
    print(tick, bot, text)
```

To see it in the viewer, add it to `DELIVERY_SCENARIOS` in `delivery_scenarios.py`.

**Change the settings.** Energy costs are in `energy.py`. Camera, radio and patience settings are in `config.py`.

**Replace the brain.** The simulator only needs `receive`, `perceive`, `decide`, `on_action_result` and `drain_outbox` from a bot. Subclass `DeliveryBot` and override `decide` to try your own strategy, for example a learned one.
