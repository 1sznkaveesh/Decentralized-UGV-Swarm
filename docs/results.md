# Results

Energy is the average per layout. To repeat a table, run the command above it.

## Against central planning

`python scripts/benchmark_delivery.py`

| Scenario | Best central plan | One box per bot | This swarm |
|---|---|---|---|
| relay | 47.5 | 57.0 | **47.5** |
| cluster | 57.5 | 67.0 | **61.0** |
| spread | 79.5 | 93.5 | **84.5** |

`python scripts/benchmark_delivery.py --random 100`

Over 100 random layouts the swarm uses 48.6, the best central plan 47.5, and one box per bot 53.8. The swarm beats one box per bot on 82 layouts, loses on 13 and ties on 5.

## Number of bots

`python scripts/benchmark_delivery.py --random 50 --bots 5` (2 to 5 bots, same 50 layouts)

| Bots | Best central plan | One box per bot | This swarm | Handovers | Ticks |
|---|---|---|---|---|---|
| 2 | 50.6 | 53.0 | **51.7** | 28 | 48 |
| 3 | 48.8 | 55.3 | **50.0** | 43 | 45 |
| 4 | 47.8 | 52.6 | **47.9** | 65 | 40 |
| 5 | 46.3 | 51.3 | **47.4** | 84 | 40 |

## Noise and wrong information

We ran 1,440 simulations: 60 random layouts, with 2 to 5 bots, with 0 to 2 boxes in the wrong place, and with and without noise (10% missed detections, range errors, 20% of radio messages lost).

- 1,437 delivered every box, and no box ever ended on the edge.
- There were 20 bumps in total: 15 pushes against something hidden behind the box, and 5 collisions caused by noise.
- The 3 failures are all the same layout (seed 51), see below.

## Known limits

- Bots trade one job or one whole box at a time. Better swaps of several jobs are missed.
- Each box has one fixed route. Planning routes and trades together could save more.
- Finding the best job order is exact, which gets slow with many more boxes. A bot with more than 9 jobs keeps them in the order it got them.
- A box hidden behind the pushed box is only found by bumping into it.
- In layout 51 with 2 misplaced boxes, a hidden box completes a 2x2 block that no push can undo.
