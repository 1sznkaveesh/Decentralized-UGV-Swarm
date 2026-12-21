# ADR-0003: Order jobs of different boxes with "before" rules

## Status
Accepted (2026-12-21)

## Context
Each box's route is planned on its own, with the other boxes as obstacles where they stand now. But boxes move, and they wait between segments: at their start, at each turn, and finally on their goal. Without coordination:
- a box was pushed into a cell where another box was waiting between its segments. Everyone then re-planned, and the extra driving cost up to 30 energy in some layouts;
- a box that started boxed in by other boxes got no route at all until they moved, so nobody bid for it in time;
- bots settled on plans in which each one's first job waited on another's later job, a waiting loop that only a timeout broke.

## Decision
`pushing.job_precedence` derives ordering rules from the routes, the same on every bot:
- **A box waits at its start, on another job's path**: that box's first push goes first.
- **A box ends on its goal, on another job's path**: the other job goes before that box's last push.
- **A box waits between two of its pushes, on another job's path**: the other job waits until the box has moved on. If that would make a loop, it goes before the box arrives.
- **A job's path** means the cells its box passes into, plus where its pusher stands.

These rules are used everywhere:
- **route planning** prefers routes whose rules can all be satisfied, and a boxed-in box may be routed through boxes that move first;
- **job ordering and trading** respect them, and reject orders that make waiting loops;
- **execution** starts a job only when all jobs before it are done;
- **the energy estimate** ignores boxes that will have moved;
- **the benchmark** applies the same rules, so the comparison stays fair.

## Consequences
- In 300 random layouts, every box gets a route and every set of rules can be satisfied. 38 of the 300 need rules between different boxes.
- The waiting-loop and timeout safety nets almost never fire now. They stay in case of lost messages.
- The rules use the box's cells and the pusher's standing cell only, not the pusher's walk between segments. That walk is handled at run time by waiting and making way.
