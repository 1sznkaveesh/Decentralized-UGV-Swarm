# Centralized version (last semester)

One planner controls every robot. You place robots, boxes and goals on a grid, and it plans paths that never collide.

![Three robots with their planned paths](screenshot.jpg)

```bash
python centralized/main.py       # needs Tkinter: sudo apt install python3-tk
```

Pick a tool on the left, click on the grid to place items, then press **Execute schedule**. Video: <https://youtu.be/0U6KzOHRwBk>

1. **Who takes which box:** each box gets its nearest free goal. Then robots and boxes are paired, shortest total trip first, with at most one box per robot.
2. **Paths:** each robot plans with A* over position, heading, box position and *time*. A move costs 10, a wait 2, a turn 25.
3. **No collisions:** robots plan one after another. Each path is written into a shared reservation table, and later robots treat those cells and moves as blocked at those times.
4. **Clearing the way:** a robot that has finished moves aside if it blocks a later path.

Limits: planning in a fixed order can miss solutions, and the pairing is not optimal. The [decentralized version](../README.md) removes the central planner and lets robots hand boxes over.
