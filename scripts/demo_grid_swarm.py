#!/usr/bin/env python3
"""Grid swarm demo: bots share what their depth cameras see.

    python scripts/demo_grid_swarm.py                      # viewer, hidden_goal scenario
    python scripts/demo_grid_swarm.py --scenario phantom
    python scripts/demo_grid_swarm.py --headless           # print the event log
    python scripts/demo_grid_swarm.py --headless --noise   # sensor misses, range noise, packet loss
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gridswarm import SCENARIOS, SimConfig  # noqa: E402


def make_cfg(args) -> SimConfig:
    cfg = SimConfig(seed=args.seed)
    if args.noise:
        cfg.camera.miss_prob = 0.15
        cfg.camera.range_sigma_m = 0.03
        cfg.comms.drop_prob = 0.1
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="hidden_goal")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--ticks", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", action="store_true", help="add detection misses, range noise and packet loss")
    args = ap.parse_args()

    factories = {name: (lambda f=f: f(make_cfg(args))) for name, f in SCENARIOS.items()}

    if args.headless:
        sim = factories[args.scenario]()
        sim.run(args.ticks)
        for tick, who, text in sim.events:
            print(f"t{tick:<4d} {who}: {text}")
        print()
        for b in sim.bots:
            print(b.describe())
        print(f"\nticks={sim.tick} goals_reached={sim.goals_reached()} bumps={sim.world.bumps} "
              f"messages={len(sim.bus.log)} dropped={sim.bus.dropped_count}")
        return

    from gridswarm.viewer import Viewer
    Viewer(factories, args.scenario).run()


if __name__ == "__main__":
    main()
