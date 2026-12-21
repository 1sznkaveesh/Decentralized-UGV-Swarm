#!/usr/bin/env python3
"""Box delivery demo: the bots split the pushing jobs by trading and deliver R, G, B to their goals.

    python scripts/demo_delivery.py                        # viewer (SPACE play, N step, 1-9 bot, TAB scenario)
    python scripts/demo_delivery.py --scenario spread
    python scripts/demo_delivery.py --random 7             # a random layout (seed 7)
    python scripts/demo_delivery.py --random 7 --misplace 2   # 2 boxes are not where the bots were told
    python scripts/demo_delivery.py --random 7 --bots 5       # 5 bots instead of 3
    python scripts/demo_delivery.py --headless             # print the event log and totals
    python scripts/demo_delivery.py --headless --noise     # detection misses, range noise, 20% packet loss
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gridswarm.delivery_scenarios import DELIVERY_SCENARIOS, delivery_config, random_scenario  # noqa: E402


def make_cfg(args):
    cfg = delivery_config()
    cfg.seed = args.seed
    if args.noise:
        cfg.camera.miss_prob = 0.1
        cfg.camera.range_sigma_m = 0.02
        cfg.comms.drop_prob = 0.2
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(DELIVERY_SCENARIOS), default="relay")
    ap.add_argument("--random", type=int, metavar="SEED", help="use a random layout instead")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--ticks", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0, help="noise seed")
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--misplace", type=int, default=0, metavar="K",
                    help="with --random: K boxes are not where the bots were told")
    ap.add_argument("--bots", type=int, default=3, help="with --random: number of bots (2 to 5)")
    args = ap.parse_args()

    factories = {name: (lambda f=f: f(make_cfg(args))) for name, f in DELIVERY_SCENARIOS.items()}
    start = args.scenario
    if args.random is not None:
        start = f"random {args.random}"
        factories = {start: lambda: random_scenario(args.random, make_cfg(args), misplace=args.misplace,
                                                         n_bots=args.bots), **factories}

    if not args.headless:
        from gridswarm.viewer import Viewer
        Viewer(factories, start).run()
        return

    sim = factories[start]()
    sim.run(args.ticks)
    for tick, who, text in sim.events:
        print(f"t{tick:<4d} {who}: {text}")
    w = sim.world
    print()
    for b in sim.bots:
        print(f"{b.id}: energy {w.energy[b.id]:5.1f}   jobs done: {' '.join(b.jobs_done_by_me) or '-'}")
    print(f"\ndelivered={sim.goals_reached()} ticks={sim.tick} total_energy={sim.total_energy:.1f} "
          f"bumps={w.bumps} dead_cell_violations={w.dead_cell_violations} "
          f"messages={len(sim.bus.log)} dropped={sim.bus.dropped_count}")


if __name__ == "__main__":
    main()
