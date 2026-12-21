#!/usr/bin/env python3
"""Compare decentralized bidding against central plans for box delivery.

    python scripts/benchmark_delivery.py                   # the named scenarios, one table each
    python scripts/benchmark_delivery.py --scenario relay
    python scripts/benchmark_delivery.py --random 100      # summary over 100 random layouts
    python scripts/benchmark_delivery.py --random 40 --noise
    python scripts/benchmark_delivery.py --random 20 --bots 5   # scaling: 2 to 5 bots

Plans compared (all use the same box routes and energy model):
* optimal: central brute force over every split and order of the jobs (outside the bots)
* one box per bot: each bot delivers one whole box, best matching chosen centrally
  (like last semester's centralized system: no handovers, no chaining)
* bidding: the decentralized bots, as they really run
"""

import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gridswarm.benchmark import one_box_per_bot_plan, optimal_plan, run_plan  # noqa: E402
from gridswarm.delivery_scenarios import DELIVERY_SCENARIOS, delivery_config, random_scenario  # noqa: E402


def central_plans(make):
    probe = make()
    bot0 = probe.bots[0]
    bots = {b.id: (b.cell, b.heading) for b in probe.bots}
    args = (bot0.rules, bot0.energy, bots, dict(bot0.box_cells), bot0.goals)
    return optimal_plan(*args), one_box_per_bot_plan(*args)


def bench(name: str) -> None:
    make = DELIVERY_SCENARIOS[name]
    rows = []
    if name in ("relay", "cluster", "spread"):   # elsewhere the bots are told wrong positions: a central plan would be wrong too
        for res in central_plans(make):
            rows.append((res.name, res.estimate, run_plan(make, res.plan), res.plan))
    ex = run_plan(make, None)
    rows.append(("bidding (decentralized)", None, ex, ex["plan"]))

    print(f"\n=== {name} ===")
    print(f"{'plan':42s} {'estimate':>8s} {'executed':>9s} {'ticks':>6s} {'handovers':>9s} {'done':>5s}")
    for label, est, ex, plan in rows:
        e = f"{est:8.1f}" if est is not None else "       -"
        print(f"{label:42s} {e} {ex['energy']:9.1f} {ex['ticks']:6d} {ex['handovers']:9d} {str(ex['delivered']):>5s}")
    for label, _, ex, plan in rows:
        print(f"  {label}: " + "  ".join(f"{b}={'+'.join(js) or '-'}" for b, js in sorted(plan.items())))


def bench_random(n: int, noise: bool, n_bots: int = 3) -> None:
    def cfg_for(seed):
        cfg = delivery_config()
        cfg.seed = seed
        if noise:
            cfg.camera.miss_prob = 0.1
            cfg.camera.range_sigma_m = 0.02
            cfg.comms.drop_prob = 0.1
        return cfg

    rows, failed = [], []
    for seed in range(n):
        def make(seed=seed):
            return random_scenario(seed, cfg_for(seed), n_bots=n_bots)
        best, one = central_plans(make)
        bid = run_plan(make, None, 800)
        one_ex = run_plan(make, one.plan, 800)
        best_ex = run_plan(make, best.plan, 800)
        if not bid["delivered"]:
            failed.append(seed)
        rows.append((seed, best.estimate, best_ex, one_ex, bid))

    ok = [r for r in rows if r[4]["delivered"] and r[3]["delivered"]]
    better = sum(r[4]["energy"] < r[3]["energy"] - 1e-9 for r in ok)
    worse = sum(r[4]["energy"] > r[3]["energy"] + 1e-9 for r in ok)

    def mean(xs):
        return statistics.mean(xs) if xs else float("nan")
    print(f"{n} random layouts, {n_bots} bots{', with noise and 10% packet loss' if noise else ''}")
    print(f"  bidding delivered every box in {n - len(failed)}/{n}" + (f"  (failed: {failed})" if failed else ""))
    print(f"  bidding vs one box per bot (executed): less energy in {better}, more in {worse}, "
          f"equal in {len(ok) - better - worse}")
    print(f"  mean energy: optimal estimate {mean([r[1] for r in rows]):.1f} | "
          f"optimal executed {mean([r[2]['energy'] for r in rows if r[2]['delivered']]):.1f} | "
          f"one box per bot executed {mean([r[3]['energy'] for r in ok]):.1f} | "
          f"bidding {mean([r[4]['energy'] for r in ok]):.1f}")
    print(f"  bidding: handovers {sum(r[4]['handovers'] for r in rows)}, bumps {sum(r[4]['bumps'] for r in rows)}, "
          f"boxes on dead cells {sum(r[4]['violations'] for r in rows)}, "
          f"mean ticks {mean([r[4]['ticks'] for r in ok]):.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(DELIVERY_SCENARIOS))
    ap.add_argument("--random", type=int, metavar="N", help="summary over N random layouts")
    ap.add_argument("--noise", action="store_true", help="with --random: sensor noise and packet loss")
    ap.add_argument("--bots", type=int, default=3, help="with --random: number of bots (2 to 5)")
    args = ap.parse_args()
    if args.random:
        bench_random(args.random, args.noise, args.bots)
        return
    for name in ([args.scenario] if args.scenario else DELIVERY_SCENARIOS):
        bench(name)


if __name__ == "__main__":
    main()
