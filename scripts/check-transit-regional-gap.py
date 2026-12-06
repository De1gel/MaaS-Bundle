"""Bound the CCP solutions of one transit search by spatial branch-and-bound.

The search of one start of run-transit-revival.py is repeated. For every region it
visits, the CCP solution of the fixed-assignment problem is compared with the upper
bound of the HiGHS spatial branch-and-bound on the final restricted problem. That
problem is a relaxation of the regional problem, so its upper bound is valid for the
region. A time limit is not a certificate: the gap reported is then an upper bound on
the true gap.

Usage: python scripts/check-transit-regional-gap.py --start 65 --output OUT.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from maas_bundle.benchmarks.regional_ccp import CcpRegionalSolver
from maas_bundle.design.primal import solve_primal
from maas_bundle.examples.sioux_falls_transit import (
    BOARDING_TRANSIT_CONFIG,
    build_transit_problem,
    draw_transit_menu,
    initial_transit_menu,
)


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CACHE, PROBLEM, GLOBAL = None, None, None


def setup(cache):
    global CACHE, PROBLEM, GLOBAL
    CACHE = cache
    PROBLEM = build_transit_problem(oracle_cache_path=cache, config=BOARDING_TRANSIT_CONFIG)
    GLOBAL = load("refine-regional-global-bounds")


def start_menu(problem, start, seed):
    if start == 1:
        return initial_transit_menu(BOARDING_TRANSIT_CONFIG)
    random = np.random.default_rng(seed + start - 2)
    while True:
        menu = draw_transit_menu(random, BOARDING_TRANSIT_CONFIG)
        if problem.evaluate_assignment(menu).total_profit > 1e-9:
            return menu


def bound_region(job):
    number, alpha, choices, prices, allowances, seconds, gap = job
    helpers = GLOBAL._H
    from maas_bundle.design.menu import BundleMenu

    menu = BundleMenu(prices=np.array(prices), allowances=np.array(allowances))
    retained = helpers.make_regional(PROBLEM, np.array(alpha), choices)
    ccp_profit = float(retained.profit(retained.layout.pack(menu)))
    started = perf_counter()
    try:
        search = GLOBAL.HighsSpatialSearch(retained, [menu], seconds=seconds, gap=gap)
        result = search.run()
    except Exception as error:  # report, do not hide
        return {"region": number, "ccp_profit": ccp_profit, "error": repr(error)}
    best = GLOBAL.restore(result["best_menu"])
    best_x = retained.layout.pack(best)
    best_profit = (
        float(retained.profit(best_x))
        if retained.maximum_constraint_violation(best_x) <= 1e-7
        else None
    )
    upper = float(result["upper_bound"])
    return {
        "region": number,
        "constraints": len(choices),
        "ccp_profit": ccp_profit,
        "upper_bound": upper,
        "absolute_gap": max(0.0, upper - ccp_profit),
        "relative_gap": max(0.0, upper - ccp_profit) / max(abs(upper), 1e-12),
        "closed": bool(upper - ccp_profit <= gap),
        "bnb_best_profit": best_profit,
        "bnb_improves_ccp": bool(best_profit is not None and best_profit > ccp_profit + 1e-6),
        "nodes": result.get("nodes"),
        "seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--oracle-cache", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--gap", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--regions", type=int, nargs="+")
    args = parser.parse_args()

    setup(args.oracle_cache)
    menu = start_menu(PROBLEM, args.start, args.seed)
    search = solve_primal(
        PROBLEM, menu, CcpRegionalSolver(outer_iterations=400), include_critical_ties=False
    )
    jobs = []
    for iteration in search.candidate.iterations:
        fixed = iteration.fixed_assignment_result
        solved = fixed.iterations[-1].solve_result
        choices = [
            (int(k.traveler), int(k.assigned_bundle), int(k.alternative_bundle))
            for k in fixed.active_constraints
        ]
        jobs.append(
            (
                iteration.number,
                fixed.assigned_bundles.tolist(),
                choices,
                solved.menu.prices.tolist(),
                solved.menu.allowances.tolist(),
                args.seconds,
                args.gap,
            )
        )
    if args.regions:
        jobs = [job for job in jobs if job[0] in args.regions]
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(args.oracle_cache,)) as pool:
        rows = list(pool.map(bound_region, jobs))
    report = {
        "start": args.start,
        "search_status": search.status.value,
        "final_profit": float(PROBLEM.evaluate_assignment(search.candidate.menu).total_profit),
        "seconds_per_region": args.seconds,
        "target_absolute_gap": args.gap,
        "regions": rows,
    }
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    for row in rows:
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}))


if __name__ == "__main__":
    main()
