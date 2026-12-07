"""Regional searches on the per-boarding transit instance with bundle revival.

Each start runs the regional search with CCP. When a search ends with a bundle that
has no subscribers, the bundle is replaced by a perturbed copy of a subscribed one
(``maas_bundle.design.revival``) and the search continues from that menu. A revival
is kept only if the search it starts ends with a higher profit.

Usage: PYTHONPATH=src python scripts/run-transit-revival.py --output-dir DIR
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")

import argparse
import json
import signal
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from maas_bundle.benchmarks.regional_ccp import CcpRegionalSolver
from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.primal import solve_primal
from maas_bundle.design.revival import effective_counts, revival_candidates
from maas_bundle.examples.sioux_falls_transit import (
    BOARDING_TRANSIT_CONFIG,
    BOARDING_TRANSIT_VERTEX_CACHE,
    build_transit_problem,
    draw_transit_menu,
    initial_transit_menu,
)

CONFIG = BOARDING_TRANSIT_CONFIG
PROBLEM = None


def counts_of(problem, menu):
    response = problem.evaluate_assignment(menu)
    return response, np.bincount(response.bundle_indices, minlength=menu.bundle_count)


def initial_menu(problem, start, seed, require_subscribers):
    """Start 1 is the fixed menu; the others are drawn until they qualify."""

    if start == 1:
        return initial_transit_menu(CONFIG)
    random = np.random.default_rng(seed)
    for _ in range(2000):
        menu = draw_transit_menu(random, CONFIG)
        response, counts = counts_of(problem, menu)
        if response.total_profit > 1e-9 and (not require_subscribers or counts[1:].min() > 0):
            return menu
    raise RuntimeError("no qualifying initial menu")


def search(problem, menu, args, log):
    """One regional search; returns a record and the terminal menu if it is valid."""

    solver = CcpRegionalSolver(outer_iterations=args.ccp_outer_iterations)
    entry, entry_counts = counts_of(problem, menu)
    started = perf_counter()
    diagnostics = solve_primal(
        problem,
        menu,
        solver,
        max_region_iterations=args.max_regions,
        include_critical_ties=args.initial_ties,
    )
    candidate = diagnostics.candidate
    steps = candidate.iterations
    record = {
        "entry_profit": float(entry.total_profit),
        "entry_counts": entry_counts.tolist(),
        "status": diagnostics.status.value,
        "valid": bool(diagnostics.valid),
        "seconds": perf_counter() - started,
        "regions": len(steps),
        "generation_rounds": [step.fixed_assignment_result.iteration_count for step in steps],
        "constraints": [
            [
                iteration.solve_result.active_choice_constraint_count
                for iteration in step.fixed_assignment_result.iterations
            ]
            for step in steps
        ],
        "region_profits": [step.true_profit for step in steps],
    }
    if not diagnostics.valid:
        log.append(record)
        return None
    response, counts = counts_of(problem, candidate.menu)
    record.update(
        profit=float(response.total_profit),
        counts=counts.tolist(),
        prices=candidate.menu.prices.tolist(),
        allowances=candidate.menu.allowances.tolist(),
    )
    log.append(record)
    return candidate.menu


def run_start(job):
    start, seed, args = job
    global PROBLEM
    if PROBLEM is None:
        PROBLEM = build_transit_problem(
            oracle_cache_path=args.oracle_cache,
            config=replace(CONFIG, frequency_spread=args.frequency_spread),
        )
    problem = PROBLEM
    path = Path(args.output_dir) / f"start_{start:03d}.json"
    started = perf_counter()
    payload = {"start": start, "seed": seed, "searches": [], "revivals": [], "status": "running"}

    def timeout(signum, frame):
        raise TimeoutError

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.wall_seconds)
    best = None
    try:
        if args.initial_menus_from:
            # Same initial menu as the run in that folder, whatever the model here.
            source = json.loads(
                (Path(args.initial_menus_from) / f"start_{start:03d}.json").read_text()
            )
            menu = BundleMenu(
                prices=np.asarray(source["initial_prices"]),
                allowances=np.asarray(source["initial_allowances"]),
            )
        else:
            menu = initial_menu(problem, start, seed, args.require_subscribers)
        response, counts = counts_of(problem, menu)
        payload.update(
            initial_profit=float(response.total_profit),
            initial_counts=counts.tolist(),
            initial_prices=menu.prices.tolist(),
            initial_allowances=menu.allowances.tolist(),
        )
        best = search(problem, menu, args, payload["searches"])
        payload["status"] = "terminated" if best is not None else "search_failed"
        rounds = 0
        while best is not None and args.revive and rounds < args.revival_rounds:
            best_response, best_counts = counts_of(problem, best)
            if effective_counts(best, best_counts)[1:].min() > 0:
                break
            rounds += 1
            candidates = revival_candidates(problem, best)[: args.revival_trials]
            accepted = False
            for immediate, candidate in candidates:
                entry = {"round": rounds, "from_profit": float(best_response.total_profit),
                         "candidate_profit": immediate, "search": len(payload["searches"])}
                revived = search(problem, candidate, args, payload["searches"])
                if revived is not None:
                    profit = float(problem.evaluate_assignment(revived).total_profit)
                    entry["final_profit"] = profit
                    accepted = profit > best_response.total_profit + 1e-9
                entry["accepted"] = accepted
                payload["revivals"].append(entry)
                if accepted:
                    best = revived
                    break
            if not accepted:
                break
    except TimeoutError:
        payload["status"] = "time_limit" if best is None else "terminated_time_limit_in_revival"
    except Exception as error:  # keep the batch alive and record the failure
        payload["status"] = f"error: {type(error).__name__}: {error}"
    finally:
        signal.alarm(0)
    if best is not None:
        response, counts = counts_of(problem, best)
        payload.update(
            final_profit=float(response.total_profit),
            final_counts=counts.tolist(),
            final_effective_counts=effective_counts(best, counts).tolist(),
            final_prices=best.prices.tolist(),
            final_allowances=best.allowances.tolist(),
            final_margins=problem.bundle_margins(best).tolist(),
            final_shares=[
                float(problem.traveler_weights[response.bundle_indices == b].sum())
                for b in range(best.bundle_count)
            ],
        )
    payload["seconds"] = perf_counter() - started
    path.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: payload.get(k) for k in ("start", "status", "initial_profit", "final_profit", "final_counts", "seconds")}), flush=True)
    return start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--oracle-cache", default=BOARDING_TRANSIT_VERTEX_CACHE)
    parser.add_argument("--starts", type=int, nargs="+", default=list(range(1, 101)))
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wall-seconds", type=int, default=900)
    parser.add_argument("--max-regions", type=int, default=100)
    parser.add_argument("--ccp-outer-iterations", type=int, default=400)
    parser.add_argument("--revive", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--revival-rounds", type=int, default=3)
    parser.add_argument("--revival-trials", type=int, default=3)
    parser.add_argument(
        "--initial-ties", action=argparse.BooleanOptionalAction, default=False,
        help="start each restricted problem with all travelers tied at the smallest slack",
    )
    parser.add_argument("--require-subscribers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--frequency-spread", type=float, default=1.0,
        help="scale of the trip-frequency distributions about their means; 0 is deterministic",
    )
    parser.add_argument(
        "--initial-menus-from", default=None,
        help="folder of an earlier run whose initial menus are reused start by start",
    )
    args = parser.parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "settings.json").write_text(
        json.dumps(
            {
                "arguments": vars(args),
                "experiment": replace(CONFIG, frequency_spread=args.frequency_spread).metadata(),
            },
            indent=1,
        ) + "\n"
    )
    # Start k > 1 uses seed + k - 2, as in run-sioux-falls-multistart.py.
    jobs = [(start, None if start == 1 else args.seed + start - 2, args) for start in args.starts]
    with Pool(args.workers) as pool:
        for _ in pool.imap_unordered(run_start, jobs):
            pass


if __name__ == "__main__":
    main()
