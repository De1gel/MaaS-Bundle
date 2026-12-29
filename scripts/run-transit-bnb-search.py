"""Regional searches on the per-boarding transit instance with spatial BnB as the regional solver.

The loop is that of run-transit-revival.py (same initial menus, revival rule and
output files); only the regional solver changes. Every restricted problem of the
constraint generation is solved by the HiGHS spatial branch-and-bound of
refine-regional-global-bounds.py, to an absolute gap or a time limit. The menu the
generation hands to the solver is feasible for the restricted problem, so the BnB
takes it as its incumbent as it stands: its lower bound never starts from zero.

Besides start_NNN.json, bnb_calls/start_NNN.json records every BnB call: lower and
upper bound, gap, nodes, seconds, and the assignment it belongs to.

Usage: PYTHONPATH=src python scripts/run-transit-bnb-search.py --output-dir DIR \
           --initial-menus-from results/sioux_falls_transit_boarding/revival_final3_100_20261206_v9
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")

import argparse
import hashlib
import importlib.util
import json
from dataclasses import dataclass, replace
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from maas_bundle.design.regional import RegionalSolveResult, RegionalSolveStatus
from maas_bundle.design.tolerances import DEFAULT_COST_TOLERANCE, DEFAULT_PROFIT_TOLERANCE


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REVIVAL = load("run-transit-revival")
GLOBAL = load("refine-regional-global-bounds")
CALLS = []


class SeededSpatialSearch(GLOBAL.HighsSpatialSearch):
    """Spatial BnB that takes a feasible seed menu as its incumbent as it stands.

    The base class keeps only the allowances of a seed and recomputes its prices,
    with a price window tested to 1e-9. A seed that sits on a tie has a window of
    zero width and is rejected there, which leaves the lower bound at zero.
    """

    def __init__(self, regional, seeds, *, seed_tolerance, **options):
        self.seed_menus = {
            np.asarray(seed.allowances[1:], dtype=float).tobytes(): seed for seed in seeds
        }
        self.seed_tolerance = seed_tolerance
        self.seeds_accepted = 0
        super().__init__(regional, seeds, **options)

    def profile(self, eps):
        super().profile(eps)
        seed = self.seed_menus.get(np.asarray(eps, dtype=float).tobytes())
        if seed is None:
            return
        vector = self.regional.layout.pack(seed)
        if self.regional.maximum_constraint_violation(vector) <= self.seed_tolerance:
            value = float(self.regional.profit(vector))
            if value > self.best_value:
                self.best_value, self.best_menu = value, seed
                self.seeds_accepted += 1


@dataclass(frozen=True)
class BnbRegionalSolver:
    """Regional-search adapter for the spatial branch-and-bound.

    The returned menu is the incumbent of the BnB: feasible for the restricted
    problem and no less profitable than a feasible entry menu. A call that stops at
    the time limit still returns its incumbent; the call record says whether the
    gap was closed.
    """

    seconds: float = 120.0
    gap: float = 1e-3
    feasibility_tolerance: float = DEFAULT_COST_TOLERANCE
    optimality_tolerance: float = 1e-5
    active_set_tolerance: float = 1e-4
    objective_tolerance: float = DEFAULT_PROFIT_TOLERANCE
    check_kkt: bool = False

    @property
    def name(self) -> str:
        return "bnb-highs"

    def solve(self, regional_problem, initial_menu):
        started = perf_counter()
        entry_vector = regional_problem.layout.pack(initial_menu)
        entry_violation = float(regional_problem.maximum_constraint_violation(entry_vector))
        entry_profit = float(regional_problem.profit(entry_vector))
        record = {
            "call": len(CALLS) + 1,
            "assignment": hashlib.sha1(
                np.asarray(regional_problem.assigned_bundles, dtype=np.int64).tobytes()
            ).hexdigest()[:12],
            "constraints": int(regional_problem.active_choice_constraint_count),
            "entry_profit": entry_profit,
            "entry_violation": entry_violation,
        }
        menu, status, message, nodes = initial_menu, RegionalSolveStatus.FAILED, "", 0
        try:
            search = SeededSpatialSearch(
                regional_problem,
                [initial_menu],
                seed_tolerance=self.feasibility_tolerance,
                seconds=self.seconds,
                gap=self.gap,
            )
            result = search.run()
            menu, nodes = search.best_menu, int(result["nodes"])
            record.update(
                bnb_status=result["status"],
                lower_bound=float(result["lower_bound"]),
                upper_bound=float(result["upper_bound"]),
                absolute_gap=float(result["absolute_gap"]),
                gap_closed=bool(result["certified_to_requested_gap"]),
                nodes=nodes,
                seed_accepted=bool(search.seeds_accepted),
            )
            message = (
                f"{result['status']}; upper bound {result['upper_bound']:.9g}; "
                f"gap {result['absolute_gap']:.3g}; {nodes} nodes"
            )
            status = RegionalSolveStatus.SUCCESS
        except Exception as error:  # report, do not hide
            record["error"] = repr(error)
            message = f"error: {error!r}"
        vector = regional_problem.layout.pack(menu)
        certificate = regional_problem.first_order_certificate(
            vector,
            feasibility_tolerance=self.feasibility_tolerance,
            stationarity_tolerance=self.optimality_tolerance,
            active_tolerance=self.active_set_tolerance,
            check_stationarity=self.check_kkt,
        )
        if status is RegionalSolveStatus.SUCCESS and (
            certificate.primal_violation > self.feasibility_tolerance
        ):
            status = RegionalSolveStatus.INFEASIBLE
        elapsed = perf_counter() - started
        profit = float(regional_problem.profit(vector))
        record.update(
            profit=profit,
            violation=float(certificate.primal_violation),
            seconds=elapsed,
            status=status.value,
            prices=menu.prices.tolist(),
            allowances=menu.allowances.tolist(),
        )
        CALLS.append(record)
        return RegionalSolveResult(
            solver_name=self.name,
            status=status,
            menu=menu,
            objective_value=profit,
            solve_time_seconds=float(elapsed),
            iteration_count=nodes,
            maximum_constraint_violation=certificate.primal_violation,
            optimality_measure=record.get("absolute_gap"),
            first_order_certificate=certificate,
            active_choice_constraint_count=regional_problem.active_choice_constraint_count,
            variable_count=regional_problem.variable_count,
            message=message,
            attempted_solvers=(self.name,),
            initial_menu=initial_menu,
            native_success=record.get("gap_closed"),
        )


def run_start(job):
    start, _, args = job
    path = Path(args.output_dir) / f"start_{start:03d}.json"
    if path.exists():
        return start
    # run-transit-revival.py builds its solver by this name; give it the BnB.
    REVIVAL.CcpRegionalSolver = lambda outer_iterations: BnbRegionalSolver(
        seconds=args.bnb_seconds, gap=args.bnb_gap
    )
    CALLS.clear()
    REVIVAL.run_start(job)
    calls = Path(args.output_dir) / "bnb_calls" / f"start_{start:03d}.json"
    calls.write_text(json.dumps({"start": start, "calls": CALLS}, indent=1) + "\n")
    return start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--oracle-cache", default=REVIVAL.BOARDING_TRANSIT_VERTEX_CACHE)
    parser.add_argument("--starts", type=int, nargs="+", default=list(range(1, 101)))
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wall-seconds", type=int, default=14400)
    parser.add_argument("--max-regions", type=int, default=100)
    parser.add_argument("--bnb-seconds", type=float, default=120.0)
    parser.add_argument("--bnb-gap", type=float, default=1e-3)
    parser.add_argument("--revive", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--revival-rounds", type=int, default=3)
    parser.add_argument("--revival-trials", type=int, default=3)
    parser.add_argument("--initial-ties", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--require-subscribers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--frequency-spread", type=float, default=1.0)
    parser.add_argument(
        "--initial-menus-from", default=None,
        help="folder of an earlier run whose initial menus are reused start by start",
    )
    args = parser.parse_args()
    args.ccp_outer_iterations = 0  # read by run-transit-revival.py, unused by the BnB
    (Path(args.output_dir) / "bnb_calls").mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "settings.json").write_text(
        json.dumps(
            {
                "arguments": vars(args),
                "regional_solver": "bnb-highs",
                "experiment": replace(
                    REVIVAL.CONFIG, frequency_spread=args.frequency_spread
                ).metadata(),
            },
            indent=1,
        )
        + "\n"
    )
    jobs = [(start, None if start == 1 else args.seed + start - 2, args) for start in args.starts]
    with Pool(args.workers) as pool:
        for _ in pool.imap_unordered(run_start, jobs):
            pass
    print("done", flush=True)


if __name__ == "__main__":
    main()
