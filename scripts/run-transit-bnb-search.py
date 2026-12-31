"""Regional searches on the per-boarding transit instance with spatial BnB as the regional solver.

The loop is that of run-transit-revival.py (same initial menus, revival rule and
output files); only the regional solver changes. Every restricted problem of the
constraint generation is solved by the HiGHS spatial branch-and-bound of
refine-regional-global-bounds.py, to an absolute gap or a time limit. The menu the
generation hands to the solver is feasible for the restricted problem, so the BnB
takes it as its incumbent as it stands: its lower bound never starts from zero.
Each node LP has its own short time limit, because a single stalled LP otherwise
uses up the whole budget of the call. A node whose branching box has collapsed is
split on the other bundle instead of ending the search.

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
import heapq
import importlib.util
import json
from dataclasses import dataclass, replace
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from maas_bundle.design.regional import RegionalSolveResult, RegionalSolveStatus
from maas_bundle.design.tolerances import DEFAULT_COST_TOLERANCE


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REVIVAL = load("run-transit-revival")
GLOBAL = load("refine-regional-global-bounds")
CALLS = []
PRICE_WINDOW_TOLERANCE = DEFAULT_COST_TOLERANCE


def profile_two_prices(g0, g1, g2, choices, price_caps):
    """profile_two_prices of verify-selected-nlps.py with the feasibility tolerance.

    The original accepts a price pair only if its window is consistent to 1e-9. At a
    tie the window has zero width, and roundoff of that size rejects menus that are
    feasible to the 1e-7 the BnB requires of a menu right afterwards.
    """

    tolerance = PRICE_WINDOW_TOLERANCE
    shape = (g1.shape[1], g2.shape[1])
    low1, low2 = np.zeros(shape), np.zeros(shape)
    up1, up2 = np.full(shape, price_caps[0]), np.full(shape, price_caps[1])
    low_delta, up_delta = np.zeros(shape), np.full(shape, np.inf)
    for traveler, b, a in choices:
        values = [g0[traveler], g1[traveler, :, None], g2[traveler, None, :]]
        rhs = values[a] - values[b]
        if (b, a) == (1, 0):
            up1 = np.minimum(up1, rhs)
        elif (b, a) == (2, 0):
            up2 = np.minimum(up2, rhs)
        elif (b, a) == (0, 1):
            low1 = np.maximum(low1, -rhs)
        elif (b, a) == (0, 2):
            low2 = np.maximum(low2, -rhs)
        elif (b, a) == (1, 2):
            low_delta = np.maximum(low_delta, -rhs)
        elif (b, a) == (2, 1):
            up_delta = np.minimum(up_delta, rhs)
        else:
            raise ValueError((b, a))
    with np.errstate(invalid="ignore"):
        p1 = np.minimum(up1, up2 - low_delta)
        p2 = np.minimum(up2, up1 + up_delta)
        feasible = (
            np.isfinite(p1)
            & np.isfinite(p2)
            & (p1 >= low1 - tolerance)
            & (p2 >= low2 - tolerance)
            & (p2 - p1 >= low_delta - tolerance)
            & (p2 - p1 <= up_delta + tolerance)
        )
    return p1, p2, feasible


# The BnB reaches the function through this helper module.
GLOBAL._H.profile_two_prices = profile_two_prices


class SeededSpatialSearch(GLOBAL.HighsSpatialSearch):
    """Spatial BnB that takes a feasible seed menu as its incumbent as it stands.

    The base class keeps only the allowances of a seed and recomputes its prices,
    with a price window tested to 1e-9. A seed that sits on a tie has a window of
    zero width and is rejected there, which leaves the lower bound at zero.

    The base class also gives every node LP the whole remaining time of the call.
    The dual simplex sometimes stalls on one LP until that limit. Here an LP gets
    lp_seconds; a stalled LP is retried once by interior point, and if that fails
    too the node keeps its inherited bound and is branched as usual.

    The base class branches only inside the box of one bundle and ends the whole
    search when that box has no width left. Here such a node is split along the
    widest side of either bundle, and retired only when its box is a point.
    """

    def __init__(self, regional, seeds, *, seed_tolerance, lp_seconds, **options):
        self.seed_menus = {
            np.asarray(seed.allowances[1:], dtype=float).tobytes(): seed for seed in seeds
        }
        self.seed_tolerance = seed_tolerance
        self.lp_seconds = lp_seconds
        self.lp_stalls = self.lp_stalls_unresolved = 0
        self.fallback_branches = self.collapsed_nodes = 0
        super().__init__(regional, seeds, **options)
        self.seed_lower_bound = float(self.best_value)

    def solve_lp(self, cost, matrix, limits, equalities, eq_rhs, low, high, deadline):
        capped = min(deadline, perf_counter() + self.lp_seconds)
        result = super().solve_lp(cost, matrix, limits, equalities, eq_rhs, low, high, capped)
        if result.status == 1 and perf_counter() < deadline:
            self.lp_stalls += 1
            result = linprog(
                -cost,
                A_ub=matrix,
                b_ub=limits,
                A_eq=equalities,
                b_eq=eq_rhs,
                bounds=np.column_stack((low, high)),
                method="highs-ipm",
                options={
                    "time_limit": max(0.001, min(deadline - perf_counter(), self.lp_seconds)),
                    "primal_feasibility_tolerance": 1e-9,
                    "dual_feasibility_tolerance": 1e-9,
                },
            )
            if not result.success:
                self.lp_stalls_unresolved += 1
        return result

    def branching(self, lo, hi, point, bundle, traveler):
        """Return (bundle row, mode column, split value), or None for a point box."""

        row = bundle - 1
        widths = hi[row] - lo[row]
        if traveler is None:
            variation = np.ones_like(widths)
        else:
            grads = np.array(
                [
                    self.evaluate(traveler, bundle, v)[1]
                    for v in product(*zip(lo[row], hi[row], strict=True))
                ]
            )
            variation = np.ptp(grads, axis=0)
        fraction = np.divide(
            point[row] - lo[row], widths, out=np.zeros_like(widths), where=widths > 0
        )
        scores = widths * np.maximum(variation, 1e-8) * np.maximum(fraction * (1 - fraction), 1e-4)
        column = int(np.argmax(scores))
        if widths[column] <= 1e-10:
            sides = hi - lo
            row, column = (int(v) for v in np.unravel_index(np.argmax(sides), sides.shape))
            if sides[row, column] <= 1e-10:
                return None
            self.fallback_branches += 1
        width = hi[row, column] - lo[row, column]
        split = float(
            np.clip(
                point[row, column], lo[row, column] + 0.01 * width, hi[row, column] - 0.01 * width
            )
        )
        return row, column, split

    def run(self):
        """The search loop of the base class with the branching rule above."""

        pad = GLOBAL.PAD
        started = perf_counter()
        deadline = started + self.seconds
        root_gross = float(self.regional.bundle_demand @ self.caps)
        heap = [(-root_gross, 0, self.root_lower, self.root_upper)]
        counter, nodes, retired = 0, 0, self.best_value
        status = "time_limit"
        while heap and perf_counter() < deadline:
            neg_upper, _, lo, hi = heapq.heappop(heap)
            inherited = -neg_upper
            if inherited <= self.best_value + self.target_gap:
                retired = max(retired, inherited)
                continue
            tightened = self.tighten(lo, hi)
            if tightened is None:
                retired = max(retired, self.best_value + pad)
                continue
            hi = tightened
            bound, point, bundle, traveler = self.solve_box(lo, hi, inherited, deadline)
            nodes += 1
            if np.isneginf(bound):
                pass
            elif bound <= self.best_value + self.target_gap:
                retired = max(retired, bound)
            else:
                choice = self.branching(lo, hi, point, bundle, traveler)
                if choice is None:
                    retired = max(retired, bound)
                    self.collapsed_nodes += 1
                else:
                    row, column, split = choice
                    for side in (0, 1):
                        child_lo, child_hi = lo.copy(), hi.copy()
                        if side:
                            child_lo[row, column] = split
                        else:
                            child_hi[row, column] = split
                        counter += 1
                        heapq.heappush(heap, (-bound, counter, child_lo, child_hi))
            upper = max(self.best_value, retired, -heap[0][0] if heap else -np.inf)
            if upper - self.best_value <= self.target_gap:
                status = "gap_closed"
                break
        upper = max(self.best_value, retired, -heap[0][0] if heap else -np.inf)
        if status != "gap_closed" and not heap:
            status = (
                "gap_closed"
                if upper - self.best_value <= self.target_gap
                else "exhausted_with_retired_nodes"
            )
        return {
            "status": status,
            "seconds": perf_counter() - started,
            "lower_bound": self.best_value,
            "upper_bound": upper,
            "absolute_gap": upper - self.best_value,
            "target_absolute_gap": self.target_gap,
            "certified_to_requested_gap": upper - self.best_value <= self.target_gap,
            "nodes": nodes,
            "open_nodes": len(heap),
            "oracle_evaluations": self.count_evaluations,
        }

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
    lp_seconds: float = 1.0
    feasibility_tolerance: float = DEFAULT_COST_TOLERANCE
    optimality_tolerance: float = 1e-5
    active_set_tolerance: float = 1e-4
    check_kkt: bool = False

    @property
    def objective_tolerance(self) -> float:
        """Loss up to which solve_fixed_assignment keeps the region's starting menu.

        The BnB stops within ``gap`` of the optimum, so its menu can fall below the
        starting menu of the region by that much; the starting menu is then kept.
        """
        return self.gap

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
                lp_seconds=self.lp_seconds,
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
                seed_lower_bound=search.seed_lower_bound,
                lp_stalls=search.lp_stalls,
                lp_stalls_unresolved=search.lp_stalls_unresolved,
                fallback_branches=search.fallback_branches,
                collapsed_nodes=search.collapsed_nodes,
                open_nodes=int(result["open_nodes"]),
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
        seconds=args.bnb_seconds, gap=args.bnb_gap, lp_seconds=args.bnb_lp_seconds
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
    parser.add_argument("--bnb-lp-seconds", type=float, default=1.0)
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
