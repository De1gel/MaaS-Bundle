"""Verify a feasible CCP prototype with LP cutting planes and the exact oracle.

This is a fixed-assignment experiment, not a replacement regional solver or a
global-optimality claim. Run with PYTHONPATH=src in the maas-bundle environment.
No demand discretization or new dual-vertex enumeration is performed.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from maas_bundle.benchmarks.regional_ccp import solve_feasible_ccp
from maas_bundle.design.boundary import ChoiceConstraintIndex, CriticalConstraintSet
from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.regional import MenuVariableLayout, RestrictedRegionalProblem
from maas_bundle.examples.sioux_falls import (
    build_sioux_falls_problem,
    initial_sioux_falls_menu,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outer-iterations", type=int, default=15)
    parser.add_argument("--cut-iterations", type=int, default=120)
    parser.add_argument("--radius", type=float, default=48.0)
    parser.add_argument("--starts", type=int, default=3)
    args = parser.parse_args()
    problem = build_sioux_falls_problem(
        oracle_cache_path="results/sioux_falls_five_modes/dual_vertices.npz"
    )
    initial = initial_sioux_falls_menu()
    layout = MenuVariableLayout(problem.bundle_count, problem.mode_count)
    report = {
        "method": "feasible CCP; convex subproblems solved by LP cutting planes",
        "scope": "fixed assignment; linear provision cost; bounded step box",
        "traveler_count": problem.traveler_count,
        "mode_count": problem.mode_count,
        "upper_variables": layout.variable_count,
        "normalized_profit_units": "USD/representative weighted person/month",
        "feasibility_tolerance": 1e-8,
        "allowance_step_radius": args.radius,
        "price_step_radius": 100.0,
        "outer_iteration_limit": args.outer_iterations,
        "cut_iteration_limit": args.cut_iterations,
        "runs": [],
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    # A rank > 1 rules out a differentiable common scalar valuation coordinate.
    coordinate_allowances = initial.allowances.copy()
    coordinate_allowances[1] += np.array([0.123, 0.456, 0.789, 0.246, 0.357])
    coordinate_menu = BundleMenu(initial.prices, coordinate_allowances)
    initial_values = problem.evaluate_valuations(coordinate_menu)
    gradients = -initial_values.expected_omega[:, 1]
    finite_difference = np.empty_like(gradients)
    step = 1e-4
    for mode in range(problem.mode_count):
        high, low = coordinate_allowances.copy(), coordinate_allowances.copy()
        high[1, mode] += step
        low[1, mode] -= step
        vh = problem.evaluate_valuations(BundleMenu(initial.prices, high)).route_values[:, 1]
        vl = problem.evaluate_valuations(BundleMenu(initial.prices, low)).route_values[:, 1]
        finite_difference[:, mode] = (vh - vl) / (2 * step)
    report["valuation_coordinate_check"] = {
        "allowance_point": coordinate_allowances[1].tolist(),
        "oracle_gradient_singular_values": np.linalg.svd(gradients, compute_uv=False).tolist(),
        "finite_difference_singular_values": np.linalg.svd(
            finite_difference, compute_uv=False
        ).tolist(),
        "gradient_max_difference": float(np.max(np.abs(gradients - finite_difference))),
    }

    # Construct actual paired-choice boundary points; search for a strict Jensen
    # gap using the same cached oracle used in the full experiment.
    rng = np.random.default_rng(20261021)
    best_gap = -np.inf
    counterexample = None
    for _ in range(16):
        low = rng.uniform(0, 20, problem.mode_count)
        high = low + rng.uniform(10, 70, problem.mode_count)
        premium = high + 40
        values = []
        for allowance in (low, high, (low + high) / 2):
            menu = BundleMenu(
                np.array([0.0, 10.0, 20.0]),
                np.array([np.zeros(problem.mode_count), allowance, premium]),
            )
            values.append(problem.evaluate_valuations(menu).route_values)
        gap = (values[0][:, 1] + values[1][:, 1]) / 2 - values[2][:, 1]
        traveler = int(np.argmax(gap))
        if gap[traveler] > best_gap:
            best_gap = float(gap[traveler])
            prices = [10 + v[traveler, 1] - v[traveler, 2] for v in values[:2]]
            counterexample = {
                "traveler_index": traveler,
                "assigned_option": 2,
                "alternative_option": 1,
                "basic_allowance_endpoints": [low.tolist(), high.tolist()],
                "premium_allowance_fixed": premium.tolist(),
                "basic_price_fixed": 10.0,
                "premium_price_endpoints": [float(p) for p in prices],
                "endpoint_choice_residuals": [
                    float(prices[j] - 10 + values[j][traveler, 2] - values[j][traveler, 1])
                    for j in range(2)
                ],
                "midpoint_choice_violation": best_gap,
                "scope": "one exact choice constraint; not the full assignment region",
            }
    report["nonconvex_choice_counterexample"] = counterexample
    save()

    def record_step(run, candidate, entry):
        run["history"].append(entry)
        run["final_prices"] = candidate.prices.tolist()
        run["final_allowances"] = candidate.allowances.tolist()
        run["final_fixed_assignment_profit"] = entry["fixed_assignment_profit"]
        run["elapsed_seconds"] = entry["elapsed_seconds"]
        print(json.dumps({"start": run["start"], **entry}), flush=True)
        save()

    for start in range(args.starts):
        if start == 0:
            menu = initial
        else:
            source_dir = Path("results/sioux_falls_five_modes/multistart_100_20261019")
            record = json.loads((source_dir / f"start_{start + 1:03d}.json").read_text())
            menu = BundleMenu(
                np.array(record["initial_prices"]), np.array(record["initial_allowances"])
            )
        started = perf_counter()
        assignment = problem.evaluate_assignment(menu, choice_tolerance=1e-9)
        alpha = assignment.bundle_indices
        critical = CriticalConstraintSet(alpha, problem.bundle_count)
        ii, aa = np.where(np.arange(problem.bundle_count)[None, :] != alpha[:, None])
        critical.add_all(
            tuple(
                ChoiceConstraintIndex(int(i), int(alpha[i]), int(a))
                for i, a in zip(ii, aa, strict=True)
            )
        )
        regional = RestrictedRegionalProblem(problem, critical)
        run = {
            "start": start + 1,
            "initial_fixed_assignment_profit": assignment.total_profit,
            "choice_constraint_count": len(ii),
            "initial_prices": menu.prices.tolist(),
            "initial_allowances": menu.allowances.tolist(),
            "history": [],
            "status": "outer_iteration_limit",
        }
        report["runs"].append(run)
        result = solve_feasible_ccp(
            regional,
            menu,
            outer_iterations=args.outer_iterations,
            cut_iterations=args.cut_iterations,
            allowance_step_radius=args.radius,
            entry_tolerance=1e-8,
            on_step=partial(record_step, run),
        )
        run["status"] = (
            "small_improvement; not a local-optimality certificate"
            if result.status == "small_improvement"
            else result.status
        )
        run["final_prices"] = result.menu.prices.tolist()
        run["final_allowances"] = result.menu.allowances.tolist()
        run["final_fixed_assignment_profit"] = regional.profit(layout.pack(result.menu))
        run["elapsed_seconds"] = perf_counter() - started
        save()
    print(
        json.dumps({"output": str(args.output), "statuses": [r["status"] for r in report["runs"]]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
