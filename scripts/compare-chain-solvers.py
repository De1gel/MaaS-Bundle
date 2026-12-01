"""Compare pure CCP, one-shot SLSQP and saved B&B on the same frozen NLPs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from maas_bundle.benchmarks.regional_ccp import solve_feasible_ccp
from maas_bundle.design.boundary import ChoiceConstraintIndex, CriticalConstraintSet
from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.regional import RestrictedRegionalProblem, ScipyRegionalSolver
from maas_bundle.examples.sioux_falls import build_sioux_falls_problem

TOL = 1e-7


def make_region(problem, assignment, choices):
    constraints = CriticalConstraintSet(assignment, problem.bundle_count)
    constraints.add_all(tuple(ChoiceConstraintIndex(*choice) for choice in choices))
    return RestrictedRegionalProblem(problem, constraints)


def read_menu(record):
    return BundleMenu(record["prices"], record["allowances"])


def measure_menu(regional, full, menu):
    x = regional.layout.pack(menu)
    first_order = regional.first_order_certificate(
        x, feasibility_tolerance=TOL, stationarity_tolerance=1e-5, active_tolerance=1e-4
    )
    return {
        "menu": {"prices": menu.prices.tolist(), "allowances": menu.allowances.tolist()},
        "profit": regional.profit(x),
        "restricted_violation": first_order.primal_violation,
        "restricted_feasible": first_order.primal_violation <= TOL,
        "full_region_violation": full.maximum_constraint_violation(x),
        "normalized_stationarity": first_order.normalized_stationarity_residual,
        "passes_first_order_screen": first_order.satisfies_kkt,
    }


def summarize(rows, method):
    items = [row[method] for row in rows]
    feasible = [item for item in items if item["restricted_feasible"]]
    return {
        "total_seconds": sum(item["seconds"] for item in items),
        "median_seconds": float(np.median([item["seconds"] for item in items])),
        "restricted_feasible_count": len(feasible),
        "full_region_feasible_count": sum(item["full_region_violation"] <= TOL for item in items),
        "first_order_screen_pass_count": sum(item["passes_first_order_screen"] for item in items),
        "stops": dict(Counter(item["status"] for item in items)),
    }


def write_reports(output, report):
    rows = report["calls"]
    report["summary"] = {
        scope: {method: summarize(subset, method) for method in ("ccp", "slsqp", "bnb")}
        for scope, subset in (
            ("all_calls", rows),
            ("last_call_per_region", [row for row in rows if row["is_region_endpoint"]]),
        )
        if subset
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    flat = []
    for row in rows:
        entry = {k: row[k] for k in ("call", "region", "is_region_endpoint", "initial_profit")}
        for method in ("ccp", "slsqp", "bnb"):
            entry.update(
                {
                    f"{method}_{key}": value
                    for key, value in row[method].items()
                    if key not in {"menu", "history"}
                }
            )
        entry["ccp_minus_slsqp"] = row["ccp"]["profit"] - row["slsqp"]["profit"]
        flat.append(entry)
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=flat[0])
        writer.writeheader()
        writer.writerows(flat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bnb",
        type=Path,
        default=Path("results/longest_chain_global_timing_20261027/global_timing.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calls", type=int, nargs="+")
    parser.add_argument("--ccp-seconds", type=float, default=20)
    args = parser.parse_args()
    if not np.isfinite(args.ccp_seconds) or args.ccp_seconds <= 0:
        parser.error("--ccp-seconds must be positive and finite")
    if any((args.output / name).exists() for name in ("comparison.json", "comparison.csv")):
        parser.error("comparison output already exists")
    bnb = json.loads(args.bnb.read_text())
    if not bnb["complete"]:
        parser.error("the B&B batch must have finished recording all requested calls")
    source_trace = Path(bnb["source_trace"])
    trace = json.loads(source_trace.read_text())
    if not trace["complete"] or not trace["matches_saved_fields"]:
        parser.error("the source replay must match its saved trajectory")
    global_calls = {row["call"]: row for row in bnb["calls"]}
    call_numbers = sorted(global_calls) if args.calls is None else args.calls
    if (
        not call_numbers
        or len(set(call_numbers)) != len(call_numbers)
        or any(n not in global_calls for n in call_numbers)
    ):
        parser.error("--calls must identify distinct calls in the B&B report")
    endpoints = {row["region"]: row["call"] for row in trace["calls"]}
    problem = build_sioux_falls_problem(
        oracle_cache_path="results/sioux_falls_five_modes/dual_vertices.npz"
    )
    full_regions = {}
    report = {
        "scope": "saved restricted NLPs; original assignments, constraints and starting menus",
        "trace": str(source_trace),
        "bnb_source": str(args.bnb),
        "bnb_tree_budget_seconds": bnb["node_search_time_limit_per_call"],
        "bnb_gap_target": bnb["target_absolute_gap"],
        "bnb_timing": "saved wall time, including the original SLSQP seed and B&B setup",
        "local_timing": "fresh serial runs; per-solver valuation cache cleared before timing",
        "feasibility_tolerance": TOL,
        "normalized_stationarity_tolerance": 1e-5,
        "active_constraint_tolerance": 1e-4,
        "ccp_seconds": args.ccp_seconds,
        "ccp_max_steps": 100,
        "ccp_max_cuts_per_step": 120,
        "ccp_box_step": {"price": 100, "allowance": 48},
        "ccp_convex_feasibility_tolerance": 1e-8,
        "ccp_profit_stop_tolerance": 1e-6,
        "slsqp_max_iterations": 2000,
        "slsqp_ftol": 1e-9,
        "calls": [],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for n in call_numbers:
        saved = trace["calls"][n - 1]
        if saved["call"] != n or saved["region"] != global_calls[n]["region"]:
            raise ValueError(f"B&B and original replay do not match at call {n}")
        key = saved["assignment_sha256"]
        alpha = np.array(trace["regions"][key]["assigned_bundles"])
        if key not in full_regions:
            choices = (
                (i, int(b), a)
                for i, b in enumerate(alpha)
                for a in range(problem.bundle_count)
                if a != b
            )
            full_regions[key] = make_region(problem, alpha, choices)
        full = full_regions[key]
        initial = read_menu(saved["initial_menu"])

        regional = make_region(problem, alpha, saved["choice_constraints"])
        problem._valuation_cache.clear()
        start = perf_counter()
        ccp = solve_feasible_ccp(regional, initial, time_limit=args.ccp_seconds)
        ccp_seconds = perf_counter() - start
        ccp_metrics = measure_menu(regional, full, ccp.menu)
        ccp_metrics.update(
            seconds=ccp_seconds,
            status=ccp.status,
            iterations=len(ccp.history),
            lp_solves=ccp.lp_solves,
            history=ccp.history,
        )

        regional = make_region(problem, alpha, saved["choice_constraints"])
        problem._valuation_cache.clear()
        solver = ScipyRegionalSolver(
            options={"maxiter": 2000, "ftol": 1e-9},
            check_kkt=False,
            enable_recovery=False,
            enable_fallback=False,
        )
        start = perf_counter()
        sqp = solver.solve(regional, initial)
        sqp_seconds = perf_counter() - start
        sqp_metrics = measure_menu(regional, full, sqp.menu)
        sqp_metrics.update(
            seconds=sqp_seconds,
            status=sqp.status.value,
            native_success=sqp.metrics()["native_success"],
        )

        global_call = global_calls[n]
        bnb_metrics = measure_menu(regional, full, read_menu(global_call["best_menu"]))
        if (
            not bnb_metrics["restricted_feasible"]
            or abs(bnb_metrics["profit"] - global_call["lower_bound"]) > TOL
        ):
            raise ValueError(f"saved B&B incumbent fails re-evaluation at call {n}")
        bnb_metrics.update(
            seconds=global_call["global_total_seconds_including_slsqp"],
            status=global_call["status"],
            upper=global_call["upper_bound"],
            gap=global_call["absolute_gap"],
            nodes=global_call["nodes"],
            certified_to_target=global_call["certified_to_requested_gap"],
        )
        for record in (sqp_metrics, ccp_metrics):
            record["upper_minus_profit"] = (
                bnb_metrics["upper"] - record["profit"] if record["restricted_feasible"] else None
            )
        report["calls"].append(
            {
                "call": n,
                "region": saved["region"],
                "is_region_endpoint": endpoints[saved["region"]] == n,
                "initial_profit": regional.profit(regional.layout.pack(initial)),
                "ccp": ccp_metrics,
                "slsqp": sqp_metrics,
                "bnb": bnb_metrics,
            }
        )
        print(
            f"{n:2d} CCP {ccp.status:<20} {ccp_metrics['profit']:12.8f} {ccp_seconds:6.2f}s "
            f"SLSQP {sqp_metrics['profit']:12.8f} {sqp_seconds:6.2f}s "
            f"B&B [{bnb_metrics['profit']:.8f}, {bnb_metrics['upper']:.8f}]",
            flush=True,
        )
    write_reports(args.output, report)


if __name__ == "__main__":
    main()
