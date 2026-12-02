"""Compare CCP and SLSQP on fully checked regional endpoints under four costs."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from maas_bundle.benchmarks.regional_ccp import solve_feasible_ccp
from maas_bundle.design.boundary import (
    ChoiceConstraintIndex,
    CriticalConstraintSet,
    separate_choice_constraints,
)
from maas_bundle.design.regional import RestrictedRegionalProblem, ScipyRegionalSolver

_SPEC = importlib.util.spec_from_file_location(
    "cost_bounds", Path(__file__).with_name("refine-regional-global-bounds.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_BOUNDS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BOUNDS)
TOL = 1e-7


def compare_local(full, saved_rows, seed, method, ccp_seconds, cost_hessian):
    problem = full.problem
    problem._valuation_cache.clear()
    critical = CriticalConstraintSet(full.assigned_bundles, problem.bundle_count)
    critical.add_all(tuple(ChoiceConstraintIndex(*row) for row in saved_rows))
    sqp = ScipyRegionalSolver(
        options={"maxiter": 2000, "ftol": 1e-10},
        feasibility_tolerance=TOL,
        check_kkt=False,
        enable_recovery=False,
        enable_fallback=False,
    )
    start = perf_counter()
    best = seed
    best_profit = full.profit(full.layout.pack(seed))
    steps = lp_solves = cg_round = 0
    status = solver_status = "constraint_generation_limit"
    while cg_round < 30:
        remaining = ccp_seconds - (perf_counter() - start)
        if method == "ccp" and remaining <= 0:
            status = "time_limit"
            break
        cg_round += 1
        regional = RestrictedRegionalProblem(problem, critical)
        if method == "ccp":
            result = solve_feasible_ccp(
                regional,
                best,
                time_limit=remaining,
                outer_iterations=200,
                improvement_tolerance=1e-7,
                cost_hessian_upper=cost_hessian,
            )
            solver_status = result.status
            steps += len(result.history)
            lp_solves += result.lp_solves
        else:
            result = sqp.solve(regional, best)
            solver_status = result.status.value
        candidate = result.menu
        x = full.layout.pack(candidate)
        if full.maximum_constraint_violation(x) <= TOL:
            profit = full.profit(x)
            if profit >= best_profit:
                best, best_profit = candidate, profit
            status = "full_feasible"
            break
        separation = separate_choice_constraints(
            candidate, problem.evaluate_valuations(candidate), critical, violation_tolerance=TOL
        )
        if critical.add_all(tuple(item.index for item in separation.additions)) == 0:
            status = "constraint_generation_stalled"
            break
    return {
        "profit": best_profit,
        "menu": _BOUNDS._H.record_menu(best),
        "seconds": perf_counter() - start,
        "status": status,
        "solver_status": solver_status,
        "rounds": cg_round,
        "ccp_steps": steps if method == "ccp" else None,
        "ccp_lp_solves": lp_solves if method == "ccp" else None,
        "full_region_violation": full.maximum_constraint_violation(full.layout.pack(best)),
    }


def run_call(problem, trace, call, cost_case, ccp_seconds, cost_hessian):
    saved = trace["calls"][call - 1]
    assignment = np.asarray(trace["regions"][saved["assignment_sha256"]]["assigned_bundles"])
    full = _BOUNDS._H.make_regional(
        problem,
        assignment,
        [(i, int(b), a) for i, b in enumerate(assignment) for a in range(3) if a != b],
    )
    for name in ("initial_menu", "menu"):
        seed = _BOUNDS.restore(saved[name])
        x = full.layout.pack(seed)
        if full.maximum_constraint_violation(x) <= TOL:
            break
    else:
        raise ValueError(f"Neither archived menu is full-region feasible in call {call}")
    return {
        "call": call,
        "region": saved["region"],
        "cost_case": cost_case,
        "seed_source": name,
        "initial_profit": full.profit(x),
        "ccp": compare_local(
            full, saved["choice_constraints"], seed, "ccp", ccp_seconds, cost_hessian
        ),
        "slsqp": compare_local(
            full, saved["choice_constraints"], seed, "slsqp", ccp_seconds, cost_hessian
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-case", choices=_BOUNDS.COST_CASES, required=True)
    parser.add_argument("--calls", type=int, nargs="+", required=True)
    parser.add_argument("--ccp-seconds", type=float, default=90)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.ccp_seconds) or args.ccp_seconds <= 0:
        parser.error("--ccp-seconds must be positive and finite")
    if args.output.exists():
        parser.error("comparison output already exists")
    archived = json.loads((_BOUNDS.SOURCE / "global_timing.json").read_text())
    trace = json.loads(Path(archived["source_trace"]).read_text())
    base = _BOUNDS._H.build_sioux_falls_problem(oracle_cache_path=_BOUNDS.CACHE)
    problem = _BOUNDS.benchmark_cost(base, args.cost_case)
    # For s + (1 - cos(s/3))/4 the second derivative in s is at most 1/36.
    hessian = (
        np.outer(base.unit_allowance_cost, base.unit_allowance_cost) / 36
        if args.cost_case == "nonconvex"
        else None
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for call in args.calls:
        row = run_call(problem, trace, call, args.cost_case, args.ccp_seconds, hessian)
        rows.append(row)
        _BOUNDS._BASE.save(args.output, {"cost_case": args.cost_case, "calls": rows})
        print(
            f"{args.cost_case} {row['region']}: CCP {row['ccp']['profit']:.10f}, "
            f"SLSQP {row['slsqp']['profit']:.10f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
