"""Extend saved regional global bounds using HiGHS node relaxations."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csr_matrix, vstack

_SPEC = importlib.util.spec_from_file_location(
    "global_benchmark", Path(__file__).with_name("benchmark-chain-global.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)
_H, PAD = _BASE._H, _BASE.PAD
SOURCE = Path("results/longest_chain_global_timing_20261027")
VERIFICATION = Path("results/longest_trajectory_nlp_verification_20261027/verification.json")
CACHE = "results/sioux_falls_five_modes/dual_vertices.npz"
PROFIT_CUTOFF_PAD = 1e-7
DOMAIN_BOUND_PAD = 2e-7


def corrected_upper(cost, matrix, rhs, equalities, eq_rhs, low, high, result):
    """Correct any dual residual on the finite LP box in extended precision."""
    dtype = np.longdouble
    dual = np.maximum(-result.ineqlin.marginals, 0).astype(dtype)
    eq_dual = -result.eqlin.marginals.astype(dtype)
    residual = cost.astype(dtype) - matrix.astype(dtype).T @ dual
    residual -= equalities.astype(dtype).T @ eq_dual
    correction = np.maximum(residual * low, residual * high).sum()
    upper = dual @ rhs.astype(dtype) + eq_dual @ eq_rhs.astype(dtype) + correction
    return max(float(upper), -float(result.fun)) + PAD


def incumbent_cutoff(rows, rhs, objective, incumbent):
    matrix = vstack((csr_matrix(np.asarray(rows)), csr_matrix(-objective[None, :])))
    return matrix, np.r_[rhs, -incumbent + PROFIT_CUTOFF_PAD]


def budget_vertices(lower, upper, costs, budget):
    """Intersect a box with a positive linear cost cap before forming the envelope."""
    masks = np.array(list(product((False, True), repeat=len(lower))))
    corners = np.where(masks, upper, lower)
    values = corners @ costs
    if budget >= values[-1]:
        return np.unique(corners, axis=0)
    if budget < values[0]:
        return np.empty((0, len(lower)))

    # One halfspace creates new vertices only at its intersections with edges.
    vertices = [corners[values <= budget]]
    for j in np.flatnonzero(upper > lower):
        start = np.flatnonzero(~masks[:, j])
        end = start + 2 ** (len(lower) - j - 1)
        crossing = start[(values[start] < budget) & (values[end] > budget)]
        points = corners[crossing].copy()
        points[:, j] += (budget - values[crossing]) / costs[j]
        vertices.append(points)
    return np.unique(np.vstack(vertices), axis=0)


class HighsSpatialSearch(_BASE.SpatialSearch):
    """Use the original branch logic with a sparse HiGHS relaxation."""

    def __init__(
        self,
        regional,
        seeds,
        *,
        seconds,
        gap,
        node_tightening=False,
        node_gap_limit=np.inf,
        budget_polytope=False,
        record_root=False,
    ):
        super().__init__(regional, None, seeds, seconds=seconds, gap=gap)
        # Options unknown to scipy are forwarded directly to HiGHS.
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads", category=OptimizeWarning
        )
        saturation = np.zeros_like(self.root_upper)
        for i, b in self.keys:
            oracle = self.p.route_oracles[i][b]
            baseline = oracle.slopes[np.all(oracle.omega == 0, axis=1)]
            if len(baseline) == 0:
                saturation[b - 1] = np.inf
                continue
            # Above the cap a zero-usage dual piece beats every piece using
            # this mode, for every demand in support and every other allowance.
            difference = np.maximum(0, oracle.slopes - baseline.max())
            ratios = np.divide(
                difference[:, None],
                oracle.omega,
                out=np.zeros_like(oracle.omega),
                where=oracle.omega > 0,
            )
            cap = self.p.demand_distributions[i].upper * ratios.max(axis=0) + PAD
            saturation[b - 1] = np.maximum(saturation[b - 1], cap)
        self.root_upper = np.minimum(self.root_upper, saturation)
        self.root_sweeps = 2
        self.node_tightening = node_tightening
        self.node_gap_limit = node_gap_limit
        self.budget_polytope = budget_polytope
        self.bundle_budgets = np.full(2, np.inf)
        self.root_budgets_pending = budget_polytope
        self.node_tightenings = 0
        self.record_root = record_root
        self.root_relaxation = None
        self.single_threaded_lp = True

    def solve_lp(self, cost, matrix, limits, equalities, eq_rhs, low, high, deadline):
        lp_arguments = dict(
            A_ub=matrix,
            b_ub=limits,
            A_eq=equalities,
            b_eq=eq_rhs,
            bounds=np.column_stack((low, high)),
            method="highs-ds",
        )
        options = {
            "time_limit": max(0.001, deadline - perf_counter()),
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        }
        if self.single_threaded_lp:
            options["threads"] = 1
        result = linprog(-cost, options=options, **lp_arguments)
        # Another SciPy caller may have initialized HiGHS' process-wide thread pool.
        if "threads" in options and result.status == 4 and perf_counter() < deadline:
            self.single_threaded_lp = False
            options.pop("threads")
            options["time_limit"] = max(0.001, deadline - perf_counter())
            result = linprog(-cost, options=options, **lp_arguments)
        return result

    def solve_box(self, lo, hi, inherited_upper, deadline, *, tighten_node=True):
        if self.budget_polytope:
            gross = self.regional.bundle_demand @ self.caps
            minimum_cost = (self.cost_coefficients * lo).sum(axis=1)
            budgets = np.minimum(self.bundle_budgets, gross - self.best_value - minimum_cost[::-1])
            corners = [
                budget_vertices(
                    lo[b], hi[b], self.cost_coefficients[b], budgets[b] + DOMAIN_BOUND_PAD
                )
                for b in range(2)
            ]
            if any(len(vertices) == 0 for vertices in corners):
                return self.best_value + PAD, (lo + hi) / 2, 1, self.travelers[0]
        else:
            corners = [np.array(list(product(*zip(lo[b], hi[b], strict=True)))) for b in range(2)]
        data = {key: [self.evaluate(*key, v) for v in corners[key[1] - 1]] for key in self.keys}
        eps = np.arange(2, 2 + 2 * self.m).reshape(2, self.m)
        offsets = np.cumsum([eps.max() + 1, *map(len, corners)])
        lam = [np.arange(offsets[b], offsets[b + 1]) for b in range(2)]
        size = sum(map(len, corners))
        g_index = {key: offsets[-1] + j for j, key in enumerate(self.lower_keys)}
        width = offsets[-1] + len(g_index)
        low = np.r_[
            np.zeros(2),
            lo.ravel(),
            np.zeros(size),
            [self.minimum_g[key] for key in self.lower_keys],
        ]
        high = np.r_[
            self.caps[1:],
            hi.ravel(),
            np.ones(size),
            [self.g0[i] + PAD for i, _ in self.lower_keys],
        ]
        cost = np.zeros(width)
        cost[:2] = self.regional.bundle_demand[1:]
        cost[eps] = -self.cost_coefficients
        equalities = np.zeros((2 * (1 + self.m), width))
        eq_rhs = np.zeros(len(equalities))
        for b in range(2):
            j = b * (1 + self.m)
            equalities[j, lam[b]] = 1
            eq_rhs[j] = 1
            equalities[j + 1 : j + 1 + self.m, eps[b]] = np.eye(self.m)
            equalities[j + 1 : j + 1 + self.m, lam[b]] = -corners[b].T
        equalities = csr_matrix(equalities)
        rows, rhs = [], []
        upper = {key: np.array([d[2] for d in data[key]]) for key in self.upper_keys}
        for k in self.regional.active_indices:
            i, b, a = k.traveler, k.assigned_bundle, k.alternative_bundle
            row, offset = np.zeros(width), 0.0
            if b:
                row[b - 1] += 1
                row[g_index[i, b]] += 1
            else:
                offset -= self.g0[i]
            if a:
                row[a - 1] -= 1
                row[lam[a - 1]] -= upper[i, a]
            else:
                offset += self.g0[i]
            rows.append(row)
            rhs.append(offset)
        order = np.zeros(width)
        order[:2] = [1, -1]
        rows.append(order)
        rhs.append(0)

        def add_plane(key, intercept, grad):
            _, b = key
            row = np.zeros(width)
            row[eps[b - 1]] = grad
            row[g_index[key]] = -1
            rows.append(row)
            rhs.append(-intercept)

        for key in self.lower_keys:
            for intercept, grad in self.seed_planes[key] + [d[:2] for d in data[key]]:
                add_plane(key, intercept, grad)

        if self.root_sweeps:
            self.root_sweeps -= 1
            # Optimize coordinate bounds over the LP relaxation restricted to
            # menus that could improve the current feasible incumbent.
            matrix, limits = incumbent_cutoff(rows, rhs, cost, self.best_value)
            changed = False
            for j in np.r_[np.arange(2), eps.ravel()]:
                if perf_counter() >= deadline or high[j] - low[j] <= 1e-7:
                    continue
                unit = np.zeros(width)
                candidate_low, candidate_high = low[j], high[j]
                for sign in (1, -1) if j >= 2 else (1,):
                    unit[j] = sign
                    lp = self.solve_lp(
                        unit, matrix, limits, equalities, eq_rhs, low, high, deadline
                    )
                    if lp.success:
                        limit = (
                            corrected_upper(unit, matrix, limits, equalities, eq_rhs, low, high, lp)
                            + 1e-7
                        )
                        if sign > 0:
                            candidate_high = min(candidate_high, limit)
                        else:
                            candidate_low = max(candidate_low, -limit)
                if candidate_low <= candidate_high:
                    changed |= (high[j] - candidate_high + candidate_low - low[j]) > 1e-7
                    low[j], high[j] = candidate_low, candidate_high
            if changed:
                lo[:], hi[:] = low[eps], high[eps]
                self.caps[1:] = high[:2]
                return self.solve_box(lo, hi, inherited_upper, deadline)
            self.root_sweeps = 0

        if self.root_budgets_pending:
            self.root_budgets_pending = False
            matrix, limits = incumbent_cutoff(rows, rhs, cost, self.best_value)
            for b in range(2):
                if perf_counter() >= deadline:
                    break
                unit = np.zeros(width)
                unit[eps[b]] = self.cost_coefficients[b]
                lp = self.solve_lp(unit, matrix, limits, equalities, eq_rhs, low, high, deadline)
                if lp.success:
                    self.bundle_budgets[b] = corrected_upper(
                        unit, matrix, limits, equalities, eq_rhs, low, high, lp
                    )
            if perf_counter() < deadline:
                return self.solve_box(lo, hi, inherited_upper, deadline)

        bound = inherited_upper
        point, branch_bundle, branch_traveler = (lo + hi) / 2, 1, self.travelers[0]
        result = None
        for _ in range(6):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            matrix, limits = csr_matrix(np.asarray(rows)), np.asarray(rhs)
            result = self.solve_lp(cost, matrix, limits, equalities, eq_rhs, low, high, deadline)
            if result.status == 2:
                return -np.inf, point, branch_bundle, branch_traveler
            if not result.success:
                break
            bound = min(
                bound, corrected_upper(cost, matrix, limits, equalities, eq_rhs, low, high, result)
            )
            point = np.clip(result.x[eps], lo, hi)
            self.profile(point)
            if bound <= self.best_value + self.target_gap:
                break
            weights = dict.fromkeys(self.upper_keys, 0.0)
            duals = result.ineqlin.marginals[: len(self.regional.active_indices)]
            for k, dual in zip(self.regional.active_indices, duals, strict=True):
                if k.alternative_bundle:
                    weights[k.traveler, k.alternative_bundle] += max(0.0, -dual)
            worst_upper = worst_lower = 0.0
            worst_score = -1.0
            for key in self.upper_keys:
                i, b = key
                exact = self.evaluate(i, b, point[b - 1])[3]
                error = upper[key] @ result.x[lam[b - 1]] - exact
                worst_upper = max(worst_upper, error)
                score = max(0, error) * (weights[key] + PAD)
                if score > worst_score:
                    worst_score, branch_bundle, branch_traveler = score, b, i
            for key in self.lower_keys:
                i, b = key
                intercept, grad, _, exact = self.evaluate(i, b, point[b - 1])
                worst_lower = max(worst_lower, exact - result.x[g_index[key]])
                add_plane(key, intercept, grad)
            if worst_lower < max(1e-6, 0.05 * worst_upper):
                break

        if (
            self.record_root
            and self.root_relaxation is None
            and result is not None
            and result.success
        ):
            self.root_relaxation = (result.x[:2], point, corners, [result.x[x] for x in lam])

        if (
            self.node_tightening
            and tighten_node
            and result is not None
            and result.success
            and self.target_gap < bound - self.best_value <= self.node_gap_limit
            and perf_counter() < deadline
        ):
            matrix, limits = incumbent_cutoff(rows, rhs, cost, self.best_value)
            b = branch_bundle - 1
            gradients = np.array([d[1] for d in data[branch_traveler, branch_bundle]])
            scores = (hi[b] - lo[b]) * np.maximum(np.ptp(gradients, axis=0), 1e-8)
            lower, upper = lo.copy(), hi.copy()
            for j in np.argsort(-scores)[:2]:
                unit = np.zeros(width)
                for sign in (1, -1):
                    if perf_counter() >= deadline:
                        break
                    unit[eps[b, j]] = sign
                    lp = self.solve_lp(
                        unit, matrix, limits, equalities, eq_rhs, low, high, deadline
                    )
                    if lp.status == 2:
                        return (
                            min(bound, self.best_value + PAD),
                            point,
                            branch_bundle,
                            branch_traveler,
                        )
                    if not lp.success:
                        continue
                    limit = (
                        corrected_upper(unit, matrix, limits, equalities, eq_rhs, low, high, lp)
                        + DOMAIN_BOUND_PAD
                    )
                    if sign > 0:
                        upper[b, j] = min(upper[b, j], limit)
                    else:
                        lower[b, j] = max(lower[b, j], -limit)
            widths = hi - lo
            if (
                np.all(upper >= lower)
                and np.any(widths - (upper - lower) > 0.2 * widths + 1e-6)
                and perf_counter() < deadline
            ):
                self.node_tightenings += 1
                lo[:], hi[:] = lower, upper
                return self.solve_box(lo, hi, bound, deadline, tighten_node=False)
        return bound, point, branch_bundle, branch_traveler


def restore(record):
    return _H._HELPERS.restore_menu(record)


def separate_root_choices(full, retained, choices, seeds, gap, deadline, *, budget_polytope):
    """Add original rows whose LP relaxations cut the previous root solution."""
    for _ in range(3):
        if perf_counter() >= deadline:
            break
        probe = HighsSpatialSearch(
            retained, seeds, seconds=6, gap=gap, budget_polytope=budget_polytope, record_root=True
        )
        probe.solve_box(
            probe.root_lower.copy(),
            probe.root_upper.copy(),
            retained.bundle_demand @ probe.caps,
            min(deadline, perf_counter() + 6),
        )
        if probe.root_relaxation is None:
            break
        prices, allowances, vertices, weights = probe.root_relaxation
        menu = _BASE.BundleMenu(np.r_[0, prices], np.vstack([np.zeros(probe.m), allowances]))
        residuals = full.constraint_values(full.layout.pack(menu))[: len(full.active_indices)]
        additions = set()
        counts = Counter()
        for j in np.argsort(-residuals):
            if residuals[j] <= 1e-6 or perf_counter() >= deadline:
                break
            key = full.active_indices[j]
            i, b, a = key.traveler, key.assigned_bundle, key.alternative_bundle
            if (i, b, a) in choices or counts[b, a] >= 3:
                continue
            g0 = 0.0
            if b == 0 or a == 0:
                g0 = full.problem.route_oracles[i][0].expected_value(
                    menu.allowances[0], full.problem.demand_distributions[i]
                )
            gb_lower = g0
            if b:
                intercept, gradient, _, _ = probe.evaluate(i, b, menu.allowances[b])
                gb_lower = intercept + gradient @ menu.allowances[b]
            ga_upper = g0
            if a:
                ga_upper = sum(
                    weight * probe.evaluate(i, a, vertex)[2]
                    for weight, vertex in zip(weights[a - 1], vertices[a - 1], strict=True)
                    if weight > 0
                )
            if menu.prices[b] - menu.prices[a] + gb_lower - ga_upper > 1e-6:
                additions.add((i, b, a))
                counts[b, a] += 1
        if not additions:
            break
        choices.update(additions)
        # Recompute the saturation caps for the expanded set of valuation keys.
        retained = _H.make_regional(full.problem, full.assigned_bundles, sorted(choices))
    return retained


def run_one(
    number,
    seconds,
    gap,
    previous,
    extra_rows_per_pair=0,
    *,
    node_tightening=False,
    node_gap_limit=np.inf,
    budget_polytope=False,
    separate_root=False,
):
    historical = json.loads((SOURCE / "global_timing.json").read_text())
    baseline = historical["calls"][number - 1]
    trace = json.loads(Path(historical["source_trace"]).read_text())
    saved = trace["calls"][number - 1]
    problem = _H.build_sioux_falls_problem(oracle_cache_path=CACHE)
    alpha = np.array(trace["regions"][saved["assignment_sha256"]]["assigned_bundles"])
    full = _H.make_regional(
        problem,
        alpha,
        [(i, int(b), a) for i, b in enumerate(alpha) for a in range(3) if a != b],
    )
    seeds = [restore(saved["menu"]), restore(baseline["best_menu"])]
    verified = json.loads(VERIFICATION.read_text())
    checked = next(run for run in verified["runs"] if run["call"] == number)
    seeds.extend(
        restore(item["menu"])
        for item in [checked["original"], *checked["restarts"]]
        if item.get("menu")
    )

    def feasible_profits(menus):
        return [
            (full.profit(full.layout.pack(menu)), menu)
            for menu in menus
            if full.maximum_constraint_violation(full.layout.pack(menu)) <= 1e-7
        ]

    old_lower, _ = max(feasible_profits(seeds[:2]), key=lambda x: x[0])
    old_upper = baseline["upper_bound"]
    if number == 41:
        pilot = json.loads((SOURCE / "pilot_call_41_60s_v1.json").read_text())["calls"][0]
        old_upper = min(old_upper, pilot["upper_bound"])
    if previous is not None:
        seed = restore(previous["best_full_region_menu"])
        old_lower, _ = max(feasible_profits([*seeds[:2], seed]), key=lambda x: x[0])
        seeds.append(seed)
        old_upper = min(old_upper, previous["upper"])
    choices = {tuple(row) for row in saved["choice_constraints"]}
    if extra_rows_per_pair:
        _, anchor = max(feasible_profits(seeds), key=lambda item: item[0])
        values = full.constraint_values(full.layout.pack(anchor))
        counts = {}
        for j in np.argsort(-values[: len(full.active_indices)]):
            key = full.active_indices[j]
            pair = (key.assigned_bundle, key.alternative_bundle)
            row = (key.traveler, *pair)
            if row not in choices and counts.get(pair, 0) < extra_rows_per_pair:
                choices.add(row)
                counts[pair] = counts.get(pair, 0) + 1
    retained = _H.make_regional(problem, alpha, sorted(choices))
    started = perf_counter()
    if separate_root:
        retained = separate_root_choices(
            full,
            retained,
            choices,
            seeds,
            gap,
            started + min(22, seconds / 3),
            budget_polytope=budget_polytope,
        )
    search = HighsSpatialSearch(
        retained,
        seeds,
        seconds=max(0, seconds - (perf_counter() - started)),
        gap=gap,
        node_tightening=node_tightening,
        node_gap_limit=node_gap_limit,
        budget_polytope=budget_polytope,
    )
    result = search.run()
    lower, menu = max(feasible_profits([*seeds, restore(result["best_menu"])]), key=lambda x: x[0])
    upper = min(old_upper, result["upper_bound"])
    if upper < lower - 1e-7:
        raise ValueError(f"Conflicting bounds in call {number}: {lower} > {upper}")
    return {
        "call": number,
        "region": saved["region"],
        "old_lower": old_lower,
        "old_upper": old_upper,
        "lower": lower,
        "upper": max(lower, upper),
        "gap": max(0.0, upper - lower),
        "seconds": perf_counter() - started,
        "best_full_region_menu": _H.record_menu(menu),
        "full_region_violation": full.maximum_constraint_violation(full.layout.pack(menu)),
        "retained_choice_constraints": len(choices),
        "node_tightenings": search.node_tightenings,
        "search": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calls", required=True, type=int, nargs="+")
    parser.add_argument("--previous", type=Path, help="JSON report with bounds to retain")
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--gap", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extra-rows-per-pair", type=int, default=0)
    parser.add_argument("--node-tightening", action="store_true")
    parser.add_argument("--node-gap-limit", type=float, help="only tighten nodes below this gap")
    parser.add_argument("--budget-polytope", action="store_true")
    parser.add_argument("--separate-root", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "bounds.json"
    if path.exists():
        parser.error("use a new output directory to preserve existing results")
    previous = {}
    if args.previous is not None:
        previous = {row["call"]: row for row in json.loads(args.previous.read_text())["calls"]}
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed(
            [
                pool.submit(
                    run_one,
                    n,
                    args.seconds,
                    args.gap,
                    previous.get(n),
                    args.extra_rows_per_pair,
                    node_tightening=args.node_tightening,
                    node_gap_limit=np.inf if args.node_gap_limit is None else args.node_gap_limit,
                    budget_polytope=args.budget_polytope,
                    separate_root=args.separate_root,
                )
                for n in args.calls
            ]
        ):
            result = future.result()
            records.append(result)
            records.sort(key=lambda r: r["call"])
            _BASE.save(
                path,
                {
                    "seconds_per_call": args.seconds,
                    "target_gap": args.gap,
                    "workers": args.workers,
                    "node_tightening": args.node_tightening,
                    "node_gap_limit": args.node_gap_limit,
                    "budget_polytope": args.budget_polytope,
                    "separate_root": args.separate_root,
                    "calls": records,
                },
            )
            names = ["call", "region", "old_lower", "old_upper", "lower", "upper", "gap", "seconds"]
            with (args.output / "bounds.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=names, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(records)
            print(json.dumps({key: result[key] for key in names}), flush=True)


if __name__ == "__main__":
    main()
