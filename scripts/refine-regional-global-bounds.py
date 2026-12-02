"""Extend saved regional global bounds using HiGHS node relaxations."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csr_matrix, vstack

from maas_bundle.design.cost import (
    CallableProvisionCost,
    checked_cost_gradients,
    checked_cost_values,
)
from maas_bundle.design.primal import solve_fixed_assignment
from maas_bundle.design.regional import ScipyRegionalSolver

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
COST_CASES = ("linear", "convex", "concave", "nonconvex")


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
    """Vertices of a box intersected with one affine cost cut."""
    masks = np.array(list(product((False, True), repeat=len(lower))))
    corners = np.where(masks, upper, lower)
    values = corners @ costs
    if budget >= values.max():
        return np.unique(corners, axis=0)
    if budget < values.min():
        return np.empty((0, len(lower)))

    # One halfspace creates new vertices only at its intersections with edges.
    vertices = [corners[values <= budget]]
    for j in np.flatnonzero((upper > lower) & (costs != 0)):
        start = np.flatnonzero(~masks[:, j])
        end = start + 2 ** (len(lower) - j - 1)
        below = np.minimum(values[start], values[end]) < budget
        above = np.maximum(values[start], values[end]) > budget
        crossing = start[below & above]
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
        linear_reference=None,
    ):
        self.linear_reference = linear_reference
        super().__init__(regional, None, seeds, seconds=seconds, gap=gap)
        # Options unknown to scipy are forwarded directly to HiGHS.
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads", category=OptimizeWarning
        )
        if self.cost_kind == "linear":
            self.root_upper = np.minimum(self.root_upper, self.saturation_caps())
        self.root_sweeps = 2
        self.node_tightening = node_tightening
        self.node_gap_limit = node_gap_limit
        self.budget_polytope = budget_polytope
        self.bundle_budgets = np.full(2, np.inf)
        self.root_budgets_pending = budget_polytope and self.cost_kind in ("linear", "convex")
        self.node_tightenings = 0
        self.record_root = record_root
        self.root_relaxation = None
        self.single_threaded_lp = True

    def saturation_caps(self):
        saturation = np.zeros((2, self.m))
        for i, b in self.keys:
            oracle = self.p.route_oracles[i][b]
            baseline = oracle.slopes[np.all(oracle.omega == 0, axis=1)]
            demand_upper = getattr(self.p.demand_distributions[i], "upper", np.inf)
            if len(baseline) == 0 or not np.isfinite(demand_upper):
                saturation[b - 1] = np.inf
                continue
            # Above the cap a zero-usage dual piece dominates every piece using this mode.
            differences = np.maximum(0, oracle.slopes - baseline.max())
            ratios = np.divide(
                differences[:, None],
                oracle.omega,
                out=np.zeros_like(oracle.omega),
                where=oracle.omega > 0,
            )
            cap = demand_upper * ratios.max(axis=0) + PAD
            saturation[b - 1] = np.maximum(saturation[b - 1], cap)
        return saturation

    def initialize_cost(self):
        self.demand = self.regional.bundle_demand[1:]
        self.provision_cost = self.p.provision_cost
        if self.p.unit_allowance_cost is not None:
            self.cost_kind = "linear"
            super().initialize_cost()
            return
        self.cost_kind = getattr(self.provision_cost, "curvature", "general")
        if self.cost_kind not in ("convex", "concave", "general"):
            raise ValueError(
                "Nonlinear provision cost curvature must be convex, concave or general"
            )
        self.cost_nondecreasing = getattr(self.provision_cost, "nondecreasing", False)
        self.cost_box_bound = getattr(self.provision_cost, "box_lower_bound", None)
        self.cost_box_plane = getattr(self.provision_cost, "box_affine_lower_bound", None)
        if (
            self.cost_kind == "convex"
            and isinstance(self.provision_cost, CallableProvisionCost)
            and self.provision_cost.gradient is None
        ):
            # Finite differences are useful for local searches, but do not certify supports.
            self.cost_kind = "general"
        self.domain_upper = self.p.allowance_upper_bounds.copy()
        if self.cost_nondecreasing:
            self.domain_upper = np.minimum(self.domain_upper, self.saturation_caps())
        if not np.all(np.isfinite(self.domain_upper)):
            raise ValueError(
                "Nonlinear B&B needs finite allowance bounds, or nondecreasing cost "
                "and finite route-value saturation caps"
            )

    def allowance_caps(self):
        if self.cost_kind == "linear":
            return super().allowance_caps()
        return self.domain_upper.copy()

    def weighted_cost(self, allowances):
        inputs = allowances.view()
        inputs.setflags(write=False)
        return self.demand * checked_cost_values(self.provision_cost, inputs)

    def profile(self, eps):
        previous_value, previous_menu = self.best_value, self.best_menu
        super().profile(eps)
        if self.linear_reference is not None and self.best_value > previous_value:
            unit, upper = self.linear_reference
            menu = self.best_menu
            linear_profit = self.demand @ (menu.prices[1:] - menu.allowances[1:] @ unit)
            if linear_profit > upper + PROFIT_CUTOFF_PAD:
                self.best_value, self.best_menu = previous_value, previous_menu

    def bundle_cost_at(self, b, vertices):
        allowances = np.zeros((2, self.m))
        values = []
        for vertex in vertices:
            allowances[b] = vertex
            values.append(self.weighted_cost(allowances)[b])
        return np.asarray(values)

    def cost_floor(self, lo, hi):
        if self.cost_kind == "linear":
            return (self.cost_coefficients * lo).sum(axis=1)
        floor = self.weighted_cost(lo) if self.cost_nondecreasing else np.zeros(2)
        if self.cost_box_bound is not None:
            bounds = np.asarray(self.cost_box_bound(lo.copy(), hi.copy()), dtype=float)
            if bounds.shape != (2,) or not np.all(np.isfinite(bounds)):
                raise ValueError("box_lower_bound must return two finite per-subscriber bounds")
            floor = np.maximum(floor, self.demand * bounds)
        return np.maximum(0, floor - PAD)

    def cost_support(self, point):
        inputs = point.view()
        inputs.setflags(write=False)
        gradients = self.demand[:, None] * checked_cost_gradients(self.provision_cost, inputs)
        intercepts = self.weighted_cost(point) - (point * gradients).sum(axis=1) - PAD
        return intercepts, gradients

    def box_cost_support(self, lo, hi):
        if self.cost_kind != "general" or self.cost_box_plane is None:
            return None
        intercept, slopes = self.cost_box_plane(lo.copy(), hi.copy())
        intercept, slopes = np.asarray(intercept, dtype=float), np.asarray(slopes, dtype=float)
        if intercept.shape != (2,) or slopes.shape != lo.shape:
            raise ValueError("box_affine_lower_bound must return shapes (B,) and (B, M)")
        if not np.all(np.isfinite(intercept)) or not np.all(np.isfinite(slopes)):
            raise ValueError("box_affine_lower_bound must return finite coefficients")
        return self.demand * intercept - PAD, self.demand[:, None] * slopes

    def tighten(self, lo, hi):
        if self.cost_kind == "linear":
            return super().tighten(lo, hi)
        gross = self.regional.bundle_demand @ self.caps
        return None if self.cost_floor(lo, hi).sum() > gross - self.best_value + PAD else hi

    def clip_corners(self, lo, hi, corners, floor, box_plane):
        gross = self.regional.bundle_demand @ self.caps
        budgets = np.minimum(self.bundle_budgets, gross - self.best_value - floor[::-1])
        budgets += DOMAIN_BOUND_PAD
        if self.cost_kind == "linear":
            return [
                budget_vertices(lo[b], hi[b], self.cost_coefficients[b], budgets[b])
                for b in range(2)
            ]
        if self.cost_kind == "convex":
            intercept, slopes = self.cost_support(hi)
        elif self.cost_kind == "concave":
            widths = hi - lo
            slopes = np.zeros_like(lo)
            intercept = np.zeros(2)
            for b in range(2):
                axis_points = lo[b] + np.diag(widths[b])
                base_cost = self.bundle_cost_at(b, [lo[b]])[0]
                slopes[b] = np.divide(
                    self.bundle_cost_at(b, axis_points) - base_cost,
                    widths[b],
                    out=np.zeros(self.m),
                    where=widths[b] > 0,
                )
                # Valid on all vertices, hence valid throughout for concave K.
                residuals = self.bundle_cost_at(b, corners[b]) - corners[b] @ slopes[b]
                intercept[b] = residuals.min() - PAD
        elif box_plane is not None:
            intercept, slopes = box_plane
        else:
            return corners
        return [
            budget_vertices(lo[b], hi[b], slopes[b], budgets[b] - intercept[b]) for b in range(2)
        ]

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
        corners = [np.array(list(product(*zip(lo[b], hi[b], strict=True)))) for b in range(2)]
        floor = self.cost_floor(lo, hi)
        box_plane = self.box_cost_support(lo, hi)
        if self.budget_polytope:
            corners = self.clip_corners(lo, hi, corners, floor, box_plane)
            if any(len(vertices) == 0 for vertices in corners):
                return self.best_value + PAD, (lo + hi) / 2, 1, self.travelers[0]
        vertex_cost = (
            [self.bundle_cost_at(b, corners[b]) for b in range(2)]
            if self.cost_kind in ("convex", "concave")
            else []
        )
        data = {key: [self.evaluate(*key, v) for v in corners[key[1] - 1]] for key in self.keys}
        eps = np.arange(2, 2 + 2 * self.m).reshape(2, self.m)
        offsets = np.cumsum([eps.max() + 1, *map(len, corners)])
        lam = [np.arange(offsets[b], offsets[b + 1]) for b in range(2)]
        size = sum(map(len, corners))
        g_index = {key: offsets[-1] + j for j, key in enumerate(self.lower_keys)}
        valuation_end = offsets[-1] + len(g_index)
        cost_vars = (
            np.arange(valuation_end, valuation_end + 2)
            if self.cost_kind in ("convex", "general")
            else np.empty(0, dtype=int)
        )
        width = valuation_end + len(cost_vars)
        cost_ceiling = floor
        if self.cost_kind == "convex":
            cost_ceiling = np.maximum(floor, [values.max() + PAD for values in vertex_cost])
        elif box_plane is not None:
            intercept, slopes = box_plane
            # A feasible lift can set the auxiliary cost to max(floor, plane).
            plane_max = [intercept[b] + (corners[b] @ slopes[b]).max() for b in range(2)]
            cost_ceiling = np.maximum(floor, np.asarray(plane_max) + PAD)
        low = np.r_[
            np.zeros(2),
            lo.ravel(),
            np.zeros(size),
            [self.minimum_g[key] for key in self.lower_keys],
            floor[: len(cost_vars)],
        ]
        high = np.r_[
            self.caps[1:],
            hi.ravel(),
            np.ones(size),
            [self.g0[i] + PAD for i, _ in self.lower_keys],
            cost_ceiling[: len(cost_vars)],
        ]
        cost_rows = np.zeros((2, width))
        for b in range(2):
            if self.cost_kind == "linear":
                cost_rows[b, eps[b]] = self.cost_coefficients[b]
            elif self.cost_kind == "concave":
                cost_rows[b, lam[b]] = np.maximum(0, vertex_cost[b] - PAD)
            else:
                cost_rows[b, cost_vars[b]] = 1.0
        cost = -cost_rows.sum(axis=0)
        cost[:2] = self.demand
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
        if self.linear_reference is not None:
            unit, reference_cap = self.linear_reference
            reference = np.zeros(width)
            reference[:2] = self.demand
            reference[eps] = -self.demand[:, None] * unit
            rows.append(reference)
            rhs.append(reference_cap + PROFIT_CUTOFF_PAD)

        def add_plane(key, intercept, grad):
            _, b = key
            row = np.zeros(width)
            row[eps[b - 1]] = grad
            row[g_index[key]] = -1
            rows.append(row)
            rhs.append(-intercept)

        def add_cost_planes(intercept, gradient):
            for b in range(2):
                row = np.zeros(width)
                row[eps[b]] = gradient[b]
                row[cost_vars[b]] = -1
                rows.append(row)
                rhs.append(-intercept[b])

        if self.cost_kind == "convex":
            for point in (lo, hi, np.clip(self.best_menu.allowances[1:], lo, hi)):
                add_cost_planes(*self.cost_support(point))
        if box_plane is not None:
            add_cost_planes(*box_plane)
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
                unit = cost_rows[b]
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
            if self.cost_kind != "linear":
                cost_error = self.weighted_cost(point) - cost_rows @ result.x
                b = int(np.argmax(cost_error))
                if cost_error[b] > max(1e-7, worst_score):
                    branch_bundle, branch_traveler = b + 1, None
                if self.cost_kind == "convex" and cost_error[b] > 1e-7:
                    add_cost_planes(*self.cost_support(point))
                    worst_lower = max(worst_lower, cost_error[b])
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
            scores = hi[b] - lo[b]
            if (branch_traveler, branch_bundle) in data:
                gradients = np.array([d[1] for d in data[branch_traveler, branch_bundle]])
                scores = scores * np.maximum(np.ptp(gradients, axis=0), 1e-8)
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


def benchmark_cost(problem, case):
    """Change the supply cost while keeping every choice region fixed."""
    if case == "linear":
        return problem
    if case not in COST_CASES:
        raise ValueError(f"Unknown cost case {case}")
    unit = problem.unit_allowance_cost

    def values(allowances):
        base = allowances @ unit
        if case == "nonconvex":
            return base + 0.25 * (1 - np.cos(base / 3))
        adjustment = 0.25 * base * (base / (base + 10))
        return base + adjustment if case == "convex" else base - adjustment

    def gradient(allowances):
        base = allowances @ unit
        if case == "nonconvex":
            slope = 1 + np.sin(base / 3) / 12
        else:
            marginal = 0.25 * (1 - (10 / (base + 10)) ** 2)
            slope = 1 + marginal if case == "convex" else 1 - marginal
        return slope[:, None] * unit

    def nonconvex_lower_plane(lo, hi):
        midpoint = (lo + hi) / 2
        base = midpoint @ unit
        width = (hi - lo) @ unit
        slopes = gradient(midpoint)
        # The second derivative in baseline cost is bounded below by -1/36.
        tangent_at_midpoint = values(midpoint) - width**2 / 288
        use_taylor = tangent_at_midpoint > base
        intercept = tangent_at_midpoint - (slopes * midpoint).sum(axis=1)
        return np.where(use_taylor, intercept, 0), np.where(use_taylor[:, None], slopes, unit)

    return replace(
        problem,
        provision_cost=CallableProvisionCost(
            problem.mode_count,
            values,
            gradient,
            curvature=case if case in ("convex", "concave") else "general",
            nondecreasing=True,
            box_affine_lower_bound=nonconvex_lower_plane if case == "nonconvex" else None,
        ),
    )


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
    cost_case="linear",
    linear_reference=None,
):
    if previous is not None and previous.get("cost_case", "linear") != cost_case:
        raise ValueError("Saved bounds belong to a different cost objective")
    historical = json.loads((SOURCE / "global_timing.json").read_text())
    baseline = historical["calls"][number - 1]
    trace = json.loads(Path(historical["source_trace"]).read_text())
    saved = trace["calls"][number - 1]
    base_problem = _H.build_sioux_falls_problem(oracle_cache_path=CACHE)
    problem = benchmark_cost(base_problem, cost_case)
    reference = None
    if linear_reference is not None:
        if linear_reference["call"] != number or linear_reference["region"] != saved["region"]:
            raise ValueError("Linear reference must use the same fixed-assignment region")
        reference = (base_problem.unit_allowance_cost, float(linear_reference["upper"]))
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
    old_upper = baseline["upper_bound"] if cost_case == "linear" else None
    if number == 41 and old_upper is not None:
        pilot = json.loads((SOURCE / "pilot_call_41_60s_v1.json").read_text())["calls"][0]
        old_upper = min(old_upper, pilot["upper_bound"])
    if previous is not None:
        seed = restore(previous["best_full_region_menu"])
        old_lower, _ = max(feasible_profits([*seeds[:2], seed]), key=lambda x: x[0])
        seeds.append(seed)
        old_upper = previous["upper"] if old_upper is None else min(old_upper, previous["upper"])
    choices = {tuple(row) for row in saved["choice_constraints"]}
    local_profit = local_seconds = None
    if cost_case != "linear":
        _, start_menu = max(feasible_profits(seeds), key=lambda item: item[0])
        local_solver = ScipyRegionalSolver(
            options={"maxiter": 500, "ftol": 1e-10},
            feasibility_tolerance=1e-7,
            check_kkt=False,
            enable_fallback=False,
            slsqp_restarts=1,
        )
        local = solve_fixed_assignment(
            problem, start_menu, alpha, local_solver, violation_tolerance=1e-7, max_iterations=30
        )
        local_seconds = local.solve_time_seconds
        choices.update(
            (row.traveler, row.assigned_bundle, row.alternative_bundle)
            for row in local.active_constraints
        )
        feasible_local = feasible_profits([local.menu])
        if feasible_local:
            local_profit = feasible_local[0][0]
            seeds.append(local.menu)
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
        linear_reference=reference,
    )
    result = search.run()
    lower, menu = max(feasible_profits([*seeds, restore(result["best_menu"])]), key=lambda x: x[0])
    upper = result["upper_bound"] if old_upper is None else min(old_upper, result["upper_bound"])
    if upper < lower - 1e-7:
        raise ValueError(f"Conflicting bounds in call {number}: {lower} > {upper}")
    return {
        "call": number,
        "region": saved["region"],
        "cost_case": cost_case,
        "affine_cost_bound": getattr(problem.provision_cost, "box_affine_lower_bound", None)
        is not None,
        "old_lower": old_lower,
        "old_upper": old_upper,
        "local_profit": local_profit,
        "local_seconds": local_seconds,
        "linear_reference_upper": None if reference is None else reference[1],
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
    parser.add_argument("--cost-case", choices=COST_CASES, default="linear")
    parser.add_argument(
        "--linear-reference", type=Path, help="saved linear bound report for cutoffs"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "bounds.json"
    if path.exists():
        parser.error("use a new output directory to preserve existing results")
    previous = {}
    if args.previous is not None:
        report = json.loads(args.previous.read_text())
        if report.get("cost_case", "linear") != args.cost_case:
            parser.error("--previous must use the same cost case")
        previous = {row["call"]: row for row in report["calls"]}
    linear_references = {}
    if args.linear_reference is not None:
        report = json.loads(args.linear_reference.read_text())
        if report.get("cost_case", "linear") != "linear":
            parser.error("--linear-reference requires a linear-cost bound report")
        linear_references = {row["call"]: row for row in report["calls"]}
        if not set(args.calls).issubset(linear_references):
            parser.error("--linear-reference must cover every requested call")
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
                    cost_case=args.cost_case,
                    linear_reference=linear_references.get(n),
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
                    "cost_case": args.cost_case,
                    "target_gap": args.gap,
                    "workers": args.workers,
                    "node_tightening": args.node_tightening,
                    "node_gap_limit": args.node_gap_limit,
                    "budget_polytope": args.budget_polytope,
                    "separate_root": args.separate_root,
                    "linear_reference": str(args.linear_reference)
                    if args.linear_reference
                    else None,
                    "calls": records,
                },
            )
            names = [
                "call",
                "region",
                "cost_case",
                "old_lower",
                "old_upper",
                "local_profit",
                "local_seconds",
                "lower",
                "upper",
                "gap",
                "seconds",
            ]
            with (args.output / "bounds.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=names, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(records)
            print(json.dumps({key: result[key] for key in names}), flush=True)


if __name__ == "__main__":
    main()
