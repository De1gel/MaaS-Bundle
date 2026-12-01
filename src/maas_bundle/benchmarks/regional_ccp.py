"""Feasible convex-concave search for a fixed assignment and constraint set."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.regional import RestrictedRegionalProblem


@dataclass(frozen=True)
class CCPResult:
    menu: BundleMenu
    status: str
    history: list[dict]
    lp_solves: int


def solve_feasible_ccp(
    regional: RestrictedRegionalProblem,
    initial: BundleMenu,
    *,
    outer_iterations: int = 100,
    cut_iterations: int = 120,
    allowance_step_radius: float = 48.0,
    time_limit: float | None = None,
    entry_tolerance: float = 1e-7,
    cut_tolerance: float = 1e-8,
    improvement_tolerance: float = 1e-6,
    on_step: Callable[[BundleMenu, dict], None] | None = None,
) -> CCPResult:
    """Optimize a linear-cost region with convex inner approximations.

    Use supporting cuts to solve each convex subproblem. Keep the last
    accepted original-feasible menu if a subproblem cannot be completed.
    """
    started = perf_counter()
    deadline = started + time_limit if time_limit is not None else np.inf
    p, layout = regional.problem, regional.layout
    if p.unit_allowance_cost is None:
        raise ValueError("this CCP solver requires linear provision cost")
    x = layout.pack(initial)
    if regional.maximum_constraint_violation(x) > entry_tolerance:
        return CCPResult(initial, "infeasible_entry", [], 0)

    objective = -regional.profit_gradient(x)
    travelers = regional.valuation_travelers
    traveler_rows = {i: row for row, i in enumerate(travelers)}
    choices = regional.active_indices
    ii = np.array([traveler_rows[k.traveler] for k in choices], dtype=int)
    aa = np.array([k.alternative_bundle for k in choices], dtype=int)
    bb = np.array([k.assigned_bundle for k in choices], dtype=int)
    designed, modes = layout.designed_bundle_count, layout.mode_count
    paid_a, paid_b = aa > 0, bb > 0
    row = np.arange(len(choices))
    price_matrix = np.zeros((regional.constraint_count, layout.variable_count))
    price_matrix[row[paid_b], bb[paid_b] - 1] += 1
    price_matrix[row[paid_a], aa[paid_a] - 1] -= 1
    order = len(choices) + np.arange(designed - 1)
    price_matrix[order, np.arange(designed - 1)] = 1
    price_matrix[order, np.arange(1, designed)] = -1
    radius = np.r_[np.full(designed, 100.0), np.full(designed * modes, allowance_step_radius)]
    history = []
    lp_solves = 0
    menu = initial

    def support(vector, candidate, valuation, alt_intercept, alt_gradient, affine_matrix):
        # h_hat = C_b - C_a + G_ib - affine(G_ia at the anchor).
        residual = price_matrix @ vector
        residual[: len(choices)] += valuation.route_values[ii, bb] - (
            alt_intercept + np.sum(alt_gradient * candidate.allowances[aa], axis=1)
        )
        matrix = affine_matrix.copy()
        for mode in range(modes):
            matrix[row[paid_b], designed + (bb[paid_b] - 1) * modes + mode] -= (
                valuation.expected_omega[ii[paid_b], bb[paid_b], mode]
            )
        return residual, matrix

    for outer in range(outer_iterations):
        anchor = p.evaluate_valuations_for_travelers(menu, travelers)
        alt_gradient = -anchor.expected_omega[ii, aa]
        alt_intercept = anchor.route_values[ii, aa] - np.sum(
            alt_gradient * menu.allowances[aa], axis=1
        )
        affine_matrix = price_matrix.copy()
        for mode in range(modes):
            affine_matrix[row[paid_a], designed + (aa[paid_a] - 1) * modes + mode] -= alt_gradient[
                paid_a, mode
            ]

        residual, matrix = support(x, menu, anchor, alt_intercept, alt_gradient, affine_matrix)
        cuts, rhs = [matrix], [matrix @ x - residual]
        lower = np.maximum(0, x - radius)
        upper = np.minimum(regional.upper_bounds, x + radius)
        bounds = list(zip(lower, upper, strict=True))

        previous_lp_solves = lp_solves
        for _ in range(cut_iterations):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                return CCPResult(menu, "time_limit", history, lp_solves)
            options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
            if time_limit is not None:
                options["time_limit"] = remaining
            lp = linprog(
                objective,
                A_ub=np.vstack(cuts),
                b_ub=np.concatenate(rhs),
                bounds=bounds,
                method="highs",
                options=options,
            )
            lp_solves += 1
            if not lp.success:
                status = "time_limit" if lp.status == 1 and time_limit is not None else "lp_failed"
                return CCPResult(menu, status, history, lp_solves)

            query = np.clip(lp.x, lower, upper)
            candidate = layout.unpack(query)
            valuation = p.evaluate_valuations_for_travelers(candidate, travelers)
            residual, matrix = support(
                query, candidate, valuation, alt_intercept, alt_gradient, affine_matrix
            )
            violated = residual > cut_tolerance
            if not np.any(violated):
                break
            cuts.append(matrix[violated])
            rhs.append(matrix[violated] @ query - residual[violated])
        else:
            return CCPResult(menu, "cut_iteration_limit", history, lp_solves)

        profit, previous = regional.profit(query), regional.profit(x)
        violation = regional.maximum_constraint_violation(query)
        if violation > cut_tolerance:
            return CCPResult(menu, "candidate_infeasible", history, lp_solves)
        if profit < previous:
            status = (
                "small_improvement"
                if previous - profit <= improvement_tolerance
                else "profit_decrease"
            )
            return CCPResult(menu, status, history, lp_solves)
        history.append(
            {
                "iteration": outer + 1,
                "fixed_assignment_profit": profit,
                "improvement": profit - previous,
                "lp_solves": lp_solves - previous_lp_solves,
                "lp_upper_minus_candidate_profit": float(-lp.fun - profit),
                "lp_cut_count": sum(len(c) for c in cuts),
                "convex_subproblem_violation": max(0.0, float(np.max(residual, initial=0))),
                "original_choice_violation": violation,
                "step_inf_norm": float(np.max(np.abs(query - x))),
                "elapsed_seconds": perf_counter() - started,
            }
        )
        menu, x = candidate, query
        if on_step is not None:
            on_step(menu, history[-1])
        if profit - previous <= improvement_tolerance:
            return CCPResult(menu, "small_improvement", history, lp_solves)
    return CCPResult(menu, "outer_iteration_limit", history, lp_solves)
