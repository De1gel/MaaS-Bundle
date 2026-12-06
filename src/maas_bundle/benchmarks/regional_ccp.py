"""Feasible convex-concave search for a fixed assignment and constraint set."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linprog

from maas_bundle.design.cost import CallableProvisionCost
from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.regional import (
    RegionalSolveResult,
    RegionalSolveStatus,
    RestrictedRegionalProblem,
)
from maas_bundle.design.tolerances import DEFAULT_COST_TOLERANCE, DEFAULT_PROFIT_TOLERANCE


@dataclass(frozen=True)
class CCPResult:
    menu: BundleMenu
    status: str
    history: list[dict]
    lp_solves: int


# Consecutive steps without a profit gain after which the procedure stops.
PLATEAU_ITERATIONS = 10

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
    step_tolerance: float = 1e-6,
    cost_hessian_upper: ArrayLike | None = None,
    on_step: Callable[[BundleMenu, dict], None] | None = None,
) -> CCPResult:
    """Optimize a region with convex inner approximations.

    For general smooth costs, cost_hessian_upper must dominate each per-subscriber
    cost Hessian on the design domain. Convex costs are kept in the subproblem;
    concave costs use a tangent majorant. Retain the last accepted feasible
    menu if a subproblem cannot be completed.

    The search stops as converged only when both the profit improvement and the
    step are small. A small improvement alone does not identify a stationary
    point: the iterates can cross a plateau with steps that are not small.
    """
    started = perf_counter()
    deadline = started + time_limit if time_limit is not None else np.inf
    p, layout = regional.problem, regional.layout
    kind = (
        "linear"
        if p.unit_allowance_cost is not None
        else getattr(p.provision_cost, "curvature", "general")
    )
    if kind not in ("linear", "convex", "concave", "general"):
        raise ValueError("Unsupported CCP provision-cost curvature")
    if kind != "linear" and isinstance(p.provision_cost, CallableProvisionCost):
        if p.provision_cost.gradient is None:
            raise ValueError("Nonlinear CCP requires an explicit cost gradient")
    x = layout.pack(initial)
    if regional.maximum_constraint_violation(x) > entry_tolerance:
        return CCPResult(initial, "infeasible_entry", [], 0)

    travelers = regional.valuation_travelers
    traveler_rows = {i: row for row, i in enumerate(travelers)}
    choices = regional.active_indices
    ii = np.array([traveler_rows[k.traveler] for k in choices], dtype=int)
    aa = np.array([k.alternative_bundle for k in choices], dtype=int)
    bb = np.array([k.assigned_bundle for k in choices], dtype=int)
    designed, modes = layout.designed_bundle_count, layout.mode_count
    epigraph = kind in ("convex", "general")
    demand = regional.bundle_demand[1:]
    hessian = None
    if kind == "general":
        hessian = np.asarray(cost_hessian_upper, dtype=float)
        if hessian.shape != (modes, modes) or not np.all(np.isfinite(hessian)):
            raise ValueError("General CCP requires a finite cost_hessian_upper of shape (M, M)")
        if not np.allclose(hessian, hessian.T) or np.linalg.eigvalsh(hessian).min() < -1e-12:
            raise ValueError("cost_hessian_upper must be symmetric and positive semidefinite")
    revenue_gradient = np.r_[demand, np.zeros(designed * modes)]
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
    lp_tolerance = 1e-10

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

    def surrogate_cost(query, anchor_x, anchor_cost, anchor_cost_gradient):
        if kind == "convex":
            return (
                revenue_gradient @ query - regional.profit(query),
                revenue_gradient - regional.profit_gradient(query),
            )
        step = query - anchor_x
        displacement = step[designed:].reshape(designed, modes)
        correction = demand[:, None] * (displacement @ hessian)
        cost = anchor_cost + anchor_cost_gradient @ step
        cost += 0.5 * np.sum(displacement * correction)
        return cost, anchor_cost_gradient + np.r_[np.zeros(designed), correction.ravel()]

    stalled, plateau = 0, None
    for outer in range(outer_iterations):
        anchor_profit = regional.profit(x)
        anchor_profit_gradient = regional.profit_gradient(x)
        anchor_cost = revenue_gradient @ x - anchor_profit
        anchor_cost_gradient = revenue_gradient - anchor_profit_gradient
        objective = np.r_[-revenue_gradient, 1.0] if epigraph else -anchor_profit_gradient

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
        # An accepted anchor may violate a constraint by up to cut_tolerance.
        # Relaxing each surrogate row by that amount keeps the anchor feasible
        # for its own subproblem, so a step cannot lose profit. The relaxation
        # stays below cut_tolerance by the LP tolerance, and candidates are
        # still accepted against cut_tolerance, so violations cannot grow.
        # The entry test admits violations up to entry_tolerance, which exceeds
        # cut_tolerance; optimistic tie-breaking produces such rows. Each row is
        # therefore judged against its own tolerance, the larger of cut_tolerance
        # and its violation at the anchor, and its surrogate is relaxed to 0.8 of
        # that tolerance. A violation can then never grow, and one above
        # cut_tolerance shrinks by a fifth in every accepted step.
        row_tolerance = np.maximum(cut_tolerance, residual)
        slack = np.clip(residual, 0.0, 0.8 * row_tolerance)
        accept_tolerance = float(row_tolerance.max())
        cuts, rhs = [matrix], [matrix @ x - residual + slack]
        lower = np.maximum(0, x - radius)
        upper = np.minimum(regional.upper_bounds, x + radius)
        bounds = list(zip(lower, upper, strict=True))
        if epigraph:
            bounds.append((0.0, None))
            cuts[0] = np.column_stack((cuts[0], np.zeros(len(cuts[0]))))
            cuts.append(np.r_[anchor_cost_gradient, -1.0][None, :])
            rhs.append(np.array([anchor_cost_gradient @ x - anchor_cost]))

        previous_lp_solves = lp_solves
        last_query = None
        for _ in range(cut_iterations):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                return CCPResult(menu, "time_limit", history, lp_solves)
            # The tight tolerance keeps LP roundoff below the margin between the
            # relaxed rows and cut_tolerance. HiGHS occasionally cannot meet
            # it, so looser solves are tried before reporting a failure.
            # If the default HiGHS choice ends without a status at all three
            # tolerances, the dual simplex and interior-point codes are tried too.
            # A looser solve is safe: candidates are still accepted against
            # cut_tolerance on the original constraints.
            attempts = [("highs", scale * lp_tolerance) for scale in (1, 10, 100)]
            attempts += [(method, 100 * lp_tolerance) for method in ("highs-ds", "highs-ipm")]
            for method, tolerance in attempts:
                options = {
                    "primal_feasibility_tolerance": tolerance,
                    "dual_feasibility_tolerance": tolerance,
                }
                if time_limit is not None:
                    options["time_limit"] = max(deadline - perf_counter(), 1e-3)
                lp = linprog(
                    objective,
                    A_ub=np.vstack(cuts),
                    b_ub=np.concatenate(rhs),
                    bounds=bounds,
                    method=method,
                    options=options,
                )
                if lp.success or lp.status == 1:
                    break
            lp_solves += 1
            if not lp.success:
                status = "time_limit" if lp.status == 1 and time_limit is not None else "lp_failed"
                return CCPResult(menu, status, history, lp_solves)

            query = np.clip(lp.x[: layout.variable_count], lower, upper)
            candidate = layout.unpack(query)
            valuation = p.evaluate_valuations_for_travelers(candidate, travelers)
            residual, matrix = support(
                query, candidate, valuation, alt_intercept, alt_gradient, affine_matrix
            )
            violated = residual > row_tolerance
            cost_violated = False
            if epigraph:
                cost_value, cost_gradient = surrogate_cost(
                    query, x, anchor_cost, anchor_cost_gradient
                )
                cost_violated = cost_value - lp.x[-1] > cut_tolerance
                if cost_violated:
                    cuts.append(np.r_[cost_gradient, -1.0][None, :])
                    rhs.append(np.array([cost_gradient @ query - cost_value]))
            if not np.any(violated) and not cost_violated:
                break
            if np.any(violated):
                selected = matrix[violated]
                cuts.append(
                    np.column_stack((selected, np.zeros(len(selected)))) if epigraph else selected
                )
                # HiGHS measures feasibility on its scaled model, so its point may
                # violate the cuts by more than the requested tolerance, and by
                # more than the margin between slack and row_tolerance. The LP
                # then returns the same point again. In that case the new cut is
                # tightened by the violation actually observed.
                backoff = 0.0
                if last_query is not None and np.array_equal(query, last_query):
                    backoff = max(
                        0.0, float(np.max(np.vstack(cuts[:-1]) @ lp.x - np.concatenate(rhs)))
                    )
                last_query = query
                rhs.append(selected @ query - residual[violated] + slack[violated] - backoff)
        else:
            return CCPResult(menu, "cut_iteration_limit", history, lp_solves)

        profit, previous = regional.profit(query), regional.profit(x)
        violation = regional.maximum_constraint_violation(query)
        if violation > accept_tolerance:
            return CCPResult(menu, "candidate_infeasible", history, lp_solves)
        if profit < previous:
            status = (
                "small_improvement"
                if previous - profit <= max(improvement_tolerance, 10 * cut_tolerance)
                else "profit_decrease"
            )
            return CCPResult(menu, status, history, lp_solves)
        inner_gap = float(
            -lp.fun
            - (revenue_gradient @ query - cost_value if epigraph else anchor_profit_gradient @ query)
        )
        history.append(
            {
                "iteration": outer + 1,
                "fixed_assignment_profit": profit,
                "improvement": profit - previous,
                "lp_solves": lp_solves - previous_lp_solves,
                "lp_gap_for_inner_objective": inner_gap,
                "lp_cut_count": sum(len(c) for c in cuts),
                "convex_subproblem_violation": max(0.0, float(np.max(residual, initial=0))),
                "original_choice_violation": violation,
                "step_inf_norm": float(np.max(np.abs(query - x))),
                "elapsed_seconds": perf_counter() - started,
            }
        )
        entry = menu
        menu, x = candidate, query
        if on_step is not None:
            on_step(menu, history[-1])
        # Both tests are relative: to the profit level and to the largest menu entry.
        if profit - previous <= improvement_tolerance * max(1.0, abs(profit)):
            if history[-1]["step_inf_norm"] <= step_tolerance * max(
                1.0, float(np.max(np.abs(query)))
            ):
                return CCPResult(menu, "small_improvement", history, lp_solves)
            # The profit is flat but the menu still moves, e.g. along the price of a
            # bundle without subscribers. Such a direction can be followed forever,
            # so stop after a few such steps and return the menu where they began.
            stalled, plateau = stalled + 1, entry if plateau is None else plateau
            if stalled >= PLATEAU_ITERATIONS:
                return CCPResult(plateau, "small_improvement", history, lp_solves)
        else:
            stalled, plateau = 0, None
    return CCPResult(menu, "outer_iteration_limit", history, lp_solves)


@dataclass(frozen=True)
class CcpRegionalSolver:
    """Regional-search adapter for the feasible convex-concave procedure.

    Every returned menu is feasible for the restricted problem and no less
    profitable than the entry menu. The result is a success only when the
    procedure stops by its own convergence test.
    """

    outer_iterations: int = 400
    cut_iterations: int = 200
    improvement_tolerance: float = 1e-4
    step_tolerance: float = 1e-3
    feasibility_tolerance: float = DEFAULT_COST_TOLERANCE
    optimality_tolerance: float = 1e-5
    active_set_tolerance: float = 1e-4
    objective_tolerance: float = DEFAULT_PROFIT_TOLERANCE
    check_kkt: bool = False
    cost_hessian_upper: ArrayLike | None = None

    @property
    def name(self) -> str:
        return "ccp-highs"

    def solve(
        self, regional_problem: RestrictedRegionalProblem, initial_menu: BundleMenu
    ) -> RegionalSolveResult:
        started = perf_counter()
        result = solve_feasible_ccp(
            regional_problem,
            initial_menu,
            outer_iterations=self.outer_iterations,
            cut_iterations=self.cut_iterations,
            entry_tolerance=self.feasibility_tolerance,
            improvement_tolerance=self.improvement_tolerance,
            step_tolerance=self.step_tolerance,
            cost_hessian_upper=self.cost_hessian_upper,
        )
        elapsed = perf_counter() - started
        vector = regional_problem.layout.pack(result.menu)
        certificate = regional_problem.first_order_certificate(
            vector,
            feasibility_tolerance=self.feasibility_tolerance,
            stationarity_tolerance=self.optimality_tolerance,
            active_tolerance=self.active_set_tolerance,
            check_stationarity=self.check_kkt,
        )
        feasible = certificate.primal_violation <= self.feasibility_tolerance
        converged = result.status == "small_improvement" and (
            certificate.satisfies_kkt if self.check_kkt else True
        )
        if not feasible:
            status = RegionalSolveStatus.INFEASIBLE
        elif converged:
            status = RegionalSolveStatus.SUCCESS
        elif result.status in ("outer_iteration_limit", "cut_iteration_limit", "time_limit"):
            status = RegionalSolveStatus.ITERATION_LIMIT
        else:
            status = RegionalSolveStatus.FAILED
        return RegionalSolveResult(
            solver_name=self.name,
            status=status,
            menu=result.menu,
            objective_value=regional_problem.profit(vector),
            solve_time_seconds=float(elapsed),
            iteration_count=len(result.history),
            maximum_constraint_violation=certificate.primal_violation,
            optimality_measure=None,
            first_order_certificate=certificate,
            active_choice_constraint_count=regional_problem.active_choice_constraint_count,
            variable_count=regional_problem.variable_count,
            message=f"{result.status}; {result.lp_solves} LP solves",
            attempted_solvers=(self.name,),
            initial_menu=initial_menu,
            native_success=result.status == "small_improvement",
        )
