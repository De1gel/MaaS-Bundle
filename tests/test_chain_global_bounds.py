"""Check full-domain bound logic against an analytically solvable NLP."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import gurobipy as gp
import numpy as np
import pytest
from scipy.optimize import brentq

from maas_bundle.benchmarks.regional_ccp import solve_feasible_ccp
from maas_bundle.design.boundary import ChoiceConstraintIndex, CriticalConstraintSet
from maas_bundle.design.cost import CallableProvisionCost
from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.problem import BundleDesignProblem
from maas_bundle.design.regional import RestrictedRegionalProblem
from maas_bundle.oracle.demand_distribution import UniformDemandDistribution
from maas_bundle.oracle.route_value import RouteValueOracle

_SPEC = importlib.util.spec_from_file_location(
    "chain_global", Path(__file__).parents[1] / "scripts/benchmark-chain-global.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

_HIGHS_SPEC = importlib.util.spec_from_file_location(
    "regional_bound_refinement",
    Path(__file__).parents[1] / "scripts/refine-regional-global-bounds.py",
)
assert _HIGHS_SPEC is not None and _HIGHS_SPEC.loader is not None
_HIGHS = importlib.util.module_from_spec(_HIGHS_SPEC)
_HIGHS_SPEC.loader.exec_module(_HIGHS)


@pytest.fixture
def env():
    with gp.Env(empty=True) as environment:
        environment.setParam("OutputFlag", 0)
        environment.start()
        yield environment


def quadratic_problem(*, baseline=False, participation_only=False):
    # G(e)=E[max(mu-e,0)]=(2-e)^2/4 for e in [0,2], mu~U[0,2].
    # Profit max is attained at both allowances=1.6, both prices=.96:
    # max_e 1-G(e)-.2e = .64. Larger e>=2 only increases provision cost.
    vertices = [[0, 0], [2, 0], [3, 1]] if baseline else [[0, 0], [1, 1]]
    oracle = RouteValueOracle(np.array(vertices, dtype=float))
    p = BundleDesignProblem(
        traveler_weights=np.array([0.5, 0.5]),
        unit_allowance_cost=np.array([0.2]),
        route_oracles=((oracle,) * 3,) * 2,
        demand_distributions=(UniformDemandDistribution(0, 2),) * 2,
    )
    critical = CriticalConstraintSet(np.array([1, 2]), 3)
    critical.add_all(
        tuple(
            ChoiceConstraintIndex(i, b, a)
            for i, b in enumerate([1, 2])
            for a in range(3)
            if a != b and (not participation_only or a == 0)
        )
    )
    return RestrictedRegionalProblem(p, critical)


def test_global_gap_closes_around_known_full_domain_optimum(env):
    regional = quadratic_problem()
    seed = BundleMenu(np.array([0, 0.75, 0.75]), np.array([[0], [1], [1]], dtype=float))
    search = _MODULE.SpatialSearch(regional, env, [seed], seconds=10, gap=1e-4)
    result = search.run()
    assert result["certified_to_requested_gap"]
    assert result["lower_bound"] <= 0.64 + 1e-7
    assert result["upper_bound"] >= 0.64 - 1e-7
    assert result["absolute_gap"] <= 1e-4
    assert result["best_retained_violation"] <= 1e-7


@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize(
    ("node_tightening", "budget_polytope"), [(False, False), (True, False), (True, True)]
)
def test_highs_refinement_preserves_known_global_optimum(
    baseline, node_tightening, budget_polytope
):
    regional = quadratic_problem(baseline=baseline)
    seed = BundleMenu([0, 0.75, 0.75], [[0], [1], [1]])
    result = _HIGHS.HighsSpatialSearch(
        regional,
        [seed],
        seconds=10,
        gap=1e-4,
        node_tightening=node_tightening,
        budget_polytope=budget_polytope,
    ).run()
    assert result["certified_to_requested_gap"]
    assert result["lower_bound"] <= 0.64 + 1e-7
    assert result["upper_bound"] >= 0.64 - 1e-7
    assert result["best_retained_violation"] <= 1e-7


def test_budget_vertices_include_new_edge_intersections():
    vertices = _HIGHS.budget_vertices(
        np.array([0.0, 0.0, 2.0]),
        np.array([1.0, 1.0, 2.0]),
        np.array([1.0, 1.0, 1.0]),
        3.5,
    )
    np.testing.assert_array_equal(
        vertices, [[0, 0, 2], [0, 1, 2], [0.5, 1, 2], [1, 0, 2], [1, 0.5, 2]]
    )


@pytest.mark.parametrize("case", ["convex", "concave", "general", "general-affine"])
def test_highs_nonlinear_cost_bounds_known_profit(case):
    curvature = "general" if case == "general-affine" else case

    def values(e):
        x = e[:, 0]
        if curvature == "convex":
            return 0.2 * x + 0.1 * x**2
        if curvature == "concave":
            clipped = np.minimum(x, 4)
            return 0.4 * clipped - 0.05 * clipped**2
        return 0.4 * x - 0.1 * (1 - np.cos(x))

    def gradients(e):
        if curvature == "convex":
            return 0.2 + 0.2 * e
        if curvature == "concave":
            return np.maximum(0, 0.4 - 0.1 * e)
        return 0.4 - 0.1 * np.sin(e)

    def lower_plane(lo, hi):
        center = (lo + hi) / 2
        slopes = gradients(center)
        intercept = values(center) - (center * slopes).sum(axis=1) - 0.0125 * (hi - lo)[:, 0] ** 2
        return intercept, slopes

    regional = quadratic_problem()
    cost = CallableProvisionCost(
        1,
        values,
        gradients,
        curvature=curvature,
        nondecreasing=True,
        box_affine_lower_bound=lower_plane if case == "general-affine" else None,
    )
    problem = replace(regional.problem, provision_cost=cost)
    choices = [
        (k.traveler, k.assigned_bundle, k.alternative_bundle) for k in regional.active_indices
    ]
    regional = _HIGHS._H.make_regional(problem, regional.assigned_bundles, choices)
    allowance = {
        "convex": 8 / 7,
        "concave": 1.5,
        "general": brentq(lambda x: 0.6 - 0.5 * x + 0.1 * np.sin(x), 0, 2),
    }[curvature]
    optimum = allowance - allowance**2 / 4 - values(np.array([[allowance]]))[0]
    seed = BundleMenu([0, 0.75, 0.75], [[0], [1], [1]])
    result = _HIGHS.HighsSpatialSearch(
        regional,
        [seed],
        seconds=1 if case == "general" else 20,
        gap=1e-3,
        node_tightening=True,
        budget_polytope=True,
        linear_reference=(np.array([0.2]), 0.6400001) if case == "general-affine" else None,
    ).run()
    if case != "general":
        assert result["certified_to_requested_gap"]
    assert result["nodes"] > 0
    assert result["lower_bound"] <= optimum + 1e-7
    assert result["upper_bound"] >= optimum - 1e-7
    if case != "general":
        # With participation only, the convex inner constraints have no
        # opposing ties that force a CCP step to stay near its anchor.
        ccp_region = _HIGHS._H.make_regional(
            problem, regional.assigned_bundles, [row for row in choices if row[2] == 0]
        )
        ccp = solve_feasible_ccp(
            ccp_region,
            seed,
            cost_hessian_upper=np.array([[0.1]]) if curvature == "general" else None,
            improvement_tolerance=1e-7,
        )
        ccp_vector = ccp_region.layout.pack(ccp.menu)
        assert ccp.history
        assert ccp_region.maximum_constraint_violation(ccp_vector) <= 1e-7
        assert np.min([step["improvement"] for step in ccp.history]) >= 0
        assert optimum - 1e-3 <= ccp_region.profit(ccp_vector) <= optimum + 1e-7


def test_budget_vertices_support_signed_cost_planes():
    vertices = _HIGHS.budget_vertices(np.zeros(2), np.ones(2), np.array([1.0, -1.0]), 0.5)
    np.testing.assert_array_equal(vertices, [[0, 0], [0, 1], [0.5, 0], [1, 0.5], [1, 1]])


def test_nonmonotone_cost_can_make_allowance_above_valuation_saturation_optimal():
    def values(e):
        return np.sin(np.pi * e[:, 0] / 3) ** 2

    regional = quadratic_problem()
    problem = replace(
        regional.problem,
        allowance_upper_bounds=3.0,
        provision_cost=CallableProvisionCost(
            1, values, box_lower_bound=lambda lo, hi: np.minimum(values(lo), values(hi))
        ),
    )
    choices = [
        (k.traveler, k.assigned_bundle, k.alternative_bundle) for k in regional.active_indices
    ]
    regional = _HIGHS._H.make_regional(problem, regional.assigned_bundles, choices)
    search = _HIGHS.HighsSpatialSearch(regional, [], seconds=5, gap=1e-3)
    np.testing.assert_allclose(search.root_upper, 3)
    result = search.run()
    assert result["lower_bound"] >= 1 - 1e-3
    assert result["upper_bound"] >= 1 - 1e-7


def test_ccp_keeps_feasibility_and_profit_on_known_quadratic_region():
    regional = quadratic_problem()
    seed = BundleMenu([0, 0.75, 0.75], [[0], [1], [1]])
    result = solve_feasible_ccp(regional, seed, outer_iterations=3)
    profits = [regional.profit(regional.layout.pack(seed))]
    profits.extend(step["fixed_assignment_profit"] for step in result.history)
    assert result.status == "outer_iteration_limit"
    assert result.lp_solves >= len(result.history) == 3
    assert np.all(np.diff(profits) >= 0)
    assert all(step["original_choice_violation"] <= 1e-8 for step in result.history)
    assert profits[0] < regional.profit(regional.layout.pack(result.menu)) <= 0.64 + 1e-8


def test_ccp_reaches_known_profit_when_only_participation_constraints_remain():
    regional = quadratic_problem(participation_only=True)
    seed = BundleMenu([0, 0.75, 0.75], [[0], [1], [1]])
    result = solve_feasible_ccp(regional, seed)
    assert result.status == "small_improvement"
    x = regional.layout.pack(result.menu)
    assert regional.maximum_constraint_violation(x) <= 1e-8
    assert regional.profit(x) == pytest.approx(0.64, abs=2e-7)


def test_ccp_retains_entry_on_time_limit_and_reports_infeasible_entry():
    regional = quadratic_problem()
    seed = BundleMenu([0, 0.75, 0.75], [[0], [1], [1]])
    stopped = solve_feasible_ccp(regional, seed, time_limit=0)
    assert stopped.status == "time_limit"
    assert stopped.menu is seed
    assert stopped.lp_solves == 0

    infeasible = BundleMenu([0, 1, 1], [[0], [1], [1]])
    rejected = solve_feasible_ccp(regional, infeasible)
    assert rejected.status == "infeasible_entry"
    assert rejected.lp_solves == 0


def test_time_limit_preserves_unsearched_domain_upper_bound(env):
    regional = quadratic_problem()
    seed = BundleMenu(np.array([0, 0.75, 0.75]), np.array([[0], [1], [1]], dtype=float))
    search = _MODULE.SpatialSearch(regional, env, [seed], seconds=0, gap=1e-4)
    result = search.run()
    assert result["status"] == "time_limit"
    assert not result["certified_to_requested_gap"]
    assert result["upper_bound"] >= 0.64
    assert result["open_nodes"] == 1


def test_lp_dual_residual_correction_is_valid_even_with_zero_duals(env):
    from types import SimpleNamespace

    with gp.Model(env=env) as model:
        x = model.addMVar(2, lb=0, ub=2)
        model.addConstr(x.sum() <= 1)
        model.setObjective(np.array([3.0, 2.0]) @ x, gp.GRB.MAXIMIZE)
        model.optimize()
        assert _MODULE.lp_dual_upper_bound(model) >= 3.0
        # Without residual correction these zero duals would incorrectly give
        # objective upper bound zero. The variable bounds safely absorb r'x.
        inexact = SimpleNamespace(
            getVars=model.getVars,
            getConstrs=model.getConstrs,
            getAttr=lambda attr, objects: (
                [0.0] * len(objects) if attr == "Pi" else model.getAttr(attr, objects)
            ),
            getA=model.getA,
            ObjCon=model.ObjCon,
            ObjVal=model.ObjVal,
        )
        assert _MODULE.lp_dual_upper_bound(inexact) >= 10.0


def test_positive_route_baseline_tightens_caps_without_losing_optimum(env):
    # Adding 2*E[mu] to all bundle valuations leaves every price difference
    # unchanged. The safe price cap must reduce from 3 to 1, with the same .64 optimum.
    regional = quadratic_problem(baseline=True)
    seed = BundleMenu(np.array([0, 0.75, 0.75]), np.array([[0], [1], [1]], dtype=float))
    search = _MODULE.SpatialSearch(regional, env, [seed], seconds=10, gap=1e-4)
    assert np.all(search.caps[1:] <= 1 + 1e-6)
    assert np.all(search.root_upper >= 1.6)
    result = search.run()
    assert result["certified_to_requested_gap"]
    assert result["lower_bound"] <= 0.64 + 1e-7 <= result["upper_bound"] + 1e-7
