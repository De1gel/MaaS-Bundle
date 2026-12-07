"""Profit lost by designing the menu as if travelers knew their trip frequency.

The trip-frequency distributions are scaled about their means by a spread s; s = 0 is
the deterministic model. For every s with a multistart folder ``spread_<s>`` the
script

1. takes the best menu of that folder and improves it by searches started from the
   best menus of the other folders, so that the benchmark at each s does not depend
   on one set of starts;
2. evaluates the deterministic menu under the model with spread s;
3. keeps the allowances of the deterministic menu and re-optimizes its fees under
   the model with spread s. With fixed allowances the profit is piecewise linear in
   the fees and increasing inside each piece, so the search over the intersections
   of the indifference lines is exact.

Usage: PYTHONPATH=src python scripts/analyze-uncertainty-cost.py --root DIR --output OUT.json
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from maas_bundle.benchmarks.regional_ccp import CcpRegionalSolver
from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.primal import solve_primal
from maas_bundle.design.tolerances import DEFAULT_COST_TOLERANCE
from maas_bundle.examples.sioux_falls_transit import (
    BOARDING_TRANSIT_CONFIG,
    BOARDING_TRANSIT_VERTEX_CACHE,
    build_transit_problem,
)


def best_menu(folder):
    records = [json.loads(path.read_text()) for path in sorted(Path(folder).glob("start_*.json"))]
    records = [record for record in records if "final_profit" in record]
    best = max(records, key=lambda record: record["final_profit"])
    profits = [record["final_profit"] for record in records]
    menu = BundleMenu(
        prices=np.asarray(best["final_prices"]), allowances=np.asarray(best["final_allowances"])
    )
    return menu, {"starts": len(records), "best_start": best["start"], "median_profit": float(np.median(profits))}


def outcome(problem, menu):
    response = problem.evaluate_assignment(menu)
    return {
        "profit": float(response.total_profit),
        "classes": np.bincount(response.bundle_indices, minlength=menu.bundle_count).tolist(),
        "shares": response.bundle_demand.tolist(),
        "prices": menu.prices.tolist(),
        "allowances": menu.allowances.tolist(),
    }


def search(problem, menu):
    """Regional search from a menu; None if it has no profit or the search fails."""

    if problem.evaluate_assignment(menu).total_profit <= 1e-9:
        return None
    diagnostics = solve_primal(
        problem, menu, CcpRegionalSolver(outer_iterations=400), include_critical_ties=False
    )
    return diagnostics.candidate.menu if diagnostics.valid else None


def repair_fees(problem, menu, chunk=4000):
    """Fees with the largest optimistic profit for the allowances of a two-bundle menu."""

    travel = problem.evaluate_valuations(menu).route_values
    weights = problem.traveler_weights
    provision = menu.prices - problem.bundle_margins(menu)
    cap = float(problem.price_upper_bounds.max())
    first = travel[:, 0] - travel[:, 1]
    second = travel[:, 0] - travel[:, 2]
    step = travel[:, 1] - travel[:, 2]

    def grid(a, b):
        return np.stack(np.meshgrid(a, b, indexing="ij"), axis=-1).reshape(-1, 2)

    pairs = np.vstack(
        (
            grid(first, second),
            np.column_stack((np.repeat(first, step.size), (first[:, None] + step[None, :]).ravel())),
            np.column_stack(((second[:, None] - step[None, :]).ravel(), np.repeat(second, step.size))),
        )
    )
    pairs = pairs[np.all((pairs >= 0) & (pairs <= cap), axis=1)]
    pairs = np.unique(np.round(pairs, 9), axis=0)
    best_profit, best_pair = -np.inf, None
    for begin in range(0, len(pairs), chunk):
        fees = np.column_stack((np.zeros(len(pairs[begin : begin + chunk])), pairs[begin : begin + chunk]))
        margins = fees - provision[None, :]
        costs = travel[None, :, :] + fees[:, None, :]
        tied = costs <= costs.min(axis=2, keepdims=True) + DEFAULT_COST_TOLERANCE
        earned = np.where(tied, margins[:, None, :], -np.inf).max(axis=2)
        profits = earned @ weights
        k = int(np.argmax(profits))
        if profits[k] > best_profit:
            best_profit, best_pair = float(profits[k]), pairs[begin + k]
    order = np.r_[0, 1 + np.argsort(best_pair, kind="stable")]
    prices = np.r_[0.0, best_pair][order]
    return BundleMenu(prices=prices, allowances=menu.allowances[order]), len(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--baseline", required=True, help="multistart folder of the model with spread 1")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--cross-starts", action=argparse.BooleanOptionalAction, default=True,
        help="improve the best menu of each spread by searches from the other menus",
    )
    args = parser.parse_args()

    folders = {float(path.name.split("_")[1]): path for path in Path(args.root).glob("spread_*") if path.is_dir()}
    folders[1.0] = Path(args.baseline)
    spreads = sorted(folders)
    problems = {
        s: build_transit_problem(
            oracle_cache_path=BOARDING_TRANSIT_VERTEX_CACHE,
            config=replace(BOARDING_TRANSIT_CONFIG, frequency_spread=s),
        )
        for s in spreads
    }
    menus, report = {}, {"spreads": spreads, "designs": {}, "deterministic_menu": {}}
    for s in spreads:
        menus[s], info = best_menu(folders[s])
        info["multistart_profit"] = problems[s].evaluate_assignment(menus[s]).total_profit
        report["designs"][s] = info

    # Benchmarks that do not depend on one set of starts: search from the other menus.
    for s in spreads:
        profit = report["designs"][s]["multistart_profit"]
        source = None
        for other in spreads:
            if other == s or not args.cross_starts:
                continue
            candidate = search(problems[s], menus[other])
            if candidate is None:
                continue
            value = problems[s].evaluate_assignment(candidate).total_profit
            if value > profit + 1e-9:
                profit, source, improved = value, other, candidate
        if source is not None:
            menus[s] = improved
        report["designs"][s].update(improved_from=source, **outcome(problems[s], menus[s]))
        print(s, report["designs"][s]["multistart_profit"], "->", profit, "from", source, flush=True)

    deterministic = menus[0.0]
    for s in spreads:
        problem = problems[s]
        entry = {"optimal_profit": report["designs"][s]["profit"],
                 "predicted_profit": report["designs"][0.0]["profit"],
                 "as_designed": outcome(problem, deterministic)}
        repaired, candidates = repair_fees(problem, deterministic)
        entry["fees_repaired"] = outcome(problem, repaired)
        entry["fee_candidates"] = candidates
        continued = search(problem, repaired) if args.cross_starts else None
        if continued is not None:
            entry["search_from_repaired"] = outcome(problem, continued)
            if entry["search_from_repaired"]["profit"] > entry["optimal_profit"]:
                entry["optimal_profit"] = entry["search_from_repaired"]["profit"]
                report["designs"][s].update(improved_from="repaired", **entry["search_from_repaired"])
        for key in ("as_designed", "fees_repaired"):
            entry[f"loss_{key}_percent"] = 100 * (1 - entry[key]["profit"] / entry["optimal_profit"])
        # Jensen gap: by how much the deterministic model overstates the value of a bundle.
        true_travel = problem.evaluate_valuations(deterministic).route_values
        model_travel = problems[0.0].evaluate_valuations(deterministic).route_values
        chosen = problems[0.0].evaluate_assignment(deterministic).bundle_indices
        gap = (true_travel - model_travel)[np.arange(chosen.size), chosen]
        weights = problem.traveler_weights
        subscribed = chosen > 0
        entry["overstated_value_per_subscriber"] = float(
            weights[subscribed] @ gap[subscribed] / weights[subscribed].sum()
        )
        entry["largest_overstated_value"] = float(gap.max())
        entry["largest_payg_gap"] = float(np.abs(true_travel[:, 0] - model_travel[:, 0]).max())
        report["deterministic_menu"][s] = entry
        print(s, {k: (round(v, 3) if isinstance(v, float) else v["profit"]) for k, v in entry.items()
                  if k != "fee_candidates" and not isinstance(v, int)}, flush=True)
    Path(args.output).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
