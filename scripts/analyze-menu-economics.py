"""Economic decomposition of a menu on the per-boarding transit instance.

For every option of the menu, the script reports who chooses it and how the PAYG
travel cost of these travelers splits into the fee, the remaining travel cost, the
provision cost and the surplus they keep. Mode usage is not part of the dual
valuation, so the allocation problem is solved as a network-flow linear program
at quadrature points of the trip frequency. The quadrature value of the expected
travel cost is compared with the oracle as a check.

Usage: PYTHONPATH=src python scripts/analyze-menu-economics.py --menu START.json --output OUT.json
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack

from maas_bundle.design.menu import BundleMenu
from maas_bundle.examples.sioux_falls_transit import (
    BOARDING_TRANSIT_CONFIG,
    BOARDING_TRANSIT_VERTEX_CACHE,
    _spread,
    build_transit_problem,
    transit_od_pairs,
    weighted_transit_graph,
)


class AllocationLP:
    """Trip allocation of one segment as a flow problem for one trip."""

    def __init__(self, segment, config):
        graph = weighted_transit_graph(segment, config)
        self.nodes = {node: k for k, node in enumerate(graph.nodes)}
        edges = list(graph.edges(data=True))
        self.arc_count = len(edges)
        self.mode_count = len(config.mode_names)
        tails = [self.nodes[t] for t, _, _ in edges]
        heads = [self.nodes[h] for _, h, _ in edges]
        arcs = np.arange(self.arc_count)
        incidence = coo_matrix(
            (np.r_[np.ones(self.arc_count), -np.ones(self.arc_count)], (tails + heads, np.r_[arcs, arcs])),
            shape=(len(self.nodes), self.arc_count),
        )
        self.minutes = np.array([e["travel_time"] for _, _, e in edges])
        self.cost = np.array([e["generalized_cost"] for _, _, e in edges])
        modal = [(e["mode_index"], k) for k, (_, _, e) in enumerate(edges) if e["mode_index"] is not None]
        self.usage = coo_matrix(
            (np.ones(len(modal)), ([m for m, _ in modal], [k for _, k in modal])),
            shape=(self.mode_count, self.arc_count),
        ).tocsr()
        self.tariff = np.asarray(config.payg_usd_per_unit)
        zeros = coo_matrix((len(self.nodes), self.mode_count))
        self.a_eq = hstack([incidence, zeros]).tocsr()
        identity = coo_matrix((np.ones(self.mode_count), (range(self.mode_count),) * 2))
        self.a_ub = hstack([self.usage, -identity]).tocsr()
        self.objective = np.r_[self.cost, self.tariff]

    def solve(self, origin, destination, allowance_per_trip):
        """Return cost, minutes, mode usage and overage of one trip."""

        supply = np.zeros(len(self.nodes))
        supply[self.nodes[origin]], supply[self.nodes[destination]] = 1.0, -1.0
        result = linprog(
            self.objective, A_ub=self.a_ub, b_ub=allowance_per_trip, A_eq=self.a_eq, b_eq=supply,
            bounds=(0, None), method="highs",
        )
        if result.status != 0:
            raise RuntimeError(result.message)
        flow, overage = result.x[: self.arc_count], result.x[self.arc_count :]
        return result.fun, self.minutes @ flow, self.usage @ flow, overage


def quadrature(segment, config, count):
    """Equal-probability trip frequencies of a segment."""

    levels = (np.arange(count) + 0.5) / count
    if segment == 0:
        low, high = _spread(config.low_frequency_trips_per_month, config.frequency_spread)
        return low + levels * (high - low)
    low, mode, high = _spread(config.high_frequency_trips_per_month, config.frequency_spread)
    left = low + np.sqrt(levels * (high - low) * (mode - low))
    right = high - np.sqrt((1 - levels) * (high - low) * (high - mode))
    return np.where(levels < (mode - low) / (high - low), left, right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu", required=True, help="start_*.json with final_prices and final_allowances")
    parser.add_argument("--output", required=True)
    parser.add_argument("--frequency-spread", type=float, default=1.0)
    parser.add_argument("--points", type=int, default=60)
    args = parser.parse_args()

    config = replace(BOARDING_TRANSIT_CONFIG, frequency_spread=args.frequency_spread)
    problem = build_transit_problem(oracle_cache_path=BOARDING_TRANSIT_VERTEX_CACHE, config=config)
    record = json.loads(Path(args.menu).read_text())
    menu = BundleMenu(
        prices=np.asarray(record["final_prices"]), allowances=np.asarray(record["final_allowances"])
    )
    response = problem.evaluate_assignment(menu)
    chosen = response.bundle_indices
    weights = problem.traveler_weights
    travel = response.route_values
    costs = response.generalized_costs
    tariff = np.asarray(config.payg_usd_per_unit)
    modes = len(config.mode_names)
    classes = [(o, d, s) for _, o, d in transit_od_pairs() for s in range(2)]
    programs = [AllocationLP(segment, config) for segment in range(2)]
    frequencies = [quadrature(segment, config, args.points) for segment in range(2)]

    # Per class: PAYG trip, and the expected outcome under the chosen option.
    keys = ("trips", "payg_minutes", "payg_fares", "minutes", "overage", "exhausted", "check")
    stats = {key: np.zeros(len(classes)) for key in keys}
    payg_usage = np.zeros((len(classes), modes))
    usage = np.zeros((len(classes), modes))
    covered = np.zeros((len(classes), modes))
    exhausted = np.zeros((len(classes), modes))
    for i, (origin, destination, segment) in enumerate(classes):
        program, mu = programs[segment], frequencies[segment]
        mean = mu.mean()
        _, minutes, use, _ = program.solve(origin, destination, np.zeros(modes))
        stats["trips"][i] = mean
        stats["payg_minutes"][i] = minutes
        stats["payg_fares"][i] = mean * tariff @ use
        payg_usage[i] = mean * use
        if chosen[i] == 0:
            stats["minutes"][i], usage[i] = minutes, mean * use
            stats["overage"][i] = stats["payg_fares"][i]
            stats["check"][i] = 0.0
            continue
        allowance = menu.allowances[chosen[i]]
        value = 0.0
        for trips in mu:
            cost, minutes, use, over = program.solve(origin, destination, allowance / trips)
            value += trips * cost / mu.size
            stats["minutes"][i] += trips * minutes / mu.size / mean
            stats["overage"][i] += trips * tariff @ over / mu.size
            usage[i] += trips * use / mu.size
            covered[i] += np.minimum(trips * use, allowance) / mu.size
            exhausted[i] += (over > 1e-9) / mu.size
        stats["check"][i] = value - travel[i, chosen[i]]

    margins = response.bundle_margins
    provision = menu.prices - margins
    gradient = np.vstack((np.zeros(modes), problem.provision_cost_gradients(menu)))
    omega = response.valuation.expected_omega
    segments = np.array([s for _, _, s in classes])
    slack = np.sort(costs, axis=1)
    report = {"menu": {"prices": menu.prices.tolist(), "allowances": menu.allowances.tolist()},
              "profit": response.total_profit, "mode_order": list(config.mode_names),
              "largest_quadrature_error": float(np.abs(stats["check"]).max()), "options": []}
    for b in range(menu.bundle_count):
        members = chosen == b
        w = weights[members] / weights[members].sum()

        def mean(values):
            return float(w @ values[members])

        tied = members & (slack[:, 1] - slack[:, 0] < 1e-6)
        option = {
            "option": b,
            "classes": int(members.sum()),
            "traveler_share": float(weights[members].sum()),
            "high_segment_share": float(w @ (segments[members] == 1)),
            "trips": mean(stats["trips"]),
            "fee": float(menu.prices[b]),
            "face_value": float(tariff @ menu.allowances[b]),
            "provision_cost": float(provision[b]),
            "margin": float(margins[b]),
            "payg_cost": mean(travel[:, 0]),
            "payg_fares": mean(stats["payg_fares"]),
            "payg_time_cost": mean(travel[:, 0] - stats["payg_fares"]),
            "bundle_travel_cost": mean(travel[:, b]),
            "bundle_overage": mean(stats["overage"]),
            "bundle_time_cost": mean(travel[:, b] - stats["overage"]),
            "willingness_to_pay": mean(travel[:, 0] - travel[:, b]),
            "traveler_surplus": mean(costs[:, 0] - costs[:, b]),
            "minutes_per_trip_payg": mean(stats["payg_minutes"]),
            "minutes_per_trip": mean(stats["minutes"]),
            "payg_usage": (w @ payg_usage[members]).tolist(),
            "usage": (w @ usage[members]).tolist(),
            "covered_usage": (w @ covered[members]).tolist(),
            "exhaustion_probability": (w @ exhausted[members]).tolist(),
            "expected_shadow_price_mean": (w @ omega[members, b]).tolist(),
            "expected_shadow_price_min": omega[members, b].min(axis=0).tolist(),
            "expected_shadow_price_max": omega[members, b].max(axis=0).tolist(),
            "marginal_provision_cost": gradient[b].tolist(),
            "indifferent_classes": int(tied.sum()),
            "indifferent_to": np.bincount(
                np.argsort(costs[tied], axis=1)[:, :2].ravel(), minlength=menu.bundle_count
            ).tolist(),
        }
        report["options"].append(option)
    Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
