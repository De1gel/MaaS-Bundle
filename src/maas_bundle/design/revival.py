"""Replace a bundle without subscribers by a perturbed copy of a subscribed one.

A bundle that nobody chooses does not enter the profit, so a local search cannot
change it. The candidates built here give it the allowances of a subscribed bundle,
scaled or restricted to one mode, and the fee with the largest immediate profit.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.problem import BundleDesignProblem

DEFAULT_SCALES = (0.5, 0.75, 1.25, 1.5)


def subscriber_counts(problem: BundleDesignProblem, menu: BundleMenu) -> NDArray[np.int64]:
    """Number of traveler classes on each option under the optimistic response."""

    response = problem.evaluate_assignment(menu)
    return np.bincount(response.bundle_indices, minlength=menu.bundle_count)


def effective_counts(
    menu: BundleMenu, counts: NDArray[np.int64], *, tolerance: float = 1e-6
) -> NDArray[np.int64]:
    """Subscriber counts with the bundles that offer nothing of their own set to zero.

    A bundle whose allowances are all zero, or equal to those of an earlier option,
    is a copy of that option. Travelers assigned to it are there only through ties,
    so for the search it is as inert as a bundle without subscribers.
    """

    counts = np.asarray(counts).copy()
    for b in range(1, menu.bundle_count):
        duplicate = any(
            np.allclose(menu.allowances[b], menu.allowances[a], rtol=0.0, atol=tolerance)
            for a in range(b)
        )
        if duplicate:
            counts[b] = 0
    return counts


def _variants(allowance: NDArray[np.float64], scales) -> list[NDArray[np.float64]]:
    variants = [scale * allowance for scale in scales]
    positive = np.flatnonzero(allowance > 0)
    if positive.size > 1:
        for mode in positive:
            single = np.zeros_like(allowance)
            single[mode] = allowance[mode]
            variants.append(single)
    return variants


def _best_fee(problem, menu, response, empty, allowance, fee_cap):
    """Fee of the new bundle with the largest profit if only switches to it occur."""

    trial_allowances = menu.allowances.copy()
    trial_allowances[empty] = allowance
    trial = BundleMenu(prices=menu.prices, allowances=trial_allowances)
    travelers = np.arange(problem.traveler_count)
    travel_cost = problem.evaluate_valuations_for_travelers(trial, travelers).route_values[:, empty]
    current_cost = response.generalized_costs[travelers, response.bundle_indices]
    willingness = current_cost - travel_cost
    current_margin = response.bundle_margins[response.bundle_indices]
    provision = -problem.bundle_margins(BundleMenu(prices=np.zeros_like(menu.prices), allowances=trial_allowances))[empty]
    order = np.argsort(-willingness)
    weights = problem.traveler_weights[order]
    fees = np.clip(willingness[order], 0.0, fee_cap)
    # With fee f_k every traveler ranked at or before k switches.
    gain = np.cumsum(weights) * (fees - provision) - np.cumsum(weights * current_margin[order])
    gain[willingness[order] <= 0] = -np.inf
    best = int(np.argmax(gain))
    if not np.isfinite(gain[best]):
        return None
    return float(fees[best])


def revival_candidates(
    problem: BundleDesignProblem,
    menu: BundleMenu,
    *,
    scales=DEFAULT_SCALES,
) -> list[tuple[float, BundleMenu]]:
    """Menus in which every bundle has subscribers, best immediate profit first.

    Returns an empty list if no bundle is empty or a copy of another option, if no bundle has subscribers, or if
    no candidate gives every bundle a subscriber. Profits are the optimistic profits
    of the candidate menus; they may be below the profit of ``menu``.
    """

    response = problem.evaluate_assignment(menu)
    counts = effective_counts(
        menu, np.bincount(response.bundle_indices, minlength=menu.bundle_count)
    )
    designed = range(1, menu.bundle_count)
    empty = [b for b in designed if counts[b] == 0]
    sources = [b for b in designed if counts[b] > 0]
    if not empty or not sources:
        return []
    fee_cap = np.broadcast_to(problem.price_upper_bounds, (menu.bundle_count - 1,))
    allowance_cap = np.broadcast_to(
        problem.allowance_upper_bounds, (menu.bundle_count - 1, menu.mode_count)
    )
    target = empty[0]
    candidates = []
    for source in sources:
        for variant in _variants(menu.allowances[source], scales):
            allowance = np.minimum(variant, allowance_cap[target - 1])
            fee = _best_fee(problem, menu, response, target, allowance, fee_cap[target - 1])
            if fee is None:
                continue
            prices, allowances = menu.prices.copy(), menu.allowances.copy()
            prices[target], allowances[target] = fee, allowance
            # Keep the other empty bundles out of the way and the fees ordered.
            order = np.r_[0, 1 + np.argsort(prices[1:], kind="stable")]
            candidate = BundleMenu(prices=prices[order], allowances=allowances[order])
            outcome = problem.evaluate_assignment(candidate)
            new_counts = effective_counts(
                candidate, np.bincount(outcome.bundle_indices, minlength=menu.bundle_count)
            )
            if new_counts[1:].min() > 0 or (
                len(empty) > 1 and np.count_nonzero(new_counts[1:]) > len(sources)
            ):
                candidates.append((float(outcome.total_profit), candidate))
    candidates.sort(key=lambda item: -item[0])
    return candidates
