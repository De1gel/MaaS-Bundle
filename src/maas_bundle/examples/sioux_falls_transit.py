"""Sioux Falls instance with line-based bus and metro services, car, bike and walk.

Road network and OD table: Transportation Networks for Research (TNTP), as in
``sioux_falls.py``. Transit lines (stops, hourly frequency, stop-to-stop running
time in TNTP time units): the ``siouxfalls`` case of Open-TNM
(https://github.com/junxie016/Open-TNM), as distributed in
https://github.com/De1gel/Joint_bundle_path_user_equilibrium (``shape.txt`` and
``transit.txt``). The source labels all ten lines as buses; treating the six
low-frequency, high-capacity lines as metro is a choice made here. Lines run in
both directions. Walking takes five times the road free-flow time (the ratio in
the source ``walk.txt``) and cycling half the walking time (the source code's
rule); both are available on every road link. Fares, costs, values of time and
trip-frequency distributions are synthetic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np

from maas_bundle.design.cost import CallableProvisionCost
from maas_bundle.design.menu import BundleMenu
from maas_bundle.design.problem import BundleDesignProblem
from maas_bundle.examples.sioux_falls import (
    NODE_COUNT,
    build_sioux_falls_graph,
    sioux_falls_od_matrix,
)
from maas_bundle.examples.sioux_falls_config import TNTP_TIME_TO_MINUTES
from maas_bundle.oracle.demand_distribution import (
    DiscreteDemandDistribution,
    TriangularDemandDistribution,
    UniformDemandDistribution,
)
from maas_bundle.oracle.network import build_network_route_value_oracle
from maas_bundle.oracle.vertex_cache import load_vertex_cache, save_vertex_cache

TRANSIT_MODE_NAMES = ("bus", "metro", "car")
DEFAULT_TRANSIT_VERTEX_CACHE = "results/sioux_falls_transit/dual_vertices.npz"

# (line id, mode, vehicles per hour, stops, stop-to-stop time in TNTP units).
TRANSIT_LINES = (
    (1, "metro", 10.0, (4, 11, 23, 24), (6, 8, 2)),
    (2, "metro", 10.0, (1, 3, 12, 13, 24), (4, 4, 3, 4)),
    (3, "metro", 10.0, (11, 14, 23, 24, 13), (4, 4, 2, 4)),
    (4, "metro", 12.0, (8, 20, 21, 22, 23), (11, 6, 2, 4)),
    (5, "metro", 10.0, (7, 8, 16, 18, 20), (3, 5, 3, 4)),
    (6, "metro", 10.0, (14, 15, 19, 20, 22, 23), (5, 3, 4, 5, 4)),
    (7, "bus", 20.0, (2, 6, 8, 9, 10, 11, 12), (5, 2, 10, 3, 5, 6)),
    (8, "bus", 20.0, (4, 5, 9, 10, 17, 19, 20), (2, 5, 3, 8, 2, 4)),
    (9, "bus", 20.0, (10, 16, 17, 19, 20, 21, 24), (4, 2, 2, 4, 6, 3)),
    (10, "bus", 20.0, (1, 3, 4, 5, 9, 10, 15, 19, 20), (4, 4, 2, 5, 3, 6, 3, 4)),
)


@dataclass(frozen=True)
class TransitSiouxFallsConfig:
    """Instance parameters. One car allowance unit pays one road link.

    ``transit_fare_basis`` sets what one bus or metro unit pays: ``"segment"`` is one
    stop-to-stop segment of a line, ``"boarding"`` is one boarding, so that a ride
    without a transfer uses one unit whatever its length.
    """

    version: str = "sioux-falls-transit-lines-v1"
    transit_fare_basis: str = "segment"
    segment_shares: tuple[float, float] = (0.45, 0.55)
    value_of_time_usd_per_minute: tuple[float, float] = (0.18, 0.32)
    preference_usd_per_unit: tuple[tuple[float, ...], ...] = (
        (0.02, 0.04, 0.08),
        (0.08, 0.065, 0.04),
    )
    # Multipliers of the source time: line running time for bus and metro,
    # road free-flow time for car, bike and walk.
    bus_time_factor: float = 1.5
    metro_time_factor: float = 1.0
    car_time_factor: float = 1.0
    bike_time_factor: float = 2.5
    walk_time_factor: float = 5.0
    car_pickup_minutes: float = 3.0
    # Buses per hour on every bus line; ``None`` keeps the source frequencies.
    bus_frequency_per_hour: float | None = None
    # If true, the pickup consumes one car unit: a base fare equal to the link fare.
    car_pickup_uses_unit: bool = False
    bike_access_minutes: float = 2.0
    bike_fare_usd_per_link: float = 0.15
    # If true, bike is a fourth bundle mode: one unit pays one road link, and its PAYG
    # fare is the last entry of ``payg_usd_per_unit`` instead of ``bike_fare_usd_per_link``.
    bike_in_bundle: bool = False
    # If true (and bike is a bundle mode), unlocking a bike consumes one bike unit.
    bike_unlock_uses_unit: bool = False
    # If true, prices and allowances get upper bounds that no subscribed bundle can
    # reach (see ``transit_menu_bounds``), which makes the menu domain compact.
    bounded_menu_domain: bool = False
    payg_usd_per_unit: tuple[float, ...] = (0.30, 0.50, 0.70)
    provision_usd_per_unit: tuple[float, ...] = (0.05, 0.08, 0.45)
    # Monthly cost ceilings per mode, or ``None`` for a linear cost. With a ceiling c
    # and unit cost k the cost is c * (1 - exp(-k * allowance / c)): it starts with
    # slope k and never exceeds c, like a wholesale pass. ``None`` entries stay linear.
    provision_cap_usd_per_month: tuple[float | None, ...] | None = None
    low_frequency_trips_per_month: tuple[float, float] = (8.0, 20.0)
    high_frequency_trips_per_month: tuple[float, float, float] = (20.0, 32.0, 44.0)
    # Scales both trip-frequency distributions about their means: 1 keeps them, 0
    # replaces each by a point mass at its mean (travelers who know their frequency).
    frequency_spread: float = 1.0
    initial_prices_usd_per_month: tuple[float, float, float] = (0.0, 4.0, 10.0)
    initial_allowances_units_per_month: tuple[tuple[float, ...], ...] = (
        (0.0, 0.0, 0.0),
        (15.0, 5.0, 0.0),
        (25.0, 15.0, 10.0),
    )
    sampled_price_bounds_usd_per_month: tuple[float, float] = (1.0, 20.0)
    sampled_basic_allowance_bounds_units_per_month: tuple[float, float] = (0.0, 30.0)
    sampled_premium_increment_bounds_units_per_month: tuple[float, float] = (0.0, 40.0)

    def __post_init__(self) -> None:
        if self.transit_fare_basis not in ("segment", "boarding"):
            raise ValueError("transit_fare_basis must be 'segment' or 'boarding'")
        if self.frequency_spread < 0 or min(
            _spread(self.low_frequency_trips_per_month, self.frequency_spread)
        ) < 0:
            raise ValueError("frequency_spread must keep trip frequencies nonnegative")
        count = len(self.mode_names)
        rows = (
            self.payg_usd_per_unit,
            self.provision_usd_per_unit,
            *self.preference_usd_per_unit,
            *self.initial_allowances_units_per_month,
        )
        if any(len(row) != count for row in rows):
            raise ValueError(f"mode vectors must have {count} entries")
        caps = self.provision_cap_usd_per_month
        if caps is not None and (
            len(caps) != count or any(cap is not None and cap <= 0 for cap in caps)
        ):
            raise ValueError(f"provision caps must be {count} positive values or None")

    @property
    def mode_names(self) -> tuple[str, ...]:
        return TRANSIT_MODE_NAMES + (("bike",) if self.bike_in_bundle else ())

    def metadata(self) -> dict[str, object]:
        return {
            "parameters": asdict(self),
            "mode_order": list(self.mode_names),
            "transit_lines": [list(map(list, (line[3], line[4]))) for line in TRANSIT_LINES],
            "mode_availability": (
                "bus and metro on ten two-way lines; car, bike and walk on every road link; "
                + (
                    "walk is free and outside the bundles"
                    if self.bike_in_bundle
                    else "bike and walk are outside the bundles"
                )
            ),
            "waiting": "half the headway at every boarding",
            "allowance_unit": (
                "one boarding (bus, metro); one pickup or one road link (car)"
                + ("; one road link (bike)" if self.bike_in_bundle else "")
                if self.transit_fare_basis == "boarding"
                else "one line segment (bus, metro) or one road link (car)"
            ),
            "synthetic_parameters": "fares, costs, values of time, trip frequencies",
        }


def _spread(points, spread: float) -> tuple[float, ...]:
    """Scale the points of a symmetric distribution about their midpoint."""

    mean = 0.5 * (points[0] + points[-1])
    return tuple(mean + spread * (point - mean) for point in points)


def transit_frequency_distributions(config: TransitSiouxFallsConfig) -> tuple:
    """Trip-frequency distributions of the low and the high segment."""

    low = _spread(config.low_frequency_trips_per_month, config.frequency_spread)
    high = _spread(config.high_frequency_trips_per_month, config.frequency_spread)
    if config.frequency_spread == 0:
        return tuple(DiscreteDemandDistribution([points[0]], [1.0]) for points in (low, high))
    return UniformDemandDistribution(*low), TriangularDemandDistribution(*high)


DEFAULT_TRANSIT_CONFIG = TransitSiouxFallsConfig()

# Bus and metro charged per boarding, with amounts at the level of a mid-size US city:
# 2.00 and 2.75 USD per ride. Ride-hailing and shared bike have a base fare and a charge
# per road link, each one allowance unit: 2.25 USD for car and 1.00 USD for bike. The
# platform pays operators 40% of the fare for bus, metro and bike and 75% for car. The
# cost of bus, metro and bike allowances levels off at a wholesale monthly pass of 30,
# 45 and 15 USD; ride-hailing is paid per unit without a ceiling. Buses run every 10
# minutes (the source has 3 minutes, more frequent than its metro lines at 5 to 6
# minutes). Walking and cycling take 10 and 3 times the road free-flow time, and the
# two segments value time at 9 and 27 USD per hour. With these values about half of the
# PAYG demand uses bus, a third metro, a fifth bike and, in the high segment, a tenth
# ride-hailing. The fixed initial menu is priced at about 70% of its PAYG value.
BOARDING_TRANSIT_CONFIG = TransitSiouxFallsConfig(
    version="sioux-falls-transit-lines-boarding-v9",
    transit_fare_basis="boarding",
    value_of_time_usd_per_minute=(0.15, 0.45),
    walk_time_factor=10.0,
    bike_time_factor=3.0,
    car_pickup_uses_unit=True,
    bike_in_bundle=True,
    bike_unlock_uses_unit=True,
    bounded_menu_domain=True,
    bus_frequency_per_hour=6.0,
    preference_usd_per_unit=((0.10, 0.15, 0.30, 0.05), (0.30, 0.25, 0.15, 0.20)),
    payg_usd_per_unit=(2.00, 2.75, 2.25, 1.00),
    provision_usd_per_unit=(0.80, 1.10, 1.70, 0.40),
    provision_cap_usd_per_month=(30.0, 45.0, None, 15.0),
    initial_prices_usd_per_month=(0.0, 45.0, 110.0),
    initial_allowances_units_per_month=(
        (0.0, 0.0, 0.0, 0.0),
        (15.0, 5.0, 0.0, 10.0),
        (25.0, 15.0, 10.0, 20.0),
    ),
    sampled_price_bounds_usd_per_month=(10.0, 150.0),
)
BOARDING_TRANSIT_VERTEX_CACHE = "results/sioux_falls_transit_boarding/dual_vertices_v9.npz"


def build_transit_graph(config: TransitSiouxFallsConfig = DEFAULT_TRANSIT_CONFIG) -> nx.MultiDiGraph:
    """Layered graph: physical nodes, one layer per line direction, car and bike layers.

    ``travel_time`` is in minutes, ``fare`` is an out-of-bundle charge in USD and
    ``mode_index`` is the bundle mode consumed, or ``None``. Bus and metro units are
    consumed on the line segments or on the boarding arcs, by ``transit_fare_basis``.
    """

    graph = nx.MultiDiGraph()
    graph.add_nodes_from(range(1, NODE_COUNT + 1))

    def add(tail, head, minutes, mode=None, fare=0.0):
        graph.add_edge(tail, head, travel_time=minutes, mode_index=mode, fare=fare)

    for tail, head, edge in build_sioux_falls_graph().edges(data=True):
        minutes = edge["free_flow_time"]
        add(tail, head, config.walk_time_factor * minutes)
        add(("car", tail), ("car", head), config.car_time_factor * minutes, 2)
        add(
            ("bike", tail),
            ("bike", head),
            config.bike_time_factor * minutes,
            3 if config.bike_in_bundle else None,
            0.0 if config.bike_in_bundle else config.bike_fare_usd_per_link,
        )
    for node in range(1, NODE_COUNT + 1):
        add(node, ("car", node), config.car_pickup_minutes, 2 if config.car_pickup_uses_unit else None)
        add(("car", node), node, 0.0)
        add(
            node,
            ("bike", node),
            config.bike_access_minutes,
            3 if config.bike_in_bundle and config.bike_unlock_uses_unit else None,
        )
        add(("bike", node), node, 0.0)
    factors = {"bus": config.bus_time_factor, "metro": config.metro_time_factor}
    per_boarding = config.transit_fare_basis == "boarding"
    for line, mode, frequency, stops, times in TRANSIT_LINES:
        if mode == "bus" and config.bus_frequency_per_hour is not None:
            frequency = config.bus_frequency_per_hour
        wait = 30.0 / frequency
        for direction, (path, running) in enumerate(
            ((stops, times), (stops[::-1], times[::-1]))
        ):
            layer = [("line", line, direction, stop) for stop in path]
            index = TRANSIT_MODE_NAMES.index(mode)
            for stop, node in zip(path, layer, strict=True):
                add(stop, node, wait, index if per_boarding else None)
                add(node, stop, 0.0)
            for tail, head, units in zip(layer[:-1], layer[1:], running, strict=True):
                add(
                    tail,
                    head,
                    factors[mode] * TNTP_TIME_TO_MINUTES * units,
                    None if per_boarding else index,
                )
    return graph


def transit_geometry_signature(config: TransitSiouxFallsConfig = DEFAULT_TRANSIT_CONFIG) -> str:
    """Hash everything that changes the dual vertices."""

    graph = build_transit_graph(config)
    geometry = {
        "schema": "line-based-transit-v1",
        "arcs": sorted(
            (repr(tail), repr(head), edge["travel_time"], edge["mode_index"], edge["fare"])
            for tail, head, edge in graph.edges(data=True)
        ),
        "value_of_time": config.value_of_time_usd_per_minute,
        "preferences": config.preference_usd_per_unit,
        "tariffs": config.payg_usd_per_unit,
    }
    return hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()


def weighted_transit_graph(
    segment: int, config: TransitSiouxFallsConfig = DEFAULT_TRANSIT_CONFIG
) -> nx.MultiDiGraph:
    """Attach the segment's generalized cost (time, preference, out-of-bundle fare)."""

    graph = build_transit_graph(config)
    beta = config.value_of_time_usd_per_minute[segment]
    preference = config.preference_usd_per_unit[segment]
    for _, _, edge in graph.edges(data=True):
        mode = edge["mode_index"]
        edge["generalized_cost"] = (
            beta * edge["travel_time"] + edge["fare"] + (0.0 if mode is None else preference[mode])
        )
    return graph


def transit_od_pairs() -> list[tuple[float, int, int]]:
    """Positive TNTP OD pairs as (flow, origin, destination), largest first."""

    demand = sioux_falls_od_matrix()
    pairs = [
        (float(demand[o, d]), o + 1, d + 1) for o, d in zip(*np.nonzero(demand), strict=True)
    ]
    return sorted(pairs, key=lambda item: (-item[0], item[1], item[2]))


def preprocess_transit_oracles(
    output_path=DEFAULT_TRANSIT_VERTEX_CACHE,
    *,
    config: TransitSiouxFallsConfig = DEFAULT_TRANSIT_CONFIG,
    progress=None,
) -> dict[str, object]:
    """Enumerate and save the dual vertices of every OD pair and segment."""

    started = perf_counter()
    signature = transit_geometry_signature(config)
    path = Path(output_path)
    mode_count = len(config.mode_names)
    oracles = (
        load_vertex_cache(path, signature=signature, mode_count=mode_count)
        if path.exists()
        else {}
    )
    graphs = [weighted_transit_graph(segment, config) for segment in range(2)]
    pairs = transit_od_pairs()
    metadata = {"experiment": config.metadata(), "complete": False}
    for number, (_, origin, destination) in enumerate(pairs, 1):
        for segment, graph in enumerate(graphs):
            if (origin, destination, segment) not in oracles:
                oracles[origin, destination, segment] = build_network_route_value_oracle(
                    graph, origin, destination, config.payg_usd_per_unit
                )
        if number % 25 == 0 or number == len(pairs):
            metadata["complete"] = number == len(pairs)
            save_vertex_cache(path, oracles, signature=signature, metadata=metadata)
            if progress is not None:
                progress(f"{number}/{len(pairs)} OD pairs")
    counts = [oracle.vertex_count for oracle in oracles.values()]
    return {
        "cache_path": str(path),
        "geometry_signature": signature,
        "positive_od_pairs": len(pairs),
        "traveler_types": len(oracles),
        "mode_count": mode_count,
        "total_vertices": sum(counts),
        "maximum_vertices": max(counts),
        "preprocessing_seconds": perf_counter() - started,
    }


def transit_provision_cost(config: TransitSiouxFallsConfig) -> CallableProvisionCost:
    """Separable concave cost: saturating in the capped modes, linear in the others."""

    unit = np.asarray(config.provision_usd_per_unit, dtype=float)
    capped = np.array([cap is not None for cap in config.provision_cap_usd_per_month])
    cap = np.array([cap or 1.0 for cap in config.provision_cap_usd_per_month])

    def decay(allowances):
        return np.exp(-unit[capped] * allowances[:, capped] / cap[capped])

    def values(allowances):
        linear = allowances[:, ~capped] @ unit[~capped]
        return linear + ((1.0 - decay(allowances)) * cap[capped]).sum(axis=1)

    def gradient(allowances):
        result = np.broadcast_to(unit, allowances.shape).copy()
        result[:, capped] = unit[capped] * decay(allowances)
        return result

    return CallableProvisionCost(
        unit.size, values, gradient, curvature="concave", nondecreasing=True
    )


def transit_menu_bounds(oracles, config: TransitSiouxFallsConfig) -> tuple[float, float]:
    """Price and allowance caps that do not exclude any menu worth offering.

    A traveler subscribes only if the price is at most the PAYG travel cost, so the
    price cap is the largest PAYG cost over all classes at the highest trip frequency.
    The allowance cap is the highest trip frequency times a bound on the units one trip
    can use: the most road links on a fastest road path, plus the car pickup.
    """

    highest = max(
        _spread(points, config.frequency_spread)[-1]
        for points in (config.low_frequency_trips_per_month, config.high_frequency_trips_per_month)
    )
    zero = np.zeros(len(config.mode_names))
    price_cap = max(float(oracle.value(highest, zero)) for oracle in oracles)
    roads = build_sioux_falls_graph()
    hops = max(
        len(path) - 1
        for _, paths in nx.all_pairs_dijkstra_path(roads, weight="free_flow_time")
        for path in paths.values()
    )
    return float(np.ceil(price_cap)), float(highest * (hops + 1))


def build_transit_problem(
    *,
    oracle_cache_path: str | Path = DEFAULT_TRANSIT_VERTEX_CACHE,
    config: TransitSiouxFallsConfig = DEFAULT_TRANSIT_CONFIG,
) -> BundleDesignProblem:
    """Two traveler segments per positive OD pair, weighted by TNTP OD flow."""

    cached = load_vertex_cache(
        oracle_cache_path,
        signature=transit_geometry_signature(config),
        mode_count=len(config.mode_names),
    )
    pairs = transit_od_pairs()
    total = sum(flow for flow, _, _ in pairs)
    weights, oracles, distributions = [], [], []
    segment_distributions = transit_frequency_distributions(config)
    for flow, origin, destination in pairs:
        for segment, share in enumerate(config.segment_shares):
            oracle = cached[origin, destination, segment]
            weights.append(share * flow / total)
            oracles.append((oracle, oracle, oracle))
            distributions.append(segment_distributions[segment])
    price_cap, allowance_cap = (
        transit_menu_bounds(cached.values(), config)
        if config.bounded_menu_domain
        else (np.inf, np.inf)
    )
    cost = (
        {"unit_allowance_cost": np.asarray(config.provision_usd_per_unit)}
        if config.provision_cap_usd_per_month is None
        else {"provision_cost": transit_provision_cost(config)}
    )
    return BundleDesignProblem(
        traveler_weights=np.asarray(weights),
        **cost,
        route_oracles=tuple(oracles),
        demand_distributions=tuple(distributions),
        price_upper_bounds=price_cap,
        allowance_upper_bounds=allowance_cap,
    )


def initial_transit_menu(config: TransitSiouxFallsConfig = DEFAULT_TRANSIT_CONFIG) -> BundleMenu:
    return BundleMenu(
        prices=np.asarray(config.initial_prices_usd_per_month),
        allowances=np.asarray(config.initial_allowances_units_per_month),
    )


def draw_transit_menu(
    random: np.random.Generator, config: TransitSiouxFallsConfig = DEFAULT_TRANSIT_CONFIG
) -> BundleMenu:
    """Draw one PAYG/basic/premium menu without screening."""

    count = len(config.mode_names)
    prices = np.concatenate(
        ([0.0], np.sort(random.uniform(*config.sampled_price_bounds_usd_per_month, size=2)))
    )
    basic = random.uniform(*config.sampled_basic_allowance_bounds_units_per_month, size=count)
    premium = basic + random.uniform(
        *config.sampled_premium_increment_bounds_units_per_month, size=count
    )
    return BundleMenu(prices=prices, allowances=np.vstack((np.zeros(count), basic, premium)))
