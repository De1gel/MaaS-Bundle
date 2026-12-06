"""Line-based Sioux Falls instance: network structure, times and oracle."""

import networkx as nx
import numpy as np
import pytest

from maas_bundle.examples import sioux_falls_transit as transit
from maas_bundle.oracle.network import build_network_route_value_oracle

CONFIG = transit.DEFAULT_TRANSIT_CONFIG


def test_lines_match_the_source_tables() -> None:
    assert len(transit.TRANSIT_LINES) == 10
    assert sum(len(times) for *_, times in transit.TRANSIT_LINES) == 50
    assert [mode for _, mode, *_ in transit.TRANSIT_LINES] == ["metro"] * 6 + ["bus"] * 4
    for _, _, frequency, stops, times in transit.TRANSIT_LINES:
        assert len(stops) == len(times) + 1 and frequency > 0


def test_graph_times_follow_the_configured_rules() -> None:
    graph = transit.build_transit_graph(CONFIG)
    # Road link 1-2 takes 6 source units, hence 3.6 minutes by car.
    assert graph[("car", 1)][("car", 2)][0]["travel_time"] == pytest.approx(3.6)
    assert graph[("bike", 1)][("bike", 2)][0]["travel_time"] == pytest.approx(9.0)
    assert graph[1][2][0]["travel_time"] == pytest.approx(18.0)
    assert graph[1][2][0]["mode_index"] is None
    # Line 1 is a metro with 10 vehicles/hour: 3-minute wait, 3.6 minutes from 4 to 11.
    stop = ("line", 1, 0, 4)
    assert graph[4][stop][0]["travel_time"] == pytest.approx(3.0)
    assert graph[stop][("line", 1, 0, 11)][0]["travel_time"] == pytest.approx(3.6)
    assert graph[stop][("line", 1, 0, 11)][0]["mode_index"] == 1
    # Line 7 is a bus with 20 vehicles/hour, 1.5 times the source running time.
    stop = ("line", 7, 1, 6)
    assert graph[6][stop][0]["travel_time"] == pytest.approx(1.5)
    assert graph[stop][("line", 7, 1, 2)][0]["travel_time"] == pytest.approx(1.5 * 3.0)
    priced = [edge["mode_index"] for *_, edge in graph.edges(data=True)]
    assert priced.count(0) == 2 * 26 and priced.count(1) == 2 * 24 and priced.count(2) == 76


def test_oracle_reproduces_shortest_generalized_cost() -> None:
    graph = transit.weighted_transit_graph(1, CONFIG)
    tariffs = np.asarray(CONFIG.payg_usd_per_unit)
    oracle = build_network_route_value_oracle(graph, 1, 20, tariffs)
    vertices = oracle.vertices
    assert vertices.shape[1] == 4
    assert np.all(vertices[:, 1:] >= -1e-9) and np.all(vertices[:, 1:] <= tariffs + 1e-9)
    weighted = nx.DiGraph()
    for tail, head, edge in graph.edges(data=True):
        mode = edge["mode_index"]
        cost = edge["generalized_cost"] + (0.0 if mode is None else tariffs[mode])
        if not weighted.has_edge(tail, head) or cost < weighted[tail][head]["weight"]:
            weighted.add_edge(tail, head, weight=cost)
    payg_cost = nx.shortest_path_length(weighted, 1, 20, weight="weight")
    # With no allowance the trip cost is the largest pi over vertices with omega = tariff.
    at_tariff = vertices[np.all(np.abs(vertices[:, 1:] - tariffs) <= 1e-9, axis=1)]
    assert at_tariff[:, 0].max() == pytest.approx(payg_cost)


def test_signature_changes_with_times_and_fares() -> None:
    from dataclasses import replace

    base = transit.transit_geometry_signature(CONFIG)
    assert transit.transit_geometry_signature(replace(CONFIG, bus_time_factor=1.2)) != base
    assert transit.transit_geometry_signature(replace(CONFIG, bike_fare_usd_per_link=0.0)) != base
    assert transit.transit_geometry_signature(replace(CONFIG, provision_usd_per_unit=(1, 1, 1))) == base


def test_boarding_basis_charges_one_unit_per_ride() -> None:
    config = transit.BOARDING_TRANSIT_CONFIG
    graph = transit.build_transit_graph(config)
    # The unit is consumed on the boarding arc and not on the line segments.
    stop = ("line", 7, 1, 6)
    assert graph[6][stop][0]["mode_index"] == 0
    assert graph[stop][("line", 7, 1, 2)][0]["mode_index"] is None
    assert graph[stop][6][0]["mode_index"] is None
    priced = [edge["mode_index"] for *_, edge in graph.edges(data=True)]
    # One boarding arc per stop and direction: 30 bus stops and 30 metro stops.
    # Car units: 76 road links plus one pickup arc at each of the 24 nodes (base fare).
    assert priced.count(0) == 2 * 30 and priced.count(1) == 2 * 30 and priced.count(2) == 76 + 24
    # Bike units: 76 road links plus one unlock arc at each node.
    assert priced.count(3) == 76 + 24
    assert graph[6][("car", 6)][0]["mode_index"] == 2
    assert transit.transit_geometry_signature(config) != transit.transit_geometry_signature(CONFIG)
    # A ride over several segments of one line uses one unit: bus line 9 from 10 to 17.
    weighted = transit.weighted_transit_graph(0, config)
    oracle = build_network_route_value_oracle(
        weighted, 10, 17, np.asarray(config.payg_usd_per_unit)
    )
    assert oracle.vertex_count >= 1
    with pytest.raises(ValueError):
        transit.TransitSiouxFallsConfig(transit_fare_basis="distance")



def test_bike_is_a_fourth_bundle_mode() -> None:
    config = transit.BOARDING_TRANSIT_CONFIG
    assert config.mode_names == ("bus", "metro", "car", "bike")
    edge = transit.build_transit_graph(config)[("bike", 1)][("bike", 2)][0]
    assert edge["mode_index"] == 3 and edge["fare"] == 0.0
    assert CONFIG.mode_names == ("bus", "metro", "car")
    assert transit.build_transit_graph(CONFIG)[("bike", 1)][("bike", 2)][0]["mode_index"] is None
    assert transit.initial_transit_menu(config).allowances.shape == (3, 4)
    with pytest.raises(ValueError):
        transit.TransitSiouxFallsConfig(bike_in_bundle=True)


def test_capped_provision_cost_is_concave_and_bounded() -> None:
    config = transit.BOARDING_TRANSIT_CONFIG
    cost = transit.transit_provision_cost(config)
    assert np.allclose(cost.values(np.zeros((1, 4))), 0.0)
    assert np.allclose(cost.gradients(np.zeros((1, 4))), config.provision_usd_per_unit)
    far = cost.values(np.array([[1e4, 1e4, 0.0, 1e4]]))
    assert far[0] == pytest.approx(30.0 + 45.0 + 15.0)
    # Ride-hailing stays linear; the other modes have decreasing marginal cost.
    a, b = np.array([[10.0, 10.0, 10.0, 10.0]]), np.array([[20.0, 20.0, 20.0, 20.0]])
    assert cost.gradients(b)[0, 2] == cost.gradients(a)[0, 2] == 1.70
    assert np.all(cost.gradients(b)[0, [0, 1, 3]] < cost.gradients(a)[0, [0, 1, 3]])
    step = 1e-6
    numeric = (cost.values(a + [[step, 0, 0, 0]]) - cost.values(a)) / step
    assert numeric[0] == pytest.approx(cost.gradients(a)[0, 0], rel=1e-4)
