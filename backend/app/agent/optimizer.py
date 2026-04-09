"""
OR-Tools: reorder activities within a day to reduce travel distance (TSP-style).
Falls back to original order if fewer than 2 nodes with coordinates.
"""

from __future__ import annotations

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from app.agent.tools import haversine_km
from app.models.schemas import Activity


def _distance_matrix(activities: list[Activity]) -> list[list[int]]:
    n = len(activities)
    mat: list[list[int]] = []
    for i in range(n):
        row: list[int] = []
        for j in range(n):
            if i == j:
                row.append(0)
                continue
            a, b = activities[i], activities[j]
            if (
                a.lat is not None
                and a.lon is not None
                and b.lat is not None
                and b.lon is not None
            ):
                m = int(haversine_km(a.lat, a.lon, b.lat, b.lon) * 1000)
            else:
                m = abs(i - j) * 1000
            row.append(m)
        mat.append(row)
    return mat


def optimize_day_order(activities: list[Activity]) -> list[Activity]:
    if len(activities) <= 2:
        return list(activities)
    coords = sum(
        1
        for a in activities
        if a.lat is not None and a.lon is not None
    )
    if coords < 2:
        return list(activities)

    dist = _distance_matrix(activities)
    manager = pywrapcp.RoutingIndexManager(len(dist), 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(from_idx: int, to_idx: int) -> int:
        i = manager.IndexToNode(from_idx)
        j = manager.IndexToNode(to_idx)
        return dist[i][j]

    transit = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.seconds = 2
    sol = routing.SolveWithParameters(params)
    if not sol:
        return list(activities)
    order: list[int] = []
    idx = routing.Start(0)
    while not routing.IsEnd(idx):
        order.append(manager.IndexToNode(idx))
        idx = sol.Value(routing.NextVar(idx))
    return [activities[i] for i in order]
