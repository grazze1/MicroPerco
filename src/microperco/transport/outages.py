# SPDX-License-Identifier: Apache-2.0
"""Deterministic single-junction outages for finite, two-terminal networks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from ..exceptions import ConfigurationError
from .network import ResistorNetwork, solve_resistor_network


@dataclass(frozen=True, slots=True)
class EdgeOutage:
    """One independent open circuit, indexed in the original network."""

    edge_index: int
    connected: bool
    effective_conductance: float
    relative_loss: float | None


def iter_edge_outages(
    network: ResistorNetwork, edge_indices: Iterable[int] | None = None
) -> Iterator[EdgeOutage]:
    """Remove each requested edge separately and re-solve at unit voltage.

    Parallel edges retain distinct indices. Loss is undefined for an initially
    disconnected network. Budget one baseline solve plus one solve per index.
    """
    baseline = solve_resistor_network(network).effective_conductance
    edges = network.edges
    for index in range(len(edges)) if edge_indices is None else edge_indices:
        if type(index) is not int or not 0 <= index < len(edges):
            raise ConfigurationError("edge index outside the original network")
        reduced = replace(network, edges=edges[:index] + edges[index + 1 :])
        solution = solve_resistor_network(reduced)
        value = solution.effective_conductance
        yield EdgeOutage(
            index,
            solution.connected,
            value,
            (baseline - value) / baseline if baseline else None,
        )
