# SPDX-License-Identifier: Apache-2.0
import pytest

from microperco.exceptions import ConfigurationError
from microperco.transport import ResistorEdge, ResistorNetwork, iter_edge_outages


def test_parallel_branches_bridge_and_floating_edge() -> None:
    edges = (
        ResistorEdge(0, 1, 1),
        ResistorEdge(0, 1, 3),
        ResistorEdge(1, 2, 4),
        ResistorEdge(3, 4, 1),
    )
    network = ResistorNetwork(5, edges, 0, 2)
    rows = list(iter_edge_outages(network))
    assert [r.effective_conductance for r in rows] == pytest.approx([12 / 7, 0.8, 0, 2])
    assert [r.relative_loss for r in rows] == pytest.approx([1 / 7, 0.6, 1, 0])
    assert [r.connected for r in rows] == [True, True, False, True]
    assert list(iter_edge_outages(network, [2, 0])) == [rows[2], rows[0]]
    assert network.edges == edges


def test_disconnected_and_invalid_selection() -> None:
    network = ResistorNetwork(3, (ResistorEdge(0, 1, 1),), 0, 2)
    assert next(iter_edge_outages(network)).relative_loss is None
    for index in (True, -1, 1):
        with pytest.raises(ConfigurationError):
            list(iter_edge_outages(network, [index]))
