# SPDX-License-Identifier: Apache-2.0
"""Compare a series chain with two parallel paths after single junction failures."""

from microperco import Domain, Sphere, build_conductivity_network
from microperco.transport import iter_edge_outages

for paths in (1, 2):
    particles = [Sphere((x, y, 0), 1) for y in (-2, 2)[:paths] for x in (-4, -2, 0, 2, 4)]
    geometry = build_conductivity_network(particles, Domain(10, False))
    for outage in iter_edge_outages(geometry.network):
        junction = geometry.junctions[outage.edge_index]
        print(paths, outage.edge_index, junction.kind, outage.connected, outage.relative_loss)
