"""CPU side of the pinned EAGLE-2 forest, independent of Metal.

The root is node zero. Input parents refer to the original node numbering.
The first w-1 nodes by descending path probability form a valid subtree.
"""

import math
from collections import Counter


class Forest:
    def __init__(self, anchor, tokens, parents, probabilities):
        self.tokens = [anchor, *tokens]
        self.parents = [-1, *parents]
        self.p = [1.0, *probabilities]
        self.depth = [0]
        # Check before indexing. This also catches malformed diagnostic files.
        for i, (parent, p) in enumerate(zip(parents, probabilities, strict=True), 1):
            if (
                not 0 <= parent < i
                or not 0 <= p <= self.p[parent]
                or not math.isfinite(p)
            ):
                raise ValueError("invalid EAGLE-2 edge")
            self.depth.append(self.depth[parent] + 1)
        if len(self.depth) != len(self.tokens):
            raise ValueError("inconsistent forest size")
        self.rank = sorted(
            range(1, len(self.tokens)), key=lambda u: (-self.p[u], self.depth[u], u)
        )

    def select(self, width):
        """Return proposals, parent layout and node IDs in canonical breadth-first order."""
        if not 1 <= width <= len(self.tokens):
            raise ValueError("width outside candidate forest")
        by_depth = {}
        for u in self.rank[: width - 1]:
            by_depth.setdefault(self.depth[u], []).append(u)
        nodes, parents, index = [0], [-1], {0: 0}
        for depth in sorted(by_depth):
            for u in sorted(
                by_depth[depth], key=lambda v: (index[self.parents[v]], -self.p[v], v)
            ):
                parents.append(index[self.parents[u]])
                index[u] = len(nodes)
                nodes.append(u)
        linear = all(p == i - 1 for i, p in enumerate(parents))
        return (
            [self.tokens[u] for u in nodes],
            None if linear else tuple(parents),
            nodes,
        )

    def features(self, nodes):
        """Quantities available before verification. Includes the root in the expected yield."""
        counts = Counter(self.tokens[u] for u in nodes)
        return dict(
            expected=sum(self.p[u] for u in nodes),
            depth=max(self.depth[u] for u in nodes),
            repeats=len(nodes) - len(counts),
            pairs=sum(n * (n - 1) // 2 for n in counts.values()),
        )


def path_for(tokens, parents, predictions):
    """Greedy path and next-token predictions, including correction or bonus."""
    if not tokens or len(tokens) != len(predictions):
        raise ValueError("missing target predictions")
    edges = list(range(-1, len(tokens) - 1)) if parents is None else parents
    if len(edges) != len(tokens) or edges[0] != -1:
        raise ValueError("invalid root")
    children = {}
    for i, p in enumerate(edges[1:], 1):
        if not 0 <= p < i:
            raise ValueError("invalid ancestor")
        children.setdefault((p, tokens[i]), i)
    path = [0]
    while (child := children.get((path[-1], predictions[path[-1]]))) is not None:
        path.append(child)
    return path, [predictions[i] for i in path]
