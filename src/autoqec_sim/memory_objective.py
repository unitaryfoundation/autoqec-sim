# Copyright 2026 Unitary Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy
# of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Multi-round memory objective: score a stabilizer code by the logical
error rate of a syndrome-extraction memory experiment, not by its encoder.

The encoder single-fault objective of :mod:`autoqec_sim.circuit_noise`
cannot see a local-Clifford deformation of a code (a Hadamard at the end of
the encoder only relabels weight-1 faults, all detected), so it cannot
express bias tailoring (``experiments/noise_aware/REPORT.md``, verdict items 2
to 4 and 6). This module builds, for a code given by its stabilizer
generators and logicals, an ``R``-round syndrome-extraction circuit with
one ancilla per generator, applies a ``autoqec_sim.noise.Profile`` with its
timing model, derives stim's detector error model, and estimates the
logical error rate per round with one of four fidelity tiers:

``proxy``
    closed form from the DEM: the failure probability of the
    maximum-likelihood decoder restricted to fault sets of weight at most
    two (:func:`pfail_low_weight`, ``O(M^2)`` in the number ``M`` of DEM
    mechanisms, exact to ``O(p^3)``), plus the exact circuit-level
    distance ``d_circ`` up to weight 4 and the mass of its minimum-weight
    undetectable logical fault sets (:func:`exact_dcirc`, ported from
    ``ion-search/lib.py``). When no undetectable logical fault set of
    weight at most 4 exists (a circuit distance of 5 or 6) the weight-2
    form is zero and the proxy escalates to weight 3:
    :func:`undetectable_logicals` lists every weight-5 and weight-6
    undetectable logical fault set by a canonical cluster search over the
    detector hypergraph, and their 3-subsets are the only weight-3 fault
    sets the decoder can get wrong. No sampling, no decoder dependency.
``sampled``
    small-shot Monte Carlo from the DEM with an exact maximum-likelihood
    decoder when ``detectors + observables <= exact_ml_bits`` (dynamic
    program over the joint syndrome distribution, ``2^(D+O)`` table; the
    decoder's failure probability is then exact and no shots are needed),
    otherwise a lookup decoder built from the same weight-``<= 2`` fault
    sets with a one-mechanism completion for unseen syndromes.
``bposd``
    full sampling with the board's pinned BP+OSD decoder (``ldpc``,
    optional dependency, validation only).
``tesseract``
    full sampling with Tesseract (``tesseract-decoder``, optional
    dependency), a most-likely-error search decoder that takes the DEM as
    it is, without decomposition; distinct syndromes are decoded once.

:func:`undetectable_sets` lists the minimum-weight undetectable logical
fault sets of a DEM by probability (pair tables up to weight 3, the
cluster search beyond), for the fault report of
:func:`autoqec_sim.evaluate_code`.

Circuits (:func:`build_memory_circuit`). Every generator ``g_j`` gets an
ancilla prepared in ``|+>``, controlled-``P`` gates (``CX``, ``CY``,
``CZ``) onto its support in a fixed order, then ``H`` and a ``Z``-basis
measurement. By default every generator runs in one interleaved block with
one measurement per round: the gate orders are chosen jointly among the
hook-safe ones (:func:`hook_orders`) and each generator's gates take layers
inside a round as short as the longest generator allows, such that no
qubit sees two gates in one layer and, for every pair of generators that
share qubits with different Pauli letters, an even number of those qubits
sees one generator first (otherwise an ancilla would measure its generator
times ``Z`` of another ancilla, a random outcome). The standard four-layer
surface-code cycle is one such schedule. When no schedule exists within
the search cap (the Steane code), the generators fall back to batches of
mutually interleavable ones, one block after another with their own
measurements (``extraction="batched"`` forces this). A
:class:`~autoqec_sim.code.SubsystemCode` is measured through its gauge
generators, in batches, and each stabilizer's detector compares the parity
of the gauge outcomes whose product it is. Preparation and
final readout are noiseless ``MPP`` measurements of every generator and of
the logical operators of the chosen basis (``Z`` or ``X`` memory);
detectors compare consecutive measurements of each generator, and the
observables compare the initial and final logical readout. With
``flags="one"`` each generator of weight at least three gets a flag qubit
(``|0>``, two ``CX`` from the ancilla around the middle of the support,
measured and declared a detector) in the Chao-Reichardt pattern; flags
need all-to-all connectivity here.

Connectivity (:class:`Layout`). ``all_to_all_layout`` (the ion chain)
places ancilla ``j`` on qubit ``n + j``. ``square_layout(rows, cols)``
puts the data qubits on the lattice and ancilla sites at every plaquette
center including the boundary ring, with edges only between a site and
its corner data qubits (the rotated-surface-code hardware layout);
generators are assigned to sites by a greedy minimum of the path lengths
to their support, and a controlled gate to a non-adjacent qubit is routed
along a shortest path with the nearest-neighbour CNOT ladder of the
noise-aware experiment (intermediate qubits restored), so non-local
generators pay in gates and depth. A generator that needs routing runs in
a batch of its own. The profile's connectivity graph is replaced by the
layout's graph, so the noise module's placement check applies to the
routed circuit.

Reward (:class:`MemoryReward`). The environment reward of the noise-aware
experiment with the memory term in place of the encoder term:
``min(d, d*)/d* - 1 - q_1`` on every state and, on states at the target
distance with no weight-1 stabilizer, ``weight * log10(p_ref / p_round)``
clipped to ``+-clip`` decades, where ``p_round`` is the per-round logical
error estimate of the chosen tier summed over the memory bases. Such a
state ends the episode (the reward exposes ``success_fn``, which
:class:`autoqec_sim.env.CodeDiscoveryEnv` picks up). Results are cached
by the reduced row echelon form of the stabilizer block, so a code is
evaluated once per run. The memory term depends only on the code, not on
the encoding circuit that produced it.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import stim

from autoqec_sim import noise as nm
from autoqec_sim.noise import Profile

from .code import EXACT_MAX_N, StabilizerCode, SubsystemCode
from .graphs import Graph
from .reward import batched_distance, low_weight_stabilizer_penalty
from .symplectic import rref

__all__ = [
    "BASES",
    "TIERS",
    "Layout",
    "MemoryCircuit",
    "MemoryObjective",
    "MemoryResult",
    "MemoryReward",
    "all_to_all_layout",
    "build_memory_circuit",
    "code_distance",
    "code_key",
    "dem_signature",
    "exact_dcirc",
    "exact_ml_failure",
    "hook_orders",
    "interleavable",
    "interleaved_slots",
    "make_memory_reward",
    "memory_dem",
    "per_round",
    "pfail_low_weight",
    "sample_failures",
    "square_layout",
    "undetectable_logicals",
    "undetectable_sets",
]

BASES = ("Z", "X")
TIERS = ("proxy", "sampled", "bposd", "tesseract")
_LETTER = {(1, 0): "X", (1, 1): "Y", (0, 1): "Z"}
_CONTROLLED = {"X": "CX", "Y": "CY", "Z": "CZ"}
# basis change so that a controlled-P becomes a routed controlled-X:
# P = U X U^dagger, time order U^dagger, CX, U
_BASIS_PRE = {"X": (), "Y": ("S_DAG",), "Z": ("H",)}
_BASIS_POST = {"X": (), "Y": ("S",), "Z": ("H",)}


# --------------------------------------------------------------------------
# layouts
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Layout:
    """Physical register: data qubits ``0..n-1``, ancilla sites ``sites``
    (physical indices; flag qubits, when any, take the spare sites), and a
    connectivity graph over every physical qubit (``None`` for
    all-to-all)."""

    n: int
    sites: tuple
    graph: Graph | None
    name: str = ""

    @property
    def num_qubits(self) -> int:
        return max((self.n, *[s + 1 for s in self.sites]))

    def adjacent(self, a: int, b: int) -> bool:
        return True if self.graph is None else self.graph.has_edge(a, b)

    def shortest_path(self, a: int, b: int) -> list[int]:
        if self.graph is None or self.adjacent(a, b):
            return [a, b]
        adj = {q: set() for q in range(self.graph.n)}
        for u, v in self.graph.edges:
            adj[u].add(v)
            adj[v].add(u)
        prev = {a: None}
        frontier = [a]
        while frontier and b not in prev:
            nxt = []
            for u in frontier:
                for v in sorted(adj[u]):
                    if v not in prev:
                        prev[v] = u
                        nxt.append(v)
            frontier = nxt
        if b not in prev:
            raise ValueError(f"no path from {a} to {b} in layout {self.name!r}")
        path = [b]
        while path[-1] != a:
            path.append(prev[path[-1]])
        return path[::-1]

    def distances_from(self, a: int) -> dict[int, int]:
        """BFS distance from ``a`` to every node (all-to-all: 1 everywhere)."""
        if self.graph is None:
            return {q: (0 if q == a else 1) for q in range(self.num_qubits)}
        adj = {q: set() for q in range(self.graph.n)}
        for u, v in self.graph.edges:
            adj[u].add(v)
            adj[v].add(u)
        dist = {a: 0}
        frontier = [a]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            frontier = nxt
        return dist


def all_to_all_layout(n: int, m: int, flags: int = 0) -> Layout:
    """Ion-chain layout: data ``0..n-1``, ancillas ``n..n+m-1``, flag
    qubits after them, every pair connected."""
    return Layout(n, tuple(range(n, n + m + flags)), None, name=f"all_to_all:{n}+{m + flags}")


def square_layout(rows: int, cols: int) -> Layout:
    """Data qubits row-major on a ``rows x cols`` lattice, one ancilla site
    per plaquette center ``(i - 1/2, j - 1/2)`` for ``i in 0..rows``,
    ``j in 0..cols`` (the boundary ring included), each adjacent to its
    corner data qubits and to nothing else."""
    n = rows * cols
    sites = []
    edges = []
    s = n
    for i in range(rows + 1):
        for j in range(cols + 1):
            for di, dj in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
                r, c = i + di, j + dj
                if 0 <= r < rows and 0 <= c < cols:
                    edges.append((r * cols + c, s))
            sites.append(s)
            s += 1
    graph = Graph(s, tuple(sorted({(min(a, b), max(a, b)) for a, b in edges})), name=f"square_sites:{rows}x{cols}")
    return Layout(n, tuple(sites), graph, name=graph.name)


def layout_for(code_n: int, m: int, connectivity, flags: int = 0) -> Layout:
    """``connectivity`` is ``"all_to_all"``, ``"square:RxC"``, or a
    :class:`Layout`."""
    if isinstance(connectivity, Layout):
        return connectivity
    if connectivity == "all_to_all":
        return all_to_all_layout(code_n, m, flags)
    if isinstance(connectivity, str) and connectivity.startswith("square:"):
        r, c = (int(v) for v in connectivity.split(":")[1].split("x"))
        if r * c != code_n:
            raise ValueError(f"square:{r}x{c} has {r * c} data qubits, the code has {code_n}")
        if flags:
            raise ValueError("flag qubits need all-to-all connectivity in this layout")
        return square_layout(r, c)
    raise ValueError(f"unknown connectivity {connectivity!r}")


def _long_range_cnot(path: list[int]) -> list[tuple]:
    """CNOT from ``path[0]`` to ``path[-1]`` with nearest-neighbour CNOTs
    along the path: the four-gate identity through the middle qubit,
    applied recursively, or a SWAP chain (three CNOTs per SWAP) when that
    is shorter; the intermediate qubits are restored. (The construction of
    the noise-aware experiment's baseline router.)"""
    steps = len(path) - 1
    if steps == 1:
        return [("CX", path[0], path[1])]

    def recursive(p):
        if len(p) == 2:
            return [("CX", p[0], p[1])]
        m = len(p) // 2
        left, right = p[: m + 1], p[m:]
        return recursive(right) + recursive(left) + recursive(right) + recursive(left)

    def swap(u, v):
        return [("CX", u, v), ("CX", v, u), ("CX", u, v)]

    chain = []
    for i in range(steps - 1):
        chain += swap(path[i], path[i + 1])
    chain += [("CX", path[steps - 1], path[steps])]
    for i in range(steps - 2, -1, -1):
        chain += swap(path[i], path[i + 1])
    rec = recursive(path)
    return rec if len(rec) <= len(chain) else chain


# --------------------------------------------------------------------------
# generators
# --------------------------------------------------------------------------
def _support(row: np.ndarray, n: int, order: str, rng) -> list[tuple[int, str]]:
    """``[(qubit, letter), ...]`` of one symplectic row in the gate order."""
    sup = [(q, _LETTER[(int(row[q]), int(row[n + q]))]) for q in range(n) if row[q] or row[n + q]]
    if order == "random":
        rng.shuffle(sup)
    return sup


class _CompletionCost:
    """``cost(E)``: the fewest extra single-qubit Paulis that complete the
    Pauli ``E`` to an undetected nontrivial logical of the code (0 when
    ``E`` itself is one), computed exactly up to ``max_cost`` with the
    Knill-Laflamme kernel and cached per Pauli."""

    def __init__(self, code: StabilizerCode, max_cost: int):
        from .errors import paulis_of_weight
        from .reward import undetected_mask

        self.tab = code.to_tableau()
        self.k = code.k
        self.n = code.n
        self.max_cost = int(max_cost)
        self._mask = undetected_mask
        self._extra = [paulis_of_weight(code.n, w) for w in range(1, self.max_cost + 1)]
        self.cache: dict[bytes, int] = {}

    def __call__(self, e: np.ndarray) -> int:
        key = e.tobytes()
        c = self.cache.get(key)
        if c is None:
            c = self.max_cost + 1
            if self._mask(self.tab, self.k, e[None])[0, 0]:
                c = 0
            else:
                for w, extra in enumerate(self._extra, start=1):
                    if self._mask(self.tab, self.k, extra ^ e[None]).any():
                        c = w
                        break
            self.cache[key] = c
        return c


def _order_value(order, cost: _CompletionCost, target: int, vec) -> int:
    """The minimum criterion value of one gate order (see :func:`_hook_order`),
    stopping early once it falls below ``target``."""
    w = len(order)
    val = 10**6
    for t in range(1, w):
        val = min(val, 1 + cost(vec(order[t:])))
        if val < target:
            return val
    for i in range(1, w):
        for j in range(i + 1, w):
            val = min(val, 2 + cost(vec(order[i:j])))
            if val < target:
                return val
    return val


def _acceptable_orders(sup: list[tuple[int, str]], n: int, cost: _CompletionCost, target: int, rng, max_perms: int = 300, limit: int = 48) -> list[list[tuple[int, str]]]:
    """The hook-safe gate orders of one generator, up to ``limit`` of them
    with the first acceptable one first; when no order is acceptable, up to
    ``limit`` orders by decreasing minimum criterion value, the best first
    (the schedule search then chooses among them freely). Permutations are
    enumerated for weight ``<= 6`` and sampled otherwise."""
    w = len(sup)
    if w <= 2:
        return [list(sup)]

    def vec(items):
        v = np.zeros(2 * n, dtype=np.uint8)
        for q, p in items:
            if p in ("X", "Y"):
                v[q] ^= 1
            if p in ("Z", "Y"):
                v[n + q] ^= 1
        return v

    if w <= 6:
        candidates = itertools.permutations(sup)
    else:
        candidates = (tuple(sup[i] for i in rng.permutation(w)) for _ in range(max_perms))
    good: list[list[tuple[int, str]]] = []
    rest: list[tuple[int, int, list[tuple[int, str]]]] = []
    for i, order in enumerate(candidates):
        val = _order_value(order, cost, target, vec)
        if val >= target:
            good.append(list(order))
            if len(good) >= limit:
                break
        else:
            rest.append((-val, i, list(order)))
    if good:
        return good
    rest.sort()
    return [o for _, _, o in rest[:limit]]


def _hook_order(sup: list[tuple[int, str]], n: int, cost: _CompletionCost, target: int, rng, max_perms: int = 300) -> list[tuple[int, str]]:
    """The gate order of one generator whose ancilla hook errors are
    harmless at ``target``: for every proper suffix ``S`` of the order (the
    data error of an ancilla fault after that gate) ``1 + cost(S) >=
    target``, and for every contiguous segment ``S`` between two gates
    (two ancilla faults) ``2 + cost(S) >= target`` (the criterion of the
    ion-search schedule search). Permutations are enumerated for weight
    ``<= 6`` and sampled otherwise; the first acceptable order wins, else
    the one with the largest minimum criterion value."""
    return _acceptable_orders(sup, n, cost, target, rng, max_perms, limit=1)[0]


def _gate_layers(w: int, flagged: bool) -> list[int]:
    """Relative layer of each data gate of a generator whose gates run in
    consecutive layers from 0: with a flag, the flag CX after the first
    gate and the one before the last take layers of their own."""
    if not flagged or w < 3:
        return list(range(w))
    return [i + (1 if i >= 1 else 0) + (1 if i >= w - 1 else 0) for i in range(w)]


def _slot_options(w: int, window: int, flagged: bool) -> list[tuple[int, ...]]:
    """The layer tuples a generator's data gates may take inside a round of
    ``window`` layers: any increasing pair for an unflagged weight-2
    generator (the boundary checks of a surface code sit on non-adjacent
    layers), else the consecutive pattern of :func:`_gate_layers` at every
    shift that fits."""
    if w == 2 and not flagged:
        return [(a, b) for a in range(window) for b in range(a + 1, window)]
    pattern = _gate_layers(w, flagged)
    span = pattern[-1] + 1
    return [tuple(s + x for x in pattern) for s in range(window - span + 1)]


def _time_map(order: list[tuple[int, str]], layers) -> dict[int, tuple[str, int]]:
    """``qubit -> (letter, layer)`` of one generator's data gates."""
    return {q: (p, layers[t]) for t, (q, p) in enumerate(order)}


def _pair_ok(ta: dict[int, tuple[str, int]], tb: dict[int, tuple[str, int]]) -> bool:
    """Two generators can run in the same interleaved block when no shared
    qubit is hit in the same layer and, over the shared qubits where their
    letters differ, an even number sees the first generator's gate first.
    An odd number would leave the first ancilla's measured operator
    multiplied by ``Z`` of the second ancilla, which starts in ``|+>``, and
    the outcome would be random instead of the generator's eigenvalue."""
    first = 0
    for q, (pa, la) in ta.items():
        if q in tb:
            pb, lb = tb[q]
            if la == lb:
                return False
            if pa != pb and la < lb:
                first += 1
    return first % 2 == 0


def _search_block(candidates: list[list[tuple[list[tuple[int, str]], tuple[int, ...]]]], node_cap: int):
    """Backtracking over the generators (most neighbors and largest weight
    first) for one ``(order, layers)`` candidate each such that every pair
    passes :func:`_pair_ok`; at most ``node_cap`` placements are tried.
    Returns the chosen candidate index per generator, or ``None``."""
    m = len(candidates)
    qubits = [{q for q, _ in c[0][0]} for c in candidates]
    neigh = [[j for j in range(m) if j != i and qubits[i] & qubits[j]] for i in range(m)]
    order = sorted(range(m), key=lambda i: (-len(neigh[i]), -len(qubits[i]), i))
    maps = [[_time_map(o, layers) for o, layers in c] for c in candidates]
    assign: list[int | None] = [None] * m
    nodes = 0

    def rec(k: int) -> bool:
        nonlocal nodes
        if k == m:
            return True
        i = order[k]
        for c, tm in enumerate(maps[i]):
            nodes += 1
            if nodes > node_cap:
                return False
            if all(assign[j] is None or _pair_ok(tm, maps[j][assign[j]]) for j in neigh[i]):
                assign[i] = c
                if rec(k + 1):
                    return True
                assign[i] = None
                if nodes > node_cap:
                    return False
        return False

    return assign if rec(0) else None


def _windows(supports, flags: str, slack: int = 2):
    spans = [_gate_layers(len(s), flags == "one" and len(s) >= 3)[-1] + 1 for s in supports]
    base = max(spans) if spans else 0
    return range(base, base + slack + 1)


def interleaved_slots(supports: list[list[tuple[int, str]]], flags: str = "none", skip=(), node_cap: int = 20_000) -> list[tuple[int, ...]] | None:
    """The layer of every data gate of every generator in one interleaved
    block, for fixed gate orders ``supports``: the round is as short as the
    longest generator allows (plus up to two layers of slack), each
    generator takes one of its :func:`_slot_options`, and every pair passes
    :func:`_pair_ok`. ``None`` when no assignment exists within the search
    cap. Generators in ``skip`` (routed ones) get an empty tuple."""
    active = [j for j in range(len(supports)) if j not in skip]
    if not active:
        return None
    for window in _windows([supports[j] for j in active], flags):
        cands = [[(supports[j], layers) for layers in _slot_options(len(supports[j]), window, flags == "one" and len(supports[j]) >= 3)] for j in active]
        assign = _search_block(cands, node_cap)
        if assign is not None:
            out: list[tuple[int, ...]] = [()] * len(supports)
            for j, c in zip(active, assign, strict=True):
                out[j] = cands[active.index(j)][c][1]
            return out
    return None


def interleavable(supports: list[list[tuple[int, str]]], flags: str = "none", skip=()) -> bool:
    """Whether the gate orders ``supports`` can run as one interleaved block
    (:func:`interleaved_slots` finds a layer assignment)."""
    return interleaved_slots(supports, flags, skip) is not None


def _interleave(domains: list[list[list[tuple[int, str]]]], flags: str, node_cap: int = 20_000) -> list[list[tuple[int, str]]] | None:
    """One hook-safe order per generator, chosen from ``domains`` together
    with a layer assignment, such that the generators run as one
    interleaved block; ``None`` when none is found within the cap."""
    for window in _windows([d[0] for d in domains], flags):
        cands = [[(o, layers) for o in d for layers in _slot_options(len(o), window, flags == "one" and len(o) >= 3)] for d in domains]
        assign = _search_block(cands, node_cap)
        if assign is not None:
            return [cands[i][c][0] for i, c in enumerate(assign)]
    return None


def code_distance(code: StabilizerCode | SubsystemCode) -> int:
    """The code's exact distance up to ``EXACT_MAX_N`` qubits, else the
    randomized upper bound of :meth:`StabilizerCode.distance_upper_bound`;
    a subsystem code answers with its gauge-fixed stabilizer code."""
    base = code.fixed if isinstance(code, SubsystemCode) else code
    if base.n <= EXACT_MAX_N:
        return base.distance_exact()
    return int(base.distance_upper_bound()[0])


def hook_orders(code: StabilizerCode | SubsystemCode, target: int | None = None, seed: int = 0, interleave: bool = True, flags: str = "none") -> list[list[tuple[int, str]]]:
    """Hook-aware gate orders of every measured generator (:func:`_hook_order`);
    ``target`` defaults to :func:`code_distance`. With ``interleave`` the
    orders are chosen jointly, among the hook-safe ones, so that every
    generator can run in one interleaved block with one measurement per
    round (:func:`interleavable`); when no such choice exists within the
    search cap, each generator gets its first hook-safe order and the
    circuit falls back to batches. ``flags`` is the flag variant the circuit
    will use, which shifts the gate layers of the flagged generators. A
    subsystem code's measured generators are its gauge generators, ordered
    against its gauge-fixed stabilizer code and never interleaved."""
    if isinstance(code, SubsystemCode):
        gens, base, interleave = code.gauge, code.fixed, False
    else:
        gens, base = code.stabilizers, code
    n = base.n
    if target is None:
        target = code_distance(base)
    # the criteria of _hook_order compare 1 + cost and 2 + cost with the
    # target, so costs of target - 1 and above need not be told apart
    cost = _CompletionCost(base, max(1, target - 2))
    rng = np.random.default_rng(seed)
    supports = [_support(gens[j], n, "sorted", rng) for j in range(gens.shape[0])]
    if not interleave:
        return [_hook_order(sup, n, cost, target, rng) for sup in supports]
    domains = [_acceptable_orders(sup, n, cost, target, rng) for sup in supports]
    chosen = _interleave(domains, flags)
    return chosen if chosen is not None else [d[0] for d in domains]


def _conflict(sa: dict, sb: dict) -> bool:
    """Two generators conflict when they share a qubit with different letters."""
    return any(sb.get(q, p) != p for q, p in sa.items())


def _batches(supports: list[list[tuple[int, str]]], routed: set) -> list[list[int]]:
    """Greedy coloring of the conflict graph into batches of mutually
    interleavable generators; routed generators get a batch of their own.
    Generators are taken in order, so the CSS X block comes before the Z
    block when the generators are listed that way."""
    dicts = [dict(s) for s in supports]
    batches: list[list[int]] = []
    for j in range(len(supports)):
        if j in routed:
            batches.append([j])
            continue
        for b in batches:
            if b[0] in routed:
                continue
            if all(not _conflict(dicts[j], dicts[i]) for i in b):
                b.append(j)
                break
        else:
            batches.append([j])
    return batches


def _assign_sites(layout: Layout, supports: list[list[tuple[int, str]]]) -> list[int]:
    """One ancilla site per generator. All-to-all: site ``j``. Graph:
    greedy by decreasing weight, each generator takes the free site with
    the smallest summed distance to its support (then smallest maximum
    distance, then index)."""
    m = len(supports)
    if layout.graph is None:
        if m > len(layout.sites):
            raise ValueError("layout has fewer ancilla sites than generators")
        return list(layout.sites[:m])
    if m > len(layout.sites):
        raise ValueError(f"layout {layout.name!r} has {len(layout.sites)} sites for {m} generators")
    dist = {s: layout.distances_from(s) for s in layout.sites}
    free = list(layout.sites)
    site = [-1] * m
    for j in sorted(range(m), key=lambda j: (-len(supports[j]), j)):
        qs = [q for q, _ in supports[j]]
        best = min(free, key=lambda s: (sum(dist[s].get(q, 10**6) for q in qs), max(dist[s].get(q, 10**6) for q in qs), s))
        site[j] = best
        free.remove(best)
    return site


# --------------------------------------------------------------------------
# circuit
# --------------------------------------------------------------------------
@dataclass
class MemoryCircuit:
    """The noiseless memory experiment of one code and basis.

    ``body`` is the noisy part (``R`` rounds of syndrome extraction) as a
    TICK-layered skeleton on ``num_qubits`` physical qubits, without
    detectors; ``prefix`` and ``suffix`` are the noiseless ``MPP``
    preparation and readout. :meth:`assemble` joins a (noisy) body with
    them and appends the detectors and observables.
    """

    n: int
    k: int
    rounds: int
    basis: str
    body: stim.Circuit
    prefix: stim.Circuit
    suffix: stim.Circuit
    num_qubits: int
    ancilla: list[int]
    flag: list[int]
    batches: list[list[int]]
    supports: list[list[tuple[int, str]]]
    routed_gates: int
    two_qubit_gates: int
    layers: int
    # body measurement index of (round, generator) and of (round, flag j)
    meas_index: dict = field(default_factory=dict)
    flag_index: dict = field(default_factory=dict)
    layout_name: str = ""
    extraction: str = "batched"
    # per stabilizer, the measured generators whose outcome parity is its
    # eigenvalue (the generator itself for a stabilizer code; the gauge
    # factors for a subsystem code)
    factors: list[list[int]] | None = None

    @property
    def num_generators(self) -> int:
        return len(self.supports)

    def circuit(self) -> stim.Circuit:
        """The noiseless full circuit."""
        return self.assemble(self.body)

    def assemble(self, body: stim.Circuit) -> stim.Circuit:
        m, k = self.num_generators, self.k
        factors = self.factors if self.factors is not None else [[j] for j in range(m)]
        s = len(factors)
        n_pre = self.prefix.num_measurements
        n_body = body.num_measurements
        if n_body != self.body.num_measurements:
            raise ValueError("the noisy body has extra measurement records (heralded channels are not supported here)")
        total = n_pre + n_body + self.suffix.num_measurements
        c = stim.Circuit()
        c += self.prefix
        c += body
        c += self.suffix

        def rec(i):
            return stim.target_rec(i - total)

        def parity(r, i):
            return [rec(n_pre + self.meas_index[(r, j)]) for j in factors[i]]

        for r in range(self.rounds):
            for i in range(s):
                prev = [rec(i)] if r == 0 else parity(r - 1, i)
                c.append("DETECTOR", [*parity(r, i), *prev], [i, r])
            for j in range(m):
                if (r, j) in self.flag_index:
                    c.append("DETECTOR", [rec(n_pre + self.flag_index[(r, j)])], [j, r, 1])
        for i in range(s):
            c.append("DETECTOR", [rec(n_pre + n_body + i), *parity(self.rounds - 1, i)], [i, self.rounds])
        for i in range(k):
            c.append("OBSERVABLE_INCLUDE", [rec(s + i), rec(n_pre + n_body + s + i)], i)
        return c


def _mpp_targets(row: np.ndarray, n: int, invert: bool = False):
    """``MPP`` targets of a symplectic row; ``invert`` flips the recorded
    result (the product measured is minus the Pauli)."""
    targets = []
    for q in range(n):
        x, z = int(row[q]), int(row[n + q])
        if not (x or z):
            continue
        if targets:
            targets.append(stim.target_combiner())
        maker = {(1, 0): stim.target_x, (1, 1): stim.target_y, (0, 1): stim.target_z}[(x, z)]
        targets.append(maker(q, invert=invert and not targets))
    return targets


def build_memory_circuit(
    code: StabilizerCode | SubsystemCode,
    rounds: int,
    basis: str = "Z",
    connectivity="all_to_all",
    flags: str = "none",
    order: str = "hook",
    seed: int = 0,
    hook_target: int | None = None,
    orders: list | None = None,
    extraction: str = "auto",
) -> MemoryCircuit:
    """The memory circuit of ``code`` (see the module docstring).

    Parameters
    ----------
    code
        Stabilizer code, or a :class:`SubsystemCode`, whose gauge generators
        are measured (one ancilla each, in batches of mutually interleavable
        generators, never one interleaved block) and whose stabilizers are
        read as parities of the gauge outcomes.
    rounds
        Noisy rounds, at least 1.
    basis
        ``"Z"`` or ``"X"``: the logical operators read out.
    connectivity
        ``"all_to_all"``, ``"square:RxC"``, or a :class:`Layout`.
    flags
        ``"none"`` or ``"one"``.
    order
        ``"hook"`` (hook-aware order per generator, :func:`hook_orders`, at
        ``hook_target``, default the code's exact distance), ``"sorted"``
        (support by qubit index), or ``"random"`` (per generator, from
        ``seed``).
    seed
        Seed of the random orders.
    hook_target
        Target distance of the hook-aware order.
    orders
        Overrides the per-generator orders (``[(qubit, letter), ...]`` per
        generator, as :func:`hook_orders` returns them).
    extraction
        ``"auto"``: every unrouted generator runs in one interleaved block
        with one measurement per round when the orders allow it
        (:func:`interleavable`), else the generators run in batches of
        mutually interleavable ones, one block after another, each with its
        own measurement; ``"interleaved"`` requires the block (``ValueError``
        otherwise); ``"batched"`` always batches.

    Returns
    -------
    MemoryCircuit
    """
    if basis not in BASES:
        raise ValueError("basis must be Z or X")
    if flags not in ("none", "one"):
        raise ValueError("flags must be none or one")
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    if order not in ("hook", "sorted", "random"):
        raise ValueError("order must be hook, sorted, or random")
    if extraction not in ("auto", "interleaved", "batched"):
        raise ValueError("extraction must be auto, interleaved, or batched")
    subsystem = isinstance(code, SubsystemCode)
    if subsystem and extraction == "interleaved":
        raise ValueError("a subsystem code's gauge generators run in batches, not one interleaved block")
    if subsystem:
        extraction = "batched"
    gens = code.gauge if subsystem else code.stabilizers
    n, k = code.n, code.k
    m = gens.shape[0]
    rng = np.random.default_rng(seed)
    if orders is not None:
        supports = [list(o) for o in orders]
    elif order == "hook":
        supports = hook_orders(code, hook_target, seed, interleave=extraction != "batched", flags=flags)
    else:
        supports = [_support(gens[j], n, order, rng) for j in range(m)]
    flagged = [j for j in range(m) if flags == "one" and len(supports[j]) >= 3]
    layout = layout_for(n, m, connectivity, flags=len(flagged))
    ancilla = _assign_sites(layout, supports)
    flag_q = {}
    if flagged:
        spare = [s for s in layout.sites if s not in ancilla]
        if len(spare) < len(flagged):
            raise ValueError("not enough spare qubits for the flag variant")
        flag_q = dict(zip(flagged, spare))

    # per generator: the list of atoms (gate, qubits) in time order, and
    # whether any controlled gate had to be routed
    atoms: list[list[tuple]] = []
    routed = set()
    routed_gates = 0
    for j in range(m):
        a = ancilla[j]
        seq: list[tuple] = []
        w = len(supports[j])
        for t, (q, p) in enumerate(supports[j]):
            if layout.adjacent(a, q):
                seq.append((_CONTROLLED[p], a, q))
            else:
                path = layout.shortest_path(a, q)
                routed.add(j)
                seq += [(g, q) for g in _BASIS_PRE[p]]
                ladder = _long_range_cnot(path)
                routed_gates += len(ladder) - 1
                seq += ladder
                seq += [(g, q) for g in _BASIS_POST[p]]
            if j in flag_q and t in (0, w - 2):
                seq.append(("CX", a, flag_q[j]))
        atoms.append(seq)
    local = [j for j in range(m) if j not in routed]
    slots = interleaved_slots(supports, flags, skip=routed) if extraction != "batched" and local else None
    interleaved = slots is not None
    if extraction == "interleaved" and not interleaved:
        raise ValueError("these gate orders cannot run as one interleaved block; use extraction='auto' or 'batched'")
    batches = [local] + [[j] for j in sorted(routed)] if interleaved else _batches(supports, routed)

    lines: list[str] = [f"QUBIT_COORDS({q}) {q}" for q in range(layout.num_qubits)]
    meas_index: dict = {}
    flag_index: dict = {}
    n_meas = 0
    layers = 0
    two_q = 0

    def emit(layer_lines):
        nonlocal layers
        if layers:
            lines.append("TICK")
        lines.extend(layer_lines)
        layers += 1

    for r in range(rounds):
        for b, batch in enumerate(batches):
            anc = [ancilla[j] for j in batch]
            fl = [flag_q[j] for j in batch if j in flag_q]
            emit(["R " + " ".join(map(str, anc + fl))])
            emit(["H " + " ".join(map(str, anc))])
            packed: list[list[str]] = []
            if interleaved and b == 0:
                # every generator's data gates take the layers of its slot (the
                # slots collide nowhere and leave each ancilla measuring its own
                # generator); a flag CX sits right after the first gate and
                # right before the last
                for j in batch:
                    data_layers = list(slots[j])
                    flag_layers = [data_layers[0] + 1, data_layers[-1] - 1]
                    t = 0
                    for atom in atoms[j]:
                        if atom[0] == "CX" and j in flag_q and atom[2] == flag_q[j]:
                            layer = flag_layers.pop(0)
                        else:
                            layer = data_layers[t]
                            t += 1
                        while len(packed) <= layer:
                            packed.append([])
                        packed[layer].append(atom[0] + " " + " ".join(map(str, atom[1:])))
                        if len(atom) == 3:
                            two_q += 1
            else:
                # ASAP packing of the batch's atoms with one gate per qubit per layer
                ready: dict[int, int] = {}
                for j in batch:
                    for atom in atoms[j]:
                        qs = atom[1:]
                        layer = max((ready.get(q, 0) for q in qs), default=0)
                        while len(packed) <= layer:
                            packed.append([])
                        packed[layer].append(atom[0] + " " + " ".join(map(str, qs)))
                        for q in qs:
                            ready[q] = layer + 1
                        if len(qs) == 2:
                            two_q += 1
            for layer in packed:
                emit(layer)
            emit(["H " + " ".join(map(str, anc))])
            emit(["M " + " ".join(map(str, anc + fl))])
            for j in batch:
                meas_index[(r, j)] = n_meas
                n_meas += 1
            for j in batch:
                if j in flag_q:
                    flag_index[(r, j)] = n_meas
                    n_meas += 1
    body = stim.Circuit("\n".join(lines))

    logicals = code.logical_z if basis == "Z" else code.logical_x
    factors, signs = (code.stabilizer_factors() if subsystem else (None, [1] * code.stabilizers.shape[0]))
    prefix = stim.Circuit()
    suffix = stim.Circuit()
    for row, sign in zip(code.stabilizers, signs, strict=True):
        # the reference measures the stabilizer with the sign of its gauge product
        prefix.append("MPP", _mpp_targets(row, n, invert=sign < 0))
        suffix.append("MPP", _mpp_targets(row, n, invert=sign < 0))
    for row in logicals:
        prefix.append("MPP", _mpp_targets(row, n))
        suffix.append("MPP", _mpp_targets(row, n))
    return MemoryCircuit(
        n=n, k=k, rounds=rounds, basis=basis, body=body, prefix=prefix, suffix=suffix,
        num_qubits=layout.num_qubits, ancilla=ancilla, flag=[flag_q.get(j, -1) for j in range(m)],
        batches=batches, supports=supports, routed_gates=routed_gates, two_qubit_gates=two_q,
        layers=layers, meas_index=meas_index, flag_index=flag_index, layout_name=layout.name,
        extraction="interleaved" if interleaved else "batched", factors=factors,
    )


# --------------------------------------------------------------------------
# noise and DEM
# --------------------------------------------------------------------------
def _profile_for(profile: Profile, layout_graph: Graph | None) -> Profile:
    return profile.with_graph(None if layout_graph is None else layout_graph.to_topology())


def noisy_memory_circuit(mc: MemoryCircuit, profile: Profile, scale: float = 1.0, layout: Layout | None = None) -> stim.Circuit:
    """The full noisy circuit: ``profile`` at ``scale`` on the body (its
    graph replaced by the layout's), noiseless preparation and readout."""
    graph = None
    if layout is not None:
        graph = layout.graph
    elif mc.layout_name.startswith("square_sites"):
        r, c = (int(v) for v in mc.layout_name.split(":")[1].split("x"))
        graph = square_layout(r, c).graph
    prof = _profile_for(profile, graph)
    kw = {}
    if prof.params.idle.scope == "data":
        kw["n_data"] = mc.n
    noisy = nm.apply(mc.body, prof, scale, **kw)
    return mc.assemble(noisy)


def memory_dem(mc: MemoryCircuit, profile: Profile, scale: float = 1.0, layout: Layout | None = None) -> stim.DetectorErrorModel:
    """Detector error model of the noisy memory circuit (loops flattened,
    no decomposition; stim's approximate conversion only when the profile
    emits channels the exact one refuses)."""
    return nm.dem(noisy_memory_circuit(mc, profile, scale, layout))


@dataclass
class Signature:
    """One DEM as arrays: ``det`` ``(M, W)`` uint64 detector bit words,
    ``obs`` ``(M,)`` uint64 observable mask, ``probs`` ``(M,)``,
    ``num_detectors``, ``num_observables``."""

    det: np.ndarray
    obs: np.ndarray
    probs: np.ndarray
    num_detectors: int
    num_observables: int

    def __len__(self):
        return self.probs.shape[0]

    @property
    def words(self) -> int:
        return self.det.shape[1]

    def matrices(self):
        """Dense ``(H, L)``: detectors x mechanisms and observables x
        mechanisms, ``uint8``."""
        m = len(self)
        h = np.zeros((self.num_detectors, m), dtype=np.uint8)
        lg = np.zeros((self.num_observables, m), dtype=np.uint8)
        for w in range(self.words):
            for b in range(min(64, self.num_detectors - 64 * w)):
                h[64 * w + b] = (self.det[:, w] >> np.uint64(b)) & np.uint64(1)
        for o in range(self.num_observables):
            lg[o] = (self.obs >> np.uint64(o)) & np.uint64(1)
        return h, lg


def dem_signature(dem: stim.DetectorErrorModel) -> Signature:
    d, o = dem.num_detectors, dem.num_observables
    if o > 64:
        raise ValueError("at most 64 observables")
    words = max(1, -(-d // 64))
    det, obs, probs = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dw = [0] * words
        om = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                v = int(t.val)
                dw[v // 64] ^= 1 << (v % 64)
            elif t.is_logical_observable_id():
                om ^= 1 << int(t.val)
        det.append(dw)
        obs.append(om)
        probs.append(inst.args_copy()[0])
    if not det:
        return Signature(np.zeros((0, words), dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0), d, o)
    return Signature(
        np.array(det, dtype=np.uint64), np.array(obs, dtype=np.uint64), np.array(probs, dtype=float), d, o
    )


# --------------------------------------------------------------------------
# closed-form proxy: low-weight ML failure and exact d_circ
# --------------------------------------------------------------------------
def _pairs(m: int):
    iu = np.triu_indices(m, 1)
    return iu[0].astype(np.int64), iu[1].astype(np.int64)


def _joint_ids(*word_arrays):
    """Integer ids for detector signatures given as ``(N_i, W)`` word
    arrays, consistent across the arrays (equal rows get equal ids)."""
    if not word_arrays:
        return []
    if word_arrays[0].shape[1] == 1:
        return [a[:, 0] for a in word_arrays]
    allw = np.concatenate(word_arrays, axis=0)
    # Rows are labelled by their rank in lexicographic order (a lexsort on
    # the word columns; ``np.unique(axis=0)`` argsorts a structured view and
    # is 20 to 50 times slower on the 2M pair rows of an n = 16 DEM). Callers
    # test ``id == 0`` for the zero syndrome, so the ids are shifted by one
    # when the all-zero row is absent.
    order = np.lexsort([allw[:, w] for w in range(allw.shape[1] - 1, -1, -1)])
    srt = allw[order]
    change = np.concatenate([[True], (srt[1:] != srt[:-1]).any(axis=1)])
    ranks = np.cumsum(change) - 1
    if srt.shape[0] and not (srt[0] == 0).all():
        ranks = ranks + 1
    inv = np.empty(allw.shape[0], dtype=np.int64)
    inv[order] = ranks
    out, start = [], 0
    for a in word_arrays:
        out.append(inv[start : start + a.shape[0]])
        start += a.shape[0]
    return out


def _ml_failure_from_sets(sid: np.ndarray, obs: np.ndarray, weight: np.ndarray) -> float:
    """Failure mass of the maximum-likelihood decision over fault sets
    grouped by syndrome id: for every syndrome the decoder returns the
    observable pattern with the largest summed weight and every set with
    another pattern fails (syndrome 0 decodes to no flip)."""
    if sid.shape[0] == 0:
        return 0.0
    order = np.lexsort((obs, sid))
    s, b, w = sid[order], obs[order], weight[order]
    sub = np.flatnonzero(np.concatenate([[True], (s[1:] != s[:-1]) | (b[1:] != b[:-1])]))
    sub_mass = np.add.reduceat(w, sub)
    sub_s = s[sub]
    sub_b = b[sub]
    grp = np.flatnonzero(np.concatenate([[True], sub_s[1:] != sub_s[:-1]]))
    total = np.add.reduceat(sub_mass, grp)
    best = np.maximum.reduceat(sub_mass, grp)
    fail = total - best
    zero = sub_s[grp] == 0
    if zero.any():
        g = int(np.flatnonzero(zero)[0])
        end = grp[g + 1] if g + 1 < grp.shape[0] else sub_mass.shape[0]
        seg_b = sub_b[grp[g] : end]
        seg_m = sub_mass[grp[g] : end]
        fail[g] = float(seg_m[seg_b != 0].sum())
    return float(fail.sum())


def pfail_low_weight(sig: Signature, max_weight: int | None = 2, max_triples: int = 2_000_000, exclusive: bool = False) -> float:
    """Leading-order failure probability of the maximum-likelihood decoder
    restricted to fault sets of weight at most ``max_weight``.

    Sets are grouped by syndrome, the decoder picks the observable pattern of
    largest summed weight per syndrome, and the rest fails. This is the
    leading term of the failure rate of a code whose circuit-level distance
    is at most ``2 max_weight``, meaningful while the expected number of
    faults per shot (``sig.probs.sum()``) is below about one.

    Parameters
    ----------
    sig
        :class:`Signature` of the detector error model.
    max_weight
        2; 3 by enumeration of every triple when their number is at most
        ``max_triples``, else through :func:`undetectable_logicals` when no
        undetectable logical fault set of weight at most 4 exists (the
        3-subsets of the weight-5 and weight-6 sets are then the only
        triples the decoder can get wrong), else 2; or ``None`` for 2 with
        that escalation to 3 whenever the weight-2 form is zero.
    max_triples
        Cap on the enumeration of every triple.
    exclusive
        Weight a set by the exact probability of that set alone,
        ``prod p_i prod_{j not in set} (1 - p_j)``, instead of the low-``p``
        asymptote ``prod_{i in set} p_i``.

    Returns
    -------
    float
    """
    return _proxy_failure(sig, max_weight, max_triples, exclusive)["p_fail"]


def _proxy_failure(sig: Signature, max_weight: int | None, max_triples: int, exclusive: bool) -> dict:
    """:func:`pfail_low_weight` with its bookkeeping: ``p_fail``, the
    ``weight`` used, and ``d_circ`` (the :func:`exact_dcirc` dictionary) when
    the cluster search ran, else ``None``."""
    m = len(sig)
    out = {"p_fail": 0.0, "weight": 2, "d_circ": None}
    if m == 0:
        return out
    p = np.clip(sig.probs, 0.0, 1.0 - 1e-15)
    if exclusive:
        p0 = float(np.prod(1.0 - p))
        q = p / (1.0 - p)
    else:
        p0 = 1.0
        q = p
    words = [sig.det]
    obs = [sig.obs]
    wgt = [q * p0]
    if m >= 2:
        i, j = _pairs(m)
        words.append(sig.det[i] ^ sig.det[j])
        obs.append(sig.obs[i] ^ sig.obs[j])
        wgt.append(q[i] * q[j] * p0)
        if max_weight is not None and max_weight >= 3 and m >= 3 and m * (m - 1) * (m - 2) // 6 <= max_triples:
            cnt = m * (m - 1) * (m - 2) // 6
            flat = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(m), 3)), dtype=np.int64, count=3 * cnt)
            t = flat.reshape(cnt, 3)
            words.append(sig.det[t[:, 0]] ^ sig.det[t[:, 1]] ^ sig.det[t[:, 2]])
            obs.append(sig.obs[t[:, 0]] ^ sig.obs[t[:, 1]] ^ sig.obs[t[:, 2]])
            wgt.append(q[t[:, 0]] * q[t[:, 1]] * q[t[:, 2]] * p0)
            out["weight"] = 3
    ids = _joint_ids(*words)
    out["p_fail"] = _ml_failure_from_sets(np.concatenate(ids), np.concatenate(obs), np.concatenate(wgt))
    if out["weight"] == 3 or max_weight == 2 or m < 5:
        return out
    # weight 3 without the triple table: exact when no undetectable logical
    # fault set of weight at most 4 exists (a nonzero weight-2 form proves
    # one does; a zero one with such a set means zero-probability mechanisms)
    if out["p_fail"] > 0.0:
        return out
    found = undetectable_logicals(sig, 6)
    out["d_circ"] = _dcirc_from_logicals(found)
    if any(w <= 4 for w in found):
        return out
    out["weight"] = 3
    out["p_fail"] = _pfail_weight3(_cluster_search(sig), found, q, p0)
    return out


def _group_hits(dsorted, bsorted, psorted, idx_sorted, weight):
    n = len(dsorted)
    if n < 2:
        return None
    starts = np.flatnonzero(np.concatenate([[True], dsorted[1:] != dsorted[:-1]]))
    ends = np.concatenate([starts[1:], [n]])
    big = np.flatnonzero(ends - starts > 1)
    count, mass, witness = 0, 0.0, None
    splits = {2: 1, 4: 3}[weight]
    for g in big:
        s, e = starts[g], ends[g]
        b = bsorted[s:e]
        if (b == b[0]).all():
            continue
        p = psorted[s:e]
        _, inv = np.unique(b, return_inverse=True)
        cnt_v = np.bincount(inv)
        mass_v = np.bincount(inv, weights=p)
        tot_c, tot_m = cnt_v.sum(), mass_v.sum()
        count += int((cnt_v * (tot_c - cnt_v)).sum() // 2)
        mass += float((mass_v * (tot_m - mass_v)).sum() / 2)
        if witness is None:
            i1 = s + int(np.flatnonzero(b != b[0])[0])
            w = sorted(set(idx_sorted[s].tolist()) ^ set(idx_sorted[i1].tolist()))
            witness = w if len(w) == weight else None
    if count == 0:
        return None
    return {"d_circ": weight, "count": count // splits, "mass": mass / splits, "witness": witness}


def _cross_hits(dA, bA, pA, idxA, dB, bB, pB, idxB, weight):
    nA = len(dA)
    lo = np.searchsorted(dA, dB, side="left")
    hi = np.searchsorted(dA, dB, side="right")
    has = hi > lo
    if not has.any():
        return None
    starts = np.flatnonzero(np.concatenate([[True], dA[1:] != dA[:-1]]))
    ends = np.concatenate([starts[1:], [nA]])
    cand = np.flatnonzero(has)
    count, mass, witness = 0, 0.0, None
    splits = {3: 3, 5: 10}[weight]
    gid = np.searchsorted(starts, lo[cand], side="right") - 1
    for g in np.unique(gid):
        s, e = starts[g], ends[g]
        b, p = bA[s:e], pA[s:e]
        members = cand[gid == g]
        vals, inv = np.unique(b, return_inverse=True)
        cnt_v = np.bincount(inv, minlength=len(vals)).astype(np.int64)
        mass_v = np.bincount(inv, weights=p, minlength=len(vals))
        tot_c, tot_m = cnt_v.sum(), mass_v.sum()
        bm = bB[members]
        pos = np.searchsorted(vals, bm)
        pos_ok = pos < len(vals)
        pos_c = np.where(pos_ok, pos, 0)
        match = pos_ok & (vals[pos_c] == bm)
        sub_c = np.where(match, cnt_v[pos_c], 0)
        sub_m = np.where(match, mass_v[pos_c], 0.0)
        hits_c = tot_c - sub_c
        count += int(hits_c.sum())
        mass += float(((tot_m - sub_m) * pB[members]).sum())
        if witness is None and (hits_c > 0).any():
            mb = members[int(np.flatnonzero(hits_c > 0)[0])]
            for i in range(s, e):
                if bA[i] != bB[mb]:
                    w = sorted(set(idxA[i].tolist()) ^ set(idxB[mb].tolist()))
                    if len(w) == weight:
                        witness = w
                    break
    if count == 0:
        return None
    return {"d_circ": weight, "count": count // splits, "mass": mass / splits, "witness": witness}


# --------------------------------------------------------------------------
# undetectable fault sets beyond weight 4: canonical cluster search
# --------------------------------------------------------------------------
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount_rows(words: np.ndarray) -> np.ndarray:
    """Set bits in each row of an ``(N, W)`` uint64 array."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(words).sum(axis=1, dtype=np.int32)
    b = np.ascontiguousarray(words).view(np.uint8).reshape(words.shape[0], -1)
    return _POP8[b].sum(axis=1, dtype=np.int32)


def _lowest_set_bit(words: np.ndarray) -> np.ndarray:
    """Index of the lowest set bit in each (nonzero) row of an ``(N, W)``
    uint64 array."""
    first = (words != 0).argmax(axis=1)
    w = words[np.arange(words.shape[0]), first]
    low = w & (~w + np.uint64(1))
    return first * 64 + _popcount_rows((low - np.uint64(1))[:, None])


def _expand(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For blocks of sizes ``counts``: the block index and the offset within
    its block of every element of the concatenated blocks."""
    rows = np.repeat(np.arange(counts.shape[0]), counts)
    offsets = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    return rows, offsets


def _unique_rows(sets: np.ndarray, m: int) -> np.ndarray:
    """Distinct rows of an ``(N, w)`` array of sorted mechanism indices below
    ``m < 2**21``, in lexicographic order (three indices per 64-bit key)."""
    if sets.shape[0] == 0:
        return sets
    keys = []
    for c0 in range(0, sets.shape[1], 3):
        key = np.zeros(sets.shape[0], dtype=np.int64)
        for c in range(c0, min(c0 + 3, sets.shape[1])):
            key = key * m + sets[:, c]
        keys.append(key)
    order = np.lexsort(keys[::-1])
    srt = [k[order] for k in keys]
    change = np.ones(sets.shape[0], dtype=bool)
    change[1:] = np.logical_or.reduce([k[1:] != k[:-1] for k in srt])
    return sets[order][change]


class _ClusterSearch:
    """Tables of one DEM for the search of its undetectable fault sets.

    Detectors are relabeled by increasing degree (the search resolves the
    lowest flipped detector first, so the one with the fewest incident
    mechanisms), the incidence lists are stored in compressed form, every
    detector gets a random 64-bit key so that the hash of a set of
    mechanisms is the XOR of its members' hashes, and the hashes of all
    pairs are sorted for lookup. ``found`` caches :meth:`search` results
    by ``wmax``.
    """

    def __init__(self, sig: Signature, seed: int = 0x5EED):
        m, nd = len(sig), sig.num_detectors
        if m >= 1 << 21:
            raise ValueError("the cluster search supports fewer than 2**21 mechanisms")
        self.m, self.obs, self.probs = m, sig.obs, sig.probs
        self.words = max(1, (nd + 63) // 64)
        bits = np.unpackbits(np.ascontiguousarray(sig.det).view(np.uint8), axis=1, bitorder="little")[:, :nd].astype(bool)
        bits = bits[:, np.argsort(bits.sum(axis=0), kind="stable")]
        padded = np.zeros((m, 64 * self.words), dtype=np.uint8)
        padded[:, :nd] = bits
        self.det = np.packbits(padded, axis=1, bitorder="little").view(np.uint64).reshape(m, self.words)
        self.bits = bits
        self.cmax = int(bits.sum(axis=1).max()) if m else 0
        degree = bits.sum(axis=0)
        self.inc_ptr = np.concatenate([[0], np.cumsum(degree)]).astype(np.int64)
        self.inc_idx = (np.flatnonzero(bits.T.ravel()) % max(m, 1)).astype(np.int32)
        rng = np.random.default_rng(seed)
        keys = rng.integers(0, np.iinfo(np.int64).max, nd, dtype=np.int64).astype(np.uint64)
        self.hm = np.bitwise_xor.reduce(np.where(bits, keys[None, :], np.uint64(0)), axis=1) if nd else np.zeros(m, dtype=np.uint64)
        o1 = np.argsort(self.hm, kind="stable")
        self.h1, self.o1 = self.hm[o1], o1.astype(np.int32)
        i, j = _pairs(m)
        h2 = self.hm[i] ^ self.hm[j]
        o2 = np.argsort(h2, kind="stable")
        self.h2, self.pi, self.pj = h2[o2], i[o2].astype(np.int32), j[o2].astype(np.int32)
        # a bitmap over the top bits of the pair hashes screens the lookups
        # (most states match no pair; a set bit sends the state to the
        # binary search)
        self.screen_bits = 28
        self.screen = np.zeros(1 << (self.screen_bits - 3), dtype=np.uint8)
        top = (self.h2 >> np.uint64(64 - self.screen_bits)).astype(np.int64)
        np.bitwise_or.at(self.screen, top >> 3, (1 << (top & 7)).astype(np.uint8))
        self.found: dict[int, dict] = {}
        self.states: dict[int, int] = {}

    def _lookup(self, table: np.ndarray, hashes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rows of ``hashes`` with a match in the sorted ``table`` (repeated
        per match) and the matching positions."""
        if table is self.h2:
            top = (hashes >> np.uint64(64 - self.screen_bits)).astype(np.int64)
            cand = np.flatnonzero((self.screen[top >> 3] >> (top & 7).astype(np.uint8)) & 1)
        else:
            cand = np.arange(hashes.shape[0])
        lo = np.searchsorted(table, hashes[cand], side="left")
        ok = (lo < table.shape[0]) & (table[np.minimum(lo, table.shape[0] - 1)] == hashes[cand])
        hit, lo = cand[ok], lo[ok]
        hi = np.searchsorted(table, hashes[hit], side="right")
        rows, offsets = _expand(hi - lo)
        return hit[rows], lo[rows] + offsets

    def _irreducible(self, sets: np.ndarray) -> np.ndarray:
        """Rows of the sorted ``(N, w)`` sets with no proper nonempty
        undetectable subset (subsets of at most ``w // 2`` members have a
        nonzero hash; the complement of a larger one is smaller)."""
        n, w = sets.shape
        ok = np.ones(n, dtype=bool)
        for size in range(1, w // 2 + 1):
            for combo in itertools.combinations(range(w), size):
                h = self.hm[sets[:, combo[0]]].copy()
                for c in combo[1:]:
                    h ^= self.hm[sets[:, c]]
                ok &= h != 0
        return ok

    def search(self, wmax: int, chunk: int = 64) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Every irreducible undetectable fault set with a nonzero
        observable flip and at most ``wmax`` mechanisms, as
        ``{weight: (sets, probability products)}`` with the sets as sorted
        ``(N, weight)`` index rows.

        A set is grown from its smallest member: each step resolves the
        lowest flipped detector of the current syndrome by one of its
        incident mechanisms, and the last two members come from the pair
        table in one lookup. Every undetectable set with no undetectable
        proper subset has exactly one derivation in which each step adds
        the smallest of the set's remaining members touching the detector
        resolved, so a member that touches an earlier resolved detector
        and is smaller than the member that resolved it is rejected, and
        each set is produced once. States whose syndrome has more flipped
        detectors than the remaining members can clear are dropped.
        ``chunk`` starts are processed together.
        """
        m = self.m
        det, hm, obs, bits = self.det, self.hm, self.obs, self.bits
        found: dict[int, list] = {w: [] for w in range(1, wmax + 1)}
        self.states = dict.fromkeys(range(1, max(2, wmax - 1)), 0)
        for c0 in range(0, m, chunk):
            start = np.arange(c0, min(m, c0 + chunk), dtype=np.int32)
            mem = start[:, None]  # members, the start first
            res = np.zeros((start.shape[0], 0), dtype=np.int32)  # res[:, t] was resolved by mem[:, t + 1]
            syn, hsh, ob = det[start], hm[start], obs[start]
            k = 1
            while True:
                zero = ~syn.any(axis=1)
                if zero.any():
                    if k == 1:
                        found[1].append(mem[zero & (ob != 0)])
                    keep = ~zero
                    mem, res, syn, hsh, ob = mem[keep], res[keep], syn[keep], hsh[keep], ob[keep]
                if mem.shape[0] == 0:
                    break
                self.states[k] += mem.shape[0]
                start = mem[:, 0]
                if k == 1 and wmax >= 2:
                    # one more mechanism with the start's detector signature
                    rows, pos = self._lookup(self.h1, hsh)
                    x = self.o1[pos]
                    keep = (x > start[rows]) & ((ob[rows] ^ obs[x]) != 0) & (syn[rows] == det[x]).all(axis=1)
                    found[2].append(np.concatenate([mem[rows[keep]], x[keep, None]], axis=1))
                if k + 2 <= wmax:
                    # a pair whose combined signature equals the current syndrome
                    rows, pos = self._lookup(self.h2, hsh)
                    a, b = self.pi[pos], self.pj[pos]
                    keep = (a > start[rows]) & (b > start[rows]) & ((ob[rows] ^ obs[a] ^ obs[b]) != 0)
                    for c in range(1, k):
                        prev, hit = mem[rows, c], res[rows, c - 1]
                        keep &= (a != prev) & (b != prev)
                        keep &= ~(bits[a, hit] & (a < prev)) & ~(bits[b, hit] & (b < prev))
                    rows, a, b = rows[keep], a[keep], b[keep]
                    ok = (syn[rows] == (det[a] ^ det[b])).all(axis=1)
                    found[k + 2].append(np.concatenate([mem[rows[ok]], a[ok, None], b[ok, None]], axis=1))
                if k + 1 > wmax - 2:
                    break
                # branch: resolve the lowest flipped detector
                delta = _lowest_set_bit(syn)
                rows, offsets = _expand(self.inc_ptr[delta + 1] - self.inc_ptr[delta])
                cand = self.inc_idx[self.inc_ptr[delta[rows]] + offsets]
                keep = cand > start[rows]
                for c in range(1, k):
                    prev, hit = mem[rows, c], res[rows, c - 1]
                    keep &= (cand != prev) & ~(bits[cand, hit] & (cand < prev))
                rows, cand = rows[keep], cand[keep]
                mem = np.concatenate([mem[rows], cand[:, None]], axis=1)
                res = np.concatenate([res[rows], delta[rows, None]], axis=1)
                syn, hsh, ob = syn[rows] ^ det[cand], hsh[rows] ^ hm[cand], ob[rows] ^ obs[cand]
                k += 1
                budget = self.cmax * (wmax - k)
                if budget < 64 * self.words:
                    keep = _popcount_rows(syn) <= budget
                    mem, res, syn, hsh, ob = mem[keep], res[keep], syn[keep], hsh[keep], ob[keep]
        out = {}
        for w, parts in found.items():
            if not parts:
                continue
            sets = np.concatenate(parts, axis=0)
            if sets.shape[0] == 0:
                continue
            sets = _unique_rows(np.sort(sets, axis=1), m)
            sets = sets[self._irreducible(sets)].astype(np.int64)
            if sets.shape[0]:
                out[w] = (sets, np.prod(self.probs[sets], axis=1))
        return out


_CLUSTER_CACHE: OrderedDict[bytes, _ClusterSearch] = OrderedDict()
_CLUSTER_CACHE_SIZE = 2


def _signature_digest(sig: Signature) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for a in (sig.det, sig.obs, sig.probs):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(f"{sig.det.shape} {sig.num_detectors} {sig.num_observables}".encode())
    return h.digest()


def _cluster_search(sig: Signature) -> _ClusterSearch:
    """The :class:`_ClusterSearch` of ``sig``, kept for the last
    ``_CLUSTER_CACHE_SIZE`` signatures so that the proxy, ``exact_dcirc``,
    and ``undetectable_sets`` of one DEM share one search."""
    key = _signature_digest(sig)
    cs = _CLUSTER_CACHE.get(key)
    if cs is None:
        cs = _ClusterSearch(sig)
        _CLUSTER_CACHE[key] = cs
        while len(_CLUSTER_CACHE) > _CLUSTER_CACHE_SIZE:
            _CLUSTER_CACHE.popitem(last=False)
    else:
        _CLUSTER_CACHE.move_to_end(key)
    return cs


def undetectable_logicals(sig: Signature, wmax: int, chunk: int = 64) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Every irreducible undetectable logical fault set of a DEM with at
    most ``wmax`` mechanisms.

    A set of mechanisms is undetectable when their combined effect flips no
    detector, logical when it flips some observable, and irreducible when
    no proper nonempty subset is undetectable. The minimum-weight logical
    sets are irreducible, and so is every logical set lighter than
    ``min(d_circ + 3, 2 d_circ)``; in particular, at a circuit distance of
    5 or 6, every weight-5 and weight-6 logical set.

    Parameters
    ----------
    sig
        :class:`Signature` of the detector error model (fewer than ``2**21``
        mechanisms).
    wmax
        Largest weight listed. The search visits about ``M (c / 2)^(wmax -
        3)`` states for ``M`` mechanisms and a typical detector degree
        ``c``: the 2,107-mechanism DEM of the 5x5 surface code at five
        rounds takes about two seconds at ``wmax = 5`` and ten to twenty
        seconds at ``wmax = 6`` (2.3e7 states).
    chunk
        Starting mechanisms processed together (memory against speed).

    Returns
    -------
    dict
        ``{weight: (sets, probabilities)}`` for every weight present, the
        sets as sorted ``(N, weight)`` arrays of mechanism indices and the
        probabilities their products of mechanism probabilities. Results
        are cached per DEM for the last few signatures.
    """
    if wmax < 1:
        raise ValueError("wmax must be at least 1")
    if len(sig) == 0:
        return {}
    cs = _cluster_search(sig)
    cached = [w for w in cs.found if w >= wmax]
    if cached:
        return {w: v for w, v in cs.found[min(cached)].items() if w <= wmax}
    res = cs.search(wmax, chunk)
    cs.found[wmax] = res
    return res


def _pfail_weight3(cs: _ClusterSearch, found: dict, q: np.ndarray, p0: float) -> float:
    """Failure of the maximum-likelihood decoder over fault sets of weight
    at most 3 when no undetectable logical set of weight at most 4 exists:
    a triple is misdecoded only when it shares its syndrome with a set of
    weight at most 3 of another observable pattern, and the two then form
    an irreducible weight-5 or weight-6 logical set, so the 3-subsets of
    ``found[5]`` and ``found[6]`` are the only candidates; they are grouped
    with the singles and pairs of the same syndromes (every other syndrome
    carries one observable pattern and fails nowhere)."""
    parts = []
    for w in (5, 6):
        if w in found:
            combos = np.array(list(itertools.combinations(range(w), 3)), dtype=np.int64)
            parts.append(found[w][0][:, combos].reshape(-1, 3))
    if not parts:
        return 0.0
    t = _unique_rows(np.concatenate(parts, axis=0), cs.m)
    hm, obs, det = cs.hm, cs.obs, cs.det
    h3 = hm[t[:, 0]] ^ hm[t[:, 1]] ^ hm[t[:, 2]]
    s3 = det[t[:, 0]] ^ det[t[:, 1]] ^ det[t[:, 2]]
    ids = [h3]
    ob = [obs[t[:, 0]] ^ obs[t[:, 1]] ^ obs[t[:, 2]]]
    wt = [q[t[:, 0]] * q[t[:, 1]] * q[t[:, 2]] * p0]
    rows, pos = cs._lookup(cs.h1, h3)
    x = cs.o1[pos]
    x = np.unique(x[(det[x] == s3[rows]).all(axis=1)])
    ids.append(hm[x])
    ob.append(obs[x])
    wt.append(q[x] * p0)
    rows, pos = cs._lookup(cs.h2, h3)
    a, b = cs.pi[pos], cs.pj[pos]
    pos = np.unique(pos[((det[a] ^ det[b]) == s3[rows]).all(axis=1)])
    a, b = cs.pi[pos], cs.pj[pos]
    ids.append(cs.h2[pos])
    ob.append(obs[a] ^ obs[b])
    wt.append(q[a] * q[b] * p0)
    return _ml_failure_from_sets(np.concatenate(ids).view(np.int64), np.concatenate(ob), np.concatenate(wt))


def exact_dcirc(sig: Signature, wmax: int = 4) -> dict:
    """Exact circuit-level distance of a DEM up to ``wmax``.

    Parameters
    ----------
    sig
        :class:`Signature` of the detector error model; detector signatures
        wider than 64 bits are mapped to integer ids first.
    wmax
        Largest fault-set weight searched. Weights up to 4 come from the
        pair table; beyond, :func:`undetectable_logicals` searches weight
        by weight, at a cost that grows about twentyfold per weight (6 is
        practical for a few thousand mechanisms).

    Returns
    -------
    dict
        ``d_circ`` (the smallest number of mechanisms whose combined effect
        flips no detector and some observable, ``None`` when no such set of
        weight ``<= wmax`` exists), ``count`` of such minimum-weight sets,
        ``mass`` (their summed probability product), and ``witness`` (one set
        as mechanism indices; the most probable beyond weight 4).
    """
    m = len(sig)
    det1 = sig.det
    obs = sig.obs
    probs = sig.probs
    if m == 0:
        return {"d_circ": None, "count": 0, "mass": 0.0, "witness": None}
    if m >= 2:
        i, j = _pairs(m)
        det2w = det1[i] ^ det1[j]
        d1, d2 = _joint_ids(det1, det2w)
    else:
        (d1,) = _joint_ids(det1)
        d2 = None
    hit = np.flatnonzero((d1 == 0) & (obs != 0)) if sig.words == 1 else np.flatnonzero((~det1.any(axis=1)) & (obs != 0))
    if len(hit):
        return {"d_circ": 1, "count": len(hit), "mass": float(probs[hit].sum()), "witness": [int(hit[0])]}
    if m < 2:
        return {"d_circ": None, "count": 0, "mass": 0.0, "witness": None}
    o1 = np.argsort(d1, kind="stable")
    s1, b1, p1 = d1[o1], obs[o1], probs[o1]
    res = _group_hits(s1, b1, p1, o1.reshape(-1, 1), 2)
    if res is not None:
        return res
    b2 = obs[i] ^ obs[j]
    p2 = probs[i] * probs[j]
    idx2 = np.stack([i, j], 1)
    res = _cross_hits(s1, b1, p1, o1.reshape(-1, 1), d2, b2, p2, idx2, 3)
    if res is not None:
        return res
    o2 = np.argsort(d2, kind="stable")
    res = _group_hits(d2[o2], b2[o2], p2[o2], idx2[o2], 4)
    if res is not None:
        return res
    if wmax < 5 or m < 3:
        return {"d_circ": None, "count": 0, "mass": 0.0, "witness": None}
    for w in range(5, wmax + 1):
        found = undetectable_logicals(sig, w)
        if found:
            return _dcirc_from_logicals(found)
    return {"d_circ": None, "count": 0, "mass": 0.0, "witness": None}


def _dcirc_from_logicals(found: dict) -> dict:
    """The :func:`exact_dcirc` dictionary of the minimum weight present in
    a result of :func:`undetectable_logicals`."""
    if not found:
        return {"d_circ": None, "count": 0, "mass": 0.0, "witness": None}
    w = min(found)
    sets, probs = found[w]
    return {"d_circ": w, "count": int(sets.shape[0]), "mass": float(probs.sum()), "witness": [int(v) for v in sets[int(np.argmax(probs))]]}


def _top_sets(sets: list[tuple[np.ndarray, np.ndarray]], limit: int) -> list[tuple[tuple[int, ...], float]]:
    idx = np.concatenate([s for s, _ in sets], axis=0)
    prob = np.concatenate([p for _, p in sets])
    order = np.argsort(-prob, kind="stable")[:limit]
    return [(tuple(int(v) for v in idx[r]), float(prob[r])) for r in order]


def undetectable_sets(sig: Signature, wmax: int = 3, limit: int = 10, chunk: int = 1_000_000) -> dict:
    """The minimum-weight undetectable logical fault sets of a DEM up to
    weight ``wmax``, listed by probability: the smallest ``w`` such that
    some ``w`` mechanisms together flip no detector and some observable,
    the number of such sets, and the ``limit`` most probable of them as
    ``(mechanism indices, probability product)`` pairs in decreasing
    probability. ``weight`` is ``None`` and the list empty when no set of
    weight ``<= wmax`` exists. The weight is the ``d_circ`` of
    :func:`exact_dcirc` whenever that is at most ``wmax``; the count agrees
    with it. Triples are found as a pair plus a single with the pair's
    detector signature, scanned ``chunk`` pairs at a time; heavier sets
    come from :func:`undetectable_logicals`, weight by weight."""
    m = len(sig)
    none = {"weight": None, "count": 0, "sets": []}
    if m == 0:
        return none
    det, obs, probs = sig.det, sig.obs, sig.probs
    zero = (det == 0).all(axis=1)
    hit = np.flatnonzero(zero & (obs != 0))
    if len(hit):
        sets = [(hit.reshape(-1, 1), probs[hit])]
        return {"weight": 1, "count": len(hit), "sets": _top_sets(sets, limit)}
    if wmax < 2 or m < 2:
        return none
    (d1,) = _joint_ids(det)
    o1 = np.argsort(d1, kind="stable")
    s1 = d1[o1]
    # weight 2: two mechanisms with the same detector signature and
    # different observable flips
    starts = np.flatnonzero(np.concatenate([[True], s1[1:] != s1[:-1]]))
    ends = np.concatenate([starts[1:], [m]])
    found, count = [], 0
    for s, e in zip(starts[ends - starts > 1], ends[ends - starts > 1]):
        members = o1[s:e]
        a, b = np.triu_indices(len(members), 1)
        i, j = members[a], members[b]
        keep = obs[i] != obs[j]
        if keep.any():
            i, j = i[keep], j[keep]
            count += len(i)
            found.append((np.stack([np.minimum(i, j), np.maximum(i, j)], 1), probs[i] * probs[j]))
    if count:
        return {"weight": 2, "count": count, "sets": _top_sets(found, limit)}
    if wmax < 3 or m < 3:
        return none
    # weight 3: a pair (i < j) plus a single k > j whose detector signature
    # equals the pair's; each triple is counted once, from its two
    # smallest members
    i_all, j_all = _pairs(m)
    d1_ids, d2_ids = _joint_ids(det, det[i_all] ^ det[j_all])
    o1 = np.argsort(d1_ids, kind="stable")
    s1 = d1_ids[o1]
    best_idx, best_prob = np.zeros((0, 3), dtype=np.int64), np.zeros(0)
    for start in range(0, len(i_all), chunk):
        i, j, d2 = i_all[start : start + chunk], j_all[start : start + chunk], d2_ids[start : start + chunk]
        lo = np.searchsorted(s1, d2, side="left")
        hi = np.searchsorted(s1, d2, side="right")
        n_cand = hi - lo
        has = np.flatnonzero(n_cand > 0)
        if not len(has):
            continue
        reps = n_cand[has]
        pair = np.repeat(has, reps)
        offset = np.arange(int(reps.sum())) - np.repeat(np.cumsum(reps) - reps, reps)
        k = o1[lo[pair] + offset]
        ii, jj = i[pair], j[pair]
        keep = (k > jj) & ((obs[ii] ^ obs[jj] ^ obs[k]) != 0)
        if not keep.any():
            continue
        ii, jj, k = ii[keep], jj[keep], k[keep]
        count += len(k)
        best_idx = np.concatenate([best_idx, np.stack([ii, jj, k], 1)], axis=0)
        best_prob = np.concatenate([best_prob, probs[ii] * probs[jj] * probs[k]])
        order = np.argsort(-best_prob, kind="stable")[:limit]
        best_idx, best_prob = best_idx[order], best_prob[order]
    if count:
        return {"weight": 3, "count": count, "sets": _top_sets([(best_idx, best_prob)], limit)}
    for w in range(4, wmax + 1):
        found = undetectable_logicals(sig, w)
        if found:
            sets, p = found[min(found)]
            return {"weight": min(found), "count": int(sets.shape[0]), "sets": _top_sets([(sets, p)], limit)}
    return none


# --------------------------------------------------------------------------
# decoders
# --------------------------------------------------------------------------
def exact_ml_failure(sig: Signature, max_bits: int = 20) -> tuple[float, np.ndarray]:
    """Exact failure probability of the optimal (degenerate maximum
    likelihood) decoder for a DEM with ``D + O <= max_bits``, by the
    dynamic program ``P <- (1 - p_i) P + p_i P[index xor v_i]`` over the
    joint distribution of (syndrome, observable flips) (the construction of
    ``ion-search/decoder/exact_decoder.py``). Returns ``(p_fail, table)``
    with ``table`` of shape ``(2^O, 2^D)``. The decision for syndrome ``s``
    is ``argmax_o table[o, s]``; ``p_fail = 1 - sum_s max_o table[o, s]``."""
    d, o = sig.num_detectors, sig.num_observables
    if d + o > max_bits:
        raise ValueError(f"exact ML needs D + O <= {max_bits}, got {d + o}")
    if sig.words != 1:
        raise ValueError("exact ML needs at most 64 detectors")
    size = 1 << (d + o)
    table = np.zeros(size)
    table[0] = 1.0
    idx = np.arange(size, dtype=np.int64)
    for det, obs, p in zip(sig.det[:, 0].astype(np.int64), sig.obs.astype(np.int64), sig.probs):
        v = det | (obs << d)
        if v == 0:
            continue
        table = (1.0 - p) * table + p * table[idx ^ v]
    tab2 = table.reshape(1 << o, 1 << d)
    return float(1.0 - tab2.max(axis=0).sum()), tab2


def _pack_words(bits: np.ndarray, words: int) -> np.ndarray:
    """``(N, D)`` bool to ``(N, words)`` uint64, bit ``i`` of detector ``i``
    in word ``i // 64``."""
    n, d = bits.shape
    pad = np.zeros((n, 64 * words), dtype=np.uint8)
    pad[:, :d] = bits
    return np.packbits(pad, axis=1, bitorder="little").view(np.uint64).reshape(n, words)


class LookupDecoder:
    """Table decoder from the fault sets of weight at most two: syndrome to
    the most likely observable pattern (summed weight per pattern). An
    unseen syndrome is completed with one more mechanism (the best
    ``table[s xor det_i]`` times ``q_i``); if none fits, no flip."""

    def __init__(self, sig: Signature):
        self.sig = sig
        m = len(sig)
        p = np.clip(sig.probs, 0.0, 1.0 - 1e-15)
        self.q = p / (1.0 - p)
        words = [sig.det]
        obs = [sig.obs]
        wgt = [self.q]
        if m >= 2:
            i, j = _pairs(m)
            words.append(sig.det[i] ^ sig.det[j])
            obs.append(sig.obs[i] ^ sig.obs[j])
            wgt.append(self.q[i] * self.q[j])
        allw = np.concatenate(words)
        allo = np.concatenate(obs)
        allg = np.concatenate(wgt)
        keys = [w.tobytes() for w in allw]
        agg: dict[bytes, dict[int, float]] = {}
        for key, o, g in zip(keys, allo.tolist(), allg.tolist()):
            agg.setdefault(key, {})
            agg[key][o] = agg[key].get(o, 0.0) + g
        self.table: dict[bytes, tuple[int, float]] = {}
        for key, per in agg.items():
            best = max(per.items(), key=lambda kv: kv[1])
            self.table[key] = (best[0], best[1])
        zero = np.zeros(sig.words, dtype=np.uint64).tobytes()
        self.table[zero] = (0, float("inf"))
        self.det_words = sig.det
        self.fallbacks = 0

    def decode_words(self, words: np.ndarray) -> int:
        key = words.tobytes()
        hit = self.table.get(key)
        if hit is not None:
            return hit[0]
        self.fallbacks += 1
        cand = self.det_words ^ words[None, :]
        best_o, best_w = 0, -1.0
        for i in range(cand.shape[0]):
            h = self.table.get(cand[i].tobytes())
            if h is not None:
                w = h[1] * self.q[i] if math.isfinite(h[1]) else self.q[i]
                if w > best_w:
                    best_w, best_o = w, h[0] ^ int(self.sig.obs[i])
        return best_o


def _bposd_decoder(sig: Signature):
    try:
        from ldpc import BpOsdDecoder
        from scipy.sparse import csr_matrix
    except ImportError as exc:  # pragma: no cover
        raise ImportError("the bposd tier needs the `ldpc` package (uv run --with ldpc ...)") from exc
    h, _ = sig.matrices()
    # OSD order clamped to the redundancy of H (ldpc 2.4.1 does not check it)
    a = h.copy()
    rank, rows = 0, a.shape[0]
    for col in range(a.shape[1]):
        piv = next((r for r in range(rank, rows) if a[r, col]), None)
        if piv is None:
            continue
        a[[rank, piv]] = a[[piv, rank]]
        hit = np.nonzero(a[:, col])[0]
        a[hit[hit != rank]] ^= a[rank]
        rank += 1
    order = max(0, min(10, a.shape[1] - rank))
    return BpOsdDecoder(
        csr_matrix(h), error_channel=list(map(float, sig.probs)), max_iter=30, bp_method="minimum_sum",
        ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=order,
    )


def _distinct_index_orders(config, num_detectors: int) -> list[list[int]] | None:
    """Keep the first copy of each resolved Index order for fixed-beam decoding."""
    flags = ("beam_climbing", "sparsify_errors", "verbose", "create_visualization")
    if any(getattr(config, key, None) is not False for key in flags):
        return None
    orders = getattr(config, "det_orders", None)
    if not isinstance(orders, list) or len(orders) < 2:
        return None
    forward = list(range(num_detectors))
    reverse = forward[::-1]
    unique = []
    for order in orders:
        if not isinstance(order, list) or order not in (forward, reverse):
            return None
        if order not in unique:
            unique.append(order)
    return unique if len(unique) < len(orders) else None


def _tesseract_decoder(dem: stim.DetectorErrorModel):
    try:
        from tesseract_decoder import tesseract as T
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "the tesseract tier needs the `tesseract-decoder` package "
            "(uv run --with tesseract-decoder ..., or the `tesseract` extra)"
        ) from exc
    config = T.TesseractConfig(dem=dem)
    # Index orders depend only on detector count, preserved by DEM preprocessing.
    # Equal-cost ties keep the first successful order. Beam climbing changes the
    # beam between trials, so equal permutations need not give equal results.
    orders = _distinct_index_orders(config, dem.num_detectors)
    if orders is not None:
        try:
            config = T.TesseractConfig(dem=dem, det_orders=orders)
        except TypeError:  # older bindings without a literal-order constructor
            return T.TesseractDecoder(config)
    return T.TesseractDecoder(config)


def _decode_batch_cached(dec, dets: np.ndarray, words: np.ndarray, cache: dict, num_observables: int) -> np.ndarray:
    """Observable masks predicted by a batch decoder (``decode_batch`` on
    ``(shots, D)`` booleans to ``(shots, O)`` booleans), each distinct
    syndrome decoded once through ``cache``."""
    keys = [words[s].tobytes() for s in range(dets.shape[0])]
    todo: dict[bytes, int] = {}
    for s, key in enumerate(keys):
        if key not in cache:
            todo.setdefault(key, s)
    if todo:
        rows = np.fromiter(todo.values(), dtype=np.int64, count=len(todo))
        flips = np.asarray(dec.decode_batch(dets[rows].astype(bool))).reshape(len(rows), -1)
        shifts = np.arange(num_observables, dtype=np.int64)
        vals = (flips.astype(np.int64)[:, :num_observables] << shifts).sum(axis=1)
        for key, v in zip(todo, vals):
            cache[key] = int(v)
    return np.fromiter((cache[k] for k in keys), dtype=np.int64, count=len(keys))


def sample_failures(
    dem: stim.DetectorErrorModel,
    sig: Signature,
    decoder: str,
    shots: int,
    seed: int = 0,
    min_failures: int = 0,
    max_shots: int | None = None,
) -> dict:
    """Monte Carlo logical failures of ``dem`` under ``decoder``.

    Distinct syndromes are decoded once (every decoder here is a
    deterministic function of the syndrome). Shots grow in doublings until
    ``min_failures`` failures or ``max_shots``.

    Parameters
    ----------
    dem
        Detector error model sampled.
    sig
        Its :class:`Signature`.
    decoder
        ``"lookup"``, ``"bposd"``, or ``"tesseract"``.
    shots
        Initial number of shots.
    seed
        Sampler seed.
    min_failures
        Stop once this many failures are seen (``0``: a single pass).
    max_shots
        Cap on the doublings.

    Returns
    -------
    dict
        ``failures``, ``shots``, ``p_fail``, ``distinct_syndromes``,
        ``fallbacks`` (lookup only), ``seconds``.
    """
    t0 = time.perf_counter()
    sampler = dem.compile_sampler(seed=seed)
    lg = None
    if decoder == "lookup":
        dec = LookupDecoder(sig)
    elif decoder == "bposd":
        dec = _bposd_decoder(sig)
        _, lg = sig.matrices()
    elif decoder == "tesseract":
        dec = _tesseract_decoder(dem)
    else:
        raise ValueError("decoder must be lookup, bposd, or tesseract")
    max_shots = shots if max_shots is None else max_shots
    failures = 0
    done = 0
    cache: dict[bytes, int] = {}
    batch = shots
    while True:
        dets, obs, _ = sampler.sample(shots=batch)
        dets = dets.astype(np.uint8)
        words = _pack_words(dets, sig.words)
        obs_mask = np.zeros(batch, dtype=np.int64)
        for o in range(sig.num_observables):
            obs_mask |= obs[:, o].astype(np.int64) << o
        if decoder == "tesseract":
            pred = _decode_batch_cached(dec, dets, words, cache, sig.num_observables)
        else:
            pred = np.empty(batch, dtype=np.int64)
            for s in range(batch):
                key = words[s].tobytes()
                v = cache.get(key)
                if v is None:
                    if decoder == "lookup":
                        v = dec.decode_words(words[s])
                    else:
                        e = dec.decode(dets[s])
                        flips = (lg.astype(np.int64) @ e.astype(np.int64)) % 2
                        v = int(sum(int(f) << o for o, f in enumerate(flips)))
                    cache[key] = v
                pred[s] = v
        failures += int((pred != obs_mask).sum())
        done += batch
        if failures >= min_failures or done >= max_shots:
            break
        batch = min(batch, max_shots - done)
        if batch <= 0:
            break
    return {
        "failures": failures,
        "shots": done,
        "p_fail": failures / done if done else float("nan"),
        "distinct_syndromes": len(cache),
        "fallbacks": getattr(dec, "fallbacks", None),
        "seconds": round(time.perf_counter() - t0, 3),
    }


# --------------------------------------------------------------------------
# objective
# --------------------------------------------------------------------------
def per_round(p_shot: float, rounds: int) -> float:
    """Per-round logical error from the failure probability ``p`` of an
    ``R``-round memory experiment, in the convention of the hardware memory
    experiments: ``(1 - (1 - 2p)^(1/R)) / 2``, the per-round flip
    probability of a logical bit that can flip back, so that ``p`` saturates
    at one half. Agrees with ``1 - (1 - p)^(1/R)`` to first order in ``p``.
    """
    p = min(max(p_shot, 0.0), 1.0)
    if p >= 0.5:
        return 0.5
    return 0.5 * (1.0 - (1.0 - 2.0 * p) ** (1.0 / rounds))


def code_key(code: StabilizerCode | SubsystemCode) -> bytes:
    """Canonical key of the stabilizer group (reduced row echelon form); of
    the gauge group for a subsystem code."""
    red, _ = rref(code.gauge if isinstance(code, SubsystemCode) else code.stabilizers)
    return red.tobytes()


@dataclass
class MemoryResult:
    """Evaluation of one code under one objective: per-basis dictionaries
    and the summary ``p_round`` (sum over bases of the per-round
    failure probability of the chosen tier)."""

    tier: str
    rounds: int
    bases: tuple
    per_basis: dict
    p_round: float
    seconds: float

    def to_dict(self):
        return {
            "tier": self.tier, "rounds": self.rounds, "bases": list(self.bases), "per_basis": self.per_basis,
            "p_round": self.p_round, "seconds": self.seconds,
        }


class MemoryObjective:
    """Configuration and evaluator of the memory objective.

    Parameters
    ----------
    profile
        ``autoqec_sim.noise.Profile`` (its graph is replaced by the layout's).
    scale
        Multiplies every rate of the profile.
    rounds
        Noisy syndrome-extraction rounds (``None``: the target distance
        given to :meth:`evaluate`, else fixed).
    tier
        ``"proxy"``, ``"sampled"``, ``"bposd"``, or ``"tesseract"``.
    connectivity
        ``"all_to_all"``, ``"square:RxC"``, or a :class:`Layout`.
    flags, order, seed
        Passed to :func:`build_memory_circuit` (``order`` defaults to the
        hook-aware order at target ``rounds``).
    bases
        Memory bases evaluated and summed (default both).
    proxy_max_weight
        Fault-set weight of :func:`pfail_low_weight`: 2, 3, or ``None``
        (default) for 2 with the escalation to 3 when no undetectable
        logical fault set of weight at most 4 exists (a circuit distance
        of 5 or 6, where the weight-2 form is zero).
    with_dcirc
        Also compute :func:`exact_dcirc` (up to weight 4) in the proxy
        tier; the escalation reports ``d_circ`` (5 or 6) in any case.
    exact_ml_bits
        Largest ``D + O`` for the exact ML decoder of the sampled tier.
    shots, min_failures, max_shots
        Sampling budget of the sampled, bposd, and tesseract tiers.
    schedule_trials
        With ``order="random"``, the number of random gate orders tried
        per code (seeds ``seed .. seed + trials - 1``, the same order for
        every basis); the best summed ``p_round`` is kept.
    extraction
        ``"auto"`` (one interleaved block with one measurement per round
        when the hook-safe orders allow it, else batches), ``"interleaved"``,
        or ``"batched"``; see :func:`build_memory_circuit`.
    """

    def __init__(
        self,
        profile: Profile,
        scale: float = 1.0,
        rounds: int | None = None,
        tier: str = "proxy",
        connectivity="all_to_all",
        flags: str = "none",
        order: str = "hook",
        seed: int = 0,
        bases=BASES,
        proxy_max_weight: int | None = None,
        with_dcirc: bool = False,
        exact_ml_bits: int = 20,
        shots: int = 2000,
        min_failures: int = 0,
        max_shots: int | None = None,
        schedule_trials: int = 1,
        extraction: str = "auto",
    ):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}")
        if extraction not in ("auto", "interleaved", "batched"):
            raise ValueError("extraction must be auto, interleaved, or batched")
        self.extraction = extraction
        self.profile = profile
        self.scale = float(scale)
        self.rounds = rounds
        self.tier = tier
        self.connectivity = connectivity
        self.flags = flags
        self.order = order
        self.seed = int(seed)
        self.bases = tuple(bases)
        self.proxy_max_weight = None if proxy_max_weight is None else int(proxy_max_weight)
        self.with_dcirc = bool(with_dcirc)
        self.exact_ml_bits = int(exact_ml_bits)
        self.shots = int(shots)
        self.min_failures = int(min_failures)
        self.max_shots = max_shots
        self.schedule_trials = int(schedule_trials)
        self.cache: dict[bytes, MemoryResult] = {}
        self.evaluations = 0
        self.cache_hits = 0

    def describe(self) -> dict:
        return {
            "profile": self.profile.name, "timing": self.profile.timing.name, "scale": self.scale, "rounds": self.rounds,
            "tier": self.tier, "connectivity": self.connectivity if isinstance(self.connectivity, str) else self.connectivity.name,
            "flags": self.flags, "order": self.order, "bases": list(self.bases), "proxy_max_weight": self.proxy_max_weight,
            "exact_ml_bits": self.exact_ml_bits, "shots": self.shots, "min_failures": self.min_failures, "max_shots": self.max_shots,
            "schedule_trials": self.schedule_trials, "extraction": self.extraction,
        }

    # ------------------------------------------------------------------
    def circuit(self, code: StabilizerCode, basis: str, rounds: int, seed: int | None = None, orders=None) -> MemoryCircuit:
        seed = self.seed if seed is None else seed
        # the hook-aware order protects the code's distance, whatever the number of rounds
        return build_memory_circuit(code, rounds, basis, self.connectivity, self.flags, self.order, seed, hook_target=None, orders=orders, extraction=self.extraction)

    def dem(self, code: StabilizerCode, basis: str, rounds: int, seed: int | None = None, orders=None):
        mc = self.circuit(code, basis, rounds, seed, orders)
        return mc, memory_dem(mc, self.profile, self.scale)

    def evaluate_basis(self, code: StabilizerCode, basis: str, rounds: int, tier: str | None = None, seed: int | None = None, orders=None) -> dict:
        mc, dem = self.dem(code, basis, rounds, seed, orders)
        return self.score_basis(mc, dem, tier)

    def score_basis(self, mc: MemoryCircuit, dem: stim.DetectorErrorModel, tier: str | None = None) -> dict:
        """The per-basis dictionary of ``tier`` for a memory circuit and
        its detector error model (``evaluate_basis`` without the build)."""
        tier = self.tier if tier is None else tier
        basis, rounds = mc.basis, mc.rounds
        t0 = time.perf_counter()
        sig = dem_signature(dem)
        out = {
            "basis": basis, "rounds": rounds, "mechanisms": len(sig), "detectors": sig.num_detectors,
            "observables": sig.num_observables, "two_qubit_gates": mc.two_qubit_gates, "routed_gates": mc.routed_gates,
            "layers": mc.layers, "batches": len(mc.batches), "num_qubits": mc.num_qubits, "extraction": mc.extraction,
            "expected_faults": float(sig.probs.sum()),
        }
        if tier == "proxy":
            pr = _proxy_failure(sig, self.proxy_max_weight, 2_000_000, False)
            out["p_fail"] = pr["p_fail"]
            out["proxy_weight"] = pr["weight"]
            if self.with_dcirc or pr["d_circ"] is not None:
                dc = pr["d_circ"] if pr["d_circ"] is not None else exact_dcirc(sig, wmax=4)
                out["d_circ"] = dc["d_circ"]
                out["d_circ_count"] = dc["count"]
                out["d_circ_mass"] = dc["mass"]
        elif tier == "sampled":
            if sig.num_detectors + sig.num_observables <= self.exact_ml_bits and sig.words == 1:
                p, _ = exact_ml_failure(sig, self.exact_ml_bits)
                out["p_fail"] = p
                out["decoder"] = "exact_ml"
            else:
                r = sample_failures(dem, sig, "lookup", self.shots, self.seed, self.min_failures, self.max_shots)
                out["p_fail"] = r["p_fail"]
                out["decoder"] = "lookup"
                out["sampling"] = r
        elif tier in ("bposd", "tesseract"):
            r = sample_failures(dem, sig, tier, self.shots, self.seed, self.min_failures, self.max_shots)
            out["p_fail"] = r["p_fail"]
            out["decoder"] = tier
            out["sampling"] = r
        else:
            raise ValueError(tier)
        out["p_round"] = per_round(out["p_fail"], rounds)
        out["seconds"] = round(time.perf_counter() - t0, 4)
        return out

    def evaluate(self, code: StabilizerCode, target_distance: int | None = None, tier: str | None = None, use_cache: bool = True) -> MemoryResult:
        """Evaluate ``code``; ``rounds`` defaults to ``target_distance``
        (else the code's exact distance when ``rounds`` is ``None``)."""
        tier = self.tier if tier is None else tier
        rounds = self.rounds
        if rounds is None:
            rounds = target_distance if target_distance is not None else code_distance(code)
        key = (code_key(code), tier, rounds)
        if use_cache and key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        t0 = time.perf_counter()
        trials = self.schedule_trials if self.order == "random" else 1
        per, p_round = None, None
        for s in range(self.seed, self.seed + trials):
            # the gate order is a property of the code, shared by the bases
            orders = hook_orders(code, None, s, interleave=self.extraction != "batched", flags=self.flags) if self.order == "hook" else None
            cand = {b: self.evaluate_basis(code, b, rounds, tier, s, orders) for b in self.bases}
            p = float(sum(cand[b]["p_round"] for b in self.bases))
            if p_round is None or p < p_round:
                per, p_round = cand, p
                for b in self.bases:
                    per[b]["order_seed"] = s
        res = MemoryResult(tier, rounds, self.bases, per, p_round, round(time.perf_counter() - t0, 4))
        self.evaluations += 1
        if use_cache:
            self.cache[key] = res
        return res


# --------------------------------------------------------------------------
# environment reward
# --------------------------------------------------------------------------
class MemoryReward:
    """Environment reward with the memory term (module docstring).

    Use as ``CodeDiscoveryEnv(reward_fn=r)``; the environment adopts
    ``r.success_fn`` unless a ``success_fn`` is given explicitly.

    Parameters
    ----------
    objective
        :class:`MemoryObjective` that scores a terminal code.
    target_distance
        Distance a state must reach before the memory term is added.
    weight
        Multiplier of the memory term ``log10(p_ref / p_round)``.
    p_ref
        Reference per-round failure probability (term zero at ``p_ref``).
    clip
        Bound on the log ratio before weighting.
    p_floor
        Lower bound on ``p_round`` inside the logarithm.
    """

    def __init__(
        self,
        objective: MemoryObjective,
        target_distance: int,
        weight: float = 0.1,
        p_ref: float = 1e-2,
        clip: float = 3.0,
        p_floor: float = 1e-9,
    ):
        self.objective = objective
        self.d = int(target_distance)
        self.weight = float(weight)
        self.p_ref = float(p_ref)
        self.clip = float(clip)
        self.p_floor = float(p_floor)
        self.last_success = None
        self.terminal_calls = 0

    def term(self, code: StabilizerCode) -> float:
        p = max(self.objective.evaluate(code, self.d).p_round, self.p_floor)
        v = math.log10(self.p_ref / p)
        return self.weight * max(-self.clip, min(self.clip, v))

    def __call__(self, tab: np.ndarray, k: int) -> np.ndarray:
        d = batched_distance(tab, k, self.d - 1)
        pad = low_weight_stabilizer_penalty(tab, k, 1)
        r = np.minimum(d, self.d) / float(self.d) - 1.0 + pad
        succ = (d >= self.d) & (pad == 0.0)
        for b in np.flatnonzero(succ):
            code = StabilizerCode.from_tableau(tab, k, int(b))
            r[b] += self.term(code)
            self.terminal_calls += 1
        self.last_success = succ
        return r

    def success_fn(self, tab, k, r):
        if self.last_success is not None and self.last_success.shape == r.shape:
            return self.last_success
        return r >= 0.0


def make_memory_reward(objective: MemoryObjective, target_distance: int, **kw) -> Callable:
    """:class:`MemoryReward` as a reward callable for the environment."""
    return MemoryReward(objective, target_distance, **kw)
