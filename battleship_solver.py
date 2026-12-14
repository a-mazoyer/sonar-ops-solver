#!/usr/bin/env python3
"""
battleship_solver.py -- an interactive, online Battleship solver.

The solver plays the role of the *shooter*. You (or another program) act as the
oracle: the solver names a cell, you reply hit / miss / sunk.

Rules assumed
-------------
  * square board, n x n
  * known fleet: a multiset of boat sizes, every size >= 2
  * boats are straight horizontal or vertical segments
  * no two boats touch, not even diagonally
  * a boat sinks when all of its cells have been shot (so its size is known)
  * board drawn uniformly at random from all legal layouts
  * goal: destroy every boat in as few shots as possible

Since every boat cell must eventually be shot,
      total shots = sum(fleet)            <- unavoidable
                  + number of misses      <- the only thing a policy controls
so the solver minimises expected misses.

Cell states in the grid
-----------------------
  '.'  unknown
  '~'  water (shot and missed, OR deduced by the solver)
  'X'  hit, boat not yet sunk
  '#'  part of a destroyed boat

Save format: JSON, see save_game().  The grid is authoritative: a saved game
can be edited by hand, and sunk boats are re-derived from the '#' clusters.

Usage
-----
  python3 battleship_solver.py                       # asks for board + fleet
  python3 battleship_solver.py --size 10 --fleet 5,4,3,2,2
  python3 battleship_solver.py --load game.json
  python3 battleship_solver.py --size 10 --fleet 5,4,3,2,2 --bench 50
Type 'help' at the prompt for the command list.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, fields, asdict, replace

# --------------------------------------------------------------------------- #
#  Constants and small helpers
# --------------------------------------------------------------------------- #

UNKNOWN, WATER, HIT, SUNK = ".", "~", "X", "#"
VALID_CHARS = (UNKNOWN, WATER, HIT, SUNK)
NAMES = {UNKNOWN: "unknown", WATER: "water", HIT: "hit", SUNK: "sunk"}

_NB_CACHE: dict[int, tuple[list, list, list]] = {}


def neighbours(n: int):
    """Return (nb4, nb8, diag) adjacency lists for an n x n grid, cached."""
    if n in _NB_CACHE:
        return _NB_CACHE[n]
    nb4, nb8, diag = [], [], []
    for r in range(n):
        for c in range(n):
            a, b, d = [], [], []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        j = rr * n + cc
                        b.append(j)
                        if dr == 0 or dc == 0:
                            a.append(j)
                        else:
                            d.append(j)
            nb4.append(a)
            nb8.append(b)
            diag.append(d)
    _NB_CACHE[n] = (nb4, nb8, diag)
    return _NB_CACHE[n]


def bits(mask: int):
    """Iterate over the set bit positions of an integer."""
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def row_label(r: int, n: int) -> str:
    return chr(ord("A") + r) if n <= 26 else str(r + 1)


def fmt_cell(i: int, n: int) -> str:
    r, c = divmod(i, n)
    return f"{row_label(r, n)}{c + 1}" if n <= 26 else f"{r + 1},{c + 1}"


def parse_cell(tok: str, n: int) -> int | None:
    """Accept 'B5', 'b5', '2,5', '2 5' (row, col; both 1-based)."""
    tok = tok.strip().replace(" ", "")
    m = re.fullmatch(r"([A-Za-z])(\d+)", tok)
    if m and n <= 26:
        r = ord(m.group(1).upper()) - ord("A")
        c = int(m.group(2)) - 1
    else:
        m = re.fullmatch(r"(\d+)[,;x:](\d+)", tok)
        if not m:
            return None
        r = int(m.group(1)) - 1
        c = int(m.group(2)) - 1
    if 0 <= r < n and 0 <= c < n:
        return r * n + c
    return None


def parse_fleet(text: str) -> list[int]:
    """Accept '5,4,3,3,2' or '5 4 3 3 2' or '5,4,3x2,2'."""
    out: list[int] = []
    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)[xX*](\d+)", tok)
        if m:
            out.extend([int(m.group(1))] * int(m.group(2)))
        else:
            out.append(int(tok))
    return out


class _Abort(Exception):
    """Raised to unwind a search that hit a budget."""


class Deadline:
    """A monotonic wall-clock budget, shareable across nested searches."""

    __slots__ = ("t_end",)

    def __init__(self, seconds: float | None = None):
        self.t_end = None if not seconds or seconds <= 0 else time.monotonic() + seconds

    def expired(self) -> bool:
        return self.t_end is not None and time.monotonic() >= self.t_end

    def remaining(self) -> float:
        if self.t_end is None:
            return math.inf
        return max(0.0, self.t_end - time.monotonic())

    def split(self, frac: float) -> "Deadline":
        """A sub-budget worth `frac` of what is left."""
        d = Deadline()
        if self.t_end is not None:
            d.t_end = time.monotonic() + self.remaining() * frac
        return d


# --------------------------------------------------------------------------- #
#  Settings
# --------------------------------------------------------------------------- #


@dataclass
class Settings:
    exact_limit: int = 500_000  # max layouts enumerated exactly per analysis
    node_limit: int = 20_000_000  # search nodes allowed for that enumeration
    samples: int = 4000  # Gibbs samples kept when exact is impossible
    chains: int = 3  # independent Gibbs chains
    burn: int = 400  # burn-in steps per chain
    thin: int = 3  # keep one state every `thin` steps
    parity: bool = False  # restrict hunt shots to a min-size lattice
    rollout: bool = False  # one-step rollout of the quick base policy
    rollout_width: int = 5  # candidates evaluated by rollout
    rollout_games: int = 24  # simulations per candidate
    solve_limit: int = 2_000  # max layouts for endgame expectimax
    solve_nodes: int = 5_000_000  # node budget for expectimax
    collect_cap: int = 8_000
    max_seconds: float = 3.0  # 0 or negative = no time limit
    color: bool = True


PROFILES: dict[str, dict] = {
    "fast": dict(
        exact_limit=20_000,
        node_limit=1_000_000,
        samples=2_000,
        chains=2,
        burn=200,
        thin=2,
        solve_limit=200,
        solve_nodes=500_000,
        rollout=False,
        parity=True,
        max_seconds=0.75,
    ),
    "default": dict(  # your current settings
        exact_limit=500_000,
        node_limit=20_000_000,
        samples=4_000,
        chains=3,
        burn=400,
        thin=3,
        solve_limit=2_000,
        solve_nodes=5_000_000,
        rollout=False,
        parity=False,
        max_seconds=3.0,
    ),
    "accurate": dict(  # interactive: a few seconds per move
        exact_limit=4_000_000,
        node_limit=400_000_000,
        samples=60_000,
        chains=8,
        burn=5_000,
        thin=8,
        solve_limit=25_000,
        solve_nodes=300_000_000,
        rollout=True,
        rollout_width=8,
        rollout_games=200,
        parity=False,
        max_seconds=20.0,
    ),
    "exhaustive": dict(  # offline grading: minutes per move
        exact_limit=40_000_000,
        node_limit=4_000_000_000,
        samples=250_000,
        chains=16,
        burn=20_000,
        thin=16,
        solve_limit=300_000,
        solve_nodes=4_000_000_000,
        rollout=True,
        rollout_width=16,
        rollout_games=1_000,
        parity=False,
        max_seconds=0,
    ),
}


def apply_profile(st: Settings, profile: str):
    """Override the default settings with a named profile."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}")
    for f in fields(st):
        if f.name in PROFILES[profile]:
            setattr(st, f.name, PROFILES[profile][f.name])


def derive(board: Board, st: Settings) -> Settings:
    """Per-position caps. Pure: never mutates the user's Settings."""
    n = board.n
    cells = n * n
    rem = board.remaining()
    crowding = sum(s + 1 for s in rem.elements()) / max(1, cells)
    out = replace(st)  # a copy

    # memory guard: the only hard cap a deadline cannot provide
    out.collect_cap = max(st.solve_limit, 4 * st.rollout_games)

    if cells <= 49:  # 3x3 .. 7x7
        out.exact_limit = min(st.exact_limit, 2_000_000)
        out.solve_limit = max(st.solve_limit, 100_000)
    elif cells <= 81:  # 8x8, 9x9
        out.solve_limit = max(st.solve_limit, 40_000)
    else:  # 10x10
        out.exact_limit = min(st.exact_limit, 4_000_000)
        out.samples = max(st.samples, 100_000)
        out.chains = max(st.chains, 10)

    if crowding > 0.45:  # read from st, assigned once
        out.solve_limit = st.solve_limit * 4
    return out


# --------------------------------------------------------------------------- #
#  Board
# --------------------------------------------------------------------------- #


class Board:
    def __init__(self, n: int, fleet: list[int], grid=None):
        self.n = n
        self.fleet = sorted(fleet, reverse=True)
        self.grid = list(grid) if grid is not None else [UNKNOWN] * (n * n)
        self.nb4, self.nb8, self.diag = neighbours(n)
        self.moves: list[dict] = []
        self.undo: list[tuple] = []

    # -- basic queries ------------------------------------------------------ #

    def copy(self) -> "Board":
        b = Board(self.n, self.fleet, self.grid)
        b.moves = list(self.moves)
        return b

    def snapshot(self):
        return ("".join(self.grid), [dict(m) for m in self.moves])

    def restore(self, snap):
        self.grid = list(snap[0])
        self.moves = [dict(m) for m in snap[1]]

    def push_undo(self):
        self.undo.append(self.snapshot())
        if len(self.undo) > 400:
            self.undo.pop(0)

    def clusters(self, ch: str = HIT) -> list[list[int]]:
        """4-connected components of cells equal to `ch` (= partial boats)."""
        seen: set[int] = set()
        out: list[list[int]] = []
        g = self.grid
        for i, v in enumerate(g):
            if v == ch and i not in seen:
                comp, stack = [], [i]
                seen.add(i)
                while stack:
                    j = stack.pop()
                    comp.append(j)
                    for k in self.nb4[j]:
                        if g[k] == ch and k not in seen:
                            seen.add(k)
                            stack.append(k)
                out.append(sorted(comp))
        return out

    def cluster_at(self, i: int, ch: str = HIT) -> list[int]:
        comp, stack, seen = [], [i], {i}
        while stack:
            j = stack.pop()
            comp.append(j)
            for k in self.nb4[j]:
                if self.grid[k] == ch and k not in seen:
                    seen.add(k)
                    stack.append(k)
        return sorted(comp)

    def sunk_sizes(self) -> Counter:
        return Counter(len(c) for c in self.clusters(SUNK))

    def remaining(self) -> Counter:
        rem = Counter(self.fleet) - self.sunk_sizes()
        return Counter({s: c for s, c in rem.items() if c > 0})

    def counts(self):
        shots = sum(1 for m in self.moves if m.get("kind") == "shot")
        hits = sum(1 for m in self.moves if m.get("kind") == "shot" and m.get("result") in ("hit", "sunk"))
        return shots, hits, shots - hits


# --------------------------------------------------------------------------- #
#  Placements
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Placement:
    size: int
    cells: tuple
    cmask: int  # bitmask of the boat's own cells
    bmask: int  # cells plus 8-neighbourhood (what it blocks for others)
    clus: int  # bitmask of hit-clusters it covers
    anchor: int  # smallest cell index, used for canonical ordering


def build_index(board: Board):
    """All placements of every remaining size that are legal on their own.

    Legality here means: inside the board, no cell is water or sunk, no cell of
    the 8-halo is a ship cell (no-touching rule), and the placement is not
    already fully shot (it would have sunk).  Note that the halo test forces a
    placement overlapping a hit-cluster to contain that cluster entirely.
    """
    n, g = board.n, board.grid
    cl = board.clusters(HIT)
    cid = {x: t for t, comp in enumerate(cl) for x in comp}
    rem = board.remaining()
    idx: dict[int, list[Placement]] = {}
    for s in sorted(rem):
        lst: list[Placement] = []
        for r in range(n):
            for c in range(n):
                for dr, dc in ((0, 1), (1, 0)):
                    if s == 1 and (dr, dc) == (1, 0):
                        continue
                    if r + dr * (s - 1) >= n or c + dc * (s - 1) >= n:
                        continue
                    cells = tuple((r + dr * k) * n + (c + dc * k) for k in range(s))
                    if any(g[x] in (WATER, SUNK) for x in cells):
                        continue
                    cs = set(cells)
                    halo: set[int] = set()
                    for x in cells:
                        halo.update(board.nb8[x])
                    halo -= cs
                    if any(g[h] in (HIT, SUNK) for h in halo):
                        continue
                    nhits = sum(1 for x in cells if g[x] == HIT)
                    if nhits == s:  # would already have sunk
                        continue
                    cmask = 0
                    for x in cells:
                        cmask |= 1 << x
                    bmask = cmask
                    for h in halo:
                        bmask |= 1 << h
                    clus = 0
                    for x in cells:
                        if g[x] == HIT:
                            clus |= 1 << cid[x]
                    lst.append(Placement(s, cells, cmask, bmask, clus, cells[0]))
        idx[s] = lst
    return cl, idx


# --------------------------------------------------------------------------- #
#  Exact enumeration of consistent layouts
# --------------------------------------------------------------------------- #


def enumerate_layouts(
    board,
    cl,
    idx,
    rem,
    *,
    limit=10**9,
    node_limit=10**9,
    collect=True,
    shuffle=False,
    first_only=False,
    rng=None,
    deadline=None,
    stats=None,
):
    """Enumerate layouts of the remaining fleet consistent with the board.

    Returns (counts, nleaves, complete, layouts).  `counts[i]` is the number of
    enumerated layouts occupying cell i; `complete` says whether the enumeration
    finished within the budgets.  Boats of equal size are placed in increasing
    anchor order so that every layout is generated exactly once.
    """
    n = board.n
    N = n * n
    allmask = (1 << N) - 1
    nclus = len(cl)
    full = (1 << nclus) - 1
    counts = [0] * N
    layouts: list | None = [] if collect else None
    st = {"leaves": 0, "nodes": 0, "complete": True, "found": False, "reason": "ok"}

    by_clus: list[list[Placement]] = [[] for _ in range(nclus)]
    for s, lst in idx.items():
        for p in lst:
            m = p.clus
            while m:
                b = m & -m
                by_clus[b.bit_length() - 1].append(p)
                m ^= b

    def leaf(chosen):
        st["leaves"] += 1
        if collect:
            layouts.append(tuple(chosen))
        for p in chosen:
            for x in p.cells:
                counts[x] += 1
        st["found"] = True
        if first_only or st["leaves"] >= limit:
            st["reason"] = "first" if first_only else "layouts"
            raise _Abort

    def rec_free(k, blocked, min_anchor, free, chosen):
        st["nodes"] += 1
        if st["nodes"] > node_limit:
            st["reason"] = "nodes"
            raise _Abort
        if deadline is not None and not (st["nodes"] & 0x3FF) and deadline.expired():
            st["reason"] = "time"
            raise _Abort
        if k == len(free):
            leaf(chosen)
            return
        s = free[k]
        if (allmask & ~blocked).bit_count() < sum(free[k:]):
            return
        lo = min_anchor if (k > 0 and free[k - 1] == s) else -1
        cands = [p for p in idx[s] if p.anchor > lo and not p.clus and not (p.cmask & blocked)]
        if shuffle:
            rng.shuffle(cands)
        for p in cands:
            chosen.append(p)
            rec_free(k + 1, blocked | p.bmask, p.anchor, free, chosen)
            chosen.pop()

    def rec_clusters(blocked, covered, pool, chosen):
        st["nodes"] += 1
        if st["nodes"] > node_limit:
            st["reason"] = "nodes"
            raise _Abort
        if deadline is not None and not (st["nodes"] & 0x3FF) and deadline.expired():
            st["reason"] = "time"
            raise _Abort
        if covered == full:
            free: list[int] = []
            for s in sorted(pool, reverse=True):
                free.extend([s] * pool[s])
            rec_free(0, blocked, -1, free, chosen)
            return
        t = ~covered & full
        t = (t & -t).bit_length() - 1
        cands = [p for p in by_clus[t] if pool.get(p.size, 0) > 0 and not (p.cmask & blocked)]
        if shuffle:
            rng.shuffle(cands)
        for p in cands:
            pool[p.size] -= 1
            chosen.append(p)
            rec_clusters(blocked | p.bmask, covered | p.clus, pool, chosen)
            chosen.pop()
            pool[p.size] += 1

    try:
        rec_clusters(0, 0, dict(rem), [])
    except _Abort:
        st["complete"] = False
    except RecursionError:
        st["complete"] = False
        st["reason"] = "recursion"
    if collect and layouts is not None:
        assert len(layouts) == st["leaves"], (
            f"leaf counter {st['leaves']} != collected {len(layouts)}; " f"leaf() is recording and aborting out of order"
        )
    if stats is not None:
        stats.update(st)
    return counts, st["leaves"], st["complete"], layouts


def random_layout(board, cl, idx, rem, rng, tries=40, deadline=None, why: dict | None = None):
    """One consistent layout, or None.  `why` receives the abort reason."""
    info: dict = {}
    for _ in range(tries):
        if deadline is not None and deadline.expired():
            info["reason"] = "time"
            break
        _, leaves, _, lay = enumerate_layouts(
            board, cl, idx, rem, collect=True, shuffle=True, first_only=True, rng=rng, node_limit=200_000, deadline=deadline, stats=info
        )
        if leaves > 0 and lay:
            return list(lay[0])
        if info.get("reason") == "ok":
            break  # searched exhaustively: truly infeasible
    if why is not None:
        why.update(info)
        if info.get("reason") == "first":
            why["reason"] = "bug"  # found a leaf yet returned nothing
    return None


# --------------------------------------------------------------------------- #
#  Gibbs sampler (used when exact enumeration is too large)
# --------------------------------------------------------------------------- #


def gibbs_marginals(board: Board, cl, idx, rem: Counter, st: Settings, rng: random.Random, deadline=None):
    """Approximate occupancy marginals by Gibbs sampling over layouts.

    One sweep relocates a single boat uniformly among the placements that keep
    the layout legal and keep every hit-cluster covered.  That kernel leaves the
    uniform distribution over layouts invariant.
    """
    N = board.n**2
    nclus = len(cl)
    full = (1 << nclus) - 1
    counts = [0] * N
    kept = 0
    kept_layouts = []
    per_chain = max(1, st.samples // max(1, st.chains))
    for ci in range(st.chains):
        sub = deadline.split(1.0 / (st.chains - ci)) if deadline else None
        boats = random_layout(board, cl, idx, rem, rng, deadline=sub)
        if boats is None:
            break  # keep whatever earlier chains produced
        if not boats:
            return [0.0] * N, 0
        steps = st.burn + per_chain * st.thin
        for step in range(steps):
            if sub is not None and not (step & 0xFF) and sub.expired():
                break
            j = rng.randrange(len(boats))
            s = boats[j].size
            others, covered = 0, 0
            for k, p in enumerate(boats):
                if k != j:
                    others |= p.bmask
                    covered |= p.clus
            need = full & ~covered
            cands = [p for p in idx[s] if not (p.cmask & others) and (p.clus & need) == need]
            if cands:
                boats[j] = rng.choice(cands)
            if step >= st.burn and (step - st.burn) % st.thin == 0:
                kept_layouts.append(tuple(boats))
                kept += 1
                for p in boats:
                    for x in p.cells:
                        counts[x] += 1
    if kept == 0:
        return None, 0, []
    return [c / kept for c in counts], kept, kept_layouts


def quick_heat(board: Board, cl, idx, rem: Counter) -> list[float]:
    """Cheap independent placement count, with a bonus for wounded boats.

    Not a true posterior, but fast; used as the rollout base policy, as the
    tiebreaker, and as a fallback if sampling fails.
    """
    N = board.n**2
    g = board.grid
    h = [0.0] * N
    for s, lst in idx.items():
        w = rem.get(s, 0)
        if not w:
            continue
        for p in lst:
            nh = sum(1 for x in p.cells if g[x] == HIT)
            weight = w * (60.0**nh)
            for x in p.cells:
                if g[x] == UNKNOWN:
                    h[x] += weight
    return h


# --------------------------------------------------------------------------- #
#  Sound deduction (propagation to fixpoint)
# --------------------------------------------------------------------------- #


def forced_cells(board: Board, cl, idx, rem: Counter) -> set[int]:
    """Cells that must be ship cells, proved locally.

    For each hit-cluster, intersect every placement that could be its boat.
    Anything in the intersection is occupied in every consistent layout.
    """
    g = board.grid
    out: set[int] = set()
    for t in range(len(cl)):
        inter = None
        for s, lst in idx.items():
            if not rem.get(s):
                continue
            for p in lst:
                if (p.clus >> t) & 1:
                    inter = p.cmask if inter is None else inter & p.cmask
        if inter:
            for i in bits(inter):
                if g[i] == UNKNOWN:
                    out.add(i)
    return out


def pocket_rule(board: Board, k: int) -> int:
    """Mark UNKNOWN cells through which no straight run of k free cells passes.

    Sound because any boat covering cell i needs k = min(remaining sizes)
    consecutive non-water, non-sunk cells in a row or column through i.
    """
    n, g = board.n, board.grid
    free = [v in (UNKNOWN, HIT) for v in g]
    hrun = [0] * (n * n)
    vrun = [0] * (n * n)
    for r in range(n):
        c = 0
        while c < n:
            if not free[r * n + c]:
                c += 1
                continue
            s = c
            while c < n and free[r * n + c]:
                c += 1
            for x in range(s, c):
                hrun[r * n + x] = c - s
    for c in range(n):
        r = 0
        while r < n:
            if not free[r * n + c]:
                r += 1
                continue
            s = r
            while r < n and free[r * n + c]:
                r += 1
            for y in range(s, r):
                vrun[y * n + c] = r - s
    changed = 0
    for i in range(n * n):
        if g[i] == UNKNOWN and max(hrun[i], vrun[i]) < k:
            g[i] = WATER
            changed += 1
    return changed


def propagate(board: Board) -> int:
    """Mark every cell that provably cannot hold a boat.  Returns #new water."""
    n, g = board.n, board.grid
    N = n * n
    total = 0
    while True:
        changed = 0
        # R1/R3: diagonals of any ship cell are water; sunk boats reveal the
        #        whole 8-halo.
        for i, v in enumerate(g):
            if v == HIT:
                for j in board.diag[i]:
                    if g[j] == UNKNOWN:
                        g[j] = WATER
                        changed += 1
            elif v == SUNK:
                for j in board.nb8[i]:
                    if g[j] == UNKNOWN:
                        g[j] = WATER
                        changed += 1
        # R2: once two hits are collinear the orientation is known.
        for comp in board.clusters(HIT):
            if len(comp) >= 2:
                horizontal = len({x // n for x in comp}) == 1
                for x in comp:
                    r, c = divmod(x, n)
                    perp = [(r - 1, c), (r + 1, c)] if horizontal else [(r, c - 1), (r, c + 1)]
                    for rr, cc in perp:
                        if 0 <= rr < n and 0 <= cc < n and g[rr * n + cc] == UNKNOWN:
                            g[rr * n + cc] = WATER
                            changed += 1
        # R4a: cheap run-length pocket rule
        rem = board.remaining()
        if rem:
            changed += pocket_rule(board, min(rem))
        if changed:  # re-run the cheap rules before the costly one
            total += changed
            continue
        # R4b: a cell is water unless some remaining boat can legally cover it.
        cl, idx = build_index(board)
        rem = board.remaining()
        if rem:
            maxc = 0
            for lst in idx.values():
                for p in lst:
                    mc = p.clus.bit_count()
                    if mc > maxc:
                        maxc = mc
            # If every boat can touch at most one cluster and there are exactly
            # as many boats as clusters, no boat is free: only cluster-covering
            # placements are possible.
            free_possible = (sum(rem.values()) - len(cl)) > 0 or maxc >= 2
            cover = 0
            for s, lst in idx.items():
                if not rem.get(s):
                    continue
                for p in lst:
                    if p.clus or free_possible:
                        cover |= p.cmask
            for i in range(N):
                if g[i] == UNKNOWN and not ((cover >> i) & 1):
                    g[i] = WATER
                    changed += 1
        else:
            for i in range(N):
                if g[i] == UNKNOWN:
                    g[i] = WATER
                    changed += 1
        total += changed
        if changed == 0:
            return total


# --------------------------------------------------------------------------- #
#  Analysis = belief state
# --------------------------------------------------------------------------- #


@dataclass
class Analysis:
    rem: Counter
    clusters: list
    idx: dict
    marg: list[float]
    exact: bool
    total: int | None  # exact layout count, if known
    layouts: list | None
    forced: set
    feasible: bool
    source: str
    eff: Settings | None = None  # last field, default -> positional calls still work


def analyse(board: Board, st: Settings, rng: random.Random, deadline: Deadline | None = None) -> Analysis:
    eff = derive(board, st)
    dl = deadline or Deadline(eff.max_seconds)
    cl, idx = build_index(board)
    rem = board.remaining()
    N = board.n**2
    if not rem:
        return Analysis(rem, cl, idx, [0.0] * N, True, 1, [], set(), True, "finished", eff)

    forced = forced_cells(board, cl, idx, rem)

    # Phase 1: counting pass, half the budget, no layouts retained.
    info: dict = {}
    counts, leaves, complete, _ = enumerate_layouts(
        board, cl, idx, rem, limit=eff.exact_limit, node_limit=eff.node_limit, collect=False, deadline=dl.split(0.5), stats=info
    )

    if complete and leaves == 0:
        return Analysis(rem, cl, idx, [0.0] * N, True, 0, [], forced, False, "contradiction", eff)

    if complete:
        layouts = None
        if leaves <= eff.collect_cap:
            # Phase 2: materialise only if the endgame solver will use it.
            counts2, leaves2, ok2, layouts = enumerate_layouts(
                board, cl, idx, rem, limit=eff.exact_limit, node_limit=eff.node_limit, collect=True, deadline=dl.split(0.4)
            )
            if ok2:
                counts, leaves = counts2, leaves2
            else:
                layouts = None  # ran out of time; keep the counts
        marg = [c / leaves for c in counts]
        for i in range(N):
            if counts[i] == leaves and board.grid[i] == UNKNOWN:
                forced.add(i)
        src = f"exact ({leaves:,} layouts" + ("" if layouts is not None else ", not materialised") + ")"
        return Analysis(rem, cl, idx, marg, True, leaves, layouts, forced, True, src, eff)

    # Phase 3: sampling with whatever is left.
    marg, kept, kept_layouts = gibbs_marginals(board, cl, idx, rem, eff, rng, deadline=dl.split(0.9))
    if marg is None:
        h = quick_heat(board, cl, idx, rem)
        tot = sum(h) or 1.0
        marg = [min(1.0, x / tot * sum(rem.elements())) for x in h]
        return Analysis(rem, cl, idx, marg, False, None, None, forced, True, "heuristic heat map (no time to sample)", eff)
    return Analysis(
        rem,
        cl,
        idx,
        marg,
        False,
        None,
        kept_layouts,
        forced,
        True,
        f"Gibbs ({kept:,} samples, stopped by " f'{info.get("reason", "?")})',
        eff,
    )


# --------------------------------------------------------------------------- #
#  Endgame: exact expectimax over the remaining game
# --------------------------------------------------------------------------- #


def solve_endgame(board: Board, layouts, marg, node_budget: int, force: int | None = None, deadline: Deadline | None = None):
    """Optimal play over an explicit, exhaustive layout set.

    Returns (E[remaining shots], best_cell), or None if a budget ran out.
    Layout sets are represented as integer bitmasks, so grouping a node's
    candidates by observation is a handful of word-parallel operations rather
    than a scan over the set; and the memo key is O(1) because a group is
    fully determined by (cells shot, any one member).
    """
    N = board.n**2
    L = []  # per-layout union of ship cells
    for lay in layouts:
        m = 0
        for p in lay:
            m |= p.cmask
        L.append(m)
    nL = len(L)

    occ = [0] * N  # occ[c] = layouts occupying c
    for j, m in enumerate(L):
        for c in bits(m):
            occ[c] |= 1 << j

    # boats_at[c] = [(boat cellmask, layouts whose boat through c is that mask)]
    boats_at: list[dict] = [dict() for _ in range(N)]
    for j, lay in enumerate(layouts):
        for p in lay:
            for c in p.cells:
                boats_at[c][p.cmask] = boats_at[c].get(p.cmask, 0) | (1 << j)
    boats_at = [list(d.items()) for d in boats_at]

    shot0 = 0
    for i, v in enumerate(board.grid):
        if v != UNKNOWN:
            shot0 |= 1 << i

    memo: dict = {}
    nodes = [0]

    def done(idsm: int, shot: int) -> bool:
        for j in bits(idsm):
            if L[j] & ~shot:
                return False
        return True

    def solve(idsm: int, shot: int, forced_cell: int | None = None):
        if done(idsm, shot):
            return 0.0, None
        rep = (idsm & -idsm).bit_length() - 1  # canonical member
        key = (shot, rep)
        if forced_cell is None:
            hit = memo.get(key)
            if hit is not None:
                return hit
        nodes[0] += 1
        if nodes[0] > node_budget:
            raise _Abort
        if deadline is not None and not (nodes[0] & 0x3FF) and deadline.expired():
            raise _Abort

        total = idsm.bit_count()

        def branch(c: int) -> float:
            ns = shot | (1 << c)
            groups: dict = {}
            miss = idsm & ~occ[c]
            if miss:
                groups[("m",)] = miss
            for bmask, lb in boats_at[c]:
                sel = idsm & lb
                if not sel:
                    continue
                k = ("s", bmask.bit_count()) if not (bmask & ~ns) else ("h",)
                groups[k] = groups.get(k, 0) | sel
            v = 1.0
            for g in groups.values():
                v += g.bit_count() / total * solve(g, ns)[0]
            return v

        if forced_cell is not None:
            return branch(forced_cell), forced_cell

        common = ~0
        union = 0
        for j in bits(idsm):
            common &= L[j]
            union |= L[j]
        common &= ~shot
        if common:  # Lemma 2: a free shot
            c = (common & -common).bit_length() - 1
            memo[key] = (branch(c), c)
            return memo[key]

        union &= ~shot
        best, bestc = math.inf, None
        for c in sorted(bits(union), key=lambda x: -marg[x]):
            v = branch(c)
            if v < best:
                best, bestc = v, c
        memo[key] = (best, bestc)
        return memo[key]

    try:
        return solve((1 << nL) - 1, shot0, force)
    except (_Abort, RecursionError):
        return None


def exact_endgame(board: Board, an: Analysis, st: Settings, deadline=None):
    if not an.exact or not an.layouts:
        return None
    if not (1 <= len(an.layouts) <= st.solve_limit):
        return None
    return solve_endgame(board, an.layouts, an.marg, st.solve_nodes, deadline=deadline)


# --------------------------------------------------------------------------- #
#  Policies
# --------------------------------------------------------------------------- #


def parity_filter(board: Board, cands: list[int], marg, rem: Counter) -> list[int]:
    """Keep only one residue class of (r+c) mod k, k = smallest boat left.

    Every placement of a k-boat covers k consecutive cells and therefore meets
    every residue class, so no boat can hide from a single class.
    """
    k = min(rem) if rem else 0
    if k < 2:
        return cands
    n = board.n
    best_b, best_v = 0, -1.0
    for b in range(k):
        v = sum(marg[i] for i in cands if ((i // n + i % n) % k) == b)
        if v > best_v:
            best_b, best_v = b, v
    sub = [i for i in cands if ((i // n + i % n) % k) == best_b]
    return sub or cands


def choose_quick(board: Board, rng: random.Random, parity: bool = True):
    """Fast base policy: forced cells, then weighted placement heat."""
    cl, idx = build_index(board)
    rem = board.remaining()
    if not rem:
        return None
    g = board.grid
    forced = [i for i in forced_cells(board, cl, idx, rem) if g[i] == UNKNOWN]
    if forced:
        return max(forced, key=lambda i: max((len(c) for c in cl if any(j in board.nb4[i] for j in c)), default=0))
    h = quick_heat(board, cl, idx, rem)
    cands = [i for i in range(board.n**2) if g[i] == UNKNOWN and h[i] > 0]
    if not cands:
        cands = [i for i in range(board.n**2) if g[i] == UNKNOWN]
        if not cands:
            return None
    if parity and not cl:
        cands = parity_filter(board, cands, h, rem)
    m = max(h[i] for i in cands)
    best = [i for i in cands if h[i] >= m - 1e-9]
    return rng.choice(best)


def recommend(board: Board, an: Analysis, st: Settings, rng: random.Random):
    """Return (cell, reason) or (None, reason)."""
    st = an.eff or st
    g, n = board.grid, board.n
    if not an.rem:
        return None, "all boats destroyed"
    if not an.feasible:
        return None, "the observations are contradictory -- check the board or undo"

    unknown = [i for i in range(n * n) if g[i] == UNKNOWN]
    if not unknown:
        return None, "no unknown cells left"

    # 1. guaranteed hits cost nothing and may sink a boat: take them first
    f = [i for i in an.forced if g[i] == UNKNOWN]
    if f:

        def sink_pot(i):
            return max((len(c) for c in an.clusters if any(j in c for j in board.nb4[i])), default=0)

        return max(f, key=sink_pot), "certain hit (occupied in every consistent layout)"

    # 2. exact optimal play once the belief is small enough
    res = exact_endgame(board, an, st, deadline=Deadline(st.max_seconds * 0.4))
    if res and res[1] is not None:
        v, c = res
        return c, f"provably optimal continuation, E[remaining shots] = {v:.2f}"

    cands = [i for i in unknown if an.marg[i] > 1e-12] or unknown

    # 3. optional one-step rollout of the quick base policy
    if st.rollout and an.layouts:
        top = sorted(cands, key=lambda i: -an.marg[i])[: st.rollout_width]
        if len(top) > 1:
            best, bestv = None, math.inf
            for c in top:
                tot = 0.0
                for _ in range(st.rollout_games):
                    lay = rng.choice(an.layouts)
                    tot += simulate_from(board, lay, first=c, rng=rng, parity=st.parity)
                v = tot / st.rollout_games
                if v < bestv:
                    best, bestv = c, v
            if best is not None:
                return best, f"rollout: E[remaining shots] ~ {bestv:.2f}"

    # 4. greedy on the posterior (myopic expected cost of a shot is 1 - p)
    if not an.clusters and st.parity and not an.exact:
        cands = parity_filter(board, cands, an.marg, an.rem)

    def nb_unknown(i):
        return sum(1 for j in board.nb4[i] if g[j] == UNKNOWN)

    def tiebreak(i):
        # expected number of placements eliminated if this shot misses
        loss = 0.0
        for s, lst in an.idx.items():
            w = an.rem.get(s, 0)
            if w:
                loss += w * sum(1 for p in lst if (p.cmask >> i) & 1)
        return loss

    best = max(cands, key=lambda i: (round(an.marg[i], 6), tiebreak(i), nb_unknown(i), -i))
    return best, f"highest hit probability, p = {an.marg[best]:.3f}"


# --------------------------------------------------------------------------- #
#  Simulation (for rollout, self-test and benchmarking)
# --------------------------------------------------------------------------- #


def layout_boats(layout) -> list[set[int]]:
    return [set(p.cells) for p in layout]


def simulate_from(board: Board, layout, first: int | None, rng: random.Random, parity: bool = True, limit: int | None = None) -> int:
    """Play out the quick policy against `layout`; return the number of shots."""
    sim = board.copy()
    boats = layout_boats(layout)
    alive = [set(b) for b in boats]
    shots = 0
    cap = limit or sim.n * sim.n + 10
    cell = first
    while shots < cap:
        if not any(alive):
            break
        if cell is None:
            cell = choose_quick(sim, rng, parity)
            if cell is None:
                break
        shots += 1
        on = next((k for k, b in enumerate(boats) if cell in b), None)
        if on is None:
            sim.grid[cell] = WATER
        else:
            sim.grid[cell] = HIT
            alive[on].discard(cell)
            if not alive[on]:
                for x in boats[on]:
                    sim.grid[x] = SUNK
        propagate(sim)
        cell = None
    return shots


def random_uniform_layout(n: int, fleet: list[int], rng: random.Random, sweeps: int = 200, deadline=None, why=None):
    """A (near) uniform random legal layout: one valid layout, then Gibbs."""
    b = Board(n, fleet)
    cl, idx = build_index(b)
    rem = b.remaining()
    boats = random_layout(b, cl, idx, rem, rng, tries=200, deadline=deadline, why=why)
    if boats is None:
        return None
    for _ in range(sweeps * max(1, len(boats))):
        j = rng.randrange(len(boats))
        s = boats[j].size
        others = 0
        for k, p in enumerate(boats):
            if k != j:
                others |= p.bmask
        cands = [p for p in idx[s] if not (p.cmask & others)]
        if cands:
            boats[j] = rng.choice(cands)
    return boats


def self_play(n: int, fleet: list[int], st: Settings, rng: random.Random, full: bool = False, verbose: bool = False):
    """Solver vs a random board.  Returns (shots, misses)."""
    layout = random_uniform_layout(n, fleet, rng)
    if layout is None:
        raise ValueError("cannot place that fleet on that board")
    boats = layout_boats(layout)
    alive = [set(b) for b in boats]
    board = Board(n, fleet)
    shots = 0
    while any(alive) and shots < n * n + 10:
        if full:
            an = analyse(board, st, rng)
            cell, _ = recommend(board, an, st, rng)
        else:
            cell = choose_quick(board, rng, st.parity)
        if cell is None:
            break
        shots += 1
        on = next((k for k, b in enumerate(boats) if cell in b), None)
        if on is None:
            board.grid[cell] = WATER
            res = "miss"
        else:
            board.grid[cell] = HIT
            alive[on].discard(cell)
            res = "hit"
            if not alive[on]:
                for x in boats[on]:
                    board.grid[x] = SUNK
                res = f"SUNK {len(boats[on])}"
        board.moves.append({"kind": "shot", "cell": cell, "result": "miss" if on is None else "hit"})
        propagate(board)
        if verbose:
            print(f"  {shots:3d}  {fmt_cell(cell, n):>4}  {res}")
    return shots, shots - sum(len(b) for b in boats)


# --------------------------------------------------------------------------- #
#  Rendering
# --------------------------------------------------------------------------- #


class Ink:
    def __init__(self, on: bool):
        self.on = on and sys.stdout.isatty()

    def __call__(self, s: str, code: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.on else s


def _cellfield(text, w: int) -> str:
    """Centre `text` in a field of exactly w characters.

    Header labels and cell bodies both go through this, which is what keeps
    the columns aligned; the padding bias (extra space on the left) only has
    to be consistent, not any particular value.
    """
    s = str(text)
    if len(s) >= w:
        return s[:w]
    left = (w - len(s) + 1) // 2
    return " " * left + s + " " * (w - len(s) - left)


def render(board: Board, marg=None, rec: int | None = None, heat: bool = False, color: bool = True) -> str:
    n, g = board.n, board.grid
    ink = Ink(color)
    rw = max(len(row_label(r, n)) for r in range(n))
    # wide enough for the longest column label and for a bracketed body:
    #   normal mode bodies are '.', '[.]'      -> 3
    #   heat   mode bodies are '100', '[100]'  -> 5
    w = max(5, len(str(n)) + 2) if heat else max(3, len(str(n)) + 1)
    gutter = " " * (rw + 2)

    head = gutter + "".join(_cellfield(c + 1, w) for c in range(n))
    rule = gutter + "-" * (n * w)
    out = [head, rule]
    for r in range(n):
        lab = row_label(r, n)
        line = [f"{lab:>{rw}} |"]
        for c in range(n):
            i = r * n + c
            ch = g[i]
            if heat and ch == UNKNOWN:
                p = marg[i] if marg else 0.0
                body = str(round(p * 100)) if p >= 0.005 else ("+" if p > 0 else ".")
            else:
                body = ch
            if i == rec:
                body = f"[{body}]"
            cell = _cellfield(body, w)
            code = {WATER: "34", HIT: "1;31", SUNK: "90"}.get(ch)
            if i == rec:
                code = "1;33"  # single code, so no nested escapes
            if code:
                cell = ink(cell, code)
            line.append(cell)
        out.append("".join(line) + f" {lab}")
        # trailing label mirrors the leading one, useful on wide boards
    out.append(rule)
    out.append(head)
    return "\n".join(out)


def status(board: Board, an: Analysis | None, rec: int | None, reason: str) -> str:
    n = board.n
    shots, hits, misses = board.counts()
    rem = board.remaining()
    sunk = board.sunk_sizes()
    lines = []
    lines.append("Fleet     : " + " ".join(str(s) for s in board.fleet))
    lines.append("Destroyed : " + (" ".join(str(s) for s in sorted(sunk.elements(), reverse=True)) or "-"))
    lines.append("Remaining : " + (" ".join(str(s) for s in sorted(rem.elements(), reverse=True)) or "-"))
    waste = misses
    lines.append(
        f"Shots     : {shots}  (hits {hits}, misses {misses})   " f"wasted so far: {waste}   unavoidable total: {sum(board.fleet)}"
    )
    if an is not None:
        if an.total is not None:
            lines.append(f"Belief    : {an.total:,} consistent layouts [{an.source}]")
        else:
            lines.append(f"Belief    : too many to enumerate [{an.source}]")
        if not an.feasible:
            lines.append("!! CONTRADICTION: no layout matches these observations.")
    if rec is not None:
        lines.append(f">> SHOOT  : {fmt_cell(rec, n)}   ({reason})")
    elif reason:
        lines.append(f">> {reason}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Validation, save, load
# --------------------------------------------------------------------------- #


MIN_SIZE, MAX_SIZE = 3, 10
MIN_SHIP, MAX_SHIP = 2, 5


def validate_config(n: int, fleet: list[int], strict: bool = True) -> list[str]:
    """Check a grid size and fleet against the confirmed Boom Beach ranges."""
    msgs = []
    if not fleet:
        msgs.append("the fleet is empty")
    if strict and not (MIN_SIZE <= n <= MAX_SIZE):
        msgs.append(f"grid size {n} is outside the confirmed range " f"{MIN_SIZE}-{MAX_SIZE}")
    for s in sorted(set(fleet)):
        if strict and not (MIN_SHIP <= s <= MAX_SHIP):
            msgs.append(f"ship length {s} is outside the confirmed range " f"{MIN_SHIP}-{MAX_SHIP}")
        if s > n:
            msgs.append(f"a ship of length {s} does not fit on a {n}x{n} grid")
    # crude capacity bound under the no-touching rule: each ship of length s
    # consumes at least s cells plus a separating gap along its own axis
    need = sum(s + 1 for s in fleet)
    if need > (n + 1) * ((n + 1) // 2):
        msgs.append(f"fleet {sorted(fleet, reverse=True)} is unlikely to fit " f"on a {n}x{n} grid; the solver will confirm by search")
    return msgs


def validate(board: Board) -> list[str]:
    probs = []
    n = board.n
    for ch in board.grid:
        if ch not in VALID_CHARS:
            probs.append(f"invalid grid character {ch!r}")
            return probs
    fleet = Counter(board.fleet)
    sunk = board.sunk_sizes()
    if sunk - fleet:
        probs.append(f"destroyed boats {sorted(sunk.elements())} are not a " f"sub-multiset of the fleet {sorted(fleet.elements())}")
    for ch, label in ((SUNK, "destroyed"), (HIT, "hit")):
        for comp in board.clusters(ch):
            rows = {x // n for x in comp}
            cols = {x % n for x in comp}
            if len(rows) > 1 and len(cols) > 1:
                probs.append(f"{label} group at {fmt_cell(comp[0], n)} is not a straight line")
    rem = board.remaining()
    if rem:
        mx = max(rem)
        for comp in board.clusters(HIT):
            if len(comp) >= mx:
                probs.append(
                    f"hit group at {fmt_cell(comp[0], n)} has {len(comp)} cells "
                    f"but the largest remaining boat is {mx} "
                    f"(an unsunk boat must have at least one unshot cell)"
                )
    # different boats must not touch
    groups = board.clusters(HIT) + board.clusters(SUNK)
    owner = {}
    for t, comp in enumerate(groups):
        for x in comp:
            owner[x] = t
    for x, t in owner.items():
        for y in board.nb8[x]:
            if y in owner and owner[y] != t:
                probs.append(f"two different boats touch at {fmt_cell(x, n)}/{fmt_cell(y, n)}")
                break
    return probs


def _ensure_parent(path: str) -> str:
    """Expand the path and create any missing parent directories."""
    path = os.path.abspath(os.path.expanduser(path))
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


def save_game(board: Board, st: Settings, path: str) -> str:
    """Write the game atomically, creating directories as needed.

    Returns the absolute path actually written.
    """
    n = board.n
    data = {
        "format": "battleship-solver/1",
        "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "size": n,
        "fleet": board.fleet,
        "grid": ["".join(board.grid[r * n : (r + 1) * n]) for r in range(n)],
        "legend": {".": "unknown", "~": "water", "X": "hit", "#": "destroyed"},
        "moves": board.moves,
        "undo": [s[0] for s in board.undo[-50:]],
        "settings": asdict(st),
    }
    path = _ensure_parent(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)  # atomic: never leaves a half-written save
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def load_game(path: str, st: Settings) -> tuple[Board, list[str], str]:
    path = os.path.abspath(os.path.expanduser(path))
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    n = int(data["size"])
    fleet = [int(x) for x in data["fleet"]]
    rows = data["grid"]
    if len(rows) != n or any(len(r) != n for r in rows):
        raise ValueError("grid shape does not match size")
    board = Board(n, fleet, list("".join(rows)))
    board.moves = data.get("moves", [])
    board.undo = [(g, []) for g in data.get("undo", [])]
    for k, v in (data.get("settings") or {}).items():
        if hasattr(st, k):
            setattr(st, k, v)
    msgs = validate(board)
    added = propagate(board)
    msgs.append(f"loaded {path}: {added} further cell(s) deduced to be water " f"by the solver rules")
    return board, msgs, path


# --------------------------------------------------------------------------- #
#  Applying a shot
# --------------------------------------------------------------------------- #


def apply_shot(board: Board, cell: int, result: str) -> list[str]:
    msgs = []
    n, g = board.n, board.grid
    board.push_undo()
    if g[cell] != UNKNOWN:
        msgs.append(f"note: {fmt_cell(cell, n)} was already marked {NAMES[g[cell]]}")
    if result == "miss":
        g[cell] = WATER
    else:
        g[cell] = HIT
        if result == "sunk":
            comp = board.cluster_at(cell, HIT)
            size = len(comp)
            rem = board.remaining()
            if rem.get(size, 0) <= 0:
                msgs.append(f"!! warning: a boat of size {size} just sank but none " f"of that size was left ({sorted(rem.elements())})")
            for x in comp:
                g[x] = SUNK
            msgs.append(f"boat of size {size} destroyed")
    board.moves.append({"kind": "shot", "cell": fmt_cell(cell, n), "result": result})
    added = propagate(board)
    if added:
        msgs.append(f"{added} cell(s) deduced to be water")
    probs = validate(board)
    msgs.extend("!! " + p for p in probs)
    return msgs


# --------------------------------------------------------------------------- #
#  Interactive shell
# --------------------------------------------------------------------------- #

HELP = """
Commands
  show | board              redraw the board with the recommended shot
  heat                      redraw showing hit probabilities (%) per cell
  hint | suggest            recompute and show the recommended shot
  top [k]                   list the k most promising cells (default 8)
  prob <cell>               probability that a given cell holds a boat

  hit | h                   report the recommended shot as a hit
  miss | m                  report it as a miss
  sunk | s                  report it as a hit that destroyed the boat
  shoot <cell> <h|m|s>      report a shot at a cell of your choosing

  mark <cell> <water|hit|unknown>   edit the board by hand
  sink <cell>               declare the hit-group containing <cell> destroyed
  undo                      undo the last board change
  check                     validate the board and re-run the deduction rules

  save [file] | load <file> | autosave <file|off>
  new <size> <fleet>        start a new game, e.g.  new 10 5,4,3,3,2
  set [option value]        show or change solver settings
  sim [--v]                 solver plays one random board (self-test)
  bench <games> [--full]    statistics over many random boards
  help | quit

Cell format: B5 (rows are letters when the board is at most 26 wide),
or  row,col  with 1-based numbers, e.g. 2,5.
"""


class Shell:
    def __init__(self, board: Board, st: Settings, rng: random.Random):
        self.board = board
        self.st = st
        self.rng = rng
        self.an: Analysis | None = None
        self.rec: int | None = None
        self.reason = ""
        self.savefile: str | None = None
        self.autosave: bool = False
        self.dirty = True
        self.pending: list[str] = []

    # -- helpers ------------------------------------------------------------ #

    def refresh(self):
        if not self.dirty:
            return
        t0 = time.time()
        self.an = analyse(self.board, self.st, self.rng)
        if self.an.exact and self.an.feasible:
            extra = 0
            for i in range(self.board.n**2):
                if self.board.grid[i] == UNKNOWN and self.an.marg[i] == 0.0:
                    self.board.grid[i] = WATER
                    extra += 1
            if extra:
                self.pending.append(f"{extra} further cell(s) proved empty by exact enumeration")
                self.an = analyse(self.board, self.st, self.rng)
        self.rec, self.reason = recommend(self.board, self.an, self.st, self.rng)
        self.elapsed = time.time() - t0
        self.dirty = False

    def draw(self, heat=False):
        self.refresh()
        print()
        print(render(self.board, self.an.marg if self.an else None, self.rec, heat=heat, color=self.st.color))
        print()
        print(status(self.board, self.an, self.rec, self.reason))
        if self.board.remaining() == Counter():
            shots, hits, misses = self.board.counts()
            print(f"\n*** All boats destroyed in {shots} shots " f"({misses} wasted). ***")
        self.flush_notices()
        print()

    def touch(self):
        self.dirty = True
        if not self.autosave:
            return
        try:
            p = save_game(self.board, self.st, self.savefile)
            self.pending.append(f"autosaved -> {p}")
        except OSError as e:
            bad = self.savefile or "<unknown>"
            self.autosave = False
            self.pending.append(f"!! AUTOSAVE FAILED for {bad}: {e}")
            self.pending.append("!! autosave is now OFF -- fix the path, then re-enable it " 'with "autosave <file>"')

    def flush_notices(self):
        if self.pending:
            for m in self.pending:
                print("  " + m)
            self.pending.clear()

    def report(self, msgs):
        for m in msgs:
            print("  " + m)

    # -- command loop ------------------------------------------------------- #

    def run(self):
        self.draw()
        while True:
            try:
                line = input("solver> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not line:
                continue
            parts = line.split()
            cmd, args = parts[0].lower(), parts[1:]
            try:
                if not self.dispatch(cmd, args):
                    return
            except Exception as e:  # keep the session alive
                print(f"error: {type(e).__name__}: {e}")

    def dispatch(self, cmd, args) -> bool:
        b, st = self.board, self.st
        n = b.n

        if cmd in ("quit", "exit", "q"):
            return False
        if cmd in ("help", "?"):
            print(HELP)
        elif cmd in ("show", "board", "b"):
            self.draw()
        elif cmd == "heat":
            self.draw(heat=True)
        elif cmd in ("hint", "suggest", "rec"):
            self.dirty = True
            self.draw()
            print(f"  (analysis took {self.elapsed:.2f}s)")
        elif cmd == "top":
            self.refresh()
            k = int(args[0]) if args else 8
            cells = [i for i in range(n * n) if b.grid[i] == UNKNOWN]
            cells.sort(key=lambda i: -self.an.marg[i])
            for i in cells[:k]:
                print(f"  {fmt_cell(i, n):>4}  p = {self.an.marg[i]:.3f}")
        elif cmd == "prob":
            self.refresh()
            i = parse_cell(args[0], n) if args else None
            if i is None:
                print("  usage: prob <cell>")
            else:
                print(f"  {fmt_cell(i, n)}: state={NAMES[b.grid[i]]}, " f"p(boat)={self.an.marg[i]:.4f}")
        elif cmd in ("hit", "h", "miss", "m", "sunk", "s", "sank"):
            self.refresh()
            if self.rec is None:
                print('  no recommendation to answer; use "shoot <cell> <h|m|s>"')
            else:
                res = {"h": "hit", "hit": "hit", "m": "miss", "miss": "miss", "s": "sunk", "sunk": "sunk", "sank": "sunk"}[cmd]
                self.report(apply_shot(b, self.rec, res))
                self.touch()
                self.draw()
        elif cmd == "shoot":
            if len(args) < 2:
                print("  usage: shoot <cell> <hit|miss|sunk>")
            else:
                i = parse_cell(args[0], n)
                res = {"h": "hit", "hit": "hit", "m": "miss", "miss": "miss", "s": "sunk", "sunk": "sunk"}.get(args[1].lower())
                if i is None or res is None:
                    print("  could not parse that cell or result")
                else:
                    self.report(apply_shot(b, i, res))
                    self.touch()
                    self.draw()
        elif cmd == "mark":
            if len(args) < 2:
                print("  usage: mark <cell> <water|hit|unknown>")
            else:
                i = parse_cell(args[0], n)
                ch = {"water": WATER, "w": WATER, "hit": HIT, "h": HIT, "unknown": UNKNOWN, "u": UNKNOWN}.get(args[1].lower())
                if i is None or ch is None:
                    print("  could not parse that")
                else:
                    b.push_undo()
                    b.grid[i] = ch
                    added = propagate(b)
                    self.report([f"{added} cell(s) deduced to be water"] + ["!! " + p for p in validate(b)])
                    self.touch()
                    self.draw()
        elif cmd == "sink":
            i = parse_cell(args[0], n) if args else None
            if i is None or b.grid[i] != HIT:
                print("  usage: sink <cell>, where <cell> is a hit")
            else:
                b.push_undo()
                comp = b.cluster_at(i, HIT)
                for x in comp:
                    b.grid[x] = SUNK
                self.report(
                    [f"boat of size {len(comp)} destroyed", f"{propagate(b)} cell(s) deduced to be water"]
                    + ["!! " + p for p in validate(b)]
                )
                self.touch()
                self.draw()
        elif cmd == "undo":
            if not b.undo:
                print("  nothing to undo")
            else:
                b.restore(b.undo.pop())
                self.touch()
                self.draw()
        elif cmd == "check":
            probs = validate(b)
            added = propagate(b)
            print(f"  {len(probs)} problem(s); {added} new water cell(s) deduced")
            self.report(probs)
            self.touch()
            self.draw()
        elif cmd == "save":
            path = os.path.abspath(os.path.expanduser(args[0])) if args else (self.savefile or "battleship.json")
            try:
                print(f"  saved to {save_game(b, st, path)}")
            except OSError as e:
                print(f"  could not save to {path}: {e}")
        elif cmd == "load":
            if not args:
                print("  usage: load <file>")
            else:
                nb, msgs, path = load_game(args[0], st)
                self.board = nb
                if self.autosave:
                    self.savefile = path  # keep saving to the file you opened
                    msgs.append(f"autosave now targets {path}")
                self.report(msgs)
                self.dirty = True
                self.draw()
        elif cmd == "autosave":
            if not args and self.savefile:
                self.autosave = True
                print(f"  autosaving to {self.savefile} after every change")
            elif not args or args[0].lower() == "off":
                self.autosave = False
                print("  autosave off")
            else:
                try:
                    p = save_game(b, st, args[0])
                except OSError as e:
                    print(f"  cannot use {args[0]}: {e}; autosave left off")
                else:
                    self.autosave = True
                    self.savefile = args[0]
                    print(f"  autosaving to {p} after every change")
        elif cmd == "new":
            if len(args) < 2:
                print("  usage: new <size> <fleet>, e.g. new 10 5,4,3,3,2")
            else:
                size = int(args[0])
                fleet = parse_fleet(" ".join(args[1:]))
                self.board = Board(size, fleet)
                if self.autosave:
                    self.autosave = False
                    self.savefile = None
                    print("  !! warning: autosave turned off (new game)")
                if random_uniform_layout(size, fleet, self.rng, sweeps=1) is None:
                    print("  !! warning: that fleet does not fit on that board")
                self.dirty = True
                self.draw()
        elif cmd == "set":
            if not args:
                for f in fields(st):
                    print(f"  {f.name:<14} = {getattr(st, f.name)}")
            elif len(args) >= 2 and hasattr(st, args[0]):
                name, val = args[0], args[1]
                cur = getattr(st, name)
                if isinstance(cur, bool):
                    setattr(st, name, val.lower() in ("1", "on", "true", "yes"))
                else:
                    setattr(st, name, type(cur)(val))
                print(f"  {name} = {getattr(st, name)}")
                self.dirty = True
            else:
                print("  unknown setting")
        elif cmd == "sim":
            verbose = "--v" in args or "-v" in args
            t0 = time.time()
            shots, waste = self_play(b.n, b.fleet, st, self.rng, full=("--full" in args), verbose=verbose)
            print(f"  finished in {shots} shots ({waste} wasted, " f"minimum possible {sum(b.fleet)}) in {time.time() - t0:.1f}s")
        elif cmd == "bench":
            games = int(args[0]) if args else 20
            full = "--full" in args
            res = []
            t0 = time.time()
            for k in range(games):
                shots, waste = self_play(b.n, b.fleet, st, self.rng, full=full)
                res.append((shots, waste))
                print(f"\r  game {k + 1}/{games}: {shots} shots", end="", flush=True)
            print()
            tot = [r[0] for r in res]
            wst = [r[1] for r in res]
            tot.sort()
            wst_s = sorted(wst)
            p95 = wst_s[min(len(wst_s) - 1, int(0.95 * len(wst_s)))]
            print(f'  policy        : {"full" if full else "quick"}')
            print(f"  games         : {games}   ({time.time() - t0:.1f}s)")
            print(f"  minimum shots : {sum(b.fleet)}")
            print(f"  total shots   : mean {statistics.mean(tot):.2f}, " f"median {statistics.median(tot)}, max {max(tot)}")
            print(f"  wasted shots  : mean {statistics.mean(wst):.2f}, " f"median {statistics.median(wst)}, p95 {p95}, max {max(wst)}")
        else:
            print("  unknown command; type help")
        return True


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #


def main(argv=None):
    ap = argparse.ArgumentParser(description="Interactive Battleship solver.")
    ap.add_argument("-s", "--size", type=int, help="board side length")
    ap.add_argument("-f", "--fleet", type=str, help="boat sizes, e.g. 5,4,3,3,2")
    ap.add_argument("-l", "--load", type=str, help="load a saved game")
    ap.add_argument("--autosave", type=str, help="autosave file")
    ap.add_argument(
        "-p",
        "--profile",
        type=str,
        default="default",
        help="choose a profile to override the default solver settings [fast|default|accurate|exhaustive]",
    )
    ap.add_argument("--seed", type=int, help="random seed")
    ap.add_argument("--bench", type=int, help="run N self-play games and exit")
    ap.add_argument("--full", action="store_true", help="bench with the full policy")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--no-validate", action="store_true", help="allow grid sizes and ship lengths outside the confirmed Boom Beach ranges")
    a = ap.parse_args(argv)

    st = Settings()
    apply_profile(st, a.profile)
    if a.no_color:
        st.color = False
    rng = random.Random(a.seed)
    sys.setrecursionlimit(10000)
    path = ""

    if a.load:
        board, msgs, path = load_game(a.load, st)
        for m in msgs:
            print(m)
    else:
        size = a.size
        fleet_txt = a.fleet
        if size is None:
            size = int(input("board size (n for an n x n grid): ").strip())
        if fleet_txt is None:
            fleet_txt = input("boat sizes (e.g. 5,4,3,3,2): ")
        fleet = parse_fleet(fleet_txt)
        for m in validate_config(size, fleet, strict=not a.no_validate):
            print(f"!! {m}")
        board = Board(size, fleet)
        why: dict = {}
        if random_uniform_layout(size, fleet, rng, sweeps=1, why=why) is None:
            r = why.get("reason", "?")
            if r == "ok":
                print("!! no legal layout exists for that fleet on that grid")
            elif r == "bug":
                print("!! internal error: a layout was found but not returned; " "please report this with the grid size and fleet")
            else:
                print(f"!! could not find a layout (search stopped: {r}); " f"this is a solver limitation, not an impossible fleet")
            return 1

    if a.bench:
        res = [self_play(board.n, board.fleet, st, rng, full=a.full) for _ in range(a.bench)]
        tot = [r[0] for r in res]
        wst = [r[1] for r in res]
        print(
            f"games {a.bench}  minimum {sum(board.fleet)}  "
            f"mean total {statistics.mean(tot):.2f}  "
            f"mean wasted {statistics.mean(wst):.2f}  max wasted {max(wst)}"
        )
        return 0

    sh = Shell(board, st, rng)
    if path:
        sh.savefile = path
    if a.autosave:
        try:
            print(f"autosaving to {save_game(board, st, a.autosave)}")
            sh.autosave = True
            sh.savefile = a.autosave
        except OSError as e:
            print(f"!! cannot autosave to {a.autosave}: {e} -- autosave disabled")
    sh.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
