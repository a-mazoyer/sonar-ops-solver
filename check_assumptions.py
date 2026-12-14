#!/usr/bin/env python3
"""check_assumptions.py -- test the solver's rule assumptions against real games.

Point it at a directory of completed save files:

    python3 check_assumptions.py saves/

Test 1 (no-touching): purely logical, needs only one game to find a violation.
Test 2 (uniformity):  Monte Carlo, needs roughly 100 completed games to have
                      any useful power.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics
from collections import Counter

from battleship_solver import Board, random_uniform_layout, fmt_cell, SUNK


def load_completed(path: str):
    """Return (n, fleet, ships) for a finished game, or None."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    n = int(data["size"])
    fleet = sorted((int(x) for x in data["fleet"]), reverse=True)
    board = Board(n, fleet, list("".join(data["grid"])))
    ships = [sorted(c) for c in board.clusters(SUNK)]
    if sorted((len(s) for s in ships), reverse=True) != fleet:
        return None  # not a completed operation
    return n, fleet, ships


# --------------------------------------------------------------------------- #
#  Test 1: do distinct ships ever touch?
# --------------------------------------------------------------------------- #


def test_touching(games) -> int:
    violations = 0
    for path, (n, fleet, ships) in games:
        owner = {}
        for t, ship in enumerate(ships):
            for x in ship:
                owner[x] = t
        _, nb8, _ = __import__("battleship_solver").neighbours(n)
        seen = set()
        for x, t in owner.items():
            for y in nb8[x]:
                u = owner.get(y)
                if u is not None and u != t and (min(t, u), max(t, u)) not in seen:
                    seen.add((min(t, u), max(t, u)))
                    violations += 1
                    print(f"  TOUCH in {os.path.basename(path)}: " f"ships at {fmt_cell(x, n)} and {fmt_cell(y, n)}")
    return violations


# --------------------------------------------------------------------------- #
#  Test 2: is placement uniform?
# --------------------------------------------------------------------------- #


def stats_of(n: int, ships) -> dict:
    """Summary statistics sensitive to the usual departures from uniformity."""
    edge = sum(1 for s in ships if any(x // n in (0, n - 1) or x % n in (0, n - 1) for x in s))
    cents = [(statistics.mean(x // n for x in s), statistics.mean(x % n for x in s)) for s in ships]
    gaps = []
    for i in range(len(cents)):
        for j in range(i + 1, len(cents)):
            gaps.append(max(abs(cents[i][0] - cents[j][0]), abs(cents[i][1] - cents[j][1])))
    horiz = sum(1 for s in ships if len({x // n for x in s}) == 1)
    return {"edge_ships": edge, "mean_separation": statistics.mean(gaps) if gaps else 0.0, "horizontal_ships": horiz}


def test_uniformity(games, trials: int, rng: random.Random):
    keys = ["edge_ships", "mean_separation", "horizontal_ships"]
    obs = {k: statistics.mean(stats_of(n, ships)[k] for _, (n, _, ships) in games) for k in keys}
    null = {k: [] for k in keys}
    print(f"  simulating {trials} parallel sets of {len(games)} games...")
    for t in range(trials):
        acc = {k: [] for k in keys}
        for _, (n, fleet, _) in games:
            lay = random_uniform_layout(n, fleet, rng, sweeps=60)
            if lay is None:
                continue
            s = stats_of(n, [sorted(p.cells) for p in lay])
            for k in keys:
                acc[k].append(s[k])
        for k in keys:
            if acc[k]:
                null[k].append(statistics.mean(acc[k]))
    print(f'  {"statistic":<20} {"observed":>10} {"uniform":>10} ' f'{"sd":>8} {"p":>8}')
    worst = 1.0
    for k in keys:
        if not null[k]:
            continue
        mu = statistics.mean(null[k])
        sd = statistics.pstdev(null[k]) or 1e-9
        more = sum(1 for v in null[k] if abs(v - mu) >= abs(obs[k] - mu))
        p = (more + 1) / (len(null[k]) + 1)
        worst = min(worst, p)
        flag = "  <-- suspicious" if p < 0.05 else ""
        print(f"  {k:<20} {obs[k]:>10.3f} {mu:>10.3f} {sd:>8.3f} " f"{p:>8.3f}{flag}")
    return worst


# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="directory or glob of save files")
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    pattern = os.path.join(a.path, "*.json") if os.path.isdir(a.path) else a.path
    games = []
    skipped = 0
    for path in sorted(glob.glob(pattern)):
        try:
            g = load_completed(path)
        except (OSError, ValueError, KeyError):
            g = None
        if g is None:
            skipped += 1
        else:
            games.append((path, g))

    print(f"{len(games)} completed game(s), {skipped} skipped\n")
    if not games:
        return

    configs = Counter((n, tuple(f)) for _, (n, f, _) in games)
    for (n, f), c in sorted(configs.items()):
        print(f"  {n}x{n} fleet {list(f)}: {c} game(s)")

    print("\nTest 1: do distinct ships ever touch?")
    v = test_touching(games)
    if v == 0:
        print(f"  no violations in {len(games)} game(s) " f"-- consistent with the no-touching rule")
        print("  (absence of evidence; 20+ games with crowded grids is a " "reasonable bar)")
    else:
        print(f"  !! {v} violation(s): the no-touching rule does NOT hold.")
        print("  !! The halo deductions are unsound. Do not use the solver " "until they are disabled.")

    print("\nTest 2: is placement uniform over legal layouts?")
    if len(games) < 30:
        print(f"  only {len(games)} game(s); this test needs ~100 to be " f"informative. Running anyway.")
    worst = test_uniformity(games, a.trials, random.Random(a.seed))
    print(f"\n  smallest p-value {worst:.3f}; with three statistics, treat " f"p < 0.02 as real evidence of bias.")


if __name__ == "__main__":
    main()
