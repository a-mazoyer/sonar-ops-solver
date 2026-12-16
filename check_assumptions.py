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
from pathlib import Path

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
#  Test 3: are ships biased towards the edges?
# --------------------------------------------------------------------------- #


def p_touch_border_lone(n: int, s: int) -> float:
    """Exact P(a single ship of length s touches the border), no other ships.

    Placements: 2n(n-s+1).  Those avoiding the border lie in the (n-2)^2 core.
    """
    total = 2 * n * (n - s + 1)
    if total <= 0:
        return float("nan")
    span = (n - 2) - s + 1
    inner = 2 * (n - 2) * span if (n > 2 and span > 0) else 0
    return 1.0 - inner / total


def ship_touches_border(n: int, cells) -> bool:
    return any(x // n in (0, n - 1) or x % n in (0, n - 1) for x in cells)


def ship_border_distance(n: int, cells) -> int:
    """Chebyshev distance from the ship to the nearest wall (0 = touching)."""
    return min(min(x // n, n - 1 - x // n, x % n, n - 1 - x % n) for x in cells)


def edge_stats(n: int, ships) -> dict:
    """Per-ship-length statistics for one layout."""
    out: dict = {}
    for cells in ships:
        s = len(cells)
        rec = out.setdefault(s, {"touch": 0, "dist": 0, "count": 0})
        rec["touch"] += ship_touches_border(n, cells)
        rec["dist"] += ship_border_distance(n, cells)
        rec["count"] += 1
    return out


def test_edge_bias(games, trials: int, rng: random.Random):
    """Pooled test for an excess of ships touching the grid border.

    The per-configuration table that preceded this was fragmented into groups
    of one or two ships, where no test has power and most p-values cannot even
    get small.  Here every ship contributes to one statistic, and the null is
    the same corpus re-simulated under uniform layouts.
    """
    # ---- observed ---------------------------------------------------- #
    obs_touch = obs_dist = 0
    n_ships = 0
    by_len_obs: dict = {}
    for _, (n, fleet, ships) in games:
        for cells in ships:
            t = ship_touches_border(n, cells)
            d = ship_border_distance(n, cells)
            obs_touch += t
            obs_dist += d
            n_ships += 1
            rec = by_len_obs.setdefault(len(cells), [0, 0, 0])
            rec[0] += t
            rec[1] += d
            rec[2] += 1
    if not n_ships:
        print("  no ships to analyse")
        return 1.0

    # ---- null: re-simulate the whole corpus, `trials` times ------------ #
    null_touch, null_dist = [], []
    by_len_null: dict = {}
    print(f"  simulating {trials} replicas of the {len(games)}-game corpus...")
    for _ in range(trials):
        tt = dd = cc = 0
        per: dict = {}
        for _, (n, fleet, _) in games:
            lay = random_uniform_layout(n, fleet, rng, sweeps=80)
            if lay is None:
                continue
            for p in lay:
                t = ship_touches_border(n, p.cells)
                tt += t
                dd += ship_border_distance(n, p.cells)
                cc += 1
                r = per.setdefault(p.size, [0, 0])
                r[0] += t
                r[1] += 1
        if cc != n_ships:
            continue  # incomplete replica; discard
        null_touch.append(tt)
        null_dist.append(dd)
        for s, (t, c) in per.items():
            by_len_null.setdefault(s, []).append(t / c)

    if len(null_touch) < 30:
        print(f"  only {len(null_touch)} usable replicas; cannot test")
        return 1.0

    mu = statistics.mean(null_touch)
    sd = statistics.pstdev(null_touch) or 1e-9
    z = (obs_touch - mu) / sd
    hi = (sum(1 for v in null_touch if v >= obs_touch) + 1) / (len(null_touch) + 1)
    lo = (sum(1 for v in null_touch if v <= obs_touch) + 1) / (len(null_touch) + 1)

    mu_d = statistics.mean(null_dist)
    sd_d = statistics.pstdev(null_dist) or 1e-9

    print(f"\n  POOLED over all {n_ships} ships")
    print(f"    touching the border : {obs_touch} observed " f"({obs_touch / n_ships:.1%})")
    print(f"    uniform expectation : {mu:.1f} +/- {sd:.1f} " f"({mu / n_ships:.1%})")
    print(f"    z = {z:+.2f}   p(excess) = {hi:.3f}   p(deficit) = {lo:.3f}")
    print(f"    mean distance to wall: {obs_dist / n_ships:.2f} observed, " f"{mu_d / n_ships:.2f} +/- {sd_d / n_ships:.2f} uniform")

    # detectable effect size at ~80% power, two-sided
    mde = 2.8 * sd / n_ships
    print(f"    with {n_ships} ships this test can detect an excess of about " f"{mde:.1%}")

    # ---- per ship length ----------------------------------------------- #
    print(f"\n  BY SHIP LENGTH")
    print(f'    {"len":>4} {"ships":>6} {"observed":>9} {"uniform":>9} ' f'{"z":>7} {"p":>7}')
    for s in sorted(by_len_obs, reverse=True):
        t, d, c = by_len_obs[s]
        draws = by_len_null.get(s, [])
        if len(draws) < 30:
            continue
        m = statistics.mean(draws)
        sdev = statistics.pstdev(draws) or 1e-9
        o = t / c
        pz = (o - m) / sdev
        pp = (sum(1 for v in draws if v >= o) + 1) / (len(draws) + 1)
        flag = "  <-- excess" if pp < 0.05 else ""
        print(f"    {s:>4} {c:>6} {o:>9.3f} {m:>9.3f} {pz:>+7.2f} " f"{pp:>7.3f}{flag}")

    return min(hi, lo)


def report_baselines(games):
    """Descriptive only: how much edge-hugging the rules alone produce."""
    configs: dict = {}
    for _, (n, fleet, ships) in games:
        configs.setdefault((n, tuple(fleet)), 0)
        configs[(n, tuple(fleet))] += 1
    print(f'  {"grid":>6} {"fleet":<16} {"games":>6} {"len":>4} ' f'{"lone":>7}')
    for (n, fleet), g in sorted(configs.items()):
        shown = set()
        for s in sorted(set(fleet), reverse=True):
            label = f"{n}x{n}" if s not in shown else ""
            print(f"  {label:>6} {str(list(fleet)):<16} {g:>6} {s:>4} " f"{p_touch_border_lone(n, s):>7.3f}")
            shown.add(s)


# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="save file, glob, or directory to search recursively")
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = Path(a.path)
    if root.is_dir():
        paths = (str(p) for p in root.rglob("*.json") if p.is_file())
    elif root.is_file():
        paths = [str(root)]
    else:
        paths = (p for p in glob.iglob(a.path, recursive=True) if os.path.isfile(p))
    games = []
    skipped = 0
    for path in sorted(paths):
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

    print("\nTest 3: are ships biased towards the edges?")
    print("  Baselines -- P(a lone ship of this length touches the border):")
    report_baselines(games)
    w3 = test_edge_bias(games, a.trials, random.Random(a.seed + 1))
    print(f"\n  pooled p-value {w3:.3f}")
    print("  Reminder: a high observed rate is EXPECTED. Ships are extended")
    print("  objects, and the no-touching rule makes wall positions cheaper in")
    print("  free space, so uniform placement already hugs the edges. Only an")
    print('  excess over the "uniform" column is evidence of generator bias.')


if __name__ == "__main__":
    main()
