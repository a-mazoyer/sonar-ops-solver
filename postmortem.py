#!/usr/bin/env python3
"""postmortem.py -- replay a finished save file and grade every shot.

Two independent analyses per move:

  * the GRADING analysis, run at a profile you choose (--profile / --accurate),
    which produces the probabilities and the exact-regret verdict;
  * the AS-PLAYED analysis (--as-played), run at the settings recorded inside
    the save file, which reproduces what the solver actually saw at the time.

Grading accuracy and reproduction fidelity are different goals, so they get
different settings.  Raising the grading profile never changes what the solver
did; it only changes how much of the game can be given a provable verdict.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections import Counter
from dataclasses import fields, replace

from battleship_solver import (
    Analysis,
    Board,
    Settings,
    analyse,
    build_index,
    enumerate_layouts,
    forced_cells,
    fmt_cell,
    gibbs_marginals,
    load_game,
    parity_filter,
    parse_cell,
    propagate,
    apply_shot,
    recommend,
    solve_endgame,
    bits,
    UNKNOWN,
    WATER,
    HIT,
    SUNK,
    PROFILES,
    _Abort,
)

# --------------------------------------------------------------------------- #
#  Analysis profiles
# --------------------------------------------------------------------------- #


def build_settings(profile: str, overrides: dict) -> Settings:
    st = Settings()
    for k, v in PROFILES[profile].items():
        setattr(st, k, v)
    # parity and rollout are inert for grading; force them off so that the
    # grading analysis is never narrowed by a search heuristic.
    st.parity = False
    st.rollout = False
    st.max_seconds = 0.0  # grading is node-bounded, hence reproducible
    for k, v in overrides.items():
        if v is not None:
            setattr(st, k, v)
    return st


def describe(st: Settings, label: str) -> str:
    return (
        f"{label:<10} exact_limit={st.exact_limit:,} "
        f"node_limit={st.node_limit:,} samples={st.samples:,} "
        f"chains={st.chains} solve_limit={st.solve_limit:,} "
        f"parity={st.parity} rollout={st.rollout}"
    )


# --------------------------------------------------------------------------- #
#  Memory-safe analysis for grading
# --------------------------------------------------------------------------- #


def analyse_graded(board: Board, st: Settings, rng: random.Random, collect_cap: int) -> Analysis:
    """Like analyse(), but counts first and materialises layouts only if few.

    A large exact_limit with collect=True can consume gigabytes.  The marginals
    come from a counting pass; the explicit layout list -- needed by the exact
    regret calculation -- is built only when it will actually fit.
    """
    cl, idx = build_index(board)
    rem = board.remaining()
    N = board.n**2
    if not rem:
        return Analysis(rem, cl, idx, [0.0] * N, True, 1, [], set(), True, "finished")

    forced = forced_cells(board, cl, idx, rem)
    counts, leaves, complete, _ = enumerate_layouts(board, cl, idx, rem, limit=st.exact_limit, node_limit=st.node_limit, collect=False)

    if complete and leaves == 0:
        return Analysis(rem, cl, idx, [0.0] * N, True, 0, [], forced, False, "contradiction")

    if complete:
        layouts = None
        if leaves <= collect_cap:
            counts, leaves, complete, layouts = enumerate_layouts(
                board, cl, idx, rem, limit=st.exact_limit, node_limit=st.node_limit, collect=True
            )
        marg = [c / leaves for c in counts]
        for i in range(N):
            if counts[i] == leaves and board.grid[i] == UNKNOWN:
                forced.add(i)
        src = f"exact ({leaves:,} layouts" + ("" if layouts is not None else ", not materialised") + ")"
        return Analysis(rem, cl, idx, marg, True, leaves, layouts, forced, True, src)

    marg, kept, kept_layouts = gibbs_marginals(board, cl, idx, rem, st, rng)
    if marg is None:
        return analyse(board, st, rng)
    return Analysis(rem, cl, idx, marg, False, None, kept_layouts, forced, True, f"Gibbs ({kept:,} samples)")


# --------------------------------------------------------------------------- #
#  Why was this cell chosen?
# --------------------------------------------------------------------------- #


def explain(board: Board, an: Analysis, st: Settings, cells, top: int = 8):
    n, g = board.n, board.grid
    rem = an.rem
    k = min(rem) if rem else 0
    unknown = [i for i in range(n * n) if g[i] == UNKNOWN]
    forced = {i for i in an.forced if g[i] == UNKNOWN}
    open_cluster = bool(an.clusters)

    print(f"    belief source      : {an.source}")
    print(f"    remaining fleet    : {sorted(rem.elements(), reverse=True)}")
    print(f"    open hit clusters  : " f'{[[fmt_cell(x, n) for x in c] for c in an.clusters] or "none"}')
    print(f"    certain-hit cells  : " f'{sorted(fmt_cell(i, n) for i in forced) or "none"}')

    pool = [i for i in unknown if an.marg[i] > 1e-12] or unknown
    filt = pool
    if not open_cluster and st.parity and k >= 2:
        filt = parity_filter(board, pool, an.marg, rem)
        cls = {(i // n + i % n) % k for i in filt}
        print(f"    parity filter      : ACTIVE, k={k}, class {sorted(cls)} " f"-> {len(filt)}/{len(pool)} candidates")
    else:
        print(f"    parity filter      : inactive")

    for i in sorted(pool, key=lambda x: -an.marg[x])[:top]:
        tags = []
        if i in forced:
            tags.append("CERTAIN")
        if i not in filt:
            tags.append("cut by parity")
        nbu = sum(1 for j in board.nb4[i] if g[j] == UNKNOWN)
        print(f"      {fmt_cell(i, n):>4}  p={an.marg[i]:.4f}  " f'unknown-neighbours={nbu}  {" ".join(tags)}')

    for tok in cells:
        i = parse_cell(tok, n)
        if i is None:
            print(f"    {tok}: unparseable")
            continue
        nbu = sum(1 for j in board.nb4[i] if g[j] == UNKNOWN)
        print(
            f"    {fmt_cell(i, n)}: state={g[i]!r} p={an.marg[i]:.4f} "
            f'residue={(i // n + i % n) % k if k else "-"} '
            f"in-parity={i in filt} certain={i in forced} "
            f"unknown-neighbours={nbu}"
        )


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser(description="Replay a save file and grade every shot.")
    ap.add_argument("file")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="default", help="analysis profile used for GRADING (default: default)")
    ap.add_argument(
        "--as-played", action="store_true", help="also recompute the solver choice using the settings " "stored in the save file"
    )
    ap.add_argument("--collect-cap", type=int, default=200_000, help="max layouts held in memory for the regret search")
    ap.add_argument("--grade-nodes", type=int, default=None, help="node budget for the exact regret search")
    # individual overrides, applied after the profile
    for name in ("exact_limit", "node_limit", "samples", "chains", "burn", "thin", "solve_limit", "solve_nodes"):
        ap.add_argument("--" + name.replace("_", "-"), type=int, default=None)
    ap.add_argument("--why", type=int, help="dump full context at this move")
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    profile = a.profile
    overrides = {n: getattr(a, n) for n in ("exact_limit", "node_limit", "samples", "chains", "burn", "thin", "solve_limit", "solve_nodes")}
    grade_st = build_settings(profile, overrides)
    grade_nodes = a.grade_nodes or grade_st.solve_nodes

    # load_game overwrites the Settings it is handed with the ones recorded in
    # the file, so give it a scratch object: the result is exactly the profile
    # the game was played at.
    play_st = Settings()
    final, msgs = load_game(a.file, play_st)

    n, fleet = final.n, final.fleet
    moves = [m for m in final.moves if m.get("kind") == "shot"]
    if not moves:
        print("no move history in this save; only the final grid can be checked")
        return

    print(describe(grade_st, "grading:"))
    if a.as_played:
        print(describe(play_st, "as played:"))
    else:
        print("as played: (not reproduced; pass --as-played)")
    print(f"\nboard {n}x{n}, fleet {fleet}, {len(moves)} shots")
    print(f"unavoidable minimum {sum(fleet)}, wasted {len(moves) - sum(fleet)}\n")

    board = Board(n, fleet)
    total_regret = 0.0
    graded = unresolved = disagree_grade = disagree_play = 0
    t_start = time.time()

    for k, mv in enumerate(moves, 1):
        cell = parse_cell(str(mv["cell"]), n)
        res = mv["result"]
        rng_g = random.Random(a.seed * 1000 + k)  # per-move, reproducible
        an_g = analyse_graded(board, grade_st, rng_g, a.collect_cap)
        rec_g, _ = recommend(board, an_g, grade_st, random.Random(a.seed + k))

        p = an_g.marg[cell] if cell is not None else float("nan")
        mark = "" if an_g.exact else "~"  # ~ means sampled
        line = f'{k:3d}. {str(mv["cell"]):>4} {res:<5} p={mark}{p:.3f}'

        if a.as_played:
            rng_p = random.Random(a.seed * 7919 + k)
            an_p = analyse_graded(board, play_st, rng_p, a.collect_cap)
            rec_p, _ = recommend(board, an_p, play_st, random.Random(a.seed + k))
            if rec_p is not None and rec_p != cell:
                disagree_play += 1
                line += f"  [as-played solver: {fmt_cell(rec_p, n)}]"

        if rec_g is not None and rec_g != cell:
            disagree_grade += 1
            line += f"  [{profile} solver: {fmt_cell(rec_g, n)}]"

        if an_g.layouts and len(an_g.layouts) <= grade_st.solve_limit:
            vb = solve_endgame(board, an_g.layouts, an_g.marg, grade_nodes)
            vp = solve_endgame(board, an_g.layouts, an_g.marg, grade_nodes, force=cell)
            if vb and vp:
                regret = vp[0] - vb[0]
                total_regret += max(0.0, regret)
                graded += 1
                line += f"  | optimal={vb[0]:.3f} played={vp[0]:.3f} " f"regret={regret:+.3f}"
                if regret > 1e-6:
                    line += "  <-- SUBOPTIMAL"
            else:
                unresolved += 1
                line += "  | (search budget exhausted)"
        else:
            unresolved += 1
            why = "too many layouts" if an_g.exact else "posterior only sampled"
            line += f"  | (no verdict: {why})"

        print(line)
        if a.why == k:
            explain(board, an_g, grade_st, a.cells)
        apply_shot(board, cell, res)

    print(f"\nprofile          : {profile}")
    print(f"moves graded     : {graded}/{len(moves)}  ({unresolved} unresolved)")
    print(f"provable regret  : {total_regret:.3f} expected shots")
    if a.as_played:
        print(f"as-played solver disagreed with the log at {disagree_play} move(s) " f"(should be 0 if you followed every recommendation)")
    print(f"{profile} solver would have deviated at {disagree_grade} move(s)")
    print(f"elapsed          : {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
