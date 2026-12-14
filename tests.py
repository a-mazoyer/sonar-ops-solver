#!/usr/bin/env python3
"""tests.py -- regression and property tests for the sonar solver.

python3 tests.py                 # everything
python3 tests.py -v              # verbose
python3 tests.py TestSoundness   # one class
SLOW=1 python3 tests.py          # include the long property tests
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import re
import shutil
import tempfile
import unittest
from collections import Counter
from dataclasses import replace

import battleship_solver as bs
from battleship_solver import (
    Board,
    Settings,
    build_index,
    enumerate_layouts,
    propagate,
    analyse,
    recommend,
    apply_shot,
    validate,
    save_game,
    load_game,
    parse_cell,
    parse_fleet,
    render,
    random_uniform_layout,
    quick_heat,
    forced_cells,
    fmt_cell,
    UNKNOWN,
    WATER,
    HIT,
    SUNK,
)

SLOW = os.environ.get("SLOW") == "1"

# Configurations that must be feasible, kept small enough to brute force.
FEASIBLE = [(3, [3]), (3, [3, 3]), (4, [2, 2]), (5, [5]), (5, [3, 2]), (6, [4, 3, 2]), (7, [4, 3, 3, 2]), (10, [5, 4, 3, 3, 2]), (10, [2])]
INFEASIBLE = [(3, [4]), (3, [3, 3, 3]), (3, [2, 2, 2]), (4, [4, 4, 4])]
TINY = [(4, [2]), (4, [3, 2]), (4, [2, 2]), (5, [3, 2]), (5, [4, 2])]


# --------------------------------------------------------------------------- #
#  Independent reference implementation
# --------------------------------------------------------------------------- #


def ref_layouts(n: int, fleet: list[int]):
    """Brute-force enumeration, written independently of the solver.

    Places ships in fleet order over *ordered* tuples, then divides by the
    permutations of equal-length ships.  Deliberately uses sets and tuples
    rather than bitmasks so that a bug in the bitmask code cannot hide here.
    """
    out = []

    def legal(seg, occupied):
        for r, c in seg:
            if not (0 <= r < n and 0 <= c < n):
                return False
        for r, c in seg:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (r + dr, c + dc) in occupied:
                        return False
        return True

    def rec(k, occupied, acc):
        if k == len(fleet):
            out.append(tuple(acc))
            return
        s = fleet[k]
        for r in range(n):
            for c in range(n):
                for horiz in (True, False):
                    seg = [(r, c + i) if horiz else (r + i, c) for i in range(s)]
                    if legal(seg, occupied):
                        rec(k + 1, occupied | set(seg), acc + [frozenset(seg)])

    rec(0, set(), [])
    denom = 1
    for m in Counter(fleet).values():
        denom *= math.factorial(m)
    assert len(out) % denom == 0, "symmetry factor does not divide the count"
    # collapse ordered tuples to unordered layouts
    return {frozenset(t) for t in out}, len(out) // denom


def ref_marginals(n: int, fleet: list[int]):
    layouts, count = ref_layouts(n, fleet)
    marg = [0.0] * (n * n)
    for lay in layouts:
        for ship in lay:
            for r, c in ship:
                marg[r * n + c] += 1
    return [m / len(layouts) for m in marg], len(layouts)


def place(board: Board, cells: list[str], ch: str):
    for tok in cells:
        board.grid[parse_cell(tok, board.n)] = ch


def ship_cells(layout):
    out = set()
    for p in layout:
        out.update(p.cells)
    return out


# --------------------------------------------------------------------------- #
#  1. Soundness -- the test that matters most
# --------------------------------------------------------------------------- #


class TestSoundness(unittest.TestCase):
    """propagate() must never mark an occupied tile as water."""

    def _play_random(self, n, fleet, rng, shots):
        layout = random_uniform_layout(n, fleet, rng)
        self.assertIsNotNone(layout, f"{n}x{n} {fleet}: no layout generated")
        occupied = ship_cells(layout)
        boats = [set(p.cells) for p in layout]
        alive = [set(b) for b in boats]
        board = Board(n, fleet)
        for _ in range(shots):
            free = [i for i in range(n * n) if board.grid[i] == UNKNOWN]
            if not free or not any(alive):
                break
            cell = rng.choice(free)
            k = next((j for j, b in enumerate(boats) if cell in b), None)
            if k is None:
                board.grid[cell] = WATER
            else:
                board.grid[cell] = HIT
                alive[k].discard(cell)
                if not alive[k]:
                    for x in boats[k]:
                        board.grid[x] = SUNK
            propagate(board)
            for i in occupied:
                self.assertNotEqual(board.grid[i], WATER, f"{n}x{n} {fleet}: ship tile {fmt_cell(i, n)} marked water")
            for i in range(n * n):
                if board.grid[i] in (HIT, SUNK):
                    self.assertIn(i, occupied, f"{fmt_cell(i, n)} marked as ship but is water")
        return board

    def test_propagate_never_drowns_a_ship(self):
        rng = random.Random(12345)
        reps = 40 if SLOW else 8
        for n, fleet in [(5, [3, 2]), (7, [4, 3, 3, 2]), (10, [5, 4, 3, 3, 2])]:
            for _ in range(reps):
                self._play_random(n, fleet, rng, shots=n * n)

    def test_solver_play_never_drowns_a_ship(self):
        """The same property under the solver's own move choices."""
        st = Settings()
        st.max_seconds = 2.0 if hasattr(st, "max_seconds") else None
        rng = random.Random(7)
        for n, fleet in [(5, [3, 2]), (7, [4, 3, 3, 2])]:
            layout = random_uniform_layout(n, fleet, rng)
            occupied = ship_cells(layout)
            boats = [set(p.cells) for p in layout]
            alive = [set(b) for b in boats]
            board = Board(n, fleet)
            for _ in range(n * n + 5):
                if not any(alive):
                    break
                an = analyse(board, st, rng)
                cell, _ = recommend(board, an, st, rng)
                self.assertIsNotNone(cell, "solver gave up with ships afloat")
                self.assertEqual(board.grid[cell], UNKNOWN, "solver recommended an already-known tile")
                k = next((j for j, b in enumerate(boats) if cell in b), None)
                res = "miss" if k is None else "hit"
                if k is not None:
                    alive[k].discard(cell)
                    if not alive[k]:
                        res = "sunk"
                apply_shot(board, cell, res)
                for i in occupied:
                    self.assertNotEqual(board.grid[i], WATER)
            self.assertFalse(any(alive), "solver failed to sink every ship")

    def test_propagate_is_idempotent(self):
        rng = random.Random(3)
        for _ in range(20):
            n, fleet = 7, [4, 3, 3, 2]
            board = Board(n, fleet)
            for _ in range(rng.randrange(1, 15)):
                i = rng.randrange(n * n)
                if board.grid[i] == UNKNOWN:
                    board.grid[i] = WATER
            propagate(board)
            before = "".join(board.grid)
            self.assertEqual(propagate(board), 0, "propagate is not a fixpoint")
            self.assertEqual("".join(board.grid), before)

    def test_propagate_preserves_known_ship_tiles(self):
        board = Board(6, [4, 3])
        place(board, ["B2", "B3"], HIT)
        propagate(board)
        self.assertEqual(board.grid[parse_cell("B2", 6)], HIT)
        self.assertEqual(board.grid[parse_cell("B3", 6)], HIT)


# --------------------------------------------------------------------------- #
#  2. Enumeration invariants
# --------------------------------------------------------------------------- #


class TestEnumerationInvariants(unittest.TestCase):

    def _run(self, n, fleet, **kw):
        b = Board(n, fleet)
        cl, idx = build_index(b)
        info: dict = {}
        counts, leaves, done, lay = enumerate_layouts(b, cl, idx, b.remaining(), stats=info, **kw)
        return b, counts, leaves, done, lay, info

    def test_counter_matches_collected_list(self):
        """Regression: leaf() must record before it aborts."""
        rng = random.Random(0)
        for n, fleet in FEASIBLE:
            for kw in ({"limit": 1}, {"limit": 5}, {"limit": 10**9}, {"first_only": True, "shuffle": True, "rng": rng}):
                if kw.get("limit") == 10**9 and n > 6:
                    continue  # too slow to exhaust
                _, _, leaves, _, lay, _ = self._run(n, fleet, collect=True, **kw)
                self.assertGreater(leaves, 0, f"{n}x{n} {fleet} {kw}: no leaf")
                self.assertEqual(len(lay), leaves, f"{n}x{n} {fleet} {kw}: counted {leaves}, " f"collected {len(lay)}")

    def test_counts_sum_is_consistent(self):
        """sum(counts) == leaves * sum(fleet), exactly."""
        for n, fleet in [(5, [3, 2]), (6, [4, 3, 2]), (7, [4, 3, 3, 2])]:
            _, counts, leaves, _, _, _ = self._run(n, fleet, limit=500, collect=False)
            self.assertEqual(sum(counts), leaves * sum(fleet))

    def test_complete_means_exhaustive(self):
        """Regression: `complete` must not double as 'found something'."""
        _, _, leaves, done, _, info = self._run(4, [2, 2], collect=False)
        self.assertTrue(done)
        _, _, leaves2, done2, _, info2 = self._run(10, [5, 4, 3, 3, 2], limit=3, collect=False)
        self.assertFalse(done2, "aborted enumeration reported as complete")
        self.assertEqual(leaves2, 3)
        self.assertEqual(info2.get("reason"), "layouts")

    def test_abort_reasons(self):
        _, _, _, _, _, i1 = self._run(4, [2], collect=False)
        self.assertEqual(i1.get("reason"), "ok")
        _, _, _, _, _, i2 = self._run(10, [5, 4, 3, 3, 2], limit=2, collect=False)
        self.assertEqual(i2.get("reason"), "layouts")
        _, _, _, _, _, i3 = self._run(10, [5, 4, 3, 3, 2], node_limit=50, collect=False)
        self.assertEqual(i3.get("reason"), "nodes")

    def test_feasible_configurations(self):
        rng = random.Random(1)
        for n, fleet in FEASIBLE:
            _, _, leaves, _, _, _ = self._run(n, fleet, limit=1, collect=True)
            self.assertEqual(leaves, 1, f"{n}x{n} {fleet}: no layout found")
            self.assertIsNotNone(random_uniform_layout(n, fleet, rng, sweeps=1), f"{n}x{n} {fleet}: feasibility check failed")

    def test_infeasible_configurations(self):
        for n, fleet in INFEASIBLE:
            _, _, leaves, done, _, _ = self._run(n, fleet, collect=False)
            self.assertTrue(done, f"{n}x{n} {fleet}: search did not finish")
            self.assertEqual(leaves, 0, f"{n}x{n} {fleet}: reported as feasible")

    def test_three_by_three_double_three(self):
        """The case that broke the old suite: two 3-ships DO fit on 3x3."""
        _, _, leaves, done, lay, _ = self._run(3, [3, 3], collect=True)
        self.assertTrue(done)
        self.assertEqual(leaves, 2, "expected rows {A,C} and columns {1,3}")
        self.assertEqual(len(lay), 2)


# --------------------------------------------------------------------------- #
#  3. Counting against the reference
# --------------------------------------------------------------------------- #


class TestCounting(unittest.TestCase):

    def test_layout_counts_match_brute_force(self):
        for n, fleet in TINY:
            b = Board(n, fleet)
            cl, idx = build_index(b)
            _, leaves, done, _ = enumerate_layouts(b, cl, idx, b.remaining(), collect=False)
            _, ref = ref_layouts(n, sorted(fleet, reverse=True))
            self.assertTrue(done)
            self.assertEqual(leaves, ref, f"{n}x{n} {fleet}: solver {leaves}, reference {ref}")

    def test_duplicate_sizes_not_double_counted(self):
        """The canonical anchor ordering must count each layout exactly once."""
        for n, fleet in [(4, [2, 2]), (5, [2, 2]), (5, [3, 3]), (6, [2, 2, 2])]:
            b = Board(n, fleet)
            cl, idx = build_index(b)
            _, leaves, done, lay = enumerate_layouts(b, cl, idx, b.remaining(), collect=True)
            _, ref = ref_layouts(n, fleet)
            self.assertEqual(leaves, ref)
            distinct = {frozenset(frozenset(p.cells) for p in L) for L in lay}
            self.assertEqual(len(distinct), leaves, "duplicate layouts emitted")

    def test_counts_with_existing_observations(self):
        """Enumeration must respect hits, water and sunk ships."""
        n, fleet = 5, [3, 2]
        b = Board(n, fleet)
        place(b, ["C3"], HIT)
        propagate(b)
        cl, idx = build_index(b)
        _, leaves, done, lay = enumerate_layouts(b, cl, idx, b.remaining(), collect=True)
        self.assertTrue(done)
        self.assertGreater(leaves, 0)
        i = parse_cell("C3", n)
        for L in lay:
            self.assertIn(i, ship_cells(L), "a layout omitted a known hit")
            for x in range(n * n):
                if b.grid[x] == WATER:
                    self.assertNotIn(x, ship_cells(L), "a layout occupies a water tile")


# --------------------------------------------------------------------------- #
#  4. Probabilities
# --------------------------------------------------------------------------- #


class TestMarginals(unittest.TestCase):

    def test_exact_marginals_match_brute_force(self):
        st = Settings()
        st.exact_limit = 10**9
        st.node_limit = 10**9
        rng = random.Random(0)
        for n, fleet in TINY:
            b = Board(n, fleet)
            an = analyse(b, st, rng)
            self.assertTrue(an.exact, f"{n}x{n} {fleet}: expected exact")
            ref, _ = ref_marginals(n, sorted(fleet, reverse=True))
            for i in range(n * n):
                self.assertAlmostEqual(an.marg[i], ref[i], places=9, msg=f"{n}x{n} {fleet} at {fmt_cell(i, n)}")

    def test_marginals_sum_to_fleet_size(self):
        st = Settings()
        rng = random.Random(0)
        for n, fleet in [(5, [3, 2]), (6, [4, 3, 2]), (7, [4, 3, 3, 2])]:
            an = analyse(Board(n, fleet), st, rng)
            self.assertAlmostEqual(sum(an.marg), sum(fleet), places=6)

    def test_probabilities_are_in_range(self):
        st = Settings()
        rng = random.Random(0)
        an = analyse(Board(7, [4, 3, 3, 2]), st, rng)
        for p in an.marg:
            self.assertGreaterEqual(p, -1e-12)
            self.assertLessEqual(p, 1 + 1e-12)

    def test_symmetry_of_empty_board(self):
        """An untouched board is invariant under the dihedral group."""
        st = Settings()
        rng = random.Random(0)
        n, fleet = 6, [4, 3, 2]
        an = analyse(Board(n, fleet), st, rng)
        for r in range(n):
            for c in range(n):
                p = an.marg[r * n + c]
                for rr, cc in ((r, n - 1 - c), (n - 1 - r, c), (c, r)):
                    self.assertAlmostEqual(p, an.marg[rr * n + cc], places=6)

    @unittest.skipUnless(SLOW, "statistical; set SLOW=1")
    def test_gibbs_agrees_with_exact(self):
        st = Settings()
        st.samples, st.chains, st.burn, st.thin = 40_000, 6, 2_000, 5
        rng = random.Random(0)
        n, fleet = 6, [4, 3, 2]
        b = Board(n, fleet)
        cl, idx = build_index(b)
        exact, _, _, _ = enumerate_layouts(b, cl, idx, b.remaining(), collect=False)
        tot = sum(exact) / sum(fleet)
        exact = [c / tot for c in exact]
        samp, kept = bs.gibbs_marginals(b, cl, idx, b.remaining(), st, rng)
        self.assertGreater(kept, 1000)
        worst = max(abs(a - s) for a, s in zip(exact, samp))
        self.assertLess(worst, 0.02, f"Gibbs deviates by {worst:.4f}")


# --------------------------------------------------------------------------- #
#  5. Deduction rules, case by case
# --------------------------------------------------------------------------- #


class TestDeductionRules(unittest.TestCase):

    def test_diagonals_of_a_hit_are_water(self):
        b = Board(6, [4, 3])
        place(b, ["C3"], HIT)
        propagate(b)
        for tok in ["B2", "B4", "D2", "D4"]:
            self.assertEqual(b.grid[parse_cell(tok, 6)], WATER, tok)
        for tok in ["B3", "C2", "C4", "D3"]:
            self.assertEqual(b.grid[parse_cell(tok, 6)], UNKNOWN, tok)

    def test_orientation_locks_the_flanks(self):
        b = Board(6, [4, 3])
        place(b, ["C3", "C4"], HIT)
        propagate(b)
        for tok in ["B3", "B4", "D3", "D4"]:
            self.assertEqual(b.grid[parse_cell(tok, 6)], WATER, tok)
        for tok in ["C2", "C5"]:
            self.assertEqual(b.grid[parse_cell(tok, 6)], UNKNOWN, tok)

    def test_sunk_ship_reveals_its_halo(self):
        b = Board(6, [2, 2])
        place(b, ["C3", "C4"], SUNK)
        propagate(b)
        for tok in ["B2", "B3", "B4", "B5", "C2", "C5", "D2", "D3", "D4", "D5"]:
            self.assertEqual(b.grid[parse_cell(tok, 6)], WATER, tok)

    def test_enclosed_pocket_dies_when_too_small(self):
        """Your rule: tiles with no room for the smallest ship are water."""
        n = 6
        b = Board(n, [4, 3, 2])
        place(b, ["E1", "E2", "E3", "F3"], WATER)
        propagate(b)
        self.assertEqual(b.grid[parse_cell("F1", n)], UNKNOWN, "a 2-ship still fits in F1-F2")
        b2 = Board(n, [4, 3])  # no 2-ship left
        place(b2, ["E1", "E2", "E3", "F3"], WATER)
        propagate(b2)
        for tok in ["F1", "F2"]:
            self.assertEqual(b2.grid[parse_cell(tok, n)], WATER, tok)

    def test_single_enclosed_cell_always_dies(self):
        n = 5
        b = Board(n, [3, 2])
        place(b, ["A2", "B1", "B2"], WATER)
        propagate(b)
        self.assertEqual(b.grid[parse_cell("A1", n)], WATER)

    def test_forced_cells_are_really_forced(self):
        st = Settings()
        st.exact_limit = 10**9
        rng = random.Random(0)
        n, fleet = 5, [3, 2]
        b = Board(n, fleet)
        place(b, ["C3"], HIT)
        propagate(b)
        an = analyse(b, st, rng)
        cl, idx = build_index(b)
        for i in forced_cells(b, cl, idx, b.remaining()):
            if b.grid[i] == UNKNOWN:
                self.assertAlmostEqual(an.marg[i], 1.0, places=9, msg=f"{fmt_cell(i, n)} forced but p<1")


# --------------------------------------------------------------------------- #
#  6. Endgame solver and policy contracts
# --------------------------------------------------------------------------- #


def ref_count_free(board: Board, size: int):
    """Independent brute force: placements of one `size` ship on a part-known board.

    Written without bitmasks or build_index so that it cannot share a bug
    with the solver.  Returns the set of placements, each a frozenset of cells.
    """
    n, g = board.n, board.grid
    out = set()
    for r in range(n):
        for c in range(n):
            for dr, dc in ((0, 1), (1, 0)):
                cells = [(r + dr * k, c + dc * k) for k in range(size)]
                if any(not (0 <= y < n and 0 <= x < n) for y, x in cells):
                    continue
                idx = [y * n + x for y, x in cells]
                if any(g[i] in (WATER, SUNK) for i in idx):
                    continue
                halo = set()
                for y, x in cells:
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if 0 <= y + dy < n and 0 <= x + dx < n:
                                halo.add((y + dy) * n + (x + dx))
                halo -= set(idx)
                if any(g[i] in (HIT, SUNK) for i in halo):
                    continue
                out.add(frozenset(idx))
    return out


class TestEndgameSmallPositions(unittest.TestCase):
    """Two hand-built positions, one certain and one with a real choice."""

    def _board_with_free(self, n, fleet, free_tokens):
        b = Board(n, fleet)
        free = {parse_cell(t, n) for t in free_tokens}
        self.assertNotIn(None, free, "a cell token failed to parse")
        for i in range(n * n):
            if i not in free:
                b.grid[i] = WATER
        propagate(b)
        return b, free

    def test_unique_layout_costs_exactly_the_ship_length(self):
        """Two adjacent free cells and one 2-ship: no uncertainty, no waste."""
        st = Settings()
        st.exact_limit = 10**9
        rng = random.Random(0)
        n = 4
        b, free = self._board_with_free(n, [2], ["D3", "D4"])

        # cross-check the setup against the independent reference
        self.assertEqual(len(ref_count_free(b, 2)), 1, "the test setup no longer has a unique placement")

        an = analyse(b, st, rng)
        self.assertEqual(an.total, 1)
        self.assertEqual(set(ship_cells(an.layouts[0])), free)

        shots = 0
        while b.remaining():
            an = analyse(b, st, rng)
            cell, _ = recommend(b, an, st, rng)
            self.assertIsNotNone(cell, "gave up with a ship afloat")
            self.assertIn(cell, free, "wasted a scan on a certain position")
            shots += 1
            hidden = {x for x in free if b.grid[x] == UNKNOWN} - {cell}
            apply_shot(b, cell, "hit" if hidden else "sunk")
        self.assertEqual(shots, 2)

    def test_three_layouts_prefers_the_overlapping_cell(self):
        """Four free cells in an L: D2-D3, D3-D4 and C4-D4 all fit a 2-ship."""
        st = Settings()
        st.exact_limit = 10**9
        rng = random.Random(0)
        n = 4
        b, free = self._board_with_free(n, [2], ["C4", "D2", "D3", "D4"])

        ref = ref_count_free(b, 2)
        self.assertEqual(len(ref), 3, "the test setup no longer has three placements")

        an = analyse(b, st, rng)
        self.assertEqual(an.total, 3)
        self.assertEqual({frozenset(ship_cells(L)) for L in an.layouts}, ref)

        # D3 and D4 each appear in two of the three placements
        for tok, want in (("D3", 2 / 3), ("D4", 2 / 3), ("D2", 1 / 3), ("C4", 1 / 3)):
            self.assertAlmostEqual(an.marg[parse_cell(tok, n)], want, places=9, msg=f"marginal at {tok}")

        cell, _ = recommend(b, an, st, rng)
        self.assertIn(fmt_cell(cell, n), ("D3", "D4"), "should scan a cell shared by two placements")


class TestPolicyContracts(unittest.TestCase):

    def test_never_recommends_a_known_or_impossible_tile(self):
        st = Settings()
        rng = random.Random(11)
        for n, fleet in [(5, [3, 2]), (7, [4, 3, 3, 2])]:
            b = Board(n, fleet)
            for _ in range(12):
                an = analyse(b, st, rng)
                cell, _ = recommend(b, an, st, rng)
                if cell is None:
                    break
                self.assertEqual(b.grid[cell], UNKNOWN)
                self.assertGreater(an.marg[cell], 0.0, "recommended a provably empty tile")
                apply_shot(b, cell, "miss")

    def test_terminates_and_sinks_everything(self):
        st = Settings()
        rng = random.Random(5)
        for n, fleet in [(5, [3, 2]), (7, [4, 3, 3, 2])]:
            shots, waste = bs.self_play(n, fleet, st, rng, full=False)
            self.assertGreaterEqual(shots, sum(fleet))
            self.assertLessEqual(shots, n * n)
            self.assertEqual(shots - waste, sum(fleet))

    def test_contradictory_board_is_detected(self):
        st = Settings()
        rng = random.Random(0)
        b = Board(4, [3])
        for i in range(16):
            b.grid[i] = WATER
        an = analyse(b, st, rng)
        self.assertFalse(an.feasible)
        cell, reason = recommend(b, an, st, rng)
        self.assertIsNone(cell)

    def test_validate_catches_bad_boards(self):
        b = Board(5, [3, 2])
        place(b, ["A1", "B2"], HIT)  # diagonal: two ships touching
        self.assertTrue(validate(b))
        b2 = Board(5, [3, 2])
        place(b2, ["A1", "B1", "A2"], HIT)  # not a straight line
        self.assertTrue(validate(b2))


# --------------------------------------------------------------------------- #
#  7. Persistence, parsing, rendering
# --------------------------------------------------------------------------- #


class TestPersistence(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_round_trip(self):
        st = Settings()
        rng = random.Random(0)
        b = Board(7, [4, 3, 3, 2])
        apply_shot(b, parse_cell("C3", 7), "miss")
        apply_shot(b, parse_cell("E5", 7), "hit")
        path = os.path.join(self.dir, "deep", "nested", "game.json")
        save_game(b, st, path)
        self.assertTrue(os.path.exists(path), "parent directories not created")
        b2, msgs = load_game(path, Settings())
        self.assertEqual("".join(b2.grid), "".join(b.grid))
        self.assertEqual(b2.fleet, b.fleet)
        self.assertEqual(len(b2.moves), len(b.moves))

    def test_sunk_ships_are_rederived_from_the_grid(self):
        path = os.path.join(self.dir, "hand.json")
        with open(path, "w") as fh:
            json.dump({"size": 5, "fleet": [3, 2], "grid": ["###~~", "~~~~~", "~~~~~", ".....", "....."], "moves": []}, fh)
        b, msgs = load_game(path, Settings())
        self.assertEqual(b.sunk_sizes(), Counter({3: 1}))
        self.assertEqual(b.remaining(), Counter({2: 1}))

    def test_load_applies_deduction(self):
        path = os.path.join(self.dir, "partial.json")
        with open(path, "w") as fh:
            json.dump({"size": 5, "fleet": [3, 2], "grid": [".....", "..X..", ".....", ".....", "....."], "moves": []}, fh)
        b, msgs = load_game(path, Settings())
        # the four diagonal neighbours of the hit at B3
        for tok in ["A2", "A4", "C2", "C4"]:
            self.assertEqual(b.grid[parse_cell(tok, 5)], WATER, f"{tok} is diagonal to the hit and must be water")
        # the orthogonal neighbours must stay open: the ship runs through one
        for tok in ["A3", "B2", "B4", "C3"]:
            self.assertEqual(b.grid[parse_cell(tok, 5)], UNKNOWN, f"{tok} is a possible ship tile and must stay open")
        # A1 is NOT deducible: a vertical 3-ship at A1-B1-C1 is legal
        self.assertEqual(b.grid[parse_cell("A1", 5)], UNKNOWN)
        self.assertTrue(any("deduced" in m for m in msgs))

    def test_save_is_atomic(self):
        st = Settings()
        b = Board(5, [3, 2])
        path = os.path.join(self.dir, "atomic.json")
        save_game(b, st, path)
        leftovers = [f for f in os.listdir(self.dir) if ".tmp." in f]
        self.assertEqual(leftovers, [], "temporary file left behind")


class TestParsingAndDisplay(unittest.TestCase):

    def test_cell_parsing(self):
        self.assertEqual(parse_cell("A1", 10), 0)
        self.assertEqual(parse_cell("a1", 10), 0)
        self.assertEqual(parse_cell("B5", 10), 14)
        self.assertEqual(parse_cell("2,5", 10), 14)
        self.assertIsNone(parse_cell("Z9", 7))
        self.assertIsNone(parse_cell("A0", 7))
        self.assertIsNone(parse_cell("nonsense", 7))

    def test_cell_round_trip(self):
        for n in (3, 7, 10, 30):
            for i in range(n * n):
                self.assertEqual(parse_cell(fmt_cell(i, n), n), i)

    def test_fleet_parsing(self):
        self.assertEqual(parse_fleet("5,4,3,3,2"), [5, 4, 3, 3, 2])
        self.assertEqual(parse_fleet("5 4 3 3 2"), [5, 4, 3, 3, 2])
        self.assertEqual(sorted(parse_fleet("4,3x2,2")), [2, 3, 3, 4])

    GLYPHS = set(".~X#")

    def _cell_columns(self, board, n):
        """Screen (line, column) of each cell, located by diffing renders."""
        base = render(board, color=False).split("\n")
        pos = {}
        for i in range(n * n):
            alt = Board(n, board.fleet, board.grid)
            alt.grid[i] = HIT if board.grid[i] == UNKNOWN else UNKNOWN
            other = render(alt, color=False).split("\n")
            self.assertEqual(len(other), len(base), "changing one cell changed the line count")
            diffs = []
            for li, (a, b_) in enumerate(zip(base, other)):
                self.assertEqual(len(a), len(b_), f"changing one cell changed line {li} width")
                diffs += [(li, ci) for ci, (x, y) in enumerate(zip(a, b_)) if x != y]
            self.assertEqual(len(diffs), 1, f"changing cell {fmt_cell(i, n)} altered " f"{len(diffs)} characters, expected 1")
            pos[i] = diffs[0]
        return pos

    def _header_spans(self, lines, n):
        """Find the column-label line and the span of each label."""
        for line in lines:
            if self.GLYPHS & set(line):
                continue  # a data row, not the header
            spans, at, ok = [], 0, True
            for c in range(1, n + 1):
                j = line.find(str(c), at)
                if j < 0:
                    ok = False
                    break
                spans.append((j, j + len(str(c))))
                at = j + len(str(c))
            if ok:
                return line, spans
        self.fail(f"no column-header line found for n={n}")

    def test_cells_in_a_column_share_a_screen_column(self):
        for n in (3, 7, 10, 12):
            b = Board(n, [3, 2])
            pos = self._cell_columns(b, n)
            for r in range(n):
                for c in range(n):
                    self.assertEqual(pos[r * n + c][1], pos[c][1], f"{n}x{n}: {fmt_cell(r * n + c, n)} is not under " f"{fmt_cell(c, n)}")
            rows = {pos[r * n][0] for r in range(n)}
            self.assertEqual(len(rows), n, "two grid rows share a screen line")

    def test_column_headers_align_with_cells(self):
        """Regression: header and cells must use one padding rule."""
        for n in (3, 7, 10, 12):
            b = Board(n, [3, 2])
            pos = self._cell_columns(b, n)
            lines = render(b, color=False).split("\n")
            _, spans = self._header_spans(lines, n)
            for c in range(n):
                lo, hi = spans[c]
                label_centre = (lo + hi - 1) / 2
                cell_centre = pos[c][1]
                self.assertLessEqual(
                    abs(label_centre - cell_centre),
                    0.5,
                    f"{n}x{n}: label {c + 1} is centred at {label_centre} " f"but its cells sit at {cell_centre}",
                )

    def test_recommendation_marker_does_not_shift_columns(self):
        n = 7
        b = Board(n, [3, 2])
        plain = render(b, color=False).split("\n")
        marked = render(b, rec=parse_cell("D4", n), color=False).split("\n")
        self.assertEqual(len(plain), len(marked))
        for a, m in zip(plain, marked):
            self.assertEqual(len(a), len(m), "the recommendation marker changed a line width")


# --------------------------------------------------------------------------- #
#  8. Named regressions
# --------------------------------------------------------------------------- #


class TestRegressions(unittest.TestCase):

    def test_leaf_records_before_aborting(self):
        """first_only must return the layout it counted, not an empty list."""
        b = Board(5, [5])
        cl, idx = build_index(b)
        _, leaves, _, lay = enumerate_layouts(b, cl, idx, b.remaining(), collect=True, shuffle=True, first_only=True, rng=random.Random(0))
        self.assertEqual(leaves, 1)
        self.assertEqual(len(lay), 1)

    def test_base_case_survives(self):
        """A single ship filling a row must produce exactly 2n layouts."""
        for n in (3, 5):
            b = Board(n, [n])
            cl, idx = build_index(b)
            _, leaves, done, _ = enumerate_layouts(b, cl, idx, b.remaining(), collect=False)
            self.assertTrue(done)
            self.assertEqual(leaves, 2 * n, f"{n}x{n} [{n}]: expected {2 * n}")

    @unittest.skipUnless(hasattr(bs, "Deadline"), "Deadline absent")
    def test_zero_seconds_means_unlimited(self):
        d = bs.Deadline(0)
        self.assertFalse(d.expired())
        self.assertEqual(d.remaining(), math.inf)
        self.assertFalse(bs.Deadline(None).expired())
        self.assertFalse(bs.Deadline(0).split(0.5).expired())

    @unittest.skipUnless(hasattr(bs, "derive"), "derive absent")
    def test_derive_is_pure_and_idempotent(self):
        """Regression: derive once multiplied solve_limit on every call."""
        st = Settings()
        before = {f: getattr(st, f) for f in ("solve_limit", "exact_limit", "samples", "chains")}
        b = Board(7, [4, 3, 3, 2])
        a1 = bs.derive(b, st)
        a2 = bs.derive(b, st)
        for f, v in before.items():
            self.assertEqual(getattr(st, f), v, f"derive mutated {f}")
        for f in before:
            self.assertEqual(getattr(a1, f), getattr(a2, f), f"derive is not idempotent in {f}")

    @unittest.skipUnless(hasattr(bs, "validate_config"), "validate_config absent")
    def test_config_validation_ranges(self):
        self.assertEqual(bs.validate_config(7, [4, 3, 3, 2]), [])
        self.assertTrue(bs.validate_config(2, [2]))
        self.assertTrue(bs.validate_config(11, [5]))
        self.assertTrue(bs.validate_config(7, [6]))
        self.assertTrue(bs.validate_config(4, [5]))
        self.assertEqual(bs.validate_config(11, [6], strict=False), [])

    def test_node_bounded_play_is_deterministic(self):
        """Same seed, no clock: identical games."""

        def run(seed):
            st = Settings()
            if hasattr(st, "max_seconds"):
                st.max_seconds = 0.0
            b = Board(6, [4, 3, 2])
            rng = random.Random(seed)
            out = []
            for _ in range(6):
                an = analyse(b, st, random.Random(99))
                cell, _ = recommend(b, an, st, random.Random(99))
                if cell is None:
                    break
                out.append(cell)
                apply_shot(b, cell, "miss")
            return out

        self.assertEqual(run(1), run(1))


# --------------------------------------------------------------------------- #
#  9. Hygiene test
# --------------------------------------------------------------------------- #


class TestSuiteHygiene(unittest.TestCase):

    def test_no_duplicate_test_names(self):
        with open(__file__, encoding="utf-8") as fh:
            names = re.findall(r"^\s*def (test_\w+)", fh.read(), re.M)
        dupes = sorted(n for n, c in Counter(names).items() if c > 1)
        self.assertEqual(dupes, [], f"duplicated test names shadow each other: {dupes}")

    def test_method_names_describe_their_assertions(self):
        """A crude guard against a pasted body under the wrong name."""
        import inspect

        suspicious = []
        for cls in (TestEndgameSmallPositions,):
            for name, fn in inspect.getmembers(cls, inspect.isfunction):
                if not name.startswith("test_"):
                    continue
                src = inspect.getsource(fn)
                if "unique" in name and "an.total, 1" not in src:
                    suspicious.append(name)
                if "three" in name and "an.total, 3" not in src:
                    suspicious.append(name)
        self.assertEqual(suspicious, [], f"body does not match the method name: {suspicious}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
