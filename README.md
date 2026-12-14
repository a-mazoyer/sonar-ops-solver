# Sonar Solver

An optimal-play assistant for the **sonar operations in Boom Beach**, and for grid-search
puzzles of the Battleship family generally.

You give it the grid size and the ship lengths. It tells you where to scan. You report hit, miss
or destroyed. It redraws the grid, deduces every tile it can prove is empty, and names the next
scan. On the grid sizes Boom Beach actually uses, it plays the endgame **provably optimally** —
and can prove it afterwards.

Python 3.13, standard library only. No install, no dependencies, no network access, no telemetry.

---

## Why bother?

Every ship tile must be hit eventually, so for a fleet `S`:

```
total scans = sum(S)        <- unavoidable; no strategy changes this
            + wasted scans  <- the only thing skill or software affects
```

A 10x10 grid with ships `5,4,3,2,2` has a floor of **16** scans. Everything above 16 is waste. This
tool drives that term towards zero and, unusually, can _prove_ it did: `postmortem.py` replays a
finished operation and reports, per scan, the exact number of extra scans that choice cost in
expectation. A clean game scores a total regret of `0.000`.

---

## Does this match your game?

Verified against Boom Beach sonar operations:

| Rule                                                             | Status                   |
| ---------------------------------------------------------------- | ------------------------ |
| Square grid, 3x3 to 10x10                                        | **confirmed**            |
| Ship lengths 2 to 5 tiles                                        | **confirmed**            |
| Ships are straight, horizontal or vertical only                  | **confirmed**            |
| Ship lengths known before the operation starts                   | **confirmed**            |
| A ship is destroyed when all its tiles are hit, and you are told | **confirmed**            |
| **No two ships touch, not even at a corner**                     | **UNVERIFIED — read on** |
| Placement uniform over all legal layouts                         | unverified, low impact   |

### The no-touching rule

The assumption the solver leans on hardest. From it it deduces, free of charge:

- the four diagonal neighbours of any hit are water;
- once two collinear hits fix a ship's orientation, the tiles flanking it are water;
- the entire halo around a destroyed ship is water.

**If ships may touch in your game, these deductions are wrong.** The solver will mark occupied
tiles as water and then refuse to scan them. The failure is visible — ships remaining, no tiles
worth scanning — but it costs you an operation.

Check it against games you have already finished:

```bash
python3 check_assumptions.py saves/
```

Test 1 is purely logical and needs only one counterexample to settle the question.

### Uniform placement

Unverified and much less critical. Every deduction in the solver is logical, not statistical, so
a skewed generator cannot make it mark a ship tile as water — it only degrades the ranking of
genuinely uncertain tiles. `check_assumptions.py` runs a Monte Carlo test for this (needs ~100
finished games for useful power), checking edge frequency, ship separation and orientation bias.
Those are the statistics that catch the common generator shortcut of placing ships sequentially
at random legal positions, which produces ships more spread out and less edge-hugging than a
uniform draw.

---

## Quick start

```bash
git clone <this repo>
cd sonar-solver
python3 battleship_solver.py --size 10 --fleet 5,4,3,2,2 --autosave ./saves/zone-10.json
```

```
autosaving to /home/you/sonar-solver/saves/zone-10.json

    1  2  3  4  5  6  7  8  9  10
   ------------------------------
A | .  .  .  .  .  .  .  .  .  .  A
B | .  .  .  .  .  .  .  .  .  .  B
C | .  .  .  .  .  .  .  .  .  .  C
D | .  .  .  .  .  .  .  .  .  .  D
E | .  .  .  .  .  .  .  .  .  .  E
F | .  .  .  .  .  .  .  .  .  .  F
G | .  .  .  .  .  .  .  .  .  .  G
H | .  .  .  .  .  .  .  .  .  .  H
I | .  .  .  .  .  .  .  .  .  .  I
J | .  .  .  . [.] .  .  .  .  .  J
   ------------------------------
    1  2  3  4  5  6  7  8  9  10

Fleet     : 5 4 3 2 2
Destroyed : -
Remaining : 5 4 3 2 2
Shots     : 0  (hits 0, misses 0)   wasted so far: 0   unavoidable total: 16
Belief    : too many to enumerate [Gibbs (100,000 samples, stopped by layouts)]
>> SHOOT  : J5   (highest hit probability, p = 0.195)

solver> miss
solver> hit
solver> sunk
```

Answer each recommendation with `hit`, `miss` or `sunk` (`h` / `m` / `s`). That is the entire
loop; everything else is optional.

Rows are letters, columns numbers, so `D3` is row D column 3. Numeric `row,col` also works, and
rows become numbers on grids wider than 26.

Grid size and ship lengths are validated against the confirmed ranges (3-10, 2-5). Use
`--no-validate` to experiment outside them.

---

## Commands

Type `help` in the shell.

**Playing** — `hit` / `h`, `miss` / `m`, `sunk` / `s`, `shoot <cell> <h|m|s>`, `undo`

**Looking** — `show`, `heat` (probabilities as percentages), `top [k]`, `prob <cell>`, `hint`

**Bookkeeping** — `mark <cell> <water|hit|unknown>`, `sink <cell>`, `check`, `save [file]`,
`load <file>`, `autosave <file|off>`, `new <size> <fleet>`, `set [option value]`,
`sim`, `bench <n>`

Fleet syntax accepts `4,3,3,2`, `4 3 3 2` and `4,3x2,2`.

---

## Profiles and time budgets

```bash
python3 battleship_solver.py --size 10 --fleet 5,4,3,3,2 --profile accurate
```

| Profile      | `max_seconds` | Use                                                             |
| ------------ | ------------- | --------------------------------------------------------------- |
| `fast`       | 0.75          | Instant; fine on 7x7 and below, where exactness is cheap anyway |
| `default`    | 3.0           | Below the threshold where you notice waiting                    |
| `accurate`   | 20.0          | You are thinking about the shot anyway                          |
| `exhaustive` | 0 (unlimited) | Offline grading only; node limits are the sole guard            |

Analysis is **anytime**. `analyse` spends roughly half its budget on an exact counting pass, a
further slice materialising the layout list if the endgame solver will consume it, and whatever
remains on Gibbs sampling. Every phase degrades to the next rather than failing, and
`exact_endgame` falls back to the greedy policy if its own slice runs out.

Two settings are derived per position by `derive()` rather than taken from the profile:
`collect_cap`, a memory guard a clock cannot provide, and grid-size-dependent caps on
`exact_limit`, `samples` and `solve_limit`. `derive` is pure and returns a copy, so repeated
calls never compound and nothing you set with `set` is silently discarded.

**Determinism caveat.** Live play is time-bounded and therefore machine-dependent: a faster
machine may enumerate more and pick a different move. Grading is node-bounded and reproducible —
`postmortem.py` forces `max_seconds = 0` for exactly this reason.

On grids up to about 8x8, `accurate` is unlikely to beat `default` measurably, because the
default already plays the decisive part of the game optimally. The gains are concentrated on
10x10.

---

## Saving and resuming

Operations need not be finished in one sitting. Saves are plain, hand-editable JSON, written
atomically, with parent directories created automatically:

```json
{
  "size": 7,
  "fleet": [4, 3, 3, 2],
  "grid": [
    "##~~~~#",
    "~~~~~~#",
    "###~~~#",
    "~~~~~~~",
    "####~~~",
    "~~~~~~~",
    "~~~~~~~"
  ],
  "legend": { ".": "unknown", "~": "water", "X": "hit", "#": "destroyed" },
  "moves": [{ "kind": "shot", "cell": "A3", "result": "miss" }]
}
```

The **grid is authoritative**. Destroyed ships are re-derived from the `#` groups, so a game
started without the solver can be transcribed straight into the file. On every `load` the
deduction rules re-run and report how many extra tiles were proved to be water; hand-entered
grids often collapse substantially.

---

## How it decides

The solver maintains a **belief state**: the set of all ship layouts consistent with everything
observed. Under uniform placement each is equally likely, so a tile's hit probability is the
fraction of consistent layouts occupying it.

1. **Deduction** (`propagate`). Diagonals of hits are water; a fixed orientation makes the
   flanking tiles water; a destroyed ship reveals its halo; a cheap run-length rule kills any
   tile with no straight run of `min(remaining)` free tiles through it; and finally any tile no
   remaining ship can legally cover is water. Iterated to a fixpoint.
2. **Counting** (`enumerate_layouts`). Exact enumeration over bitmasks, with equal-length ships
   forced into increasing anchor order so each layout is counted exactly once.
3. **Sampling** (`gibbs_marginals`). Gibbs over layouts when enumeration cannot finish —
   essentially only the 10x10 opening.
4. **Free moves first.** A tile occupied in _every_ consistent layout is a guaranteed hit: it
   must be scanned eventually, so scanning it now costs nothing and may destroy a ship. A tile
   empty in every layout is never scanned.
5. **Optimal endgame** (`solve_endgame`). Expectimax over the explicit layout set, memoised on
   `(shot set, canonical member)` and grouping candidates by word-parallel bitmask operations.
   Plays the provably optimal continuation.
6. **Otherwise**, scan the highest-probability tile: the immediate expected cost of a scan is
   exactly `1 - p`, so this is the correct myopic rule.

Hunting and finishing a damaged ship are **not** separate modes. Both emerge from the
probabilities.

The parity filter (restricting scans to one diagonal residue class, which provably intersects
every possible ship) is **off by default**. It is a speed heuristic that can discard a better
tile, and with an exact posterior there is no speed argument for it.

---

## Post-mortem analysis

```bash
python3 postmortem.py ./saves/zone-10.json --profile accurate --as-played
```

```
 14. A5   miss  p=0.188  | optimal=9.412 played=9.412 regret=+0.000
 16. G1   miss  p=0.102  [accurate solver: G2]  | optimal=7.880 played=8.230 regret=+0.350  <-- SUBOPTIMAL
```

- `regret` is the extra expected scans that choice cost. It is a **proof** whenever the layout
  set was enumerated exactly and materialised.
- `p=~0.188` with a tilde marks a _sampled_ posterior; differences below ~0.01 there are noise.
- `--as-played` recomputes each decision using the settings stored in the save file, reproducing
  what the solver actually saw. It separates "misconfigured" from "unlucky".
- `--profile fast|default|accurate|exhaustive`, plus individual `--solve-limit` style overrides,
  trade time for how much of the game gets a verdict. On 7x7, `--accurate` typically grades
  every move, including the opening.
- `--why <n> --cells G1 G2` dumps the decision context at move n: both probabilities, parity
  residues, whether either tile was a proven hit, and which tiebreak fired.

**A good game has zero regret, not few scans.** A perfectly played operation can still be
unlucky. Judge by regret and by `bench` averages, never by one game.

---

## Tuning and benchmarking

```bash
for p in fast default accurate; do
  python3 battleship_solver.py --size 10 --fleet 5,4,3,2,2 --profile $p --bench 300 --full
done
```

Report **mean wasted scans** with its standard error — over 300 games that is around 0.15, so a
difference of 0.1 is noise.

Things worth knowing before raising limits by hand:

- **Memory binds before time.** Materialising millions of layouts costs gigabytes. `analyse`
  counts first and only builds the explicit list when it is under `collect_cap`.
- **`exact_limit` only helps where enumeration can finish.** A 10x10 opening has on the order of
  1e9 layouts; raising the limit there buys identical accuracy for far more work before the
  inevitable fallback to sampling.
- **`node_limit` is now a safety net, not a knob.** With time budgets on, the clock binds first
  in every realistic position.
- **Sampling precision scales as 1/sqrt(N)**: 25x the samples for 5x the accuracy.

---

## Repository layout

```
battleship_solver.py    solver, deduction engine, shell, benchmarks
postmortem.py           replay and grade a finished save
check_assumptions.py    test the rule assumptions against real games
tests.py                regression tests (run before committing)
saves/                  your games (gitignored)
```

---

## Development notes

Two invariants, both added after bugs that failed _silently_ rather than loudly. Keep them.

**1. `leaf()` records before it aborts.** The leaf counter, the `counts` marginals and the
collected `layouts` list must stay in lockstep; raising `_Abort` before appending leaves the
counter claiming successes that were never returned. Enforced by an assertion at the exit of
`enumerate_layouts`:

```python
assert len(layouts) == st['leaves']
```

**2. `complete` means exhaustive, and nothing else.** It once doubled as "found something" in
`first_only` mode, which is how the two concepts became tangled. Callers wanting "did it find
one" read `leaves > 0` or `stats['found']`.

A useful third check when debugging enumeration: `sum(counts) == leaves * sum(fleet)` must hold
exactly.

```bash
python3 tests.py
```

The suite covers degenerate configurations deliberately — `(3, [3])` and `(5, [5])`, where a
ship exactly fills a row and exercises the edge of the placement loop, and `(10, [2])` at the
opposite extreme — plus a genuinely impossible fleet that must still be reported as impossible.

---

## Limitations

- The no-touching rule is unverified against the live game. This is the one that matters.
- Placement is assumed uniform. If it is not, the solver stays correct but loses efficiency.
- Rollout only engages once the layout set is materialised, so it does not help in the sampled
  10x10 opening. On 8x8 and below the question never arises.
- Colour is disabled automatically when not writing to a terminal; `--no-color` forces it off.

---

## Contributing

In rough order of value:

1. Confirmation or correction of the no-touching rule against the live game.
2. A better Gibbs kernel for crowded grids — single-ship relocation mixes poorly with little
   free space.
3. Region decomposition: once water splits the grid into isolated pockets, each can be counted
   independently and the results combined, extending exact play to the 10x10 opening.
4. A smarter tiebreak among equal-probability tiles — currently the one whose miss eliminates
   the most placements.

Include a `bench` comparison with any change to the policy, and run `tests.py`.

---

## Acknowledgements

Designed and implemented with substantial assistance from **Opus 5**. The algorithm design, the
deduction rules, the exact expectimax endgame and most of the code were produced in
collaboration with it, including the diagnosis of several non-obvious bugs recorded in the
development notes above.

---

## Disclaimer

An unofficial, fan-made tool. Not affiliated with, endorsed by, or connected to Supercell. Boom
Beach is a trademark of Supercell Oy. This repository contains no game assets and does not
interact with the game in any way — it is a pencil-and-paper aid that you drive by hand.

## Licence

MIT. See `LICENSE`.
