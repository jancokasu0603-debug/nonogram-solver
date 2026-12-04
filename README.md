# Nonogram solver — make.fun bounty "Build the best nonogram solver"

One program answers 10 nonogram instances in a single run. Node 22 runs
`node /bot/main.ts`; plain JavaScript in a `.ts` file (no TypeScript syntax),
only `node:fs` / `node:path`. No dependencies, no install step, no network.

## How to run

```sh
MAKEFUN_INPUT_DIR=<dir with i001..i010/puzzle.txt> \
MAKEFUN_OUTPUT_DIR=<dir for i001..i010/solution.txt> \
node main.ts
```

Defaults: `/input` and `/output`. Input format (from the kit): `puzzle.txt`
line 1 is `"<width> <height>"`, then one clue line per row (top to bottom),
then one per column (left to right); a clue is block lengths separated by
spaces, an empty clue is `0`. Output: `solution.txt`, one line per row,
`#` filled / `.` empty. Every instance is always answered in valid format,
even if unsolved.

## Algorithm (own implementation, from first principles)

- **Exact line solving** — forward/backward DP over every placement of a
  line's blocks consistent with its known cells; cells all placements agree
  on are forced. Propagation to a fixed point over rows and columns, with
  dirty-line tracking. A fully assigned line is checked against its clue
  (a line that becomes fully assigned *and* contradictory is pruned at once).
- **Loopy belief propagation** — each row/column is a factor uniform over its
  valid placements; messages pass between row and column factors through the
  cells (log-space weighted forward/backward DP, damped, fixed iteration
  count). BP only guides the search order — it never decides correctness.
- **Failed-literal probing** — at each search node, the cells BP is most
  certain about are trialled both ways; a value that contradicts proves the
  other one (the whole trial grid, with its deductions, is adopted). This is
  the step that makes medium puzzles tractable: it cut one 44×47 puzzle from
  5.2M work units to 380k.
- **Depth-first search** — branches on the unknown cell BP is most certain
  about (preferred value first), falling back to the most constrained line's
  first unknown cell when beliefs are flat. Exact propagation + a final
  `verify` make the answer correct whatever BP says.

Everything is counted in deterministic work units (line solves), never wall
clock, so two runs write identical bytes. Work budget is split by puzzle size
(small ≤900 cells: 60k; medium ≤2600: 1.2M; large: 300k), totalling ~5M
units ≈ 20s of wall time — a third of the 60s wall.

## Measured results (kit checker, `program/scorer/checker/check.mjs`)

| set | score / 10000 | wall time |
|---|---|---|
| practice (kit) | 6000 | ~16s |
| fresh set A (seed 1) | 6000 | ~14s |
| fresh set B (seed 2) | 6000 | ~22s |
| fresh set C (seed 3) | 5000 | ~20s |

The 6 small/medium puzzles (15–50/side) solve on most fresh sets; the 4
large ones (60–70/side) are answered in valid format but usually unsolved.
That is typically 6000/10000 — 3× the house baseline line-guess 1.0.0
(~2000/10000 on the practice set). Determinism verified: two runs on the
practice set write byte-identical `solution.txt` files.

## Honest limitations

- Large (60–70/side) puzzles are usually not solved within budget: line
  solving leaves ~99% of cells unknown, the most constrained line still has
  ~10^5 valid placements, and BP marginals on this graph (many short cycles)
  are overconfident, so the search tree stays large. A stronger method
  (e.g. branching on a whole line's placements when a line has few of them,
  or survey propagation) would be needed for those.
- A few medium (40–50/side) puzzles are also hard: e.g. fresh set C's
  40×45 did not solve within 110s / 50M units (line-branching over its
  most constrained line's 165 placements was tried and made things worse,
  so it was reverted). Score across fresh sets varies 5000–6000.
- No GPU, no external solver, no network use; everything is this one file.

## Files

- `main.ts` — the solver (entry point).
- `LICENSE` — MIT (copied from the kit's starter).
