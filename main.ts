// Nonogram solver — my own implementation, written from first principles.
// Approach: exact line solving by forward/backward DP (every placement of a line's
// blocks consistent with its known cells is weighed; cells all placements agree on
// are forced), propagation to a fixed point over rows and columns, failed-literal
// probing at each search node (the cells belief propagation is most certain about
// are trialled both ways; a contradiction proves the other value), and depth-first
// search guided by loopy belief propagation: each line is a factor uniform over its
// valid placements, messages pass between row and column factors through the cells,
// and the search branches on the cell the beliefs are most certain about (trying its
// preferred value first), falling back to the most constrained line's first unknown
// cell when beliefs are flat. Everything is counted in deterministic work units
// (line solves), never wall-clock time, so two runs write identical bytes.
// Plain JavaScript in a .ts file: Node 22 strips types natively, and this file uses
// no TypeScript syntax, so it runs as-is. Only node:fs / node:path are used.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Scratch buffers for the line DP, sized for the largest lines the contest draws
// (70 cells, at most 35 blocks). Reused across calls: solveLine is never re-entrant.
const MAXL = 128;
const MAXK = 64;
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const fpre = new Int32Array(MAXL + 1);
const epre = new Int32Array(MAXL + 1);
const fillDiff = new Int32Array(MAXL + 1);

// Scratch for the weighted line DP (belief propagation), log-space.
const NEG = -1e9;
const logF = new Float64Array((MAXK + 1) * (MAXL + 1));
const logB = new Float64Array((MAXK + 1) * (MAXL + 1));
const prefM = new Float64Array(MAXL + 1);
const logFill = new Float64Array(MAXL);
const logEmpty = new Float64Array(MAXL);

/** log(exp(a) + exp(b)), stable. Uses a lookup table for log1p(exp(-d)) — the
 *  exp/log calls dominate the BP cost, and a 0.001-step table is far more
 *  accurate than BP's own approximations. */
const LOG_TABLE_STEP = 10000;
const LOG_TABLE_N = 400001;
const logTable = new Float64Array(LOG_TABLE_N);
for (let i = 0; i < LOG_TABLE_N; i++) logTable[i] = Math.log1p(Math.exp(-i / LOG_TABLE_STEP));
function logAdd(a, b) {
  if (a < b) {
    const t = a;
    a = b;
    b = t;
  }
  const d = a - b;
  if (d >= 40) return a;
  return a + logTable[(d * LOG_TABLE_STEP) | 0];
}

/** Parse puzzle.txt: "<width> <height>", then one clue line a row, then one a column. */
export function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** The block lengths of one line of cells (FILLED runs). */
export function lineClue(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** Whether a full grid satisfies every clue. */
export function verify(p, grid) {
  const { width: W, height: H } = p;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

/**
 * One line solved exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` its block
 * lengths. Writes the cells every consistent placement agrees on into `out` and
 * returns true; returns false when no placement fits (contradiction).
 * fwd[j][i]: first j blocks fit in cells [0, i). bwd[j][i]: blocks j.. fit in [i, L).
 */
export function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  fpre[0] = 0;
  epre[0] = 0;
  for (let i = 0; i < L; i++) {
    fpre[i + 1] = fpre[i] + (line[i] === FILLED ? 1 : 0);
    epre[i + 1] = epre[i] + (line[i] === EMPTY ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) fwd[i] = fpre[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && epre[i] - epre[s] === 0) {
        if (j === 1) ok = fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = fpre[L] - fpre[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && epre[e] - epre[i] === 0) {
        if (j === k - 1) ok = bwd[k * W + e];
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  // Mark every cell some consistent placement fills, with a difference array.
  for (let c = 0; c <= L; c++) fillDiff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (epre[s + len] - epre[s] !== 0) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1];
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1];
      if (!right) continue;
      fillDiff[s]++;
      fillDiff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiff[c];
    const canFill = run > 0;
    let canEmpty = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] && bwd[j * W + c + 1]) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

/**
 * One line's factor-to-cell messages, weighted forward/backward DP in log space.
 * `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` its block lengths, `prior` the
 * log-odds each cell is filled coming from the line's other factor (0 for known
 * cells). Writes into `outOdds` the log-odds this factor assigns to each cell
 * being filled, clamped to [-30, 30]. Returns false when no placement fits.
 * A placement's log-weight is the sum of the priors of its filled cells.
 */
export function lineMarginals(line, clue, prior, outOdds) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  fpre[0] = 0;
  epre[0] = 0;
  prefM[0] = 0;
  for (let i = 0; i < L; i++) {
    const c = line[i];
    fpre[i + 1] = fpre[i] + (c === FILLED ? 1 : 0);
    epre[i + 1] = epre[i] + (c === EMPTY ? 1 : 0);
    prefM[i + 1] = prefM[i] + (c === UNKNOWN ? prior[i] : 0);
  }
  for (let i = 0; i <= L; i++) logF[i] = fpre[i] === 0 ? 0 : NEG;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    logF[base] = NEG;
    for (let i = 1; i <= L; i++) {
      let v = NEG;
      if (line[i - 1] !== FILLED) v = logF[base + i - 1];
      const s = i - len;
      if (s >= 0 && epre[i] - epre[s] === 0) {
        let lv = NEG;
        if (j === 1) lv = logF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) lv = logF[prev + s - 1];
        if (lv > NEG / 2) v = logAdd(v, lv + (prefM[i] - prefM[s]));
      }
      logF[base + i] = v;
    }
  }
  if (logF[k * W + L] <= NEG / 2) return false;
  for (let i = 0; i <= L; i++) logB[k * W + i] = fpre[L] - fpre[i] === 0 ? 0 : NEG;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    logB[base + L] = NEG;
    for (let i = L - 1; i >= 0; i--) {
      let v = NEG;
      if (line[i] !== FILLED) v = logB[base + i + 1];
      const e = i + len;
      if (e <= L && epre[e] - epre[i] === 0) {
        let rv = NEG;
        if (j === k - 1) rv = logB[k * W + e];
        else if (e < L && line[e] !== FILLED) rv = logB[next + e + 1];
        if (rv > NEG / 2) v = logAdd(v, rv + (prefM[e] - prefM[i]));
      }
      logB[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    logFill[c] = NEG;
    logEmpty[c] = NEG;
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (epre[s + len] - epre[s] !== 0) continue;
      let lv;
      if (j === 0) lv = logF[s];
      else if (s >= 1 && line[s - 1] !== FILLED) lv = logF[j * W + s - 1];
      else continue;
      const e = s + len;
      let rv;
      if (j === k - 1) rv = logB[k * W + e];
      else if (e < L && line[e] !== FILLED) rv = logB[(j + 1) * W + e + 1];
      else continue;
      if (lv <= NEG / 2 || rv <= NEG / 2) continue;
      const w = lv + (prefM[e] - prefM[s]) + rv;
      for (let c = s; c < e; c++) logFill[c] = logAdd(logFill[c], w);
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        const a = logF[j * W + c];
        const b = logB[j * W + c + 1];
        if (a > NEG / 2 && b > NEG / 2) logEmpty[c] = logAdd(logEmpty[c], a + b);
      }
    }
    let odds = logFill[c] - logEmpty[c];
    if (odds > 30) odds = 30;
    else if (odds < -30) odds = -30;
    outOdds[c] = odds;
  }
  return true;
}

/**
 * Loopy belief propagation on the grid: each row and column is a factor uniform
 * over its valid placements; a cell's two factors message each other through it.
 * Runs a fixed number of sweeps with damping, so it is deterministic. Returns a
 * Float64Array of P(cell filled) for unknown cells (1/0 for known ones), `false`
 * when a line contradicts, or null when the work budget runs out.
 */
export function runBP(p, grid, bud, iters) {
  const { width: W, height: H } = p;
  const N = W * H;
  const rowMsg = new Float64Array(N);
  const colMsg = new Float64Array(N);
  const lineBuf = new Int8Array(Math.max(W, H));
  const prior = new Float64Array(Math.max(W, H));
  const odds = new Float64Array(Math.max(W, H));
  const DAMP = 0.5;
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        prior[x] = grid[y * W + x] === UNKNOWN ? colMsg[y * W + x] : 0;
      }
      if (!lineMarginals(lineBuf.subarray(0, W), p.rows[y], prior, odds)) return false;
      bud.used += 9;
      if (bud.used > bud.limit) return null;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          rowMsg[y * W + x] = (1 - DAMP) * rowMsg[y * W + x] + DAMP * odds[x];
        }
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        prior[y] = grid[y * W + x] === UNKNOWN ? rowMsg[y * W + x] : 0;
      }
      if (!lineMarginals(lineBuf.subarray(0, H), p.cols[x], prior, odds)) return false;
      bud.used += 9;
      if (bud.used > bud.limit) return null;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          colMsg[y * W + x] = (1 - DAMP) * colMsg[y * W + x] + DAMP * odds[y];
        }
      }
    }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (grid[i] === UNKNOWN) {
      const b = rowMsg[i] + colMsg[i];
      const bc = b > 30 ? 30 : b < -30 ? -30 : b;
      belief[i] = 1 / (1 + Math.exp(-bc));
    } else {
      belief[i] = grid[i] === FILLED ? 1 : 0;
    }
  }
  return belief;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). Only lines flagged in
 * dirtyR/dirtyC are (re)solved; null means all. Counts each line solve in bud.used.
 * Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
 */
export function propagate(p, grid, bud, dirtyR, dirtyC) {
  const { width: W, height: H } = p;
  const rD = dirtyR || new Uint8Array(H).fill(1);
  const cD = dirtyC || new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (!unk) {
        // Fully assigned: it must match its clue exactly, else this branch is dead.
        if (!sameClue(lineClue(rowBuf), p.rows[y])) return 'contradiction';
        continue;
      }
      if (++bud.used > bud.limit) return 'budget';
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          cD[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (!unk) {
        if (!sameClue(lineClue(colBuf), p.cols[x])) return 'contradiction';
        continue;
      }
      if (++bud.used > bud.limit) return 'budget';
      if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rD[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

/** One probe trial: grid copy with `cell` set, propagated from that row and column. */
function trial(p, grid, bud, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const dR = new Uint8Array(p.height);
  const dC = new Uint8Array(p.width);
  dR[(cell / p.width) | 0] = 1;
  dC[cell % p.width] = 1;
  const status = propagate(p, g, bud, dR, dC);
  return { grid: g, status };
}

/**
 * Probe the K unknown cells the BP marginals are most certain about: trial both
 * values; a value that contradicts proves the other one, and the whole trial grid
 * (with its deductions) is adopted. Returns 'solved' | 'contradiction' | 'budget',
 * true when at least one cell was proven (call again after re-propagating), or
 * false when nothing was proven.
 */
function probeTop(p, grid, bud, marg, K) {
  const cands = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) cands.push([Math.abs(marg[i] - 0.5), i]);
  }
  cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  let proved = false;
  for (const [, cell] of cands.slice(0, K)) {
    if (grid[cell] !== UNKNOWN) continue;
    const a = trial(p, grid, bud, cell, FILLED);
    if (a.status === 'solved') {
      grid.set(a.grid);
      return 'solved';
    }
    if (a.status === 'budget') return 'budget';
    const b = trial(p, grid, bud, cell, EMPTY);
    if (b.status === 'solved') {
      grid.set(b.grid);
      return 'solved';
    }
    if (b.status === 'budget') return 'budget';
    if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
    if (a.status === 'contradiction') {
      grid.set(b.grid);
      proved = true;
    } else if (b.status === 'contradiction') {
      grid.set(a.grid);
      proved = true;
    }
  }
  return proved;
}

/** First unknown cell of the line (row, then column) with the fewest unknown cells. */
function branchCell(p, grid) {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search guided by belief propagation. Each node first settles by
 * exact propagation plus probing the cells BP is most certain about (a failed
 * trial proves the other value, so this only ever fixes sound deductions). When
 * nothing more can be proven it branches on the unknown cell the beliefs are
 * most certain about (its preferred value first); when beliefs are flat, or
 * deeper in the tree, it branches on the most constrained line's first unknown
 * cell. Exact propagation and the final verify make the answer correct whatever
 * BP says — BP only decides the order of the search.
 */
export function dfs(p, grid, bud, depth = 0) {
  let marg = null;
  for (;;) {
    const s = propagate(p, grid, bud, null, null);
    if (s !== 'stuck') return s;
    marg = runBP(p, grid, bud, 2);
    if (marg === null) return 'budget';
    if (marg === false) return 'contradiction';
    const pr = probeTop(p, grid, bud, marg, 20);
    if (pr === 'solved' || pr === 'contradiction' || pr === 'budget') return pr;
    if (!pr) break;
  }
  let cell = -1;
  let firstVal = FILLED;
  {
    let bestCert = 0.35;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const cert = Math.abs(marg[i] - 0.5);
      if (cert > bestCert) {
        bestCert = cert;
        cell = i;
        firstVal = marg[i] > 0.5 ? FILLED : EMPTY;
      }
    }
  }
  if (cell < 0) {
    cell = branchCell(p, grid);
    firstVal = FILLED;
  }
  if (cell < 0) return 'contradiction';
  const other = firstVal === FILLED ? EMPTY : FILLED;
  for (const v of [firstVal, other]) {
    const g = grid.slice();
    g[cell] = v;
    const r = dfs(p, g, bud, depth + 1);
    if (r === 'solved') {
      grid.set(g);
      return 'solved';
    }
    if (r === 'budget') return 'budget';
  }
  return 'contradiction';
}

/** Solve one puzzle within bud (work counted in line solves). */
export function solvePuzzle(p, bud) {
  const grid = new Int8Array(p.width * p.height);
  const s = dfs(p, grid, bud);
  return { grid, status: s };
}

/** Grid as solution.txt: '#' filled, '.' empty, one line a row. */
export function gridText(p, grid) {
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// Total work budget for the whole set, in line solves. Deterministic: the budget is
// split across instances in order, and whatever an instance does not spend rolls
// over to the next, so the run never depends on the clock.
// The split is by puzzle size (the contest draws 2 small, 2 medium-small, 2 medium,
// 4 large): small puzzles solve in a few thousand units, medium ones need up to
// ~1M, large ones get a bounded attempt. The per-size caps sum to ~5M units, which
// the measured rate (~250k units/s) turns into ~20s of wall time — a third of the
// 60s wall, as the rules suggest.
const TOTAL_BUDGET = 5000000;
function budgetFor(puzzle) {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) return 60000;
  if (cells <= 2600) return 1200000;
  return 300000;
}

// Driver: runs only when this file is executed directly (node /bot/main.ts), not
// when imported by a test harness.
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  let remaining = TOTAL_BUDGET;
  for (let idx = 0; idx < ids.length; idx++) {
    const id = ids[idx];
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const bud = { used: 0, limit: Math.min(budgetFor(puzzle), remaining) };
    const { grid } = solvePuzzle(puzzle, bud);
    remaining -= bud.used;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}
