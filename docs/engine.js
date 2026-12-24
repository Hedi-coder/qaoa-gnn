// The same maths as qaoa.py and model/infer.py, rewritten in JavaScript
// so the whole app runs in the visitor's browser.

// ---------- QAOA simulator (qaoa.py) ----------

function cutValues(n, edges) {
  const N = 1 << n, cuts = new Float64Array(N);
  for (let z = 0; z < N; z++)
    for (const [i, j] of edges)
      if (((z >> i) & 1) !== ((z >> j) & 1)) cuts[z] += 1;
  return cuts;
}

function expectation(gamma, beta, n, cuts) {
  const N = 1 << n, amp = Math.pow(2, -n / 2);
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let z = 0; z < N; z++) {                    // |+>^n, then the cost layer
    re[z] = amp * Math.cos(gamma * cuts[z]);
    im[z] = -amp * Math.sin(gamma * cuts[z]);
  }
  const c = Math.cos(beta), s = Math.sin(beta);
  for (let k = 0; k < n; k++) {                    // mixer: e^{-i beta X} on each qubit
    const bit = 1 << k;
    for (let z = 0; z < N; z++) {
      if (z & bit) continue;
      const w = z | bit;
      const ar = re[z], ai = im[z], br = re[w], bi = im[w];
      re[z] = c * ar + s * bi;  im[z] = c * ai - s * br;
      re[w] = c * br + s * ai;  im[w] = c * bi - s * ar;
    }
  }
  let f = 0;
  for (let z = 0; z < N; z++) f += (re[z] * re[z] + im[z] * im[z]) * cuts[z];
  return f;
}

function bestAngles(n, edges, grid = 20) {
  // Coarse grid search, then a local pattern search (Python uses L-BFGS-B here)
  const cuts = cutValues(n, edges);
  const F = (g, b) => expectation(g, b, n, cuts);
  const G = Math.PI, B = Math.PI / 2;
  let best = [0, 0], fbest = -Infinity;
  for (let a = 0; a < grid; a++)
    for (let d = 0; d < grid; d++) {
      const g = G * a / grid, b = B * d / grid, f = F(g, b);
      if (f > fbest) { fbest = f; best = [g, b]; }
    }
  let step = G / grid;
  while (step > 1e-7) {
    let moved = false;
    for (const [dg, db] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const g = Math.min(G, Math.max(0, best[0] + dg * step));
      const b = Math.min(B, Math.max(0, best[1] + db * step));
      const f = F(g, b);
      if (f > fbest + 1e-12) { fbest = f; best = [g, b]; moved = true; }
    }
    if (!moved) step /= 2;
  }
  let maxCut = 0;
  for (const v of cuts) if (v > maxCut) maxCut = v;
  return { gamma: best[0], beta: best[1], expected_cut: fbest, max_cut: maxCut, cuts };
}

// ---------- The trained GNN (model/infer.py) ----------

let W = null;
const L = {};                                      // weights as fast flat arrays
function prepare() {
  for (const key of Object.keys(W)) {
    if (!key.endsWith(".weight")) continue;
    const name = key.slice(0, -7), w = W[key];
    L[name] = { out: w.length, inp: w[0].length, w: Float64Array.from(w.flat()), b: Float64Array.from(W[name + ".bias"]) };
  }
}
async function loadWeights(url = "weights.json") {
  W = await (await fetch(url)).json();
  prepare();
  predictAngles(3, [[0, 1], [1, 2]]);              // warm-up: the very first run is slow
  return W;
}

function linear(x, name) {                         // one layer: weights times x, plus bias
  const { out, inp, w, b } = L[name], y = new Float64Array(out);
  for (let o = 0; o < out; o++) {
    let acc = b[o];
    for (let i = 0; i < inp; i++) acc += w[o * inp + i] * x[i];
    y[o] = acc;
  }
  return y;
}
const relu = v => { for (let i = 0; i < v.length; i++) if (v[i] < 0) v[i] = 0; return v; };

function predictAngles(n, edges) {
  const A = Array.from({ length: n }, () => new Array(n).fill(0));
  for (const [i, j] of edges) { A[i][j] += 1; A[j][i] += 1; }
  const deg = A.map(row => row.reduce((a, b) => a + b, 0));
  let x = deg.map(d => [d / 10, d / (n - 1), n / 10]);
  for (let k = 0; k < 3; k++) {                    // 3 GIN layers: MLP(x + sum of neighbours)
    x = x.map((xi, i) => {
      const h = Float64Array.from(xi);
      for (let j = 0; j < n; j++)
        if (A[i][j]) for (let f = 0; f < h.length; f++) h[f] += A[i][j] * x[j][f];
      return relu(linear(relu(linear(h, `convs.${k}.nn.0`)), `convs.${k}.nn.2`));
    });
  }
  const dim = x[0].length;
  const mean = [], max = [];
  for (let f = 0; f < dim; f++) {                  // mean + max pooling
    let s = 0, m = -Infinity;
    for (let i = 0; i < n; i++) { s += x[i][f]; m = Math.max(m, x[i][f]); }
    mean.push(s / n); max.push(m);
  }
  const out = linear(relu(linear(mean.concat(max), "head.0")), "head.2");
  return { gamma: out[0], beta: out[1] };
}

// ---------- What the Python /predict endpoint did ----------

function runPrediction(n, edges) {
  if (!(n >= 2 && n <= 12)) throw new Error("n must be between 2 and 12");
  if (!edges.length || edges.some(e => e.length !== 2 || !(e[0] >= 0 && e[0] < n && e[1] >= 0 && e[1] < n) || e[0] === e[1]))
    throw new Error("edges must be pairs of different node numbers from 0 to n-1");

  let t0 = performance.now();
  const gnn = predictAngles(n, edges);
  const gnnMs = performance.now() - t0;

  t0 = performance.now();
  const opt = bestAngles(n, edges);
  const searchMs = performance.now() - t0;

  const cuts = opt.cuts, mc = opt.max_cut;
  const gnnCut = expectation(gnn.gamma, gnn.beta, n, cuts);
  const baseCut = expectation(W.base_gamma, W.base_beta, n, cuts);
  return {
    max_cut: mc,
    gnn: { gamma: gnn.gamma, beta: gnn.beta, expected_cut: gnnCut, ratio: gnnCut / mc, time_ms: gnnMs },
    optimal: { gamma: opt.gamma, beta: opt.beta, expected_cut: opt.expected_cut, ratio: opt.expected_cut / mc, time_ms: searchMs },
    baseline: { gamma: W.base_gamma, beta: W.base_beta, expected_cut: baseCut, ratio: baseCut / mc },
  };
}

if (typeof module !== "undefined") module.exports = { cutValues, expectation, bestAngles, predictAngles, runPrediction, setWeights: w => { W = w; prepare(); } };
