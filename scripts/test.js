const assert = require('node:assert/strict');
const { applyRoPEVec, runDecodeSimulation } = require('../js/engine.js');

// 1. KV-Cache numerical equivalence with full recompute
{
  const sim = runDecodeSimulation({ promptLen: 4, genLen: 8, useRope: true });
  for (const s of sim.steps) {
    assert.ok(s.maxEquivErr < 1e-10, `Step ${s.t} equivalence error too large: ${s.maxEquivErr}`);
  }
  assert.ok(sim.totalSavedPct > 70, `Expected >70% FLOPs saved, got ${sim.totalSavedPct}`);
}

// 2. GQA memory reduction (32/8 vs 32/32 should be 4x smaller)
{
  const mha = runDecodeSimulation({ promptLen: 4, genLen: 8, nQHeads: 32, nKvHeads: 32 });
  const gqa = runDecodeSimulation({ promptLen: 4, genLen: 8, nQHeads: 32, nKvHeads: 8 });
  const lastMha = mha.steps[mha.steps.length - 1].kvMemMB;
  const lastGqa = gqa.steps[gqa.steps.length - 1].kvMemMB;
  assert.ok(Math.abs(lastMha / lastGqa - 4.0) < 1e-9, `Expected 4x ratio, got ${lastMha / lastGqa}`);
}

// 3. RoPE relative-position dot-product invariance: <R_m q, R_n k> == <R_{m+d} q, R_{n+d} k>
{
  const q = new Float64Array([0.8, -0.4, 0.3, 0.9, -0.2, 0.5, 0.1, -0.7]);
  const k = new Float64Array([-0.3, 0.6, 0.7, -0.1, 0.4, 0.2, -0.8, 0.3]);
  const dot = (a, b) => a.reduce((acc, v, i) => acc + v * b[i], 0);
  const d1 = dot(applyRoPEVec(q, 2), applyRoPEVec(k, 5));
  const d2 = dot(applyRoPEVec(q, 12), applyRoPEVec(k, 15));
  assert.ok(Math.abs(d1 - d2) < 1e-12, `RoPE relative invariance failed: ${d1} vs ${d2}`);
}

console.log('All kv-cache-lab tests passed!');
