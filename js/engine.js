((root) => {
  // Real Float64Array causal attention & RoPE math + FLOPs/Memory model
  function rotate2D(x0, x1, angle) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [x0 * c - x1 * s, x0 * s + x1 * c];
  }

  function applyRoPEVec(vec, pos, baseTheta = 0.35) {
    const out = new Float64Array(vec.length);
    for (let i = 0; i < vec.length; i += 2) {
      const pairIdx = i / 2;
      const freq = baseTheta / Math.pow(10000, (2 * pairIdx) / vec.length);
      const [r0, r1] = rotate2D(vec[i], vec[i + 1], pos * freq);
      out[i] = r0;
      out[i + 1] = r1;
    }
    return out;
  }

  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function softmax(scores) {
    let m = -Infinity;
    for (let i = 0; i < scores.length; i++) if (scores[i] > m) m = scores[i];
    const exps = new Float64Array(scores.length);
    let sum = 0;
    for (let i = 0; i < scores.length; i++) {
      exps[i] = Math.exp(scores[i] - m);
      sum += exps[i];
    }
    for (let i = 0; i < scores.length; i++) exps[i] /= sum;
    return exps;
  }

  function generateDeterministicTokens(totalLen, dHead = 8, seed = 42) {
    const Q = [];
    const K = [];
    const V = [];
    let s = seed >>> 0;
    const rand = () => {
      s = (1664525 * s + 1013904223) >>> 0;
      return (s / 4294967296) * 2 - 1;
    };
    for (let t = 0; t < totalLen; t++) {
      const q = new Float64Array(dHead);
      const k = new Float64Array(dHead);
      const v = new Float64Array(dHead);
      for (let d = 0; d < dHead; d++) {
        q[d] = rand();
        k[d] = rand();
        v[d] = rand();
      }
      Q.push(q);
      K.push(k);
      V.push(v);
    }
    return { Q, K, V };
  }

  function runCausalFull(Q, K, V, uptoIdx, useRope = true) {
    // Recomputes full (uptoIdx+1)x(uptoIdx+1) causal attention from scratch
    const n = uptoIdx + 1;
    const dHead = Q[0].length;
    const scale = 1 / Math.sqrt(dHead);
    const outputs = [];
    let lastAttn = null;

    for (let i = 0; i < n; i++) {
      const qi = useRope ? applyRoPEVec(Q[i], i) : Q[i];
      const scores = new Float64Array(i + 1);
      for (let j = 0; j <= i; j++) {
        const kj = useRope ? applyRoPEVec(K[j], j) : K[j];
        scores[j] = dot(qi, kj) * scale;
      }
      const attn = softmax(scores);
      if (i === n - 1) lastAttn = attn;
      const out = new Float64Array(dHead);
      for (let j = 0; j <= i; j++) {
        for (let d = 0; d < dHead; d++) {
          out[d] += attn[j] * V[j][d];
        }
      }
      outputs.push(out);
    }
    return { lastOutput: outputs[n - 1], lastAttn };
  }

  function runDecodeSimulation(cfg) {
    const {
      promptLen = 4,
      genLen = 8,
      nLayers = 32,
      nQHeads = 32,
      nKvHeads = 8,
      dHead = 128,
      bytesPerParam = 2, // FP16=2, INT8/FP8=1
      useRope = true,
    } = cfg;

    const totalLen = promptLen + genLen;
    // Tiny real Float64Array vectors (d=8) to verify exact mathematical equivalence
    const { Q, K, V } = generateDeterministicTokens(totalLen, 8, 42);
    const cachedK = [];
    const cachedV = [];
    const steps = [];

    let cumNoCacheFlops = 0;
    let cumCacheFlops = 0;

    for (let t = 0; t < totalLen; t++) {
      const isPrefill = t < promptLen;
      const seqNow = t + 1;

      // Exact KV-cache append for token t
      const kt = useRope ? applyRoPEVec(K[t], t) : K[t];
      cachedK.push(kt);
      cachedV.push(V[t]);

      // Cached attention for token t only
      const qt = useRope ? applyRoPEVec(Q[t], t) : Q[t];
      const scale = 1 / Math.sqrt(8);
      const scores = new Float64Array(seqNow);
      for (let j = 0; j <= t; j++) scores[j] = dot(qt, cachedK[j]) * scale;
      const attnCached = softmax(scores);
      const outCached = new Float64Array(8);
      for (let j = 0; j <= t; j++) {
        for (let d = 0; d < 8; d++) outCached[d] += attnCached[j] * cachedV[j][d];
      }

      // Verify exact equivalence with full recompute
      const fullRes = runCausalFull(Q, K, V, t, useRope);
      let maxErr = 0;
      for (let d = 0; d < 8; d++) {
        maxErr = Math.max(maxErr, Math.abs(outCached[d] - fullRes.lastOutput[d]));
      }

      // Realistic Transformer FLOPs model (2*d_model*d_proj + 2*seq*d_head per layer)
      const dModel = nQHeads * dHead;
      const kvDim = nKvHeads * dHead;
      const projPerToken = 2 * dModel * (dModel + 2 * kvDim + dModel);
      const attnNoCache = 4 * nQHeads * dHead * (seqNow * seqNow) / 2;
      const stepNoCacheFlops = nLayers * (seqNow * projPerToken + attnNoCache);
      const stepCacheFlops = nLayers * (projPerToken + 4 * nQHeads * dHead * seqNow);

      if (!isPrefill) {
        cumNoCacheFlops += stepNoCacheFlops;
        cumCacheFlops += stepCacheFlops;
      }

      // KV Cache memory in MB: 2 (K+V) * nLayers * seqNow * nKvHeads * dHead * bytes
      const kvMemMB = (2 * nLayers * seqNow * nKvHeads * dHead * bytesPerParam) / (1024 * 1024);

      steps.push({
        t,
        seqNow,
        isPrefill,
        maxEquivErr: maxErr,
        stepNoCacheMFlops: stepNoCacheFlops / 1e6,
        stepCacheMFlops: stepCacheFlops / 1e6,
        cumNoCacheGFlops: cumNoCacheFlops / 1e9,
        cumCacheGFlops: cumCacheFlops / 1e9,
        kvMemMB,
        attnWeights: Array.from(attnCached),
        ropeQAngle: (t * 0.35),
      });
    }

    const totalSavedPct = cumNoCacheFlops > 0 ? ((1 - cumCacheFlops / cumNoCacheFlops) * 100) : 0;
    return { steps, totalSavedPct, promptLen, genLen };
  }

  const KVCacheEngine = { applyRoPEVec, rotate2D, runCausalFull, runDecodeSimulation };
  if (typeof module !== 'undefined' && module.exports) module.exports = KVCacheEngine;
  root.KVCacheEngine = KVCacheEngine;
})(typeof window !== 'undefined' ? window : globalThis);
