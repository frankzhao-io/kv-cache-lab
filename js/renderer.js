((root) => {
  function getColors() {
    const cs = getComputedStyle(document.body);
    return {
      bg: cs.getPropertyValue('--canvas-bg').trim(),
      panel: cs.getPropertyValue('--panel').trim(),
      elevated: cs.getPropertyValue('--elevated').trim(),
      border: cs.getPropertyValue('--border').trim(),
      text: cs.getPropertyValue('--text').trim(),
      muted: cs.getPropertyValue('--muted').trim(),
      primary: cs.getPropertyValue('--primary').trim(),
      ok: cs.getPropertyValue('--ok').trim(),
      err: cs.getPropertyValue('--err').trim(),
      warn: cs.getPropertyValue('--warn').trim(),
    };
  }

  function setupCanvas(canvas, w, h) {
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  function renderKvMatrixView(ctx, w, h, sim, stepIdx, colors) {
    const step = sim.steps[stepIdx];
    const n = step.seqNow;
    const total = sim.steps.length;
    const cell = Math.max(10, Math.min(20, Math.floor(260 / Math.max(total, 8))));

    // Left panel: Without KV-Cache (Full Recompute t x t)
    const lx = 36, ly = 54;
    ctx.fillStyle = colors.text; ctx.font = '700 13px sans-serif';
    ctx.fillText(`Without KV-Cache — Recomputes ${n}×${n} Causal Matrix`, lx, 28);
    ctx.fillStyle = colors.err; ctx.font = '600 11px ui-monospace, monospace';
    ctx.fillText(`Step Compute: ${step.stepNoCacheMFlops.toFixed(1)} MFLOPs (O(N²))`, lx, 44);

    for (let r = 0; r < n; r++) {
      for (let c = 0; c <= r; c++) {
        const isCurrent = r === n - 1;
        ctx.fillStyle = isCurrent ? 'rgba(220, 38, 38, 0.78)' : 'rgba(220, 38, 38, 0.25)';
        ctx.fillRect(lx + c * cell, ly + r * cell, cell - 2, cell - 2);
      }
    }

    // Right panel: With KV-Cache (1 x t row + cached K/V)
    const rx = 460, ry = 54;
    ctx.fillStyle = colors.text; ctx.font = '700 13px sans-serif';
    ctx.fillText(`With KV-Cache — Reads Cached K,V (1×${n} Row Only)`, rx, 28);
    ctx.fillStyle = colors.ok; ctx.font = '600 11px ui-monospace, monospace';
    ctx.fillText(`Step Compute: ${step.stepCacheMFlops.toFixed(1)} MFLOPs (O(N)) | Cache: ${step.kvMemMB.toFixed(1)} MB`, rx, 44);

    for (let r = 0; r < n; r++) {
      for (let c = 0; c <= r; c++) {
        if (r < n - 1) {
          ctx.fillStyle = 'rgba(100, 116, 139, 0.16)'; // Cached (no recompute!)
        } else {
          const wAttn = step.attnWeights[c] || 0;
          ctx.fillStyle = `rgba(5, 150, 105, ${Math.min(1, 0.25 + wAttn * 1.4)})`;
        }
        ctx.fillRect(rx + c * cell, ry + r * cell, cell - 2, cell - 2);
      }
    }

    // Legend
    ctx.fillStyle = colors.muted; ctx.font = '11px sans-serif';
    ctx.fillText('Red = wasted recomputation every step   |   Gray = reused from KV-Cache   |   Green = active q_t · K_cache', lx, h - 14);
  }

  function renderRopeView(ctx, w, h, sim, stepIdx, colors) {
    const step = sim.steps[stepIdx];
    const cx = 240, cy = 190, rad = 115;

    ctx.strokeStyle = colors.border; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - rad - 15, cy); ctx.lineTo(cx + rad + 15, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx, cy - rad - 15); ctx.lineTo(cx, cy + rad + 15); ctx.stroke();

    // Draw rotated K positions 0..stepIdx in slate/green and current Q_t in blue
    for (let m = 0; m <= stepIdx; m++) {
      const ang = m * 0.35;
      const isCur = m === stepIdx;
      const kx = cx + Math.cos(ang) * (rad * 0.82);
      const ky = cy - Math.sin(ang) * (rad * 0.82);
      ctx.strokeStyle = isCur ? colors.ok : colors.border;
      ctx.lineWidth = isCur ? 2.5 : 1.2;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(kx, ky); ctx.stroke();
      ctx.fillStyle = isCur ? colors.ok : colors.muted;
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillText(`k${m}`, kx + 4, ky - 4);
    }

    // Query q_t
    const qAng = stepIdx * 0.35 + 0.25;
    const qx = cx + Math.cos(qAng) * rad;
    const qy = cy - Math.sin(qAng) * rad;
    ctx.strokeStyle = colors.primary; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(qx, qy); ctx.stroke();
    ctx.fillStyle = colors.primary; ctx.font = '700 12px ui-monospace, monospace';
    ctx.fillText(`q_${stepIdx} (θ=${(stepIdx * 0.35).toFixed(2)} rad)`, qx + 8, qy);

    // Right explanation box
    const rx = 460;
    ctx.fillStyle = colors.text; ctx.font = '700 15px sans-serif';
    ctx.fillText('Rotary Position Embedding (RoPE)', rx, 70);
    ctx.fillStyle = colors.muted; ctx.font = '13px sans-serif';
    ctx.fillText(`Current token position: m = ${stepIdx}`, rx, 105);
    ctx.fillText('Each token pair (x_2i, x_{2i+1}) rotates by m·θ_i.', rx, 132);
    ctx.fillText('Dot product <R_m q, R_n k> depends ONLY on (m - n)!', rx, 159);
    ctx.fillStyle = colors.ok; ctx.font = '700 12.5px ui-monospace, monospace';
    ctx.fillText(`Equivalence Err (Cached vs Full): ${step.maxEquivErr.toExponential(1)}`, rx, 200);
  }

  function renderMainCanvas(canvas, sim, stepIdx, viewMode) {
    const w = 880, h = 360;
    const ctx = setupCanvas(canvas, w, h);
    const colors = getColors();
    ctx.fillStyle = colors.bg; ctx.fillRect(0, 0, w, h);
    if (viewMode === 'rope') {
      renderRopeView(ctx, w, h, sim, stepIdx, colors);
    } else {
      renderKvMatrixView(ctx, w, h, sim, stepIdx, colors);
    }
  }

  function renderFlopsCanvas(canvas, sim, stepIdx) {
    const w = 880, h = 120;
    const ctx = setupCanvas(canvas, w, h);
    const colors = getColors();
    ctx.fillStyle = colors.elevated; ctx.fillRect(0, 0, w, h);

    const steps = sim.steps;
    const maxG = Math.max(...steps.map(s => s.cumNoCacheGFlops), 0.1);
    const padL = 48, padR = 20, padT = 16, padB = 22, plotW = w - padL - padR, plotH = h - padT - padB;
    const xOf = (i) => padL + (i / Math.max(1, steps.length - 1)) * plotW;
    const yOf = (g) => padT + plotH - (g / maxG) * plotH;

    // No-cache O(N^3) line (red)
    ctx.strokeStyle = colors.err; ctx.lineWidth = 2.2; ctx.beginPath();
    steps.forEach((s, i) => { i === 0 ? ctx.moveTo(xOf(i), yOf(s.cumNoCacheGFlops)) : ctx.lineTo(xOf(i), yOf(s.cumNoCacheGFlops)); });
    ctx.stroke();

    // KV-cache O(N^2) line (green)
    ctx.strokeStyle = colors.ok; ctx.lineWidth = 2.2; ctx.beginPath();
    steps.forEach((s, i) => { i === 0 ? ctx.moveTo(xOf(i), yOf(s.cumCacheGFlops)) : ctx.lineTo(xOf(i), yOf(s.cumCacheGFlops)); });
    ctx.stroke();

    // Current step marker
    ctx.strokeStyle = colors.primary; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(xOf(stepIdx), padT); ctx.lineTo(xOf(stepIdx), padT + plotH); ctx.stroke();

    ctx.fillStyle = colors.muted; ctx.font = '10.5px ui-monospace, monospace';
    ctx.fillText(`Prompt (0..${sim.promptLen - 1})`, padL, h - 6);
    ctx.fillText(`Decode (${sim.promptLen}..${steps.length - 1})`, padL + 150, h - 6);
    ctx.fillStyle = colors.err; ctx.fillText('— No Cache', w - 180, 16);
    ctx.fillStyle = colors.ok; ctx.fillText('— KV-Cache', w - 90, 16);
  }

  root.KVRenderer = { renderMainCanvas, renderFlopsCanvas };
})(typeof window !== 'undefined' ? window : globalThis);
