(() => {
  const { runDecodeSimulation } = window.KVCacheEngine;
  const { renderMainCanvas, renderFlopsCanvas } = window.KVRenderer;

  const I18N = {
    en: {
      subtitle: 'Interactive LLM KV-Cache, GQA Memory & RoPE Inference Visualizer',
      tabLab: 'Inference Lab', tabGuide: 'Architecture & Guide',
      play: 'Play', pause: 'Pause', step: 'Step', reset: 'Reset',
      stepLbl: 'Token t', viewKv: 'KV-Cache Matrix', viewRope: 'RoPE Rotation',
      chartTitle: 'Cumulative Decode Compute: No Cache O(N³) vs KV-Cache O(N²)',
      ctrlTitle: 'MODEL & DECODE CONTROLS', lblPrompt: 'Prompt Tokens (P)', lblGen: 'Generated Tokens (G)',
      lblAttn: 'Attention Sharing (GQA)', lblQuant: 'KV Precision', kpiTitle: 'LIVE STEP TELEMETRY',
    },
    zh: {
      subtitle: 'LLM KV-Cache 注意力快取、GQA 記憶體優化與 RoPE 位置編碼視覺化實驗室',
      tabLab: '推論加速實驗室', tabGuide: '原理與架構說明',
      play: '播放', pause: '暫停', step: '單步', reset: '重置',
      stepLbl: 'Token t', viewKv: 'KV-Cache 矩陣對比', viewRope: 'RoPE 旋轉位置編碼',
      chartTitle: '累積解碼運算量：無快取 O(N³) vs 開啟 KV-Cache O(N²)',
      ctrlTitle: '模型與解碼參數', lblPrompt: 'Prompt 長度 (P)', lblGen: '生成 Token 數 (G)',
      lblAttn: 'Attention 共享架構 (GQA)', lblQuant: 'KV 快取精度', kpiTitle: '即時單步遙測指標',
    }
  };

  let lang = 'en';
  let isDark = false;
  let viewMode = 'kv';
  let curT = 0;
  let sim = null;
  let timer = null;

  const promptSlider = document.getElementById('promptSlider');
  const genSlider = document.getElementById('genSlider');
  const gqaSel = document.getElementById('gqaSel');
  const quantSel = document.getElementById('quantSel');
  const stepScrubber = document.getElementById('stepScrubber');
  const mainCanvas = document.getElementById('mainCanvas');
  const flopsCanvas = document.getElementById('flopsCanvas');

  function recompute() {
    const promptLen = parseInt(promptSlider.value, 10);
    const genLen = parseInt(genSlider.value, 10);
    document.getElementById('valPrompt').textContent = promptLen;
    document.getElementById('valGen').textContent = genLen;
    sim = runDecodeSimulation({
      promptLen,
      genLen,
      nKvHeads: parseInt(gqaSel.value, 10),
      bytesPerParam: parseInt(quantSel.value, 10),
    });
    const maxT = sim.steps.length - 1;
    stepScrubber.max = String(maxT);
    if (curT > maxT) curT = maxT;
    renderAll();
  }

  function renderAll() {
    if (!sim) return;
    const s = sim.steps[curT];
    const maxT = sim.steps.length - 1;
    stepScrubber.value = String(curT);
    document.getElementById('stepVal').textContent = `${curT} / ${maxT}`;

    const isZh = lang === 'zh';
    const phase = s.isPrefill ? (isZh ? 'Prefill 預填階段' : 'Prefill Phase') : (isZh ? 'Decode 自回歸生成' : 'Decode Step');
    document.getElementById('statusBanner').innerHTML = isZh
      ? `<span>Token t=${curT} (<strong>${phase}</strong>) ｜ 序列長度 N=${s.seqNow}</span><span class="ok">數值誤差 ${s.maxEquivErr.toExponential(1)} (完全等價 ✓)</span>`
      : `<span>Token t=${curT} (<strong>${phase}</strong>) | Sequence Len N=${s.seqNow}</span><span class="ok">Equivalence Err: ${s.maxEquivErr.toExponential(1)} ✓</span>`;

    document.getElementById('savedBadge').textContent = isZh
      ? `累計節省算力: ${sim.totalSavedPct.toFixed(1)}%`
      : `Decode FLOPs Saved: ${sim.totalSavedPct.toFixed(1)}%`;

    document.getElementById('kpiBody').innerHTML = `
      <tr><td>${isZh ? '無快取本步運算' : 'No-Cache Step'}</td><td class="err">${s.stepNoCacheMFlops.toFixed(1)} MFLOPs</td></tr>
      <tr><td>${isZh ? 'KV-Cache 本步運算' : 'KV-Cache Step'}</td><td class="ok">${s.stepCacheMFlops.toFixed(1)} MFLOPs</td></tr>
      <tr><td>${isZh ? 'KV-Cache 佔用記憶體' : 'KV Cache Memory'}</td><td>${s.kvMemMB.toFixed(2)} MB</td></tr>
      <tr><td>${isZh ? '節省比例' : 'FLOPs Saved'}</td><td class="ok">${sim.totalSavedPct.toFixed(1)}%</td></tr>
    `;

    renderMainCanvas(mainCanvas, sim, curT, viewMode);
    renderFlopsCanvas(flopsCanvas, sim, curT);
  }

  function renderGuide() {
    const isZh = lang === 'zh';
    document.getElementById('guidePage').innerHTML = isZh
      ? `<div class="card"><h3>什麼是 KV-Cache？</h3><p>Transformer 生成第 <code>t</code> 個字時，前面所有字的 <code>K</code> 與 <code>V</code> 向量其實不會改變。開啟 <strong>KV-Cache</strong> 後，只需計算最新一個字的 <code>q_t, k_t, v_t</code> 並接在快取後方，將單步複雜度從 <code>O(N²)</code> 降為 <code>O(N)</code>。</p></div><div class="card"><h3>GQA 與 RoPE</h3><ul><li><strong>GQA（Grouped-Query Attention）：</strong>讓多組 Query 頭共享較少的 KV 頭（如 Llama-3 <code>32Q/8KV</code>），直接省下 <strong>4× KV 記憶體</strong>。</li><li><strong>RoPE（旋轉位置編碼）：</strong>把向量旋轉 <code>m·θ</code> 角度，使內積 <code>⟨R_m q, R_n k⟩</code> 只取決於相對距離 <code>(m-n)</code>。</li></ul></div>`
      : `<div class="card"><h3>Why KV-Cache Matters</h3><p>During autoregressive decoding, past keys <code>K</code> and values <code>V</code> remain constant. Caching them reduces per-step attention projection and matrix compute from <code>O(N²)</code> down to <code>O(N)</code> while staying mathematically identical.</p></div><div class="card"><h3>GQA &amp; RoPE</h3><ul><li><strong>GQA:</strong> Sharing KV heads across Q heads (e.g. <code>32Q/8KV</code>) shrinks KV-Cache VRAM by <strong>4×</strong>.</li><li><strong>RoPE:</strong> Rotating Q/K by <code>m·θ</code> makes attention scores depend purely on relative offset <code>(m - n)</code>.</li></ul></div>`;
  }

  function applyI18n() {
    const d = I18N[lang];
    document.querySelectorAll('[data-i18n]').forEach(el => { const k = el.getAttribute('data-i18n'); if (d[k]) el.textContent = d[k]; });
    document.getElementById('themeBtn').textContent = isDark ? (lang === 'zh' ? '主題：深色' : 'Theme: Dark') : (lang === 'zh' ? '主題：淺色' : 'Theme: Light');
    document.getElementById('playBtn').textContent = timer ? d.pause : d.play;
    renderGuide();
    renderAll();
  }

  document.getElementById('langEnBtn').onclick = () => { lang = 'en'; langEnBtn.classList.add('active'); langZhBtn.classList.remove('active'); applyI18n(); };
  document.getElementById('langZhBtn').onclick = () => { lang = 'zh'; langZhBtn.classList.add('active'); langEnBtn.classList.remove('active'); applyI18n(); };
  document.getElementById('themeBtn').onclick = () => { isDark = !isDark; document.body.classList.toggle('dark', isDark); applyI18n(); };
  document.getElementById('tabLabBtn').onclick = () => { tabLabBtn.classList.add('active'); tabGuideBtn.classList.remove('active'); labPage.classList.remove('hidden'); guidePage.classList.add('hidden'); };
  document.getElementById('tabGuideBtn').onclick = () => { tabGuideBtn.classList.add('active'); tabLabBtn.classList.remove('active'); guidePage.classList.remove('hidden'); labPage.classList.add('hidden'); };
  document.getElementById('viewKvBtn').onclick = () => { viewMode = 'kv'; viewKvBtn.classList.add('active'); viewRopeBtn.classList.remove('active'); renderAll(); };
  document.getElementById('viewRopeBtn').onclick = () => { viewMode = 'rope'; viewRopeBtn.classList.add('active'); viewKvBtn.classList.remove('active'); renderAll(); };

  document.getElementById('playBtn').onclick = () => {
    if (timer) { clearInterval(timer); timer = null; applyI18n(); return; }
    if (curT >= sim.steps.length - 1) curT = 0;
    timer = setInterval(() => {
      if (curT >= sim.steps.length - 1) { clearInterval(timer); timer = null; applyI18n(); return; }
      curT++; renderAll();
    }, 450);
    applyI18n();
  };
  document.getElementById('stepBtn').onclick = () => { curT = curT >= sim.steps.length - 1 ? 0 : curT + 1; renderAll(); };
  document.getElementById('resetBtn').onclick = () => { curT = 0; renderAll(); };
  stepScrubber.oninput = () => { curT = parseInt(stepScrubber.value, 10); renderAll(); };
  [promptSlider, genSlider, gqaSel, quantSel].forEach(el => el.addEventListener('change', recompute));
  promptSlider.oninput = recompute;
  genSlider.oninput = recompute;

  recompute();
  applyI18n();
})();
