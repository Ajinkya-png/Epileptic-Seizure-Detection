/* NeuroScan AI — frontend logic
   EEG waveform renderer, probability gauge, prediction API, toast utils.
   No external dependencies required (Chart.js loaded per-page via CDN).
   -------------------------------------------------------------------- */

"use strict";

// ── Utilities ──────────────────────────────────────────────────────────

function showToast(msg, type = '') {
  let el = document.getElementById('toast');
  if (!el) return;
  el.textContent  = msg;
  el.className    = 'toast show' + (type ? ' ' + type : '');
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.classList.remove('show'); }, 3200);
}

function setLoading(on) {
  const spinner = document.getElementById('predict-spinner');
  const icon    = document.getElementById('predict-icon');
  const btn     = document.getElementById('btn-predict');
  const runAll  = document.getElementById('btn-run-all');
  if (spinner) spinner.classList.toggle('active', on);
  if (icon)    icon.style.display = on ? 'none' : '';
  if (btn)     btn.disabled = on;
  if (runAll)  runAll.disabled = on;
}


// ── EEG Waveform renderer ──────────────────────────────────────────────

const EEG = (() => {
  let _values = null;

  function draw(values) {
    _values = values;
    const canvas = document.getElementById('eeg-canvas');
    if (!canvas) return;

    const dpr    = window.devicePixelRatio || 1;
    const W      = canvas.offsetWidth  || 680;
    const H      = canvas.offsetHeight || 160;
    canvas.width  = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    ctx.clearRect(0, 0, W, H);

    // Grid lines
    ctx.strokeStyle = '#1c2230';
    ctx.lineWidth = 1;
    const gridLines = 4;
    for (let i = 1; i < gridLines; i++) {
      const y = (H / gridLines) * i;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }
    for (let i = 1; i < 8; i++) {
      const x = (W / 8) * i;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }

    // Zero line
    ctx.strokeStyle = '#2a3347';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
    ctx.setLineDash([]);

    if (!values || values.length === 0) return;

    const min  = Math.min(...values);
    const max  = Math.max(...values);
    const span = max - min || 1;
    const pad  = 20;

    // Map to canvas coords
    const pts = values.map((v, i) => ({
      x: (i / (values.length - 1)) * W,
      y: pad + ((max - v) / span) * (H - pad * 2),
    }));

    // Area fill
    const grad = ctx.createLinearGradient(0, 0, 0, H);
    grad.addColorStop(0,   'rgba(88,166,255,0.18)');
    grad.addColorStop(0.6, 'rgba(88,166,255,0.04)');
    grad.addColorStop(1,   'rgba(88,166,255,0)');
    ctx.beginPath();
    ctx.moveTo(pts[0].x, H);
    ctx.lineTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      const cp = (pts[i - 1].x + pts[i].x) / 2;
      ctx.bezierCurveTo(cp, pts[i-1].y, cp, pts[i].y, pts[i].x, pts[i].y);
    }
    ctx.lineTo(pts[pts.length - 1].x, H);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Signal line
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      const cp = (pts[i - 1].x + pts[i].x) / 2;
      ctx.bezierCurveTo(cp, pts[i-1].y, cp, pts[i].y, pts[i].x, pts[i].y);
    }
    ctx.strokeStyle = '#58a6ff';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Placeholder hide
    const ph = document.getElementById('waveform-placeholder');
    if (ph) ph.style.display = 'none';
  }

  function clear() {
    _values = null;
    const canvas = document.getElementById('eeg-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const ph = document.getElementById('waveform-placeholder');
    if (ph) ph.style.display = '';
  }

  function get() { return _values; }

  return { draw, clear, get };
})();


// ── Probability gauge ──────────────────────────────────────────────────

const Gauge = (() => {
  // Arc length for the semicircle track (r=60 from viewBox)
  const TOTAL_DASH = 188.5;

  function update(prob) {
    const fill    = document.getElementById('gauge-fill');
    const valEl   = document.getElementById('gauge-value');
    const labelEl = document.getElementById('gauge-sublabel');
    if (!fill || !valEl) return;

    const pct = Math.max(0, Math.min(1, prob));
    const offset = TOTAL_DASH * (1 - pct);

    // Color
    let color;
    if (pct >= 0.7)      color = '#f85149'; // warn
    else if (pct >= 0.4) color = '#d29922'; // yellow
    else                 color = '#3fb950'; // accent green

    fill.style.transition = 'stroke-dashoffset 0.6s cubic-bezier(.4,0,.2,1), stroke 0.3s';
    fill.style.strokeDashoffset = offset;
    fill.style.stroke = color;

    valEl.textContent = (pct * 100).toFixed(1) + '%';
    valEl.style.color = color;

    if (labelEl) {
      labelEl.textContent = pct >= 0.5 ? 'Likely seizure activity' : 'Likely normal activity';
    }

    // Progress bar
    const bar     = document.getElementById('prob-bar');
    const barWrap = document.getElementById('prob-bar-wrap');
    if (bar && barWrap) {
      barWrap.style.display = '';
      bar.style.width = (pct * 100) + '%';
      bar.className = 'progress-bar-fill' + (pct >= 0.7 ? ' high' : pct < 0.4 ? ' low' : '');
    }
  }

  function reset() {
    const fill    = document.getElementById('gauge-fill');
    const valEl   = document.getElementById('gauge-value');
    const labelEl = document.getElementById('gauge-sublabel');
    const barWrap = document.getElementById('prob-bar-wrap');
    if (fill) { fill.style.strokeDashoffset = TOTAL_DASH; fill.style.stroke = '#58a6ff'; }
    if (valEl) { valEl.textContent = '—'; valEl.style.color = 'var(--text-muted)'; }
    if (labelEl) labelEl.textContent = 'load a sample and run predict';
    if (barWrap) barWrap.style.display = 'none';
  }

  return { update, reset };
})();


// ── Prediction result display ──────────────────────────────────────────

let _trueLabel = null;

function showResult(data, trueLabel) {
  const resultEl   = document.getElementById('prediction-result');
  const placeholder = document.getElementById('result-placeholder');
  const modelName  = document.getElementById('result-model-name');
  const pillWrap   = document.getElementById('result-pill-wrap');

  if (!resultEl) return;

  resultEl.classList.add('visible');
  if (placeholder) placeholder.style.display = 'none';
  if (modelName)   { modelName.textContent = data.model; modelName.style.display = ''; }

  // Result pill
  if (pillWrap) {
    const isSeizure = data.label === 1;
    pillWrap.innerHTML = `
      <span class="result-pill ${isSeizure ? 'seizure' : 'nonseizure'}">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="width:12px;height:12px;">
          ${isSeizure
            ? '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>'
            : '<path d="M20 6L9 17l-5-5"/>'}
        </svg>
        ${data.label_name}
      </span>`;
  }

  const setProp = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
  setProp('res-prob',  data.probability.toFixed(4));
  setProp('res-conf',  data.confidence + '%');
  setProp('res-model', data.model);

  if (trueLabel !== null && trueLabel !== undefined) {
    setProp('res-true', trueLabel === 1 ? 'Seizure (1)' : 'Non-seizure (0)');

    const gtCard = document.getElementById('ground-truth-card');
    if (gtCard) {
      gtCard.style.display = '';
      const correct    = data.label === trueLabel;
      const iconEl     = document.getElementById('correct-icon');
      const textEl     = document.getElementById('correct-text');
      const trueLblEl  = document.getElementById('true-label-text');
      if (iconEl)    iconEl.textContent  = correct ? '✓' : '✗';
      if (textEl) {
        textEl.textContent = correct ? 'Correct prediction' : 'Incorrect prediction';
        textEl.style.color = correct ? 'var(--accent)' : 'var(--warn)';
      }
      if (trueLblEl) trueLblEl.textContent = 'Ground truth label: ' + (trueLabel === 1 ? 'Seizure' : 'Non-seizure');
    }
  }
}

function clearResult() {
  const resultEl = document.getElementById('prediction-result');
  const placeholder = document.getElementById('result-placeholder');
  const gtCard   = document.getElementById('ground-truth-card');
  if (resultEl)   resultEl.classList.remove('visible');
  if (placeholder) placeholder.style.display = '';
  if (gtCard)     gtCard.style.display = 'none';
  const modelName = document.getElementById('result-model-name');
  if (modelName)  modelName.style.display = 'none';
  _trueLabel = null;
}


// ── Sample loader ──────────────────────────────────────────────────────

async function loadSample() {
  const filter  = document.getElementById('sample-filter')?.value || 'any';
  const badge   = document.getElementById('sample-label-badge');
  const btnLoad = document.getElementById('btn-load-sample');
  const btnClear = document.getElementById('btn-clear');

  if (btnLoad) btnLoad.disabled = true;

  try {
    const resp = await fetch('/api/sample?filter=' + encodeURIComponent(filter));
    if (!resp.ok) throw new Error('Dataset not available (' + resp.status + ')');
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    _trueLabel = data.true_label;
    EEG.draw(data.values);
    clearResult();
    Gauge.reset();

    if (badge) {
      badge.textContent = _trueLabel === 1 ? 'Seizure' : 'Non-seizure';
      badge.className   = 'tag ' + (_trueLabel === 1 ? 'tag-red' : 'tag-green');
      badge.style.display = '';
    }
    if (btnClear) btnClear.disabled = false;

  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    if (btnLoad) btnLoad.disabled = false;
  }
}


// ── Prediction call ────────────────────────────────────────────────────

async function runPrediction() {
  const values = EEG.get();
  if (!values) { showToast('Load a sample first.', 'error'); return; }

  const modelName = document.getElementById('model-select')?.value;
  if (!modelName)  { showToast('No model selected.', 'error'); return; }

  setLoading(true);
  try {
    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: modelName, values }),
    });
    const data = await resp.json();
    if (!resp.ok || data.error) throw new Error(data.error || 'Prediction failed');

    Gauge.update(data.probability);
    showResult(data, _trueLabel);

  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    setLoading(false);
  }
}


// ── Run all models ─────────────────────────────────────────────────────

async function runAllModels() {
  const values = EEG.get();
  if (!values) { showToast('Load a sample first.', 'error'); return; }

  const models = window.TRAINED_MODELS || [];
  if (!models.length) { showToast('No trained models available.', 'error'); return; }

  const card    = document.getElementById('all-models-card');
  const tbody   = document.getElementById('all-models-tbody');
  const subtitle = document.getElementById('all-models-subtitle');
  if (!card || !tbody) return;

  setLoading(true);
  tbody.innerHTML = '';
  card.style.display = '';

  const results = [];
  for (const m of models) {
    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: m, values }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error);
      results.push(data);
    } catch (err) {
      results.push({ model: m, error: err.message });
    }
  }

  results.forEach(r => {
    const tr = document.createElement('tr');
    if (r.error) {
      tr.innerHTML = `<td class="mono">${r.model}</td><td colspan="3" style="color:var(--text-muted);">Error: ${r.error}</td>`;
    } else {
      const isSeizure = r.label === 1;
      tr.innerHTML = `
        <td class="mono">${r.model}</td>
        <td>
          <span class="tag ${isSeizure ? 'tag-red' : 'tag-green'}">${r.label_name}</span>
        </td>
        <td class="mono">${r.probability.toFixed(4)}</td>
        <td>${r.confidence}%</td>`;
    }
    tbody.appendChild(tr);
  });

  if (subtitle) {
    const agreed = results.filter(r => !r.error).every(r => r.label === results.find(x => !x.error)?.label);
    subtitle.textContent = agreed ? 'all models agree' : 'models disagree — review results';
    subtitle.style.color = agreed ? 'var(--accent)' : 'var(--warn)';
  }

  setLoading(false);
}


// ── Wire up event listeners ────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  // Predict page
  const btnLoad    = document.getElementById('btn-load-sample');
  const btnPredict = document.getElementById('btn-predict');
  const btnClear   = document.getElementById('btn-clear');
  const btnRunAll  = document.getElementById('btn-run-all');

  if (btnLoad)    btnLoad.addEventListener('click', loadSample);
  if (btnPredict) btnPredict.addEventListener('click', runPrediction);
  if (btnRunAll)  btnRunAll.addEventListener('click', runAllModels);

  if (btnClear) {
    btnClear.addEventListener('click', () => {
      EEG.clear();
      Gauge.reset();
      clearResult();
      btnClear.disabled = true;
      const badge = document.getElementById('sample-label-badge');
      if (badge) badge.style.display = 'none';
      const allCard = document.getElementById('all-models-card');
      if (allCard) allCard.style.display = 'none';
    });
  }

  // Resize waveform on window resize
  window.addEventListener('resize', () => {
    const vals = EEG.get();
    if (vals) EEG.draw(vals);
  });
});


// ── Training panel ─────────────────────────────────────────────────────────

const Trainer = (() => {
  let _sse       = null;
  let _lineCount = 0;

  function _classify(text) {
    const t = text.toLowerCase();
    if (t.includes('epoch '))                             return 'log-epoch';
    if (t.includes('loss:') || t.includes('val_loss'))   return 'log-loss';
    if (t.includes('accuracy') || t.includes('acc:'))    return 'log-acc';
    if (t.includes('warning') || t.includes('warn'))     return 'log-warn';
    if (t.includes('error') || t.includes('traceback'))  return 'log-error';
    if (t.includes('saved') || t.includes('complete') ||
        t.includes('finished') || t.includes('done'))    return 'log-done';
    if (t.startsWith('---') || t.startsWith('==='))      return 'log-sep';
    if (t.includes('info') || t.startsWith('['))         return 'log-info';
    return '';
  }

  function _appendLine(text) {
    const log = document.getElementById('train-log');
    if (!log) return;
    const prev = log.querySelector('.log-cursor');
    if (prev) prev.classList.remove('log-cursor');
    const span = document.createElement('div');
    const cls  = _classify(text);
    if (cls) span.className = cls;
    span.textContent = text || '\u00a0';
    log.appendChild(span);
    _lineCount++;
    if (_trainRunning()) span.classList.add('log-cursor');
    log.scrollTop = log.scrollHeight;
    const counter = document.getElementById('train-log-lines');
    if (counter) counter.textContent = _lineCount + ' lines';
  }

  function _trainRunning() {
    const badge = document.getElementById('train-status-badge');
    return badge && badge.dataset.running === 'true';
  }

  function _setRunning(on, models) {
    const startBtn   = document.getElementById('btn-train-start');
    const stopBtn    = document.getElementById('btn-train-stop');
    const clearBtn   = document.getElementById('btn-train-clear-log');
    const spinner    = document.getElementById('train-spinner');
    const badge      = document.getElementById('train-status-badge');
    const meta       = document.getElementById('train-card-meta');
    const logWrap    = document.getElementById('train-log-wrap');
    const checkboxes = document.querySelectorAll('.model-checkbox');

    if (startBtn) startBtn.style.display = on ? 'none' : '';
    if (stopBtn)  stopBtn.style.display  = on ? ''     : 'none';
    if (spinner)  spinner.classList.toggle('active', on);
    if (logWrap)  logWrap.style.display  = '';
    if (badge) {
      badge.style.display   = '';
      badge.dataset.running = on ? 'true' : 'false';
      if (on) { badge.textContent = 'Running'; badge.className = 'tag tag-blue'; }
    }
    if (meta) meta.textContent = on ? 'training ' + (models || []).join(', ') + '...' : '';
    checkboxes.forEach(cb => { cb.disabled = on; });
    if (!on && clearBtn) clearBtn.style.display = '';
  }

  function _setDone(success) {
    const badge   = document.getElementById('train-status-badge');
    const stopBtn = document.getElementById('btn-train-stop');
    const spinner = document.getElementById('train-spinner');
    const meta    = document.getElementById('train-card-meta');
    if (stopBtn)  stopBtn.style.display = 'none';
    if (spinner)  spinner.classList.remove('active');
    if (badge) {
      badge.dataset.running = 'false';
      badge.textContent     = success ? 'Done' : 'Failed';
      badge.className       = success ? 'tag tag-green' : 'tag tag-red';
    }
    if (meta) meta.textContent = success ? 'training complete' : 'training failed';
    document.querySelectorAll('.log-cursor').forEach(el => el.classList.remove('log-cursor'));
    document.querySelectorAll('.model-checkbox').forEach(cb => { cb.disabled = false; });
  }

  async function start() {
    const selected = [...document.querySelectorAll('.model-checkbox:checked')].map(c => c.value);
    if (!selected.length) { showToast('Select at least one model.', 'error'); return; }
    const tuneEl = document.getElementById('train-tune-check');
    const tune   = tuneEl ? tuneEl.checked : false;

    let resp, data;
    try {
      resp = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ models: selected, tune }),
      });
      data = await resp.json();
    } catch (err) { showToast('Could not reach server: ' + err.message, 'error'); return; }
    if (!resp.ok || data.error) { showToast(data.error || 'Failed to start training.', 'error'); return; }

    const log = document.getElementById('train-log');
    if (log) log.innerHTML = '';
    _lineCount = 0;
    _setRunning(true, selected);
    _appendLine('> Starting training: ' + selected.join(', ') + (tune ? '  [with HP tuning]' : ''));
    _appendLine('');

    if (_sse) _sse.close();
    _sse = new EventSource('/api/train/stream');
    _sse.onmessage = (e) => {
      const msg = e.data;
      if (msg.startsWith('__DONE__')) {
        const code    = parseInt(msg.replace('__DONE__', ''), 10);
        const success = code === 0;
        _sse.close(); _sse = null;
        _setDone(success);
        _appendLine('');
        _appendLine(success ? '> Training complete.' : '> Training exited with code ' + code + '.');
        const evalEl = document.getElementById('train-eval-check');
        if (success && evalEl && evalEl.checked) _runEvaluate();
        else setTimeout(() => location.reload(), 2000);
      } else {
        _appendLine(msg);
      }
    };
    _sse.onerror = () => {
      if (_sse) { _sse.close(); _sse = null; }
      _setDone(false);
      _appendLine('> Connection to server lost.');
    };
  }

  async function stop() {
    if (_sse) { _sse.close(); _sse = null; }
    try { await fetch('/api/train/stop', { method: 'POST' }); } catch (_e) {}
    _setDone(false);
    _appendLine('> Stopped by user.');
  }

  async function _runEvaluate() {
    _appendLine('');
    _appendLine('> Starting evaluation...');
    try {
      const resp = await fetch('/api/evaluate', { method: 'POST' });
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      const evalSse = new EventSource('/api/evaluate/stream');
      evalSse.onmessage = (e) => {
        if (e.data.startsWith('__DONE__')) {
          evalSse.close();
          _appendLine('> Evaluation complete. Reloading...');
          setTimeout(() => location.reload(), 1500);
        } else {
          _appendLine(e.data);
        }
      };
      evalSse.onerror = () => { evalSse.close(); setTimeout(() => location.reload(), 1000); };
    } catch (err) {
      _appendLine('> Evaluation unavailable: ' + err.message + '. Reloading...');
      setTimeout(() => location.reload(), 1500);
    }
  }

  async function checkOnLoad() {
    try {
      const resp = await fetch('/api/train/running');
      const data = await resp.json();
      if (!data.running) return;
      _setRunning(true, data.models);
      const logWrap = document.getElementById('train-log-wrap');
      if (logWrap) logWrap.style.display = '';
      _appendLine('> Training in progress -- reconnecting to log stream...');
      if (_sse) _sse.close();
      _sse = new EventSource('/api/train/stream');
      _sse.onmessage = (e) => {
        const msg = e.data;
        if (msg.startsWith('__DONE__')) {
          const code = parseInt(msg.replace('__DONE__', ''), 10);
          _sse.close(); _sse = null;
          _setDone(code === 0);
          const evalEl = document.getElementById('train-eval-check');
          if (code === 0 && evalEl && evalEl.checked) _runEvaluate();
          else setTimeout(() => location.reload(), 2000);
        } else {
          _appendLine(msg);
        }
      };
      _sse.onerror = () => { if (_sse) { _sse.close(); _sse = null; } };
    } catch (_e) {}
  }

  return { start, stop, checkOnLoad };
})();


// ── Wire up training panel on DOMContentLoaded ─────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  const btnStart    = document.getElementById('btn-train-start');
  const btnStop     = document.getElementById('btn-train-stop');
  const btnClearLog = document.getElementById('btn-train-clear-log');

  if (btnStart)    btnStart.addEventListener('click', () => Trainer.start());
  if (btnStop)     btnStop.addEventListener('click',  () => Trainer.stop());
  if (btnClearLog) {
    btnClearLog.addEventListener('click', () => {
      const log = document.getElementById('train-log');
      if (log) log.innerHTML = '';
      const counter = document.getElementById('train-log-lines');
      if (counter) counter.textContent = '';
    });
  }

  if (document.getElementById('train-card')) {
    Trainer.checkOnLoad();
  }
});
