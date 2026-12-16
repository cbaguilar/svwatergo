"""Embedded HTML pages for the event window inspector server."""
from __future__ import annotations

UI_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Event Window Inspector</title>
  <style>
    body { font-family: sans-serif; margin: 12px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
    label { font-size: 12px; color: #333; display:block; }
    input, select, button { padding: 6px; font-size: 13px; }
    table { border-collapse: collapse; width: 100%; margin-top: 8px; }
    th, td { border: 1px solid #ddd; padding: 6px; font-size: 12px; text-align: left; }
    th { background: #f3f3f3; position: sticky; top: 0; }
    .panel { border: 1px solid #ddd; padding: 10px; margin-top: 12px; }
    pre { white-space: pre-wrap; font-size: 12px; max-height: 280px; overflow: auto; }
    .mono { font-family: monospace; }
  </style>
</head>
<body>
  <h2>Event Window Inspector</h2>
  <div id="summary" class="mono"></div>
  <pre id="datasetStats" class="mono"></pre>
  <div style="margin:6px 0;">
    <a href="/parquet" target="_blank" rel="noopener">Open Parquet Query Page</a>
    |
    <a href="/upload" target="_blank" rel="noopener">Open Upload Inference Page</a>
    |
    <a href="#" onclick="loadDir(''); return false;">Browse Raw Dataset</a>
    |
    <a href="/raw/" target="_blank" rel="noopener">Open Static /raw/ Browser</a>
  </div>

  <div class="panel">
    <div class="row">
      <div><label>site</label><input id="site" value="" /></div>
      <div><label>split</label><input id="split" value="" /></div>
      <div><label>class</label><input id="klass" value="" /></div>
      <div><label>source</label><input id="source" value="" /></div>
      <div><label>day</label><input id="day" value="" /></div>
      <div><label>min segments</label><input id="minSeg" type="number" value="1" /></div>
      <div><label>limit</label><input id="limit" type="number" value="200" /></div>
      <div><label>&nbsp;</label><button onclick="loadWindows()">Load Windows</button></div>
    </div>
    <table id="windowsTbl">
      <thead><tr>
        <th>event_window_id</th><th>site</th><th>split</th><th>class</th><th>segments</th><th>seconds</th><th>source</th><th>day</th><th>start</th><th>end</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="panel">
    <div><b>Selected Window</b>: <span id="selectedWindow" class="mono"></span></div>
    <table id="segmentsTbl">
      <thead><tr>
        <th>sample_id</th><th>start</th><th>end</th><th>class</th><th>states</th><th>mel_ok</th><th>audio</th><th>spec</th><th>infer</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="panel">
    <div><b>Segment Media</b>: <span id="mediaInfo" class="mono"></span></div>
    <div class="row" style="margin-top:8px;">
      <div style="min-width:55%">
        <label>model path</label>
        <input id="modelPath" style="width:100%" placeholder="/mnt/d/.../audio_pca_svm_model.joblib or .../audio_tiny_cnn_model.pt" />
      </div>
      <div style="min-width:30%">
        <label>checkpoint</label>
        <select id="modelSelect" style="width:100%"></select>
      </div>
      <div><label>&nbsp;</label><button onclick="loadModels()">Refresh Models</button></div>
      <div>
        <label>model kind</label>
        <select id="modelKind">
          <option value="auto">auto</option>
          <option value="multitask_panns">multitask_panns</option>
          <option value="pca_svm">pca_svm</option>
          <option value="tiny_cnn">tiny_cnn</option>
          <option value="frozen_embed_panns">frozen_embed_panns</option>
        </select>
      </div>
      <div><label>&nbsp;</label><button onclick="inferCurrent()">Infer Current</button></div>
    </div>
    <audio id="audioPlayer" controls style="width:100%; margin-top:8px;"></audio>
    <div style="margin-top:8px;">
      <img id="specImg" style="max-width:100%; border:1px solid #ddd;" />
    </div>
    <pre id="inferOut"></pre>
  </div>

  <div class="panel">
    <div class="row">
      <div style="min-width: 60%">
        <label>raw file path (absolute, under allowed roots)</label>
        <input id="filePath" style="width:100%" />
      </div>
      <div><label>rows</label><input id="fileRows" type="number" value="20" /></div>
      <div><label>&nbsp;</label><button onclick="loadFile()">View File</button></div>
    </div>
    <pre id="filePreview"></pre>
  </div>

  <div class="panel">
    <div><b>Parquet Query</b>: inspect arbitrary parquet rows and open their media</div>
    <div class="row">
      <div style="min-width:60%">
        <label>parquet path</label>
        <input id="parquetPath" style="width:100%" />
      </div>
      <div><label>rows</label><input id="parquetRows" type="number" value="25" /></div>
      <div><label>filter col</label><input id="parquetFilterCol" value="" /></div>
      <div><label>filter val</label><input id="parquetFilterVal" value="" /></div>
    </div>
    <div class="row">
      <div><label>pca1</label><input id="parquetPca1" value="" /></div>
      <div><label>pca2</label><input id="parquetPca2" value="" /></div>
      <div><label>pca3</label><input id="parquetPca3" value="" /></div>
      <div><label>display cols</label><input id="parquetCols" value="sample_id,segment_path,audio_source,split,actuation_trit,actuation_combo,pca1,pca2,pca3,dist2" style="width:420px" /></div>
      <div><label>&nbsp;</label><button onclick="queryParquet()">Query</button></div>
    </div>
    <table id="parquetTbl">
      <thead><tr><th>actions</th><th>summary</th></tr></thead>
      <tbody></tbody>
    </table>
    <pre id="parquetMetaPreview"></pre>
  </div>

  <div class="panel">
    <div><b>Directory Browser</b>: <span id="dirPath" class="mono"></span></div>
    <table id="dirTbl">
      <thead><tr><th>name</th><th>type</th><th>size</th><th>path</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
async function jget(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  return await r.json();
}
async function loadSummary() {
  const d = await jget('/api/summary');
  document.getElementById('summary').textContent =
    `rows=${d.n_rows} windows=${d.n_windows} splits=${JSON.stringify(d.by_split)} sites=${JSON.stringify(d.by_site || {})}`;
  document.getElementById('datasetStats').textContent =
    "datasets:\\n" + JSON.stringify(d.datasets || [], null, 2);
  window.__defaultBrowseRoot = d.dataset_root || '';
  const modelEl = document.getElementById('modelPath');
  if (modelEl && !modelEl.value.trim() && d.default_models) {
    if (d.default_models.svm_exists) {
      modelEl.value = d.default_models.svm_path;
      document.getElementById('modelKind').value = 'pca_svm';
    } else if (d.default_models.tiny_cnn_exists) {
      modelEl.value = d.default_models.tiny_cnn_path;
      document.getElementById('modelKind').value = 'tiny_cnn';
    } else {
      modelEl.value = d.default_models.svm_path || d.default_models.tiny_cnn_path || '';
      document.getElementById('modelKind').value = 'auto';
    }
  }
  await loadModels();
}
async function loadModels() {
  const d = await jget('/api/models');
  const sel = document.getElementById('modelSelect');
  const modelEl = document.getElementById('modelPath');
  const current = (modelEl.value || '').trim();
  sel.innerHTML = '';
  const empty = document.createElement('option');
  empty.value = '';
  empty.textContent = '-- select .pt checkpoint --';
  sel.appendChild(empty);
  for (const p of (d.models || [])) {
    const o = document.createElement('option');
    o.value = String(p);
    o.textContent = String(p).replace((d.root || ''), '').replace(/^\\//, '');
    if (current && current === o.value) o.selected = true;
    sel.appendChild(o);
  }
  sel.onchange = () => {
    const v = (sel.value || '').trim();
    if (!v) return;
    modelEl.value = v;
    const vl = v.toLowerCase();
    if (vl.endsWith('.pt') || vl.endsWith('.pth')) {
      if (vl.includes('audio_pretrained_embedding_multitask') || vl.includes('auxsweep') || vl.includes('multitask')) {
        document.getElementById('modelKind').value = 'multitask_panns';
      } else {
        document.getElementById('modelKind').value = 'tiny_cnn';
      }
    } else if (vl.includes('frozen_mlp_head') || vl.endsWith('.joblib')) {
      if (vl.includes('frozen_mlp_head')) {
        document.getElementById('modelKind').value = 'frozen_embed_panns';
      } else {
        document.getElementById('modelKind').value = 'pca_svm';
      }
    } else {
      document.getElementById('modelKind').value = 'pca_svm';
    }
  };
}
function esc(x) { return String(x ?? ''); }
window.__currentAudioPath = '';
async function loadWindows() {
  const q = new URLSearchParams();
  const site = document.getElementById('site').value.trim();
  const split = document.getElementById('split').value.trim();
  const klass = document.getElementById('klass').value.trim();
  const source = document.getElementById('source').value.trim();
  const day = document.getElementById('day').value.trim();
  const minSeg = document.getElementById('minSeg').value.trim();
  const limit = document.getElementById('limit').value.trim();
  if (site) q.set('site', site);
  if (split) q.set('split', split);
  if (klass) q.set('primary_class', klass);
  if (source) q.set('audio_source', source);
  if (day) q.set('day_utc', day);
  if (minSeg) q.set('min_segments', minSeg);
  if (limit) q.set('limit', limit);
  const d = await jget('/api/windows?' + q.toString());
  const tb = document.querySelector('#windowsTbl tbody');
  tb.innerHTML = '';
  for (const w of d.windows) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><a href="#" data-id="${esc(w.event_window_id)}">${esc(w.event_window_id)}</a></td><td>${esc(w.site || '')}</td>
      <td>${esc(w.split)}</td><td>${esc(w.primary_class)}</td><td>${esc(w.n_segments)}</td>
      <td>${esc(w.window_seconds)}</td><td>${esc(w.audio_source)}</td><td>${esc(w.day_utc)}</td>
      <td>${esc(w.start_ts)}</td><td>${esc(w.end_ts)}</td>`;
    tb.appendChild(tr);
  }
  for (const a of tb.querySelectorAll('a[data-id]')) {
    a.onclick = async (ev) => {
      ev.preventDefault();
      await loadWindow(ev.target.getAttribute('data-id'));
    };
  }
}
async function loadWindow(id) {
  document.getElementById('selectedWindow').textContent = id;
  const d = await jget('/api/window?event_window_id=' + encodeURIComponent(id));
  const tb = document.querySelector('#segmentsTbl tbody');
  tb.innerHTML = '';
  for (const s of d.segments) {
    const tr = document.createElement('tr');
    const audioPath = esc(s.segment_path || '');
    const melPath = esc(s.mel_shard_path || '');
    const melIdx = esc(s.mel_shard_local_index ?? 0);
    tr.innerHTML = `<td class="mono">${esc(s.sample_id || '')}</td>
      <td>${esc(s.segment_start_ts_utc || '')}</td>
      <td>${esc(s.segment_end_ts_utc || '')}</td>
      <td>${esc(s.primary_class || '')}</td>
      <td>${esc(s.states_seen || '')}</td>
      <td title="${esc(s.mel_status || '')}">${s.mel_ok ? 'yes' : 'no'}</td>
      <td><button data-audio="${audioPath}">Play</button></td>
      <td><button data-audio="${audioPath}" data-mel="${melPath}" data-mel-idx="${melIdx}">Spec</button></td>
      <td><button data-audio="${audioPath}" data-infer="1">Infer</button></td>`;
    tb.appendChild(tr);
  }
  for (const b of tb.querySelectorAll('button[data-audio]')) {
    b.onclick = (ev) => {
      const btn = ev.target;
      const path = btn.getAttribute('data-audio') || '';
      const mel = btn.getAttribute('data-mel') || '';
      const melIdx = btn.getAttribute('data-mel-idx') || '0';
      const doInfer = btn.getAttribute('data-infer') === '1';
      if (doInfer) {
        inferPath(path).catch(e => alert(e.message));
      } else if (btn.textContent === 'Play') {
        showAudio(path);
        showSpec(path, mel, melIdx);
      } else {
        showSpec(path, mel, melIdx);
      }
    };
  }
}
function showAudio(path) {
  const p = document.getElementById('audioPlayer');
  p.src = '/audio?path=' + encodeURIComponent(path);
  p.play().catch(() => {});
  window.__currentAudioPath = path;
  document.getElementById('mediaInfo').textContent = `audio: ${path}`;
}
function showSpec(audioPath, melPath, melIdx) {
  const img = document.getElementById('specImg');
  let url = '';
  if (melPath) {
    url = '/spectrogram?mel_shard_path=' + encodeURIComponent(melPath) + '&mel_index=' + encodeURIComponent(melIdx || '0');
  } else {
    url = '/spectrogram?path=' + encodeURIComponent(audioPath) + '&mel_index=' + encodeURIComponent(melIdx || '0');
  }
  img.src = url;
  document.getElementById('mediaInfo').textContent = `spec: ${audioPath}`;
}
async function inferPath(path) {
  const model = document.getElementById('modelPath').value.trim();
  const kind = document.getElementById('modelKind').value;
  if (!model) throw new Error('model path is required');
  if (!path) throw new Error('audio path is required');
  const q = new URLSearchParams();
  q.set('path', path);
  q.set('model', model);
  q.set('model_kind', kind || 'auto');
  const d = await jget('/api/infer?' + q.toString());
  document.getElementById('inferOut').textContent = JSON.stringify(d, null, 2);
}
async function inferCurrent() {
  const p = window.__currentAudioPath || '';
  await inferPath(p);
}
async function loadFile() {
  const p = document.getElementById('filePath').value.trim();
  const rows = document.getElementById('fileRows').value.trim();
  if (!p) return;
  const d = await jget('/api/file?path=' + encodeURIComponent(p) + '&rows=' + encodeURIComponent(rows || '20'));
  document.getElementById('filePreview').textContent = JSON.stringify(d, null, 2);
}
async function queryParquet() {
  const path = document.getElementById('parquetPath').value.trim();
  const rows = document.getElementById('parquetRows').value.trim();
  const filterCol = document.getElementById('parquetFilterCol').value.trim();
  const filterVal = document.getElementById('parquetFilterVal').value.trim();
  const pca1 = document.getElementById('parquetPca1').value.trim();
  const pca2 = document.getElementById('parquetPca2').value.trim();
  const pca3 = document.getElementById('parquetPca3').value.trim();
  const cols = document.getElementById('parquetCols').value.trim();
  if (!path) return;
  const q = new URLSearchParams();
  q.set('path', path);
  q.set('rows', rows || '25');
  if (filterCol) q.set('filter_col', filterCol);
  if (filterVal) q.set('filter_val', filterVal);
  if (pca1) q.set('pca1', pca1);
  if (pca2) q.set('pca2', pca2);
  if (pca3) q.set('pca3', pca3);
  if (cols) q.set('display_cols', cols);
  const d = await jget('/api/parquet_query?' + q.toString());
  const tb = document.querySelector('#parquetTbl tbody');
  tb.innerHTML = '';
  for (const row of (d.rows || [])) {
    const audioPath = esc(row.segment_path || '');
    const melPath = esc(row.mel_shard_path || '');
    const melIdx = esc(row.mel_shard_local_index ?? 0);
    const summary = (d.display_cols || []).map(c => `${c}=${esc(row[c])}`).join(' | ');
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>
      <button data-audio="${audioPath}">Play</button>
      <button data-audio="${audioPath}" data-mel="${melPath}" data-mel-idx="${melIdx}">Spec</button>
      <button data-meta="1">Meta</button>
    </td><td class="mono">${summary}</td>`;
    tb.appendChild(tr);
    const buttons = tr.querySelectorAll('button');
    buttons[0].onclick = () => { showAudio(audioPath); showSpec(audioPath, melPath, melIdx); };
    buttons[1].onclick = () => { showSpec(audioPath, melPath, melIdx); };
    buttons[2].onclick = () => {
      document.getElementById('parquetMetaPreview').textContent = JSON.stringify(row, null, 2);
    };
  }
  document.getElementById('parquetMetaPreview').textContent = JSON.stringify(
    {path: d.path, total_rows: d.total_rows, rows_returned: (d.rows || []).length},
    null,
    2
  );
}
async function loadDir(path) {
  const target = path && path.length ? path : (window.__defaultBrowseRoot || '');
  const d = await jget('/api/files?path=' + encodeURIComponent(target));
  document.getElementById('dirPath').textContent = d.path;
  const tb = document.querySelector('#dirTbl tbody');
  tb.innerHTML = '';
  for (const it of d.items) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><a href="#" data-p="${esc(it.path)}">${esc(it.name)}</a></td>
      <td>${it.is_dir ? 'dir' : 'file'}</td>
      <td>${esc(it.size ?? '')}</td>
      <td class="mono">${esc(it.path)}</td>`;
    tb.appendChild(tr);
  }
  for (const a of tb.querySelectorAll('a[data-p]')) {
    a.onclick = async (ev) => {
      ev.preventDefault();
      const p = ev.target.getAttribute('data-p') || '';
      const row = ev.target.closest('tr');
      const isDir = row && row.children[1] && row.children[1].textContent === 'dir';
      if (isDir) {
        await loadDir(p);
      } else {
        document.getElementById('filePath').value = p;
        await loadFile();
      }
    };
  }
}
loadSummary().catch(e => alert(e.message));
loadWindows().catch(e => alert(e.message));
loadDir('').catch(e => console.log(e.message));
</script>
</body>
</html>
"""

UPLOAD_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Segment Upload Inspector</title>
  <style>
    body { font-family: sans-serif; margin: 12px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
    .panel { border: 1px solid #ddd; padding: 10px; margin-top: 12px; }
    label { font-size: 12px; color: #333; display:block; }
    input, select, button { padding: 6px; font-size: 13px; }
    table { border-collapse: collapse; width: 100%; margin-top: 8px; }
    th, td { border: 1px solid #ddd; padding: 6px; font-size: 12px; text-align: left; vertical-align: top; }
    th { background: #f3f3f3; position: sticky; top: 0; }
    pre { white-space: pre-wrap; font-size: 12px; max-height: 360px; overflow: auto; }
    .mono { font-family: monospace; }
    img { max-width: 100%; border: 1px solid #ddd; }
  </style>
</head>
<body>
  <h2>Segment Upload Inspector</h2>
  <div style="margin:6px 0;">
    <a href="/" rel="noopener">Open Event Window Inspector</a>
    |
    <a href="/parquet" rel="noopener">Open Parquet Query Page</a>
  </div>

  <div class="panel">
    <div class="row">
      <div style="min-width:36%">
        <label>audio file (`.wav` or `.webm`)</label>
        <input id="audioFile" type="file" accept=".wav,.wave,.webm,audio/*,video/webm" />
      </div>
      <div style="min-width:40%">
        <label>model path</label>
        <input id="modelPath" style="width:100%" />
      </div>
      <div style="min-width:22%">
        <label>checkpoint</label>
        <select id="modelSelect" style="width:100%"></select>
      </div>
    </div>
    <div class="row">
      <div>
        <label>model kind</label>
        <select id="modelKind">
          <option value="auto">auto</option>
          <option value="multitask_panns">multitask_panns</option>
          <option value="frozen_embed_panns">frozen_embed_panns</option>
          <option value="tiny_cnn">tiny_cnn</option>
          <option value="pca_svm">pca_svm</option>
        </select>
      </div>
      <div>
        <label>window seconds</label>
        <input id="windowSeconds" type="number" step="0.5" min="0.5" value="10" />
      </div>
      <div><label>&nbsp;</label><button onclick="loadModels()">Refresh Models</button></div>
      <div><label>&nbsp;</label><button onclick="runUploadInfer()">Upload + Infer</button></div>
    </div>
    <pre id="status" class="mono"></pre>
  </div>

  <div class="panel">
    <div><b>Normalized Audio</b>: <span id="audioInfo" class="mono"></span></div>
    <audio id="audioPlayer" controls style="width:100%; margin-top:8px;"></audio>
  </div>

  <div class="panel">
    <div><b>Waveform + Spectrogram</b></div>
    <img id="plotImg" />
  </div>

  <div class="panel">
    <div><b>Window Predictions</b></div>
    <table id="predTbl">
      <thead><tr>
        <th>window</th><th>start_s</th><th>end_s</th><th>label</th><th>confidence</th><th>states</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="panel">
    <div><b>Raw Output</b></div>
    <pre id="rawOut"></pre>
  </div>

<script>
async function jget(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  return await r.json();
}
function esc(x) { return String(x ?? ''); }
function chooseKindFromPath(v) {
  const s = String(v || '').toLowerCase();
  if (!s) return 'auto';
  if (s.includes('audio_pretrained_embedding_multitask') || s.includes('auxsweep') || s.includes('multitask')) return 'multitask_panns';
  if (s.includes('frozen_mlp_head')) return 'frozen_embed_panns';
  if (s.endsWith('.pt') || s.endsWith('.pth')) return 'tiny_cnn';
  return 'pca_svm';
}
async function loadDefaults() {
  const d = await jget('/api/summary');
  const modelEl = document.getElementById('modelPath');
  const kindEl = document.getElementById('modelKind');
  const pref = ((d.default_models || {}).preferred_upload_model || '').trim();
  if (!modelEl.value.trim() && pref) {
    modelEl.value = pref;
    kindEl.value = chooseKindFromPath(pref);
  }
  await loadModels();
}
async function loadModels() {
  const d = await jget('/api/models');
  const sel = document.getElementById('modelSelect');
  const modelEl = document.getElementById('modelPath');
  const current = (modelEl.value || '').trim();
  sel.innerHTML = '';
  const empty = document.createElement('option');
  empty.value = '';
  empty.textContent = '-- select checkpoint --';
  sel.appendChild(empty);
  for (const p of (d.models || [])) {
    const o = document.createElement('option');
    o.value = String(p);
    o.textContent = String(p).replace((d.root || ''), '').replace(/^\\//, '');
    if (current && current === o.value) o.selected = true;
    sel.appendChild(o);
  }
  sel.onchange = () => {
    const v = (sel.value || '').trim();
    if (!v) return;
    modelEl.value = v;
    document.getElementById('modelKind').value = chooseKindFromPath(v);
  };
}
function renderPredictions(rows) {
  const tb = document.querySelector('#predTbl tbody');
  tb.innerHTML = '';
  for (const row of (rows || [])) {
    const stateText = Array.isArray(row.states) ? row.states.map((s) =>
      `${esc(s.name)}=${esc(s.predicted_state ?? s.predicted ?? '')} (p=${Number(s.probability_on ?? s.probability ?? 0).toFixed(3)}, c=${Number(s.confidence ?? 0).toFixed(3)})`
    ).join(' | ') : '';
    const conf = row.pred_confidence_mean ?? row.pred_confidence ?? row.confidence ?? '';
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${esc(row.window_index)}</td>
      <td>${esc(row.start_sec)}</td>
      <td>${esc(row.end_sec)}</td>
      <td class="mono">${esc(row.pred_label || row.prediction_label || '')}</td>
      <td>${conf === '' ? '' : Number(conf).toFixed(3)}</td>
      <td class="mono">${esc(stateText)}</td>`;
    tb.appendChild(tr);
  }
}
async function runUploadInfer() {
  const fileEl = document.getElementById('audioFile');
  const model = document.getElementById('modelPath').value.trim();
  const kind = document.getElementById('modelKind').value;
  const windowSeconds = document.getElementById('windowSeconds').value.trim();
  const file = fileEl.files && fileEl.files[0];
  if (!file) throw new Error('select an audio file first');
  if (!model) throw new Error('model path is required');
  document.getElementById('status').textContent = 'uploading + running inference...';
  const fd = new FormData();
  fd.append('audio', file);
  fd.append('model', model);
  fd.append('model_kind', kind || 'auto');
  fd.append('window_seconds', windowSeconds || '10');
  const r = await fetch('/api/upload_infer', { method: 'POST', body: fd });
  if (!r.ok) throw new Error(await r.text());
  const d = await r.json();
  document.getElementById('status').textContent =
    `normalized=${esc((d.normalized_audio || {}).path || '')} windows=${esc(d.n_windows || 0)} effective_window_s=${esc(d.effective_window_seconds || '')}`;
  document.getElementById('audioInfo').textContent = esc((d.normalized_audio || {}).path || '');
  document.getElementById('audioPlayer').src = esc(d.normalized_audio_url || '');
  document.getElementById('plotImg').src = esc(d.plot_png_url || '');
  renderPredictions(d.windows || []);
  document.getElementById('rawOut').textContent = JSON.stringify(d, null, 2);
}
loadDefaults().catch(e => { document.getElementById('status').textContent = e.message; });
</script>
</body>
</html>
"""

PARQUET_QUERY_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Parquet Query Inspector</title>
  <style>
    body { font-family: sans-serif; margin: 12px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
    label { font-size: 12px; color: #333; display:block; }
    input, button { padding: 6px; font-size: 13px; }
    table { border-collapse: collapse; width: 100%; margin-top: 8px; }
    th, td { border: 1px solid #ddd; padding: 6px; font-size: 12px; text-align: left; vertical-align: top; }
    th { background: #f3f3f3; position: sticky; top: 0; }
    .panel { border: 1px solid #ddd; padding: 10px; margin-top: 12px; }
    pre { white-space: pre-wrap; font-size: 12px; max-height: 320px; overflow: auto; }
    .mono { font-family: monospace; }
  </style>
</head>
<body>
  <h2>Parquet Query Inspector</h2>
  <div style="margin:6px 0;">
    <a href="/" rel="noopener">Open Event Window Inspector</a>
  </div>
  <div class="panel">
    <div><b>Presets</b></div>
    <div class="row">
      <button onclick="usePreset('/mnt/d/datasets/svwatergo/derived/plots/bluerock_camera5_actuation_embedding_pca.parquet')">Bluerock Camera 5 PCA</button>
      <button onclick="usePreset('/mnt/d/datasets/svwatergo/derived_wyze_bluerock_other/plots/bluerock_other_actuation_embedding_pca.parquet')">Bluerock Other Wyze PCA</button>
      <button onclick="usePreset('/mnt/d/datasets/svwatergo/derived_wyze_pryorfarm/plots/pryorfarm_actuation_embedding_pca.parquet')">Pryor Farm Wyze PCA</button>
      <button onclick="usePreset('/mnt/d/datasets/svwatergo/derived_wyze_santateresa/plots/santateresa_actuation_embedding_pca.parquet')">Santa Teresa Wyze PCA</button>
    </div>
  </div>

  <div class="panel">
    <div class="row">
      <div style="min-width:60%">
        <label>parquet path</label>
        <input id="parquetPath" style="width:100%" />
      </div>
      <div><label>rows</label><input id="parquetRows" type="number" value="25" /></div>
      <div><label>filter col</label><input id="parquetFilterCol" value="" /></div>
      <div><label>filter val</label><input id="parquetFilterVal" value="" /></div>
    </div>
    <div class="row">
      <div><label>pca1</label><input id="parquetPca1" value="" /></div>
      <div><label>pca2</label><input id="parquetPca2" value="" /></div>
      <div><label>pca3</label><input id="parquetPca3" value="" /></div>
      <div><label>display cols</label><input id="parquetCols" value="sample_id,segment_path,audio_source,split,actuation_trit,actuation_combo,pca1,pca2,pca3,dist2" style="width:420px" /></div>
      <div><label>&nbsp;</label><button onclick="queryParquet()">Query</button></div>
    </div>
    <table id="parquetTbl">
      <thead><tr><th>actions</th><th>summary</th></tr></thead>
      <tbody></tbody>
    </table>
    <pre id="parquetMetaPreview"></pre>
  </div>

  <div class="panel">
    <div><b>Segment Media</b>: <span id="mediaInfo" class="mono"></span></div>
    <audio id="audioPlayer" controls style="width:100%; margin-top:8px;"></audio>
    <div style="margin-top:8px;">
      <img id="specImg" style="max-width:100%; border:1px solid #ddd;" />
    </div>
    <pre id="rowMeta"></pre>
  </div>

<script>
async function jget(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  return await r.json();
}
function esc(x) { return String(x ?? ''); }
function usePreset(path) {
  document.getElementById('parquetPath').value = path;
}
function showAudio(path) {
  const p = document.getElementById('audioPlayer');
  p.src = '/audio?path=' + encodeURIComponent(path);
  p.play().catch(() => {});
  document.getElementById('mediaInfo').textContent = `audio: ${path}`;
}
function showSpec(audioPath, melPath, melIdx) {
  const img = document.getElementById('specImg');
  let url = '';
  if (melPath) {
    url = '/spectrogram?mel_shard_path=' + encodeURIComponent(melPath) + '&mel_index=' + encodeURIComponent(melIdx || '0');
  } else {
    url = '/spectrogram?path=' + encodeURIComponent(audioPath) + '&mel_index=' + encodeURIComponent(melIdx || '0');
  }
  img.src = url;
  document.getElementById('mediaInfo').textContent = `spec: ${audioPath}`;
}
async function queryParquet() {
  const path = document.getElementById('parquetPath').value.trim();
  const rows = document.getElementById('parquetRows').value.trim();
  const filterCol = document.getElementById('parquetFilterCol').value.trim();
  const filterVal = document.getElementById('parquetFilterVal').value.trim();
  const pca1 = document.getElementById('parquetPca1').value.trim();
  const pca2 = document.getElementById('parquetPca2').value.trim();
  const pca3 = document.getElementById('parquetPca3').value.trim();
  const cols = document.getElementById('parquetCols').value.trim();
  if (!path) return;
  const q = new URLSearchParams();
  q.set('path', path);
  q.set('rows', rows || '25');
  if (filterCol) q.set('filter_col', filterCol);
  if (filterVal) q.set('filter_val', filterVal);
  if (pca1) q.set('pca1', pca1);
  if (pca2) q.set('pca2', pca2);
  if (pca3) q.set('pca3', pca3);
  if (cols) q.set('display_cols', cols);
  const d = await jget('/api/parquet_query?' + q.toString());
  const tb = document.querySelector('#parquetTbl tbody');
  tb.innerHTML = '';
  for (const row of (d.rows || [])) {
    const audioPath = esc(row.segment_path || '');
    const melPath = esc(row.mel_shard_path || '');
    const melIdx = esc(row.mel_shard_local_index ?? 0);
    const summary = (d.display_cols || []).map(c => `${c}=${esc(row[c])}`).join(' | ');
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>
      <button data-audio="${audioPath}">Play</button>
      <button data-audio="${audioPath}" data-mel="${melPath}" data-mel-idx="${melIdx}">Spec</button>
      <button data-meta="1">Meta</button>
    </td><td class="mono">${summary}</td>`;
    tb.appendChild(tr);
    const buttons = tr.querySelectorAll('button');
    buttons[0].onclick = () => { showAudio(audioPath); showSpec(audioPath, melPath, melIdx); };
    buttons[1].onclick = () => { showSpec(audioPath, melPath, melIdx); };
    buttons[2].onclick = () => {
      document.getElementById('rowMeta').textContent = JSON.stringify(row, null, 2);
    };
  }
  document.getElementById('parquetMetaPreview').textContent = JSON.stringify(
    {path: d.path, total_rows: d.total_rows, rows_returned: (d.rows || []).length},
    null,
    2
  );
}
(() => {
  const q = new URLSearchParams(window.location.search);
  const p = q.get('path') || '';
  if (p) document.getElementById('parquetPath').value = p;
})();
</script>
</body>
</html>
"""
