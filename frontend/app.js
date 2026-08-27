// API_BASE resolves relative to wherever the frontend is served from, so the
// same build works locally (backend on :8000, proxied) and in Docker Compose
// (nginx reverse-proxies /api to the backend service).
const API_BASE = window.API_BASE_OVERRIDE || '/api';
const HEALTH_URL = window.HEALTH_URL_OVERRIDE || '/health';

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const previewImg = document.getElementById('previewImg');
const dropzoneContent = document.getElementById('dropzoneContent');
const analyzeBtn = document.getElementById('analyzeBtn');
const errorMsg = document.getElementById('errorMsg');
const resultsPanel = document.getElementById('resultsPanel');
const historyList = document.getElementById('historyList');
const healthDot = document.getElementById('healthDot');
const healthText = document.getElementById('healthText');
const modalBackdrop = document.getElementById('modalBackdrop');
const modalContent = document.getElementById('modalContent');

let selectedFile = null;

function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.hidden = false;
}
function clearError() {
  errorMsg.hidden = true;
  errorMsg.textContent = '';
}

// ---------- Health check ----------
async function checkHealth() {
  try {
    const res = await fetch(HEALTH_URL);
    if (!res.ok) throw new Error();
    const data = await res.json();
    healthDot.className = 'dot ' + (data.model_loaded ? 'ok' : 'bad');
    healthText.textContent = data.model_loaded ? 'service online' : 'model not loaded';
  } catch {
    healthDot.className = 'dot bad';
    healthText.textContent = 'service unreachable';
  }
}

// ---------- File selection ----------
function selectFile(file) {
  if (!file) return;
  clearError();
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.hidden = false;
    dropzoneContent.hidden = true;
  };
  reader.readAsDataURL(file);
  analyzeBtn.disabled = false;
}

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener('change', (e) => selectFile(e.target.files[0]));

['dragenter', 'dragover'].forEach(evt =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add('dragover'); })
);
['dragleave', 'drop'].forEach(evt =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); })
);
dropzone.addEventListener('drop', (e) => {
  const file = e.dataTransfer.files[0];
  if (file) selectFile(file);
});

// ---------- Analyze ----------
analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  clearError();
  analyzeBtn.disabled = true;
  analyzeBtn.classList.add('loading');

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const res = await fetch(`${API_BASE}/analyze`, { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Analysis failed (HTTP ${res.status})`);
    }
    renderResult(data);
    loadHistory();
  } catch (err) {
    showError(err.message || 'Something went wrong while analyzing the image.');
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.classList.remove('loading');
  }
});

// ---------- Render result ----------
function scoreColor(label) {
  if (label === 'ACCEPTABLE') return getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
  if (label === 'DEGRADED') return getComputedStyle(document.documentElement).getPropertyValue('--warn').trim();
  return getComputedStyle(document.documentElement).getPropertyValue('--danger').trim();
}

function renderResult(data) {
  resultsPanel.hidden = false;
  resultsPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  const circumference = 251.2;
  const offset = circumference * (1 - data.quality_score / 100);
  const fill = document.getElementById('gaugeFill');
  const color = scoreColor(data.quality_label);
  fill.style.stroke = color;
  requestAnimationFrame(() => { fill.style.strokeDashoffset = offset; });

  document.getElementById('gaugeScore').textContent = data.quality_score;
  document.getElementById('gaugeScore').style.color = color;
  document.getElementById('gaugeLabel').textContent = data.quality_label;

  const stats = data.image_stats;
  const statEntries = [
    ['Dimensions', `${stats.width}×${stats.height}`],
    ['Sharpness', stats.sharpness.toFixed(1)],
    ['Brightness', `${stats.mean_brightness.toFixed(1)} / 255`],
    ['Contrast', stats.contrast.toFixed(1)],
    ['Noise σ', stats.noise_sigma.toFixed(2)],
    ['Saturation', stats.saturation_mean.toFixed(1)],
  ];
  document.getElementById('statRows').innerHTML = statEntries.map(([k, v]) =>
    `<div class="stat-item"><span class="k">${k}</span><span class="v">${v}</span></div>`
  ).join('');

  const issuesList = document.getElementById('issuesList');
  if (data.issues.length === 0) {
    issuesList.innerHTML = `<div class="no-issues">✓ No quality issues detected</div>`;
  } else {
    issuesList.innerHTML = data.issues.map(issue => `
      <div class="issue-row sev-${issue.severity}">
        <span class="issue-type">${issue.type}</span>
        <span class="issue-sev">${issue.severity}</span>
        <span class="issue-conf">${(issue.confidence * 100).toFixed(0)}% confidence</span>
        <div class="issue-explain">${issue.explanation}</div>
      </div>
    `).join('');
  }

  const factors = data.explainability.top_contributing_factors;
  const maxImportance = Math.max(...factors.map(f => f.importance), 0.001);
  document.getElementById('explainBars').innerHTML = factors.map(f => `
    <div class="explain-bar-row">
      <span>${f.feature.replace(/_/g, ' ')}</span>
      <div class="explain-bar-track"><div class="explain-bar-fill" style="width:${(f.importance / maxImportance) * 100}%"></div></div>
      <span>${f.importance.toFixed(3)}</span>
    </div>
  `).join('');
}

// ---------- History ----------
async function loadHistory() {
  try {
    const res = await fetch(`${API_BASE}/results?limit=25`);
    if (!res.ok) throw new Error();
    const items = await res.json();
    if (items.length === 0) {
      historyList.innerHTML = `<p class="empty-hint">No analyses yet — run one above to see it here.</p>`;
      return;
    }
    historyList.innerHTML = items.map(item => `
      <div class="history-item" data-id="${item.id}">
        <img class="history-thumb" src="${item.thumbnail_b64 ? 'data:image/jpeg;base64,' + item.thumbnail_b64 : ''}" alt="" />
        <div class="history-meta">
          <div class="history-name">${escapeHtml(item.filename)}</div>
          <div class="history-sub">${new Date(item.created_at).toLocaleString()} · ${item.issue_count} issue${item.issue_count === 1 ? '' : 's'}</div>
        </div>
        <span class="history-label label-${item.quality_label}">${item.quality_label}</span>
        <span class="history-score">${item.quality_score}</span>
        <button class="delete-btn" data-delete-id="${item.id}" title="Delete">✕</button>
      </div>
    `).join('');

    historyList.querySelectorAll('.history-item').forEach(el => {
      el.addEventListener('click', (e) => {
        if (e.target.closest('.delete-btn')) return;
        openHistoryDetail(el.dataset.id);
      });
    });
    historyList.querySelectorAll('.delete-btn').forEach(btn => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        await fetch(`${API_BASE}/results/${btn.dataset.deleteId}`, { method: 'DELETE' });
        loadHistory();
      });
    });
  } catch {
    historyList.innerHTML = `<p class="empty-hint">Could not load history — service may be unreachable.</p>`;
  }
}

async function openHistoryDetail(id) {
  try {
    const res = await fetch(`${API_BASE}/results/${id}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Could not load this result.');
    modalContent.innerHTML = `
      <button class="modal-close" id="modalCloseBtn">✕</button>
      <h3 style="margin-top:0">${escapeHtml(data.filename)}</h3>
      <p style="font-family: var(--mono); font-size: 12px; color: var(--muted)">${new Date(data.created_at).toLocaleString()}</p>
      <div style="font-family: var(--mono); font-size: 32px; font-weight:600; color:${scoreColor(data.quality_label)}">${data.quality_score} <span style="font-size:14px; color: var(--muted)">${data.quality_label}</span></div>
      <div style="margin-top:16px">
        ${data.issues.length === 0 ? '<div class="no-issues">✓ No quality issues detected</div>' :
          data.issues.map(issue => `
            <div class="issue-row sev-${issue.severity}" style="margin-bottom:8px">
              <span class="issue-type">${issue.type}</span>
              <span class="issue-sev">${issue.severity}</span>
              <span class="issue-conf">${(issue.confidence * 100).toFixed(0)}%</span>
              <div class="issue-explain">${issue.explanation}</div>
            </div>`).join('')}
      </div>
    `;
    modalBackdrop.hidden = false;
    document.getElementById('modalCloseBtn').addEventListener('click', () => modalBackdrop.hidden = true);
  } catch (err) {
    showError(err.message);
  }
}
modalBackdrop.addEventListener('click', (e) => { if (e.target === modalBackdrop) modalBackdrop.hidden = true; });

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// ---------- Init ----------
checkHealth();
loadHistory();
setInterval(checkHealth, 15000);
