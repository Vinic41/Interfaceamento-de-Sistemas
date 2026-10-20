/* ==========================================================
   Frontend Application Logic — Soft Sensors Studio
   Dual Units (pol / cm), Plotly Zoom/Toggle, & Robust Testing
   ========================================================== */

const API_BASE = (window.location && window.location.origin && window.location.origin.startsWith('http')) ? window.location.origin : 'http://127.0.0.1:8000';
const INCH_TO_CM = 2.54;

// Variáveis e instâncias globais
let chartLdrScatter = null;
let chartLdrParsimony = null;
let chartMotBars = null;

let currentLdrData = null;
let currentLdrUnitMode = 'both'; // 'both', 'in', 'cm'
let currentLdrDiagDataset = 'test'; // 'test' (15%) or 'robust' (1000 samples)

document.addEventListener('DOMContentLoaded', () => {
  setupNavigationTabs();
  setupLdrControls();
  setupMotoresControls();

  // Carregamento inicial automático
  fetchLdrTraining();
  fetchMotoresTraining();
});

/* ==========================================================
   1. Navegação de Abas
   ========================================================== */
function setupNavigationTabs() {
  const tabs = document.querySelectorAll('.nav-tab');
  const panes = document.querySelectorAll('.tab-pane');

  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      tabs.forEach(t => t.classList.remove('active'));
      panes.forEach(p => p.classList.remove('active'));

      tab.classList.add('active');
      const targetId = tab.getAttribute('data-tab');
      const targetPane = document.getElementById(targetId);
      if (targetPane) {
        targetPane.classList.add('active');
      }

      // Reajusta gráficos no caso de redimensionamento
      window.dispatchEvent(new Event('resize'));
    });
  });
}

/* ==========================================================
   2. Exercício 1: LDRs (Dual Units & Robust Test)
   ========================================================== */
function setupLdrControls() {
  const sliderNeurons = document.getElementById('ldr-neurons');
  const labelNeurons = document.getElementById('ldr-neurons-val');
  sliderNeurons.addEventListener('input', () => {
    labelNeurons.textContent = sliderNeurons.value;
  });

  const sliderEpochs = document.getElementById('ldr-epochs');
  const labelEpochs = document.getElementById('ldr-epochs-val');
  if (sliderEpochs && labelEpochs) {
    sliderEpochs.addEventListener('input', () => {
      labelEpochs.textContent = sliderEpochs.value;
    });
  }

  const formLdr = document.getElementById('form-ldr');
  formLdr.addEventListener('submit', (e) => {
    e.preventDefault();
    fetchLdrTraining();
  });

  // Toggle de unidade (pol / cm / ambas)
  const unitRadios = document.querySelectorAll('input[name="ldr-unit"]');
  unitRadios.forEach(radio => {
    radio.addEventListener('change', () => {
      currentLdrUnitMode = radio.value;
      if (currentLdrData) {
        updateLdrKPIs(currentLdrData.metrics);
        renderLdrScatterChart(currentLdrData.points);
        renderLdrParsimonyChart(currentLdrData.parsimony);
      }
    });
  });

  // Toggle Dataset Diagnóstico LDR (Teste 15% vs Robusto 1000 amostras)
  const btnDiagTest = document.getElementById('btn-ldr-diag-test');
  const btnDiagRobust = document.getElementById('btn-ldr-diag-robust');
  if (btnDiagTest && btnDiagRobust) {
    btnDiagTest.addEventListener('click', () => {
      currentLdrDiagDataset = 'test';
      btnDiagTest.classList.add('active');
      btnDiagRobust.classList.remove('active');
      if (currentLdrData) updateLdrDetailedDeck(currentLdrData.metrics);
    });

    btnDiagRobust.addEventListener('click', () => {
      currentLdrDiagDataset = 'robust';
      btnDiagRobust.classList.add('active');
      btnDiagTest.classList.remove('active');
      if (currentLdrData) updateLdrDetailedDeck(currentLdrData.metrics);
    });
  }

  // Simulador LDR
  const simV1 = document.getElementById('sim-v1');
  const simV2 = document.getElementById('sim-v2');
  const simV1Val = document.getElementById('sim-v1-val');
  const simV2Val = document.getElementById('sim-v2-val');

  const onSimChange = () => {
    simV1Val.textContent = `${parseFloat(simV1.value).toFixed(2)} V`;
    simV2Val.textContent = `${parseFloat(simV2.value).toFixed(2)} V`;
    simulateLdr(parseFloat(simV1.value), parseFloat(simV2.value));
  };

  simV1.addEventListener('input', onSimChange);
  simV2.addEventListener('input', onSimChange);
}

async function fetchLdrTraining() {
  const btn = document.getElementById('btn-train-ldr');
  btn.disabled = true;
  btn.innerHTML = 'Treinando...';

  const n_neurons = parseInt(document.getElementById('ldr-neurons').value);
  const activation = document.getElementById('ldr-activation').value;
  const solver = document.getElementById('ldr-solver').value;
  const max_iter = parseInt(document.getElementById('ldr-epochs') ? document.getElementById('ldr-epochs').value : 4000);

  try {
    const res = await fetch(`${API_BASE}/api/ldr/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ n_neurons, activation, solver, alpha: 0.005, max_iter })
    });
    const data = await res.json();
    currentLdrData = data;

    updateLdrKPIs(data.metrics);
    if (data.telemetry) {
      updateLdrTelemetry(data.telemetry);
    }
    renderLdrScatterChart(data.points);
    renderLdrParsimonyChart(data.parsimony);
    renderLdrPlotly3D(data.surface);

    // Atualiza simulação inicial
    const simV1 = parseFloat(document.getElementById('sim-v1').value);
    const simV2 = parseFloat(document.getElementById('sim-v2').value);
    simulateLdr(simV1, simV2);
  } catch (err) {
    console.error('Erro ao treinar LDR:', err);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <polygon points="5 3 19 12 5 21 5 3"/>
      </svg>
      Treinar & Recalcular SV`;
  }
}

function updateLdrKPIs(metrics) {
  // Treino
  document.getElementById('kpi-ldr-rmse-tr').textContent = `${metrics.rmse_train_in} in`;
  document.getElementById('kpi-ldr-rmse-tr-cm').textContent = `(${metrics.rmse_train_cm} cm)`;

  // Validação
  document.getElementById('kpi-ldr-rmse-val').textContent = `${metrics.rmse_val_in} in`;
  document.getElementById('kpi-ldr-rmse-val-cm').textContent = `(${metrics.rmse_val_cm} cm)`;

  // Teste 15%
  document.getElementById('kpi-ldr-rmse-te').textContent = `${metrics.rmse_test_in} in`;
  document.getElementById('kpi-ldr-rmse-te-cm').textContent = `(${metrics.rmse_test_cm} cm) | R²: ${metrics.r2_test}`;

  // Teste Robusto 1000 Amostras
  document.getElementById('kpi-ldr-rmse-rob').textContent = `${metrics.rmse_robust_in} in`;
  document.getElementById('kpi-ldr-rmse-rob-cm').textContent = `(${metrics.rmse_robust_cm} cm) | R²: ${metrics.r2_robust}`;

  // Parâmetros
  document.getElementById('kpi-ldr-params').textContent = metrics.n_params;

  updateLdrDetailedDeck(metrics);
}

function updateLdrTelemetry(tel) {
  if (!tel) return;
  const timeEl = document.getElementById('ldr-tel-time');
  const timeMsEl = document.getElementById('ldr-tel-time-ms');
  const cpuEl = document.getElementById('ldr-tel-cpu');
  const cpuPctEl = document.getElementById('ldr-tel-cpu-pct');
  const ramEl = document.getElementById('ldr-tel-ram');
  const rssEl = document.getElementById('ldr-tel-rss');
  const epochsEl = document.getElementById('ldr-tel-epochs');
  const speedEl = document.getElementById('ldr-tel-speed');
  const statusEl = document.getElementById('ldr-telemetry-status');

  if (timeEl) timeEl.textContent = `${tel.training_time_s} s`;
  if (timeMsEl) timeMsEl.textContent = `${tel.training_time_ms} ms decorridos`;
  if (cpuEl) cpuEl.textContent = `${tel.cpu_time_s} s`;
  if (cpuPctEl) cpuPctEl.textContent = `Carga CPU: ${tel.cpu_percent}%`;
  if (ramEl) ramEl.textContent = `${tel.ram_peak_mb} MB`;
  if (rssEl) rssEl.textContent = `RSS do processo: ${tel.process_rss_mb} MB`;
  if (epochsEl) epochsEl.textContent = `${tel.epochs_executed} / ${tel.epochs_configured}`;
  if (speedEl) speedEl.textContent = `~${tel.speed_epochs_per_sec} épocas/s`;

  if (statusEl) {
    if (tel.converged) {
      statusEl.className = 'badge-chip badge-converged';
      statusEl.textContent = '✅ Convergido';
    } else {
      statusEl.className = 'badge-chip badge-limit';
      statusEl.textContent = '⚠️ Limite de Épocas';
    }
  }
}

function updateLdrDetailedDeck(metrics) {
  if (!metrics) return;
  const isCm = currentLdrUnitMode === 'cm';
  const unit = isCm ? 'cm' : 'in';

  let det = null;
  if (currentLdrDiagDataset === 'robust') {
    det = isCm ? (metrics.detailed_rob_cm || metrics.detailed_rob_in) : metrics.detailed_rob_in;
  } else {
    det = isCm ? (metrics.detailed_cm || metrics.detailed_in) : metrics.detailed_in;
  }

  if (!det) return;

  const setEl = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };

  setEl('ldr-diag-mae', `${det.mae} ${unit}`);
  setEl('ldr-diag-maxerr', `${det.max_error} ${unit}`);
  setEl('ldr-diag-mbe', `${det.mbe > 0 ? '+' : ''}${det.mbe} ${unit}`);
  setEl('ldr-diag-stde', `${det.std_error} ${unit}`);
  setEl('ldr-diag-r2adj', det.r2_adj);
  setEl('ldr-diag-nrmse', `${det.nrmse_pct}%`);
  setEl('ldr-diag-smape', `${det.smape_pct}%`);
  setEl('ldr-diag-acc2', `${det.acc_2pct}%`);
  setEl('ldr-diag-acc5', `${det.acc_5pct}%`);
}

function renderLdrScatterChart(points) {
  const ctx = document.getElementById('chart-ldr-scatter').getContext('2d');
  if (chartLdrScatter) chartLdrScatter.destroy();

  const useCm = currentLdrUnitMode === 'cm';
  const getX = p => useCm ? p.y_true_cm : p.y_true_in;
  const getY = p => useCm ? p.y_pred_cm : p.y_pred_in;

  const trPoints = points.filter(p => p.split.includes('Treino')).map(p => ({ x: getX(p), y: getY(p), raw: p }));
  const valPoints = points.filter(p => p.split.includes('Validação')).map(p => ({ x: getX(p), y: getY(p), raw: p }));
  const tePoints = points.filter(p => p.split.includes('Teste')).map(p => ({ x: getX(p), y: getY(p), raw: p }));

  const allVals = points.map(p => getX(p));
  const minVal = Math.min(...allVals);
  const maxVal = Math.max(...allVals);
  const unitLabel = useCm ? 'cm' : 'polegadas';

  chartLdrScatter = new Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Treino (70%)',
          data: trPoints,
          backgroundColor: '#3b82f6',
          pointRadius: 5
        },
        {
          label: 'Validação (15%)',
          data: valPoints,
          backgroundColor: '#f59e0b',
          pointStyle: 'rectRot',
          pointRadius: 6
        },
        {
          label: 'Teste (15%)',
          data: tePoints,
          backgroundColor: '#10b981',
          pointStyle: 'triangle',
          pointRadius: 7
        },
        {
          label: 'Ideal (Identidade)',
          data: [{ x: minVal, y: minVal }, { x: maxVal, y: maxVal }],
          type: 'line',
          borderColor: 'rgba(255, 255, 255, 0.4)',
          borderDash: [5, 5],
          pointRadius: 0,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#e5e7eb', font: { family: 'Outfit' } } },
        tooltip: {
          callbacks: {
            label: function(context) {
              const p = context.raw.raw;
              if (!p) return '';
              return [
                `Real: ${p.y_true_in} pol (${p.y_true_cm} cm)`,
                `Pred: ${p.y_pred_in} pol (${p.y_pred_cm} cm)`,
                `Erro: ${p.error_in} pol (${p.error_cm} cm)`
              ];
            }
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: `Posição Real y (${unitLabel})`, color: '#9ca3af' },
          grid: { color: 'rgba(255, 255, 255, 0.06)' },
          ticks: { color: '#9ca3af' }
        },
        y: {
          title: { display: true, text: `Posição Estimada y (${unitLabel})`, color: '#9ca3af' },
          grid: { color: 'rgba(255, 255, 255, 0.06)' },
          ticks: { color: '#9ca3af' }
        }
      }
    }
  });
}

function renderLdrParsimonyChart(parsimony) {
  const ctx = document.getElementById('chart-ldr-parsimony').getContext('2d');
  if (chartLdrParsimony) chartLdrParsimony.destroy();

  const labels = parsimony.map(p => `${p.neurons} neurônios`);
  const useCm = currentLdrUnitMode === 'cm';
  const rmseVal = parsimony.map(p => useCm ? p.rmse_val_cm : p.rmse_val_in);
  const rmseTr = parsimony.map(p => useCm ? p.rmse_train_cm : p.rmse_train_in);
  const unitLabel = useCm ? 'cm' : 'polegadas';

  chartLdrParsimony = new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels,
      datasets: [
        {
          label: `RMSE Validação (15%) [${unitLabel}]`,
          data: rmseVal,
          borderColor: '#ef4444',
          backgroundColor: 'rgba(239, 68, 68, 0.15)',
          borderWidth: 2.5,
          tension: 0.2,
          pointRadius: 5
        },
        {
          label: `RMSE Treino (70%) [${unitLabel}]`,
          data: rmseTr,
          borderColor: '#3b82f6',
          borderDash: [4, 4],
          borderWidth: 1.8,
          tension: 0.2,
          pointRadius: 4
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#e5e7eb', font: { family: 'Outfit' } } }
      },
      scales: {
        x: {
          grid: { color: 'rgba(255, 255, 255, 0.06)' },
          ticks: { color: '#9ca3af' }
        },
        y: {
          title: { display: true, text: `RMSE (${unitLabel})`, color: '#9ca3af' },
          grid: { color: 'rgba(255, 255, 255, 0.06)' },
          ticks: { color: '#9ca3af' }
        }
      }
    }
  });
}

function renderLdrPlotly3D(surface) {
  const container = document.getElementById('plotly-ldr-surface');
  const useCm = currentLdrUnitMode === 'cm';
  const zSurface = useCm ? surface.z_cm : surface.z_in;
  const zScatter = surface.scatter.map(p => useCm ? p.z_cm : p.z_in);
  const zLabel = useCm ? 'Posição y (cm)' : 'Posição y (pol)';

  const traceSurface = {
    z: zSurface,
    x: surface.v1,
    y: surface.v2,
    type: 'surface',
    colorscale: 'Viridis',
    opacity: 0.82,
    showscale: false
  };

  const traceScatter = {
    x: surface.scatter.map(p => p.x),
    y: surface.scatter.map(p => p.y),
    z: zScatter,
    mode: 'markers',
    type: 'scatter3d',
    marker: {
      size: 4,
      color: '#ef4444',
      line: { color: '#ffffff', width: 1 }
    },
    name: 'Amostras Reais'
  };

  const layout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    margin: { l: 10, r: 10, b: 10, t: 10 },
    scene: {
      xaxis: { title: 'v1 (V)', color: '#9ca3af', gridcolor: 'rgba(255,255,255,0.1)' },
      yaxis: { title: 'v2 (V)', color: '#9ca3af', gridcolor: 'rgba(255,255,255,0.1)' },
      zaxis: { title: zLabel, color: '#9ca3af', gridcolor: 'rgba(255,255,255,0.1)' },
      bgcolor: 'transparent'
    }
  };

  const config = { responsive: true, displayModeBar: false };
  Plotly.newPlot(container, [traceSurface, traceScatter], layout, config);
}

let debounceTimerLdr = null;
function simulateLdr(v1, v2) {
  clearTimeout(debounceTimerLdr);
  debounceTimerLdr = setTimeout(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/ldr/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ v1, v2 })
      });
      const data = await res.json();
      document.getElementById('sim-y-out-in').textContent = `${data.y_pred_in.toFixed(3)} pol`;
      document.getElementById('sim-y-out-cm').textContent = `(${data.y_pred_cm.toFixed(3)} cm)`;
      
      // Barra de nível (0.0 a 2.825 pol)
      const pct = Math.max(0, Math.min(100, (data.y_pred_in / 2.825) * 100));
      document.getElementById('sim-gauge-bar').style.width = `${pct}%`;
    } catch (e) {
      console.error(e);
    }
  }, 70);
}

/* ==========================================================
   3. Exercício 2: Motores (Plotly Zoom & Toggle Traces)
   ========================================================== */
let currentMotoresTimeline = null;
let currentMotoresMode = 'chrono'; // 'chrono', 'sorted', 'errors'

function setupMotoresControls() {
  const formMot = document.getElementById('form-motores');
  formMot.addEventListener('submit', (e) => {
    e.preventDefault();
    fetchMotoresTraining();
  });

  // Botões de modo de visualização
  const modeButtons = document.querySelectorAll('.btn-mode');
  modeButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      modeButtons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentMotoresMode = btn.getAttribute('data-mode');
      if (currentMotoresTimeline) {
        renderMotoresPlotlyLineCharts(currentMotoresTimeline);
      }
    });
  });

  const sliderMotEpochs = document.getElementById('mot-epochs');
  const labelMotEpochs = document.getElementById('mot-epochs-val');
  if (sliderMotEpochs && labelMotEpochs) {
    sliderMotEpochs.addEventListener('input', () => {
      labelMotEpochs.textContent = sliderMotEpochs.value;
    });
  }

  const simFr = document.getElementById('sim-fr');
  const simSpd = document.getElementById('sim-spd');
  const simFrVal = document.getElementById('sim-fr-val');
  const simSpdVal = document.getElementById('sim-spd-val');

  const onSimMotChange = () => {
    simFrVal.textContent = parseFloat(simFr.value).toFixed(1);
    simSpdVal.textContent = `${parseFloat(simSpd.value).toFixed(0)} RPM`;
    simulateMotores(parseFloat(simFr.value), parseFloat(simSpd.value));
  };

  simFr.addEventListener('input', onSimMotChange);
  simSpd.addEventListener('input', onSimMotChange);
}

async function fetchMotoresTraining() {
  const btn = document.getElementById('btn-train-mot');
  btn.disabled = true;
  btn.innerHTML = 'Treinando Regressores...';

  const hidden_1 = parseInt(document.getElementById('mot-h1').value);
  const hidden_2 = parseInt(document.getElementById('mot-h2').value);
  const lr = parseFloat(document.getElementById('mot-lr').value);
  const max_iter = parseInt(document.getElementById('mot-epochs') ? document.getElementById('mot-epochs').value : 2500);

  try {
    const res = await fetch(`${API_BASE}/api/motores/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ hidden_1, hidden_2, lr, max_iter })
    });
    const data = await res.json();
    currentMotoresTimeline = data.timeline;

    updateMotoresTable(data.table);
    if (data.telemetry) {
      updateMotoresTelemetry(data.telemetry);
    }
    renderMotoresBarChart(data.table);
    renderMotoresPlotlyLineCharts(data.timeline);

    // Atualiza simulador
    const fr = parseFloat(document.getElementById('sim-fr').value);
    const spd = parseFloat(document.getElementById('sim-spd').value);
    simulateMotores(fr, spd);
  } catch (err) {
    console.error('Erro ao treinar Motores:', err);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M21.5 2v6h-6M2.5 22v-6h6M2 11.5a10 10 0 0 1 18.8-4.3M22 12.5a10 10 0 0 1-18.8 4.2"/>
      </svg>
      Reexecutar Comparação`;
  }
}

function updateMotoresTelemetry(tel) {
  if (!tel) return;
  const totalTimeEl = document.getElementById('mot-tel-total-time');
  const totalMsEl = document.getElementById('mot-tel-total-ms');
  const cpuEl = document.getElementById('mot-tel-cpu');
  const cpuPctEl = document.getElementById('mot-tel-cpu-pct');
  const ramEl = document.getElementById('mot-tel-ram');
  const rssEl = document.getElementById('mot-tel-rss');
  const epochsCfgEl = document.getElementById('mot-tel-epochs-cfg');

  if (totalTimeEl) totalTimeEl.textContent = `${tel.training_time_s} s`;
  if (totalMsEl) totalMsEl.textContent = `${tel.training_time_ms} ms acumulados`;
  if (cpuEl) cpuEl.textContent = `${tel.cpu_time_s} s`;
  if (cpuPctEl) cpuPctEl.textContent = `Carga CPU: ${tel.cpu_percent}%`;
  if (ramEl) ramEl.textContent = `${tel.ram_peak_mb} MB`;
  if (rssEl) rssEl.textContent = `RSS do processo: ${tel.process_rss_mb} MB`;
  if (epochsCfgEl) epochsCfgEl.textContent = `${tel.epochs_configured} máx`;

  if (tel.models) {
    // 1. Conjunto
    const mConj = tel.models.conjunto;
    if (mConj) {
      const elTime = document.getElementById('mot-tel-time-conj');
      const elEp = document.getElementById('mot-tel-ep-conj');
      const elSpd = document.getElementById('mot-tel-spd-conj');
      const badge = document.getElementById('mot-tel-badge-conj');
      if (elTime) elTime.textContent = `${mConj.time_s} s`;
      if (elEp) elEp.textContent = `${mConj.epochs_executed} épocas`;
      if (elSpd) elSpd.textContent = `~${mConj.speed_epochs_per_sec} ep/s`;
      if (badge) {
        badge.className = `badge-chip ${mConj.converged ? 'badge-converged' : 'badge-limit'}`;
        badge.textContent = mConj.converged ? '✅ Convergido' : '⚠️ Limite';
      }
    }
    // 2. Torque
    const mT = tel.models.torque;
    if (mT) {
      const elTime = document.getElementById('mot-tel-time-t');
      const elEp = document.getElementById('mot-tel-ep-t');
      const elSpd = document.getElementById('mot-tel-spd-t');
      const badge = document.getElementById('mot-tel-badge-t');
      if (elTime) elTime.textContent = `${mT.time_s} s`;
      if (elEp) elEp.textContent = `${mT.epochs_executed} épocas`;
      if (elSpd) elSpd.textContent = `~${mT.speed_epochs_per_sec} ep/s`;
      if (badge) {
        badge.className = `badge-chip ${mT.converged ? 'badge-converged' : 'badge-limit'}`;
        badge.textContent = mT.converged ? '✅ Convergido' : '⚠️ Limite';
      }
    }
    // 3. NOE
    const mNoe = tel.models.noe;
    if (mNoe) {
      const elTime = document.getElementById('mot-tel-time-noe');
      const elEp = document.getElementById('mot-tel-ep-noe');
      const elSpd = document.getElementById('mot-tel-spd-noe');
      const badge = document.getElementById('mot-tel-badge-noe');
      if (elTime) elTime.textContent = `${mNoe.time_s} s`;
      if (elEp) elEp.textContent = `${mNoe.epochs_executed} épocas`;
      if (elSpd) elSpd.textContent = `~${mNoe.speed_epochs_per_sec} ep/s`;
      if (badge) {
        badge.className = `badge-chip ${mNoe.converged ? 'badge-converged' : 'badge-limit'}`;
        badge.textContent = mNoe.converged ? '✅ Convergido' : '⚠️ Limite';
      }
    }
  }
}

function updateMotoresTable(table) {
  const tbody = document.querySelector('#table-motores-metrics tbody');
  tbody.innerHTML = '';

  table.forEach(row => {
    const tr = document.createElement('tr');
    const isWinner = (row.target.includes('NOE') && row.strategy.includes('Separada')) ||
                     (row.target.includes('Torque') && row.strategy.includes('Conjunta'));

    const acc2 = row.acc_2pct !== undefined ? row.acc_2pct : '--';
    const acc5 = row.acc_5pct !== undefined ? row.acc_5pct : '--';
    const accRob = row.acc_5pct_robust !== undefined ? row.acc_5pct_robust : acc5;

    const badgeAcc2 = acc2 >= 90 ? 'badge-acc-high' : (acc2 >= 80 ? 'badge-acc-mid' : 'badge-acc-low');
    const badgeAcc5 = acc5 >= 95 ? 'badge-acc-high' : (acc5 >= 85 ? 'badge-acc-mid' : 'badge-acc-low');
    const badgeAccRob = accRob >= 90 ? 'badge-acc-high' : 'badge-acc-mid';

    const f2 = v => (v !== undefined && v !== null && !isNaN(v)) ? Number(v).toFixed(2) : '--';
    const f4 = v => (v !== undefined && v !== null && !isNaN(v)) ? Number(v).toFixed(4) : '--';

    const mbeVal = row.mbe !== undefined ? Number(row.mbe) : 0;
    const mbeColor = Math.abs(mbeVal) < 0.5 ? '#94a3b8' : (mbeVal > 0 ? '#f472b6' : '#38bdf8');
    const mbeSign = mbeVal > 0 ? '+' : '';

    tr.innerHTML = `
      <td><strong>${row.target}</strong></td>
      <td>${row.strategy} ${isWinner ? '⭐' : ''}</td>
      <td class="${isWinner ? 'winner-cell' : ''}">${f2(row.rmse_test)}</td>
      <td>${f2(row.mae_test)}</td>
      <td style="color: #fb923c; font-weight:600;">${f2(row.max_error)}</td>
      <td style="color: ${mbeColor}; font-weight:600;">${mbeSign}${f2(mbeVal)}</td>
      <td>${f4(row.r2_adj ?? row.r2_test)}</td>
      <td>${f2(row.nrmse_test)}%</td>
      <td>${f2(row.smape_test)}%</td>
      <td><span class="badge-acc ${badgeAcc2}">${acc2}%</span></td>
      <td><span class="badge-acc ${badgeAcc5}">${acc5}%</span></td>
      <td style="color: #22d3ee; font-weight:600;">${f2(row.rmse_robust)}</td>
      <td><span class="badge-acc ${badgeAccRob}">${accRob}%</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderMotoresBarChart(table) {
  const ctx = document.getElementById('chart-mot-bars').getContext('2d');
  if (chartMotBars) chartMotBars.destroy();

  const labels = ['Torque (Nm)', 'NOE (ppm)'];
  const rmseConj = [table[0].rmse_test, table[2].rmse_test];
  const rmseSep = [table[1].rmse_test, table[3].rmse_test];

  chartMotBars = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'Estratégia Conjunta',
          data: rmseConj,
          backgroundColor: '#3b82f6',
          borderRadius: 6
        },
        {
          label: 'Estratégia Separada',
          data: rmseSep,
          backgroundColor: '#10b981',
          borderRadius: 6
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#e5e7eb', font: { family: 'Outfit' } } }
      },
      scales: {
        x: {
          grid: { color: 'rgba(255, 255, 255, 0.06)' },
          ticks: { color: '#9ca3af' }
        },
        y: {
          title: { display: true, text: 'RMSE de Teste (15%)', color: '#9ca3af' },
          grid: { color: 'rgba(255, 255, 255, 0.06)' },
          ticks: { color: '#9ca3af' }
        }
      }
    }
  });
}

/* ==========================================================
   Gráficos com Plotly.js para Motores (Zoom, Pan, e Legenda Toggle)
   ========================================================== */
function renderMotoresPlotlyLineCharts(timeline) {
  if (!timeline) return;

  const hoverlabelStyle = {
    bgcolor: '#0f172a',
    bordercolor: '#38bdf8',
    font: { family: 'JetBrains Mono, monospace', color: '#f8fafc', size: 13 }
  };

  const commonLayout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: { family: 'Outfit, sans-serif', color: '#cbd5e1' },
    margin: { l: 65, r: 25, b: 55, t: 40 },
    hovermode: 'x unified',
    hoverlabel: hoverlabelStyle,
    legend: {
      orientation: 'h',
      y: 1.18,
      x: 0,
      font: { size: 12, color: '#f8fafc' },
      bgcolor: 'rgba(15, 23, 42, 0.6)'
    }
  };

  const config = {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d']
  };

  let xDataTorque = [];
  let yTrueTorque = [];
  let yConjTorque = [];
  let ySepTorque = [];
  let xTitleTorque = '';
  let yTitleTorque = 'Torque (Nm)';

  let xDataNoe = [];
  let yTrueNoe = [];
  let yConjNoe = [];
  let ySepNoe = [];
  let xTitleNoe = '';
  let yTitleNoe = 'NOE (ppm)';

  if (currentMotoresMode === 'chrono') {
    // 1. Ordem Cronológica Real
    xDataTorque = timeline.chrono.sample_idx;
    yTrueTorque = timeline.chrono.torque_true;
    yConjTorque = timeline.chrono.torque_conj;
    ySepTorque = timeline.chrono.torque_sep;
    xTitleTorque = 'Amostra Temporal do Motor (Ordem Cronológica do Ensaio #0 a #1198)';

    xDataNoe = timeline.chrono.sample_idx;
    yTrueNoe = timeline.chrono.noe_true;
    yConjNoe = timeline.chrono.noe_conj;
    ySepNoe = timeline.chrono.noe_sep;
    xTitleNoe = 'Amostra Temporal do Motor (Ordem Cronológica do Ensaio #0 a #1198)';
  } else if (currentMotoresMode === 'sorted') {
    // 2. Ordenado por Magnitude (Curva Suave de Calibração)
    xDataTorque = timeline.sorted_torque.rank;
    yTrueTorque = timeline.sorted_torque.true;
    yConjTorque = timeline.sorted_torque.conj;
    ySepTorque = timeline.sorted_torque.sep;
    xTitleTorque = 'Amostras de Teste Ordenadas por Magnitude de Torque (Menor ao Maior)';

    xDataNoe = timeline.sorted_noe.rank;
    yTrueNoe = timeline.sorted_noe.true;
    yConjNoe = timeline.sorted_noe.conj;
    ySepNoe = timeline.sorted_noe.sep;
    xTitleNoe = 'Amostras de Teste Ordenadas por Magnitude de NOE (Menor ao Maior)';
  } else if (currentMotoresMode === 'errors') {
    // 3. Resíduos / Erro
    xDataTorque = timeline.errors.sample_idx;
    yTrueTorque = Array(xDataTorque.length).fill(0);
    yConjTorque = timeline.errors.err_t_conj;
    ySepTorque = timeline.errors.err_t_sep;
    xTitleTorque = 'Amostras de Teste (Erro Residual Δ)';
    yTitleTorque = 'Erro Residual Δ Torque (Nm)';

    xDataNoe = timeline.errors.sample_idx;
    yTrueNoe = Array(xDataNoe.length).fill(0);
    yConjNoe = timeline.errors.err_noe_conj;
    ySepNoe = timeline.errors.err_noe_sep;
    xTitleNoe = 'Amostras de Teste (Erro Residual Δ)';
    yTitleNoe = 'Erro Residual Δ NOE (ppm)';
  }

  // --- Gráfico de Torque ---
  const traceTorqueTrue = {
    x: xDataTorque,
    y: yTrueTorque,
    name: currentMotoresMode === 'errors' ? 'Referência Zero' : 'Medido (Real)',
    type: 'scatter',
    mode: 'lines',
    line: { color: '#ffffff', width: 2.4 },
    hovertemplate: '%{fullData.name}: <b>%{y:.1f} Nm</b><extra></extra>'
  };

  const traceTorqueConj = {
    x: xDataTorque,
    y: yConjTorque,
    name: 'Estimador Conjunto',
    type: 'scatter',
    mode: 'lines',
    line: { color: '#38bdf8', width: 2.0, dash: 'dash' },
    hovertemplate: '%{fullData.name}: <b>%{y:.1f} Nm</b><extra></extra>'
  };

  const traceTorqueSep = {
    x: xDataTorque,
    y: ySepTorque,
    name: 'Estimador Separado',
    type: 'scatter',
    mode: 'lines',
    line: { color: '#4ade80', width: 2.0, dash: 'dot' },
    hovertemplate: '%{fullData.name}: <b>%{y:.1f} Nm</b><extra></extra>'
  };

  const layoutTorque = {
    ...commonLayout,
    xaxis: {
      title: xTitleTorque,
      gridcolor: 'rgba(255, 255, 255, 0.08)',
      color: '#9ca3af'
    },
    yaxis: {
      title: yTitleTorque,
      gridcolor: 'rgba(255, 255, 255, 0.08)',
      color: '#9ca3af'
    }
  };

  Plotly.newPlot('plotly-mot-torque-line', [traceTorqueTrue, traceTorqueConj, traceTorqueSep], layoutTorque, config);

  // --- Gráfico de NOE ---
  const traceNoeTrue = {
    x: xDataNoe,
    y: yTrueNoe,
    name: currentMotoresMode === 'errors' ? 'Referência Zero' : 'Medido (Real)',
    type: 'scatter',
    mode: 'lines',
    line: { color: '#ffffff', width: 2.4 },
    hovertemplate: '%{fullData.name}: <b>%{y:.1f} ppm</b><extra></extra>'
  };

  const traceNoeConj = {
    x: xDataNoe,
    y: yConjNoe,
    name: 'Estimador Conjunto',
    type: 'scatter',
    mode: 'lines',
    line: { color: '#f87171', width: 2.0, dash: 'dash' },
    hovertemplate: '%{fullData.name}: <b>%{y:.1f} ppm</b><extra></extra>'
  };

  const traceNoeSep = {
    x: xDataNoe,
    y: ySepNoe,
    name: 'Estimador Separado (Maior Generalização)',
    type: 'scatter',
    mode: 'lines',
    line: { color: '#c084fc', width: 2.4 },
    hovertemplate: '%{fullData.name}: <b>%{y:.1f} ppm</b><extra></extra>'
  };

  const layoutNoe = {
    ...commonLayout,
    xaxis: {
      title: xTitleNoe,
      gridcolor: 'rgba(255, 255, 255, 0.08)',
      color: '#9ca3af',
      rangeslider: { visible: true, thickness: 0.1, bgcolor: '#111827' }
    },
    yaxis: {
      title: yTitleNoe,
      gridcolor: 'rgba(255, 255, 255, 0.08)',
      color: '#9ca3af'
    }
  };

  Plotly.newPlot('plotly-mot-noe-line', [traceNoeTrue, traceNoeConj, traceNoeSep], layoutNoe, config);
}

let debounceTimerMot = null;
function simulateMotores(fr, speed) {
  clearTimeout(debounceTimerMot);
  debounceTimerMot = setTimeout(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/motores/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ fr, speed })
      });
      const data = await res.json();

      document.getElementById('sim-torq-conj').textContent = `${data.torque_conj} Nm (Conj)`;
      document.getElementById('sim-torq-sep').textContent = `${data.torque_sep} Nm (Sep)`;
      document.getElementById('sim-noe-conj').textContent = `${data.noe_conj} ppm (Conj)`;
      document.getElementById('sim-noe-sep').textContent = `${data.noe_sep} ppm (Sep)`;
    } catch (e) {
      console.error(e);
    }
  }, 70);
}
