/* =========================================================================
   LABORATORIO VISUAL DE INTERVALOS DE CONFIANZA — PSICOLOGÍA (OLGA)
   Población N = 50 000 empleados públicos · Escala de Estrés Laboral (0-100)
   ========================================================================= */

const POP_SIZE = 50000;

const state = {
  population: new Float64Array(POP_SIZE),
  popBins: new Array(25).fill(0), // 25 bins de ancho 4 en [0, 100]
  popMean: 0,
  popSD: 0,
  muUnlocked: false,

  confLevel: 0.95,
  sampleSize: 25,
  zoomMode: true, // true = zoom al intervalo, false = escala completa 0-100

  currentSample: null, // muestra activa mostrada en pantalla
  experiments: [],     // historial de muestras ya verificadas
  selectedExpId: null,

  // Vista 2 (Campana)
  bellConf: 0.95,
  bellFocus: 'both', // 'both' | 'upper' | 'cum'
  showSampleOnBell: true,

  // Vista 3 (Z vs t)
  ztChoice: 't',
  ztSampleN: 25,

  // Vista 4 (Tamaño muestral ideal)
  sizeAlpha: 0.05,
  sizeS: 12.21,
  sizeE: 3,
  idealN: 64,

  // Semilla para generar poblaciones reproducibles y realistas
  seedCounter: 1
};

/* =========================================================
   UTILIDADES MATEMÁTICAS EXACTAS (NORMAL Y t DE STUDENT)
   ========================================================= */

function mulberry32(a) {
  return function () {
    let t = (a += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Log-Gamma (Lanczos) para PDF y Beta incompleta exactas sin desbordamiento
function lnGamma(z) {
  const g = 7;
  const p = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - lnGamma(1 - z);
  }
  z -= 1;
  let x = p[0];
  for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function normalPDF(x) {
  return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
}

// Inversa Normal Estándar (Acklam)
function normalInv(p) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return 0;

  const a = [
    -3.969683028665376e+01, 2.209460984245205e+02,
    -2.759285104469687e+02, 1.383577518672690e+02,
    -3.066479806614716e+01, 2.506628277459239e+00
  ];
  const b = [
    -5.447609879822406e+01, 1.615858368580409e+02,
    -1.556989798598866e+02, 6.680131188771972e+01,
    -1.328068155288572e+01
  ];
  const c = [
    -7.784894002430293e-03, -3.223964580411365e-01,
    -2.400758277161838e+00, -2.549732539343734e+00,
    4.374664141464968e+00, 2.938163982698783e+00
  ];
  const d = [
    7.784695709041462e-03, 3.224671290700398e-01,
    2.445134137142996e+00, 3.754408661907416e+00
  ];

  const plow = 0.02425;
  const phigh = 1 - plow;
  let q, r;

  if (p < plow) {
    q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p <= phigh) {
    q = p - 0.5;
    r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  q = Math.sqrt(-2 * Math.log(1 - p));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
          ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}

function studentTPDF(t, df) {
  const logCoef = lnGamma((df + 1) / 2) - 0.5 * Math.log(df * Math.PI) - lnGamma(df / 2);
  return Math.exp(logCoef - ((df + 1) / 2) * Math.log(1 + (t * t) / df));
}

// Fracción continua de Lentz para Beta incompleta regularizada I_x(a, b)
function betacf(x, a, b) {
  const MAXIT = 200;
  const EPS = 3e-12;
  const FPMIN = 1e-30;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

function regIncompleteBeta(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    lnGamma(a + b) - lnGamma(a) - lnGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(x, a, b)) / a;
  }
  return 1 - (bt * betacf(1 - x, b, a)) / b;
}

function studentTCDF(t, df) {
  if (t === 0) return 0.5;
  const x = df / (df + t * t);
  const ib = regIncompleteBeta(x, df / 2, 0.5);
  return t > 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

// Cuantil inverso exacto t_{df, p} donde P(T <= t) = p
function studentTInv(p, df) {
  if (p === 0.5) return 0;
  const sign = p > 0.5 ? 1 : -1;
  const target = p > 0.5 ? p : 1 - p;
  const z = normalInv(target);
  // Aproximación inicial de Peizer-Pratt / Cornish-Fisher
  const g1 = (z * z * z + z) / 4;
  const g2 = (5 * Math.pow(z, 5) + 16 * z * z * z + 3 * z) / 96;
  let t = z + g1 / df + g2 / (df * df);
  // Refinamiento de Newton-Raphson de alta precisión
  for (let i = 0; i < 7; i++) {
    const err = studentTCDF(t, df) - target;
    const pdf = studentTPDF(t, df);
    if (pdf > 1e-15) t -= err / pdf;
  }
  return sign * t;
}

function fmt(num, dec = 2) {
  return Number(num).toFixed(dec).replace('.', ',');
}

function fmtInt(num) {
  return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
}

function renderAllMath() {
  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: '\\(', right: '\\)', display: false },
        { left: '\\[', right: '\\]', display: true }
      ],
      throwOnError: false
    });
  }
}

/* =========================================================
   GENERACIÓN DE POBLACIÓN (50 000 EMPLEADOS PÚBLICOS)
   ========================================================= */

function generatePopulation(isInitial = false) {
  let targetMu, targetSigma, rng;
  if (isInitial) {
    rng = mulberry32(20261204);
    targetMu = 58.4;
    targetSigma = 13.8;
  } else {
    state.seedCounter++;
    rng = mulberry32(Date.now() + state.seedCounter * 9973);
    // Media realista secreta entre 43 y 67 puntos de estrés
    targetMu = 43 + rng() * 24;
    targetSigma = 11.5 + rng() * 4.0;
  }

  state.popBins.fill(0);
  let sum = 0;

  for (let i = 0; i < POP_SIZE; i++) {
    // Box-Muller para distribución normal
    let u1 = rng();
    let u2 = rng();
    if (u1 < 1e-12) u1 = 1e-12;
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    let val = targetMu + targetSigma * z;
    // Escala psicométrica acotada entre 0 y 100 con 1 decimal
    val = Math.max(0, Math.min(100, Math.round(val * 10) / 10));
    state.population[i] = val;
    sum += val;

    const binIdx = Math.min(24, Math.floor(val / 4));
    state.popBins[binIdx]++;
  }

  const mean = sum / POP_SIZE;
  let sqSum = 0;
  for (let i = 0; i < POP_SIZE; i++) {
    const diff = state.population[i] - mean;
    sqSum += diff * diff;
  }

  state.popMean = mean;
  state.popSD = Math.sqrt(sqSum / POP_SIZE);
  state.muUnlocked = false;
  state.currentSample = null;
  state.experiments = [];
  state.selectedExpId = null;
}

/* =========================================================
   EXTRACCIÓN ALEATORIA SIN REEMPLAZO Y CÁLCULO DEL IC
   ========================================================= */

function drawRandomSample() {
  const n = state.sampleSize;
  const chosenSet = new Set();
  while (chosenSet.size < n) {
    chosenSet.add(Math.floor(Math.random() * POP_SIZE));
  }

  const employees = Array.from(chosenSet).map((idx) => ({
    id: `EMP-${String(idx + 1).padStart(5, '0')}`,
    index: idx,
    stress: state.population[idx]
  }));

  const calc = computeSampleInterval(employees, state.confLevel);
  return {
    expNumber: null,
    verified: false,
    hit: null,
    employees,
    ...calc
  };
}

function computeSampleInterval(employees, confLevel) {
  const n = employees.length;
  const mean = employees.reduce((acc, e) => acc + e.stress, 0) / n;
  const sumSq = employees.reduce((acc, e) => acc + Math.pow(e.stress - mean, 2), 0);
  const sd = Math.sqrt(sumSq / (n - 1));

  // Corrección por población finita idéntica a la sesión anterior
  const fpc = Math.sqrt((POP_SIZE - n) / POP_SIZE);
  const se = (sd / Math.sqrt(n)) * fpc;

  const alpha = 1 - confLevel;
  const df = n - 1;
  const tCrit = studentTInv(1 - alpha / 2, df);
  const margin = tCrit * se;
  const lower = mean - margin;
  const upper = mean + margin;
  const tObs = se > 0 ? (mean - state.popMean) / se : 0;

  return {
    n,
    confLevel,
    alpha,
    df,
    mean,
    sd,
    fpc,
    se,
    tCrit,
    margin,
    lower,
    upper,
    tObs
  };
}

function verifySampleObj(sample) {
  state.muUnlocked = true;
  sample.verified = true;
  sample.hit = state.popMean >= sample.lower && state.popMean <= sample.upper ? 1 : 0;
  sample.expNumber = state.experiments.length + 1;
  state.experiments.push(sample);
  state.selectedExpId = sample.expNumber;
}

// Re-calcula todos los intervalos si el usuario cambia el Nivel de Confianza en vivo
function recalculateForConfidence(newConf) {
  state.confLevel = newConf;
  if (state.currentSample && !state.currentSample.verified) {
    Object.assign(
      state.currentSample,
      computeSampleInterval(state.currentSample.employees, newConf)
    );
  }
  state.experiments.forEach((exp) => {
    Object.assign(exp, computeSampleInterval(exp.employees, newConf));
    exp.hit = state.popMean >= exp.lower && state.popMean <= exp.upper ? 1 : 0;
  });
  if (state.selectedExpId !== null) {
    const found = state.experiments.find((e) => e.expNumber === state.selectedExpId);
    if (found) state.currentSample = found;
  }
}

/* =========================================================
   ACTUALIZACIÓN DE LA INTERFAZ Y CONTADORES (1s y 0s)
   ========================================================= */

function updateAllViews() {
  updateScoreboard();
  updateControlsState();
  renderCurrentIntervalSVG();
  updateSampleStatsStrip();
  renderEmployeesGrid();
  renderHistorySVG();
  renderBellSVG();
  renderZTCompareSVG();
  renderSampleSizeView();
  renderPopulationSVG();
}

function updateScoreboard() {
  const total = state.experiments.length;
  const hits = state.experiments.reduce((acc, e) => acc + e.hit, 0);
  const misses = total - hits;

  const ratioEl = document.getElementById('kpi-ratio');
  const hitsDetailEl = document.getElementById('kpi-hits-detail');
  const pctEl = document.getElementById('kpi-pct');
  const missesEl = document.getElementById('kpi-misses');
  const barFill = document.getElementById('kpi-bar-fill');
  const targetTick = document.getElementById('kpi-target-tick');
  const targetLabel = document.getElementById('kpi-target-label');

  const confPct = Math.round(state.confLevel * 100);
  targetLabel.textContent = `Confianza: ${confPct} %`;
  targetTick.style.left = `${confPct}%`;

  ratioEl.textContent = `${hits} / ${total}`;
  missesEl.textContent = `Fuera (0): ${misses}`;

  if (total === 0) {
    hitsDetailEl.textContent = 'Sin muestras';
    pctEl.textContent = '— %';
    barFill.style.width = '0%';
  } else {
    const pct = (hits / total) * 100;
    hitsDetailEl.textContent = `${hits} en 1 · ${misses} en 0`;
    pctEl.textContent = `${fmt(pct, 1)} %`;
    barFill.style.width = `${Math.min(100, pct)}%`;
  }

  // Tarjeta de Media Poblacional (oculta vs revelada)
  const muCard = document.getElementById('mu-status-card');
  const muEl = document.getElementById('kpi-mu');
  const muSubEl = document.getElementById('kpi-mu-sub');
  const popMuBadge = document.getElementById('pop-mu-badge');

  if (!state.muUnlocked) {
    muCard.classList.remove('unlocked');
    muEl.textContent = '🔒 Oculta';
    muSubEl.textContent = state.currentSample ? 'Pulsa «2. Verificar μ»' : 'Construye el IC primero';
    popMuBadge.textContent = 'μ: 🔒 Oculta';
  } else {
    muCard.classList.add('unlocked');
    muEl.textContent = `${fmt(state.popMean, 2)}`;
    muSubEl.textContent = `σ = ${fmt(state.popSD, 2)}`;
    popMuBadge.textContent = `μ = ${fmt(state.popMean, 2)} · σ = ${fmt(state.popSD, 2)}`;
  }
}

function updateControlsState() {
  const btnDraw = document.getElementById('btn-draw');
  const btnVerify = document.getElementById('btn-verify');

  btnDraw.textContent = `🎲 1. Muestra (n = ${state.sampleSize})`;

  const hasUnverified = state.currentSample && !state.currentSample.verified;
  btnVerify.disabled = !hasUnverified;
  if (hasUnverified) {
    btnVerify.classList.add('pulse');
  } else {
    btnVerify.classList.remove('pulse');
  }
}

function renderTexInto(el, tex, displayMode = false) {
  if (!el) return;
  if (window.katex) {
    window.katex.render(tex, el, { throwOnError: false, displayMode });
  } else {
    el.textContent = tex;
  }
}

function updateSampleStatsStrip() {
  const s = state.currentSample;
  const badge = document.getElementById('verdict-badge');
  const statusP = document.getElementById('current-sample-status');
  const titleH2 = document.getElementById('current-sample-title');
  const subFormula = document.getElementById('formula-substituted-text');

  if (!s) {
    titleH2.textContent = 'Intervalo Actual';
    statusP.textContent = '';
    badge.className = 'verdict-badge hidden';
    ['st-mean', 'st-sd', 'st-se', 'st-tcrit', 'st-margin', 'st-ci'].forEach((id) => {
      document.getElementById(id).textContent = '—';
    });
    subFormula.textContent = 'Extrae una muestra para ver el cálculo.';
    return;
  }

  document.getElementById('st-mean').textContent = `${fmt(s.mean, 2)}`;
  document.getElementById('st-sd').textContent = `${fmt(s.sd, 2)}`;
  document.getElementById('st-se').textContent = `${fmt(s.se, 2)}`;
  document.getElementById('st-tcrit').textContent = `${fmt(s.tCrit, 3)} (gl=${s.df})`;
  document.getElementById('st-margin').textContent = `± ${fmt(s.margin, 2)}`;
  document.getElementById('st-ci').textContent = `[${fmt(s.lower, 2)} , ${fmt(s.upper, 2)}]`;

  const f2 = (v) => fmt(v, 2).replace(',', '{,}');
  const f3 = (v) => fmt(v, 3).replace(',', '{,}');
  const texSub =
    `EE = \\frac{${f2(s.sd)}}{\\sqrt{${s.n}}}\\sqrt{\\frac{50\\,000-${s.n}}{50\\,000}} = ${f2(s.se)}` +
    `\\quad\\longrightarrow\\quad E = ${f3(s.tCrit)} \\cdot ${f2(s.se)} = ${f2(s.margin)}` +
    `\\quad\\longrightarrow\\quad [${f2(s.lower)},\\; ${f2(s.upper)}]`;
  renderTexInto(subFormula, texSub, false);

  if (!s.verified) {
    titleH2.textContent = `Muestra (n = ${s.n})`;
    statusP.textContent = `IC ${Math.round(s.confLevel * 100)} %: [${fmt(s.lower, 2)} , ${fmt(s.upper, 2)}]`;
    badge.className = 'verdict-badge verdict-pending';
    badge.textContent = '⏳ Sin verificar';
  } else {
    titleH2.textContent = `Experimento #${s.expNumber} (n = ${s.n})`;
    statusP.textContent = `IC ${Math.round(s.confLevel * 100)} %: [${fmt(s.lower, 2)} , ${fmt(s.upper, 2)}] · μ = ${fmt(state.popMean, 2)}`;
    if (s.hit === 1) {
      badge.className = 'verdict-badge verdict-hit';
      badge.textContent = '✅ Cuenta = 1 (μ dentro)';
    } else {
      badge.className = 'verdict-badge verdict-miss';
      badge.textContent = '❌ Cuenta = 0 (Error Tipo I)';
    }
  }
}

/* =========================================================
   TARJETAS DE LOS 25 EMPLEADOS (ID + ESTRÉS 0 A 100)
   ========================================================= */

function stressColor(val) {
  if (val < 40) return '#25855A'; // estrés bajo
  if (val < 68) return '#2B6CB0'; // estrés moderado
  return '#C53030';               // estrés alto
}

function renderEmployeesGrid() {
  const grid = document.getElementById('employees-grid');
  const title = document.getElementById('employees-title');
  const s = state.currentSample;

  if (!s) {
    title.textContent = `Muestra (${state.sampleSize} Empleados)`;
    grid.innerHTML = `<div class="empty-state">Sin muestra extraída</div>`;
    return;
  }

  title.textContent = s.verified
    ? `Muestra #${s.expNumber} (${s.n} Empleados)`
    : `Muestra (${s.n} Empleados)`;

  grid.innerHTML = s.employees
    .map((emp) => {
      const col = stressColor(emp.stress);
      return `
        <div class="emp-card" title="Empleado ${emp.id}: Estrés ${fmt(emp.stress, 1)} / 100">
          <span class="emp-id">${emp.id}</span>
          <span class="emp-score">${fmt(emp.stress, 1)}</span>
          <div class="emp-bar">
            <div class="emp-bar-fill" style="width:${emp.stress}%; background:${col};"></div>
          </div>
        </div>`;
    })
    .join('');
}

/* =========================================================
   SVG 1: GRÁFICO DEL INTERVALO ACTUAL
   ========================================================= */

function renderCurrentIntervalSVG() {
  const svg = document.getElementById('svg-current-ci');
  const W = 860, H = 215;
  const padL = 55, padR = 55;
  const plotW = W - padL - padR;
  const s = state.currentSample;

  if (!s) {
    svg.innerHTML = `
      <rect x="0" y="0" width="${W}" height="${H}" fill="#FCFBF9"/>
      <line x1="${padL}" y1="135" x2="${W - padR}" y2="135" stroke="#CBD5E1" stroke-width="2"/>
      ${[0, 25, 50, 75, 100].map((v) => {
        const x = padL + (v / 100) * plotW;
        return `
          <line x1="${x}" y1="130" x2="${x}" y2="140" stroke="#94A3B8" stroke-width="1.5"/>
          <text x="${x}" y="158" text-anchor="middle" font-size="12" fill="#64748B">${v}</text>`;
      }).join('')}
      <text x="${W / 2}" y="86" text-anchor="middle" font-size="15" font-weight="700" fill="#64748B">
        Escala 0 – 100 · Pulsa «1. Muestra» o «⚡ +1 Clic»
      </text>`;
    return;
  }

  let minX = 0, maxX = 100;
  if (state.zoomMode) {
    // Eje fijo y simétrico centrado SIEMPRE en la media poblacional μ
    let halfSpan = Math.max(
      22,
      Math.ceil(Math.abs(s.lower - state.popMean) + 3),
      Math.ceil(Math.abs(s.upper - state.popMean) + 3)
    );
    state.experiments.forEach((e) => {
      halfSpan = Math.max(
        halfSpan,
        Math.ceil(Math.abs(e.lower - state.popMean) + 3),
        Math.ceil(Math.abs(e.upper - state.popMean) + 3)
      );
    });
    minX = state.popMean - halfSpan;
    maxX = state.popMean + halfSpan;
  }

  const xScale = (val) => padL + ((val - minX) / (maxX - minX)) * plotW;

  // Ticks limpios del eje X
  const range = maxX - minX;
  const step = range <= 22 ? 2 : range <= 45 ? 5 : 10;
  const firstTick = Math.ceil(minX / step) * step;
  let ticksHTML = '';
  for (let v = firstTick; v <= maxX; v += step) {
    const tx = xScale(v);
    ticksHTML += `
      <line x1="${tx}" y1="158" x2="${tx}" y2="165" stroke="#94A3B8" stroke-width="1.4"/>
      <text x="${tx}" y="182" text-anchor="middle" font-size="12" fill="#64748B">${v}</text>`;
  }

  // Puntos individuales de la muestra (suaves en la parte inferior)
  const dotsHTML = s.employees
    .filter((e) => e.stress >= minX && e.stress <= maxX)
    .map((e, i) => {
      const dx = xScale(e.stress);
      const dy = 142 + ((i % 3) - 1) * 5;
      return `<circle cx="${dx.toFixed(1)}" cy="${dy}" r="3.6" fill="#D97706" opacity="0.45"><title>${e.id}: ${fmt(e.stress, 1)}</title></circle>`;
    })
    .join('');

  const xLow = xScale(Math.max(minX, s.lower));
  const xHigh = xScale(Math.min(maxX, s.upper));
  const xMean = xScale(s.mean);

  let ciColor = '#1D5B9B';
  let ciFill = '#E7F1FC';
  if (s.verified) {
    ciColor = s.hit === 1 ? '#16794B' : '#C92A2A';
    ciFill = s.hit === 1 ? '#E6F6EE' : '#FFE9E9';
  }

  // Línea vertical de la media poblacional SOLO si esta muestra ya fue verificada
  let muHTML = '';
  if (s.verified) {
    const xMu = xScale(state.popMean);
    muHTML = `
      <line x1="${xMu}" y1="22" x2="${xMu}" y2="160" stroke="#5B3FA8" stroke-width="3" stroke-dasharray="6,4"/>
      <rect x="${xMu - 52}" y="6" width="104" height="24" rx="12" fill="#5B3FA8"/>
      <text x="${xMu}" y="22" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">
        μ = ${fmt(state.popMean, 2)}
      </text>`;
  } else {
    muHTML = `
      <rect x="${W / 2 - 72}" y="8" width="144" height="24" rx="12" fill="#FEF3C7" stroke="#F59E0B"/>
      <text x="${W / 2}" y="24" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400E">
        🔒 μ oculta
      </text>`;
  }

  svg.innerHTML = `
    <rect x="0" y="0" width="${W}" height="${H}" fill="#FCFBF9"/>
    <!-- Banda sombreada del intervalo -->
    <rect x="${xLow}" y="52" width="${Math.max(2, xHigh - xLow)}" height="68" rx="8" fill="${ciFill}" opacity="0.85"/>

    <!-- Eje base -->
    <line x1="${padL}" y1="158" x2="${W - padR}" y2="158" stroke="#94A3B8" stroke-width="1.8"/>
    ${ticksHTML}
    <text x="${W / 2}" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#64748B">
      Estrés laboral (0 – 100)
    </text>

    <!-- Puntos de la muestra -->
    ${dotsHTML}

    <!-- Brazos del margen de error -E y +E -->
    <line x1="${xLow}" y1="62" x2="${xMean - 6}" y2="62" stroke="${ciColor}" stroke-width="1.5" stroke-dasharray="3,3"/>
    <line x1="${xMean + 6}" y1="62" x2="${xHigh}" y2="62" stroke="${ciColor}" stroke-width="1.5" stroke-dasharray="3,3"/>
    <text x="${(xLow + xMean) / 2}" y="57" text-anchor="middle" font-size="11.5" font-weight="700" fill="${ciColor}">−E (${fmt(s.margin, 2)})</text>
    <text x="${(xMean + xHigh) / 2}" y="57" text-anchor="middle" font-size="11.5" font-weight="700" fill="${ciColor}">+E (${fmt(s.margin, 2)})</text>

    <!-- Segmento grueso del Intervalo de Confianza -->
    <line x1="${xLow}" y1="88" x2="${xHigh}" y2="88" stroke="${ciColor}" stroke-width="6" stroke-linecap="round"/>
    <line x1="${xLow}" y1="74" x2="${xLow}" y2="102" stroke="${ciColor}" stroke-width="4" stroke-linecap="round"/>
    <line x1="${xHigh}" y1="74" x2="${xHigh}" y2="102" stroke="${ciColor}" stroke-width="4" stroke-linecap="round"/>

    <!-- Punto central: Media muestral -->
    <circle cx="${xMean}" cy="88" r="7.5" fill="#FFFFFF" stroke="${ciColor}" stroke-width="4"/>

    <!-- Etiquetas de L_inf, media muestral y L_sup -->
    <text x="${xLow}" y="121" text-anchor="middle" font-size="12.5" font-weight="700" fill="${ciColor}">${fmt(s.lower, 2)}</text>
    <text x="${xMean}" y="118" text-anchor="middle" font-size="12" font-weight="700" fill="#1E293B">x̄ = ${fmt(s.mean, 2)}</text>
    <text x="${xHigh}" y="121" text-anchor="middle" font-size="12.5" font-weight="700" fill="${ciColor}">${fmt(s.upper, 2)}</text>

    ${muHTML}
  `;
}

/* =========================================================
   SVG 2: BOSQUE DE INTERVALOS (HISTORIAL DE 1s Y 0s)
   ========================================================= */

function renderHistorySVG() {
  const svg = document.getElementById('svg-history');
  const exps = state.experiments;
  const W = 500;

  if (exps.length === 0) {
    svg.setAttribute('viewBox', `0 0 ${W} 210`);
    svg.innerHTML = `
      <rect x="0" y="0" width="${W}" height="210" fill="#FCFBF9"/>
      <text x="${W / 2}" y="110" text-anchor="middle" font-size="13.5" font-weight="700" fill="#94A3B8">
        Sin intervalos verificados aún
      </text>`;
    return;
  }

  const rowH = 32;
  const topPad = 36;
  const botPad = 30;
  const H = Math.max(210, topPad + exps.length * rowH + botPad);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const padL = 56;
  const padR = 56;
  const plotW = W - padL - padR;

  let halfSpan = 22;
  exps.forEach((e) => {
    halfSpan = Math.max(
      halfSpan,
      Math.ceil(Math.abs(e.lower - state.popMean) + 3),
      Math.ceil(Math.abs(e.upper - state.popMean) + 3)
    );
  });
  const minX = state.popMean - halfSpan;
  const maxX = state.popMean + halfSpan;
  const xScale = (v) => padL + ((v - minX) / (maxX - minX)) * plotW;
  const xMu = xScale(state.popMean);

  const rowsHTML = exps
    .map((e, idx) => {
      const y = topPad + idx * rowH + rowH / 2;
      const x1 = xScale(Math.max(minX, e.lower));
      const x2 = xScale(Math.min(maxX, e.upper));
      const xm = xScale(e.mean);
      const isSelected = state.selectedExpId === e.expNumber;
      const col = e.hit === 1 ? '#16794B' : '#C92A2A';
      const badgeBg = e.hit === 1 ? '#E6F6EE' : '#FFE9E9';

      return `
        <g class="hist-row-clickable" data-exp="${e.expNumber}">
          <rect class="row-bg" x="4" y="${y - rowH / 2 + 2}" width="${W - 8}" height="${rowH - 4}" rx="7"
                fill="${isSelected ? '#EDE9FE' : 'transparent'}"
                stroke="${isSelected ? '#8B5CF6' : 'transparent'}" stroke-width="1.2"/>
          <text x="28" y="${y + 4}" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">#${e.expNumber}</text>
          <line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="${col}" stroke-width="3.6" stroke-linecap="round"/>
          <line x1="${x1}" y1="${y - 5}" x2="${x1}" y2="${y + 5}" stroke="${col}" stroke-width="2.2"/>
          <line x1="${x2}" y1="${y - 5}" x2="${x2}" y2="${y + 5}" stroke="${col}" stroke-width="2.2"/>
          <circle cx="${xm}" cy="${y}" r="4.2" fill="#FFFFFF" stroke="${col}" stroke-width="2.5"/>
          <rect x="${W - 52}" y="${y - 11}" width="40" height="22" rx="11" fill="${badgeBg}" stroke="${col}" stroke-width="1"/>
          <text x="${W - 32}" y="${y + 4}" text-anchor="middle" font-size="12.5" font-weight="700" fill="${col}">${e.hit}</text>
        </g>`;
    })
    .join('');

  svg.innerHTML = `
    <rect x="0" y="0" width="${W}" height="${H}" fill="#FCFBF9"/>
    <text x="28" y="22" text-anchor="middle" font-size="11" font-weight="700" fill="#64748B">Clic</text>
    <text x="${W - 32}" y="22" text-anchor="middle" font-size="11" font-weight="700" fill="#64748B">Cuenta</text>

    ${rowsHTML}

    <!-- Línea vertical continua de la media poblacional μ -->
    <line x1="${xMu}" y1="26" x2="${xMu}" y2="${H - 18}" stroke="#5B3FA8" stroke-width="2.2" stroke-dasharray="5,4"/>
    <rect x="${xMu - 48}" y="4" width="96" height="20" rx="10" fill="#5B3FA8"/>
    <text x="${xMu}" y="18" text-anchor="middle" font-size="11" font-weight="700" fill="#FFFFFF">μ = ${fmt(state.popMean, 1)}</text>
  `;

  // Permitir clic en cada fila para inspeccionar esa muestra
  svg.querySelectorAll('.hist-row-clickable').forEach((g) => {
    g.addEventListener('click', () => {
      const id = Number(g.getAttribute('data-exp'));
      const found = state.experiments.find((x) => x.expNumber === id);
      if (found) {
        state.selectedExpId = id;
        state.currentSample = found;
        updateAllViews();
      }
    });
  });
}

/* =========================================================
   SVG 3 (VISTA 2): CAMPANA DE CONFIANZA, ALFA Y ALFA/2
   ========================================================= */

function renderBellSVG() {
  const svg = document.getElementById('svg-bell');
  const W = 860, H = 340;
  const padL = 55, padR = 55, baseY = 265, topY = 48;
  const plotW = W - padL - padR;
  const plotH = baseY - topY;

  const conf = state.bellConf;
  const alpha = 1 - conf;
  const halfAlpha = alpha / 2;
  const df = state.sampleSize - 1;
  const tCrit = studentTInv(1 - halfAlpha, df);

  const maxT = 4.0;
  const xScale = (t) => padL + ((t + maxT) / (2 * maxT)) * plotW;
  const yMaxPDF = studentTPDF(0, df);
  const yScale = (t) => baseY - (studentTPDF(t, df) / yMaxPDF) * plotH;

  function areaPath(tStart, tEnd, steps = 90) {
    let d = `M ${xScale(tStart).toFixed(1)} ${baseY}`;
    for (let i = 0; i <= steps; i++) {
      const t = tStart + ((tEnd - tStart) * i) / steps;
      d += ` L ${xScale(t).toFixed(1)} ${yScale(t).toFixed(1)}`;
    }
    d += ` L ${xScale(tEnd).toFixed(1)} ${baseY} Z`;
    return d;
  }

  let curvePath = '';
  const curveSteps = 160;
  for (let i = 0; i <= curveSteps; i++) {
    const t = -maxT + (2 * maxT * i) / curveSteps;
    curvePath += (i === 0 ? 'M ' : ' L ') + `${xScale(t).toFixed(1)} ${yScale(t).toFixed(1)}`;
  }

  const xCritL = xScale(-tCrit);
  const xCritR = xScale(tCrit);
  const xZero = xScale(0);

  // Colores según el modo pedagógico seleccionado
  let centerFill = 'rgba(22, 121, 75, 0.20)';
  let leftTailFill = 'rgba(201, 42, 42, 0.34)';
  let rightTailFill = 'rgba(201, 42, 42, 0.34)';
  let helperBanner = '';

  if (state.bellFocus === 'both') {
    helperBanner = `α = ${fmt(alpha * 100, 0)} %  →  α/2 = ${fmt(halfAlpha * 100, 1)} % (izq.) + ${fmt(halfAlpha * 100, 1)} % (der.)`;
  } else if (state.bellFocus === 'upper') {
    centerFill = 'rgba(148, 163, 184, 0.14)';
    leftTailFill = 'rgba(148, 163, 184, 0.14)';
    rightTailFill = 'rgba(201, 42, 42, 0.55)';
    helperBanner = `Tabla cola derecha: gl = ${df}, α/2 = ${fmt(halfAlpha, 3)}  →  t* = ${fmt(tCrit, 3)}`;
  } else {
    centerFill = 'rgba(29, 91, 155, 0.28)';
    leftTailFill = 'rgba(29, 91, 155, 0.28)';
    rightTailFill = 'rgba(201, 42, 42, 0.18)';
    helperBanner = `Tabla acumulada: ${fmt(conf * 100, 0)} % + ${fmt(halfAlpha * 100, 1)} % = ${fmt((1 - halfAlpha) * 100, 1)} % (${fmt(1 - halfAlpha, 3)})  →  t* = ${fmt(tCrit, 3)}`;
  }

  // Pin opcional con la última muestra verificada (solo si μ ya está desbloqueada)
  let samplePinHTML = '';
  if (state.showSampleOnBell && state.muUnlocked && state.currentSample && state.currentSample.verified) {
    const tObs = state.currentSample.tObs;
    const clampedT = Math.max(-maxT + 0.12, Math.min(maxT - 0.12, tObs));
    const px = xScale(clampedT);
    const isInside = Math.abs(tObs) <= tCrit;
    const pinCol = isInside ? '#16794B' : '#C92A2A';
    samplePinHTML = `
      <line x1="${px}" y1="72" x2="${px}" y2="${baseY}" stroke="${pinCol}" stroke-width="2.6"/>
      <circle cx="${px}" cy="${baseY}" r="6" fill="${pinCol}" stroke="#FFF" stroke-width="2"/>
      <rect x="${px - 58}" y="48" width="116" height="24" rx="12" fill="${pinCol}"/>
      <text x="${px}" y="64" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">
        t = ${fmt(tObs, 2)}
      </text>`;
  }

  // Actualizar textos cortos de las 3 tarjetas inferiores
  document.getElementById('vc-conf-title').textContent = `1 − α = ${Math.round(conf * 100)} %`;
  document.getElementById('vc-alpha-title').textContent =
    `α = ${fmt(alpha * 100, 0)} % → ${fmt(halfAlpha * 100, 1)} % + ${fmt(halfAlpha * 100, 1)} %`;
  document.getElementById('vc-crit-title').textContent = `t* = ± ${fmt(tCrit, 3)}`;
  document.getElementById('vc-crit-desc').textContent =
    `gl = ${df} · cola = ${fmt(halfAlpha, 3)}`;

  svg.innerHTML = `
    <rect x="0" y="0" width="${W}" height="${H}" fill="#FCFBF9"/>

    <!-- Banner superior explicativo -->
    <rect x="35" y="10" width="${W - 70}" height="28" rx="14" fill="#F1ECFD"/>
    <text x="${W / 2}" y="28" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4C2E9B">
      ${helperBanner}
    </text>

    <!-- Áreas bajo la campana -->
    <path d="${areaPath(-maxT, -tCrit, 50)}" fill="${leftTailFill}"/>
    <path d="${areaPath(-tCrit, tCrit, 100)}" fill="${centerFill}"/>
    <path d="${areaPath(tCrit, maxT, 50)}" fill="${rightTailFill}"/>

    <!-- Contorno de la campana t de Student -->
    <path d="${curvePath}" fill="none" stroke="#1E293B" stroke-width="2.6"/>

    <!-- Fronteras críticas -t* y +t* -->
    <line x1="${xCritL}" y1="${yScale(-tCrit)}" x2="${xCritL}" y2="${baseY}" stroke="#5B3FA8" stroke-width="2.4" stroke-dasharray="5,4"/>
    <line x1="${xCritR}" y1="${yScale(tCrit)}" x2="${xCritR}" y2="${baseY}" stroke="#5B3FA8" stroke-width="2.4" stroke-dasharray="5,4"/>
    <line x1="${xZero}" y1="${topY}" x2="${xZero}" y2="${baseY}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="3,4"/>

    <!-- Eje horizontal -->
    <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#475569" stroke-width="1.8"/>

    <!-- Etiquetas centrales y de colas -->
    <text x="${xZero}" y="175" text-anchor="middle" font-size="18" font-weight="700" fill="#16794B">
      ${Math.round(conf * 100)} % central
    </text>
    <text x="${xZero}" y="196" text-anchor="middle" font-size="12.5" font-weight="700" fill="#16794B">
      (1 − α = ${fmt(conf, 2)})
    </text>

    <text x="${Math.max(95, xCritL - 52)}" y="232" text-anchor="middle" font-size="13" font-weight="700" fill="#C92A2A">
      α/2 = ${fmt(halfAlpha * 100, 1)} %
    </text>
    <text x="${Math.max(95, xCritL - 52)}" y="248" text-anchor="middle" font-size="11.5" fill="#C92A2A">
      (${fmt(halfAlpha, 3)})
    </text>

    <text x="${Math.min(W - 95, xCritR + 52)}" y="232" text-anchor="middle" font-size="13" font-weight="700" fill="#C92A2A">
      α/2 = ${fmt(halfAlpha * 100, 1)} %
    </text>
    <text x="${Math.min(W - 95, xCritR + 52)}" y="248" text-anchor="middle" font-size="11.5" fill="#C92A2A">
      (${fmt(halfAlpha, 3)})
    </text>

    <!-- Valores críticos en el eje -->
    <rect x="${xCritL - 44}" y="${baseY + 8}" width="88" height="24" rx="6" fill="#5B3FA8"/>
    <text x="${xCritL}" y="${baseY + 24}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">
      −t* = −${fmt(tCrit, 3)}
    </text>

    <text x="${xZero}" y="${baseY + 23}" text-anchor="middle" font-size="13" font-weight="700" fill="#475569">0</text>

    <rect x="${xCritR - 44}" y="${baseY + 8}" width="88" height="24" rx="6" fill="#5B3FA8"/>
    <text x="${xCritR}" y="${baseY + 24}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">
      +t* = +${fmt(tCrit, 3)}
    </text>

    <text x="${W / 2}" y="318" text-anchor="middle" font-size="12" fill="#64748B">
      t de Student (gl = ${df})
    </text>

    ${samplePinHTML}
  `;
}

/* =========================================================
   SVG 4 (VISTA 3): COMPARADOR DINÁMICO Z vs t DE STUDENT
   ========================================================= */

function renderZTCompareSVG() {
  const svg = document.getElementById('svg-zt-compare');
  const W = 560, H = 275;
  const padL = 40, padR = 40, baseY = 185, topY = 26;
  const plotW = W - padL - padR;
  const plotH = baseY - topY;

  const n = state.ztSampleN;
  const df = n - 1;
  const zCrit = normalInv(0.975); // 1.960
  const tCrit = studentTInv(0.975, df);
  const maxX = 4.2;

  const xScale = (x) => padL + ((x + maxX) / (2 * maxX)) * plotW;
  const yMax = normalPDF(0);
  const yNorm = (x) => baseY - (normalPDF(x) / yMax) * plotH;
  const yStud = (x) => baseY - (studentTPDF(x, df) / yMax) * plotH;

  let pathZ = '', pathT = '';
  const steps = 140;
  for (let i = 0; i <= steps; i++) {
    const x = -maxX + (2 * maxX * i) / steps;
    pathZ += (i === 0 ? 'M ' : ' L ') + `${xScale(x).toFixed(1)} ${yNorm(x).toFixed(1)}`;
    pathT += (i === 0 ? 'M ' : ' L ') + `${xScale(x).toFixed(1)} ${yStud(x).toFixed(1)}`;
  }

  document.getElementById('zt-n-label').textContent = `n = ${n} (gl = ${df})`;
  document.getElementById('cmp-z-val').textContent = `± ${fmt(zCrit, 3)}`;
  const cmpTLabel = document.getElementById('cmp-t-label');
  if (cmpTLabel) {
    cmpTLabel.innerHTML = `Student \\(t^*\\) (gl=${df})`;
    if (window.renderMathInElement) window.renderMathInElement(cmpTLabel, { delimiters: [{ left: '\\(', right: '\\)', display: false }], throwOnError: false });
  }
  document.getElementById('cmp-t-val').textContent = `± ${fmt(tCrit, 3)}`;
  const pctExtra = ((tCrit - zCrit) / zCrit) * 100;
  document.getElementById('cmp-diff-val').textContent = `+ ${fmt(pctExtra, 1)} %`;

  svg.innerHTML = `
    <rect x="0" y="0" width="${W}" height="255" fill="#FCFBF9"/>

    <line x1="65" y1="18" x2="92" y2="18" stroke="#1D5B9B" stroke-width="2.5" stroke-dasharray="6,4"/>
    <text x="98" y="22" font-size="12" font-weight="700" fill="#1D5B9B">Normal Z</text>

    <line x1="255" y1="18" x2="282" y2="18" stroke="#5B3FA8" stroke-width="3"/>
    <text x="288" y="22" font-size="12" font-weight="700" fill="#5B3FA8">t de Student (gl = ${df})</text>

    <path d="${pathZ}" fill="none" stroke="#1D5B9B" stroke-width="2.3" stroke-dasharray="6,4"/>
    <path d="${pathT}" fill="none" stroke="#5B3FA8" stroke-width="3"/>
    <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#64748B" stroke-width="1.6"/>

    <text x="46" y="214" font-size="11.5" font-weight="700" fill="#1D5B9B">Z:</text>
    <line x1="${xScale(-zCrit)}" y1="210" x2="${xScale(zCrit)}" y2="210" stroke="#1D5B9B" stroke-width="5" stroke-linecap="round"/>

    <text x="46" y="240" font-size="11.5" font-weight="700" fill="#5B3FA8">t:</text>
    <line x1="${xScale(-tCrit)}" y1="236" x2="${xScale(tCrit)}" y2="236" stroke="#5B3FA8" stroke-width="5" stroke-linecap="round"/>
  `;
}

/* =========================================================
   SVG 5 (VISTA 4): POBLACIÓN DE 50 000 EMPLEADOS PÚBLICOS
   ========================================================= */

function renderPopulationSVG() {
  const svg = document.getElementById('svg-population');
  const W = 860, H = 310;
  const padL = 60, padR = 45, topY = 35, baseY = 255;
  const plotW = W - padL - padR;
  const plotH = baseY - topY;

  const maxBin = Math.max(...state.popBins, 1);
  const xScale = (v) => padL + (v / 100) * plotW;

  const barsHTML = state.popBins
    .map((count, i) => {
      const x = xScale(i * 4) + 1.5;
      const bw = plotW / 25 - 3;
      const bh = (count / maxBin) * (plotH - 12);
      const y = baseY - bh;
      return `
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}"
              rx="4" fill="#BFD7F5" stroke="#7FA8DC" stroke-width="1">
          <title>Estrés [${i * 4} – ${(i + 1) * 4}): ${fmtInt(count)} empleados</title>
        </rect>`;
    })
    .join('');

  // Curva normal teórica ajustada al histograma
  let curveD = '';
  const peakDensity = 1 / (state.popSD * Math.sqrt(2 * Math.PI));
  const peakCount = POP_SIZE * 4 * peakDensity;
  for (let s = 0; s <= 120; s++) {
    const v = (s / 120) * 100;
    const z = (v - state.popMean) / state.popSD;
    const expectedCount = POP_SIZE * 4 * (Math.exp(-0.5 * z * z) / (state.popSD * Math.sqrt(2 * Math.PI)));
    const y = baseY - (expectedCount / Math.max(maxBin, peakCount)) * (plotH - 12);
    curveD += (s === 0 ? 'M ' : ' L ') + `${xScale(v).toFixed(1)} ${y.toFixed(1)}`;
  }

  let sampleDotsHTML = '';
  if (state.currentSample) {
    sampleDotsHTML = state.currentSample.employees
      .map((e, i) => {
        const cx = xScale(e.stress);
        const cy = baseY - 10 - (i % 4) * 9;
        return `<circle cx="${cx.toFixed(1)}" cy="${cy}" r="4.8" fill="#D97706" stroke="#FFFFFF" stroke-width="1.4"><title>${e.id}: ${fmt(e.stress, 1)}</title></circle>`;
      })
      .join('');
  }

  let muLineHTML = '';
  if (state.muUnlocked) {
    const xMu = xScale(state.popMean);
    muLineHTML = `
      <line x1="${xMu}" y1="26" x2="${xMu}" y2="${baseY}" stroke="#5B3FA8" stroke-width="3" stroke-dasharray="6,4"/>
      <rect x="${xMu - 65}" y="6" width="130" height="22" rx="11" fill="#5B3FA8"/>
      <text x="${xMu}" y="21" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">μ = ${fmt(state.popMean, 2)}</text>`;
  }

  const ticksHTML = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    .map((v) => {
      const tx = xScale(v);
      return `
        <line x1="${tx}" y1="${baseY}" x2="${tx}" y2="${baseY + 6}" stroke="#64748B" stroke-width="1.4"/>
        <text x="${tx}" y="${baseY + 22}" text-anchor="middle" font-size="12" fill="#475569">${v}</text>`;
    })
    .join('');

  svg.innerHTML = `
    <rect x="0" y="0" width="${W}" height="${H}" fill="#FCFBF9"/>
    ${barsHTML}
    <path d="${curveD}" fill="none" stroke="#1D5B9B" stroke-width="2.6"/>
    ${sampleDotsHTML}
    ${muLineHTML}
    <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#475569" stroke-width="1.8"/>
    ${ticksHTML}
    <text x="${W / 2}" y="293" text-anchor="middle" font-size="12" font-weight="700" fill="#64748B">
      Estrés laboral (0 – 100)
    </text>
  `;
}

function updateDecisionSummary() {
  const box = document.getElementById('decision-summary-box');
  if (!box) return;
  if (state.ztChoice === 'z') {
    box.innerHTML = `Con \\(\\sigma\\) conocida \\(\\longrightarrow\\) <strong>Normal \\(Z\\)</strong> (\\(Z^* = 1{,}96\\) al 95 %)`;
  } else {
    box.innerHTML = `Con \\(s\\) muestral (\\(n = ${state.sampleSize}\\)) \\(\\longrightarrow\\) <strong>\\(t\\) de Student</strong> (\\(gl = ${state.sampleSize - 1}\\))`;
  }
  renderAllMath();
}

/* =========================================================
   VISTA 4: TAMAÑO MUESTRAL IDEAL (CURVA Y FÓRMULA KATEX)
   ========================================================= */

function renderSampleSizeView() {
  const eqBox = document.getElementById('size-equation-box');
  const svg = document.getElementById('svg-sample-size');
  const btnApply = document.getElementById('btn-apply-ideal-n');
  if (!eqBox || !svg) return;

  const alpha = state.sizeAlpha;
  const s = Math.max(0.5, state.sizeS || 12.21);
  const E = Math.max(0.2, state.sizeE || 3);

  // Valor estándar de tabla redondeado a 2 decimales para coincidir con el cuaderno (ej. 1,96)
  const zRaw = normalInv(1 - alpha / 2);
  const z = Math.round(zRaw * 100) / 100;
  const rawN = Math.pow((z * s) / E, 2);
  const idealN = Math.max(3, Math.ceil(rawN));
  state.idealN = idealN;

  if (btnApply) {
    btnApply.textContent = `🎯 Simular con n = ${idealN}`;
  }

  const fz = fmt(z, 2).replace(',', '{,}');
  const fs = fmt(s, 2).replace(',', '{,}');
  const fe = fmt(E, E % 1 === 0 ? 0 : 2).replace(',', '{,}');
  const fraw = fmt(rawN, 2).replace(',', '{,}');

  const tex =
    `n \\ge \\left(\\frac{z_{\\alpha/2} \\cdot s}{E}\\right)^2 = ` +
    `\\left(\\frac{${fz} \\cdot ${fs}}{${fe}}\\right)^2 = ${fraw}` +
    `\\quad \\Longrightarrow \\quad \\mathbf{n = ${idealN}}`;
  renderTexInto(eqBox, tex, true);

  // Gráfico dinámico E(n) = z * s / sqrt(n)
  const W = 860, H = 250;
  const padL = 62, padR = 45, topY = 26, baseY = 205;
  const plotW = W - padL - padR;
  const plotH = baseY - topY;

  const minN = 10;
  const maxN = Math.max(140, Math.ceil((idealN * 1.6) / 10) * 10);
  const errAt = (nVal) => (z * s) / Math.sqrt(nVal);
  const maxErr = Math.max(errAt(minN) * 1.08, E * 1.4);

  const xScale = (nVal) => padL + ((nVal - minN) / (maxN - minN)) * plotW;
  const yScale = (eVal) => baseY - (Math.min(maxErr, eVal) / maxErr) * plotH;

  let curveD = '';
  for (let i = 0; i <= 120; i++) {
    const nv = minN + ((maxN - minN) * i) / 120;
    curveD += (i === 0 ? 'M ' : ' L ') + `${xScale(nv).toFixed(1)} ${yScale(errAt(nv)).toFixed(1)}`;
  }

  const yTargetE = yScale(E);
  const xIdeal = xScale(Math.min(maxN, idealN));
  const yIdeal = yScale(errAt(idealN));

  // Punto comparativo n = 25
  const x25 = xScale(25);
  const e25 = errAt(25);
  const y25 = yScale(e25);

  let ticksX = '';
  const stepN = maxN <= 160 ? 20 : 50;
  for (let nv = 20; nv <= maxN; nv += stepN) {
    const tx = xScale(nv);
    ticksX += `
      <line x1="${tx}" y1="${baseY}" x2="${tx}" y2="${baseY + 6}" stroke="#64748B" stroke-width="1.3"/>
      <text x="${tx}" y="${baseY + 21}" text-anchor="middle" font-size="12" fill="#475569">${nv}</text>`;
  }

  svg.innerHTML = `
    <rect x="0" y="0" width="${W}" height="${H}" fill="#FCFBF9"/>

    <!-- Meta de error máximo E -->
    <line x1="${padL}" y1="${yTargetE}" x2="${W - padR}" y2="${yTargetE}" stroke="#16794B" stroke-width="2" stroke-dasharray="6,4"/>
    <text x="${W - padR - 6}" y="${yTargetE - 7}" text-anchor="end" font-size="12" font-weight="700" fill="#16794B">
      Meta E = ± ${fmt(E, E % 1 === 0 ? 0 : 2)}
    </text>

    <!-- Curva E(n) -->
    <path d="${curveD}" fill="none" stroke="#1D5B9B" stroke-width="3"/>

    <!-- Referencia n = 25 -->
    <line x1="${x25}" y1="${y25}" x2="${x25}" y2="${baseY}" stroke="#D97706" stroke-width="1.8" stroke-dasharray="4,3"/>
    <circle cx="${x25}" cy="${y25}" r="5.5" fill="#D97706" stroke="#FFF" stroke-width="2"/>
    <text x="${x25 + 8}" y="${y25 - 8}" font-size="12" font-weight="700" fill="#B45309">
      n = 25 (E = ±${fmt(e25, 2)})
    </text>

    <!-- Punto ideal n -->
    <line x1="${xIdeal}" y1="${yIdeal}" x2="${xIdeal}" y2="${baseY}" stroke="#5B3FA8" stroke-width="2.4" stroke-dasharray="5,3"/>
    <circle cx="${xIdeal}" cy="${yIdeal}" r="7" fill="#5B3FA8" stroke="#FFF" stroke-width="2.2"/>
    <rect x="${xIdeal - 54}" y="${Math.max(8, yIdeal - 34)}" width="108" height="24" rx="12" fill="#5B3FA8"/>
    <text x="${xIdeal}" y="${Math.max(24, yIdeal - 18)}" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">
      Ideal: n = ${idealN}
    </text>

    <!-- Ejes -->
    <line x1="${padL}" y1="${topY}" x2="${padL}" y2="${baseY}" stroke="#64748B" stroke-width="1.6"/>
    <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#64748B" stroke-width="1.6"/>
    ${ticksX}
    <text x="${W / 2}" y="242" text-anchor="middle" font-size="12" font-weight="700" fill="#64748B">
      Tamaño de muestra (n)
    </text>
    <text x="18" y="${(topY + baseY) / 2}" transform="rotate(-90 18 ${(topY + baseY) / 2})" text-anchor="middle" font-size="12" font-weight="700" fill="#64748B">
      Margen de error (E)
    </text>
  `;
}

/* =========================================================
   EVENTOS E INTERACTIVIDAD
   ========================================================= */

function initEvents() {
  // Navegación por pestañas
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = btn.getAttribute('data-tab');
      document.querySelectorAll('.tab-btn').forEach((b) => {
        b.classList.toggle('active', b === btn);
        b.setAttribute('aria-selected', b === btn ? 'true' : 'false');
      });
      document.querySelectorAll('.view').forEach((v) => {
        v.classList.toggle('active', v.id === `view-${tab}`);
      });
    });
  });

  // Paso 1: Extraer muestra aleatoria (sin exponer aún el resultado contra μ en el gráfico)
  document.getElementById('btn-draw').addEventListener('click', () => {
    state.selectedExpId = null;
    state.currentSample = drawRandomSample();
    updateAllViews();
  });

  // Paso 2: Verificar si la media poblacional cae en el intervalo construido
  document.getElementById('btn-verify').addEventListener('click', () => {
    if (state.currentSample && !state.currentSample.verified) {
      verifySampleObj(state.currentSample);
      updateAllViews();
      scrollHistoryToBottom();
    }
  });

  // +1 Clic directo (extrae muestra de n=25 y verifica en un solo clic)
  document.getElementById('btn-quick-one').addEventListener('click', () => {
    const sample = drawRandomSample();
    state.currentSample = sample;
    verifySampleObj(sample);
    updateAllViews();
    scrollHistoryToBottom();
  });

  // +5 muestras seguidas
  document.getElementById('btn-quick-five').addEventListener('click', () => {
    for (let i = 0; i < 5; i++) {
      const sample = drawRandomSample();
      state.currentSample = sample;
      verifySampleObj(sample);
    }
    updateAllViews();
    scrollHistoryToBottom();
  });

  // Nueva población secreta (oculta μ de nuevo y reinicia contador)
  document.getElementById('btn-new-pop').addEventListener('click', () => {
    generatePopulation(false);
    updateAllViews();
  });

  // Limpiar solo el historial manteniendo la misma población
  document.getElementById('btn-clear-history').addEventListener('click', () => {
    state.experiments = [];
    state.selectedExpId = null;
    state.currentSample = null;
    updateAllViews();
  });

  // Selector de nivel de confianza en Vista 1
  document.querySelectorAll('#conf-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#conf-pills .pill-btn').forEach((b) => b.classList.toggle('active', b === btn));
      const newConf = Number(btn.getAttribute('data-conf'));
      state.bellConf = newConf;
      document.querySelectorAll('#bell-conf-pills .pill-btn').forEach((b) => {
        b.classList.toggle('active', Number(b.getAttribute('data-bconf')) === newConf);
      });
      recalculateForConfidence(newConf);
      updateAllViews();
    });
  });

  // Selector e input numérico de tamaño de muestra n
  const inputN = document.getElementById('input-n');
  function applySampleSize(newN) {
    const clamped = Math.max(3, Math.min(500, Math.round(newN || 25)));
    state.sampleSize = clamped;
    inputN.value = String(clamped);
    document.querySelectorAll('#n-quick-pills .pill-btn').forEach((b) => {
      b.classList.toggle('active', Number(b.getAttribute('data-npill')) === clamped);
    });
    updateAllViews();
    updateDecisionSummary();
  }

  inputN.addEventListener('change', (e) => applySampleSize(Number(e.target.value)));

  document.querySelectorAll('#n-quick-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => applySampleSize(Number(btn.getAttribute('data-npill'))));
  });

  // Controles de Vista 4 (Tamaño muestral ideal)
  document.querySelectorAll('#size-alpha-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#size-alpha-pills .pill-btn').forEach((b) => b.classList.toggle('active', b === btn));
      state.sizeAlpha = Number(btn.getAttribute('data-salpha'));
      renderSampleSizeView();
    });
  });

  document.getElementById('in-size-s').addEventListener('input', (e) => {
    state.sizeS = parseFloat(e.target.value) || 12.21;
    renderSampleSizeView();
  });

  document.getElementById('in-size-e').addEventListener('input', (e) => {
    state.sizeE = parseFloat(e.target.value) || 3;
    renderSampleSizeView();
  });

  document.getElementById('btn-use-sample-s').addEventListener('click', () => {
    if (state.currentSample) {
      const sRounded = Math.round(state.currentSample.sd * 100) / 100;
      state.sizeS = sRounded;
      document.getElementById('in-size-s').value = String(sRounded);
      renderSampleSizeView();
    }
  });

  document.getElementById('btn-apply-ideal-n').addEventListener('click', () => {
    const ideal = state.idealN || 64;
    // Actualizar también la píldora rápida de ideal en la barra principal
    const idealPill = document.querySelector('#n-quick-pills .pill-btn:last-child');
    if (idealPill) {
      idealPill.setAttribute('data-npill', String(ideal));
      idealPill.textContent = `${ideal} (ideal)`;
    }
    applySampleSize(ideal);
    // Ir a la pestaña 1 y extraer una muestra con el tamaño ideal
    const simTab = document.querySelector('.tab-btn[data-tab="sim"]');
    if (simTab) simTab.click();
    state.selectedExpId = null;
    state.currentSample = drawRandomSample();
    updateAllViews();
  });

  // Alternar zoom vs escala 0-100
  document.getElementById('btn-scale-mode').addEventListener('click', (e) => {
    state.zoomMode = !state.zoomMode;
    e.currentTarget.textContent = state.zoomMode ? '🔍 Zoom' : '📏 0–100';
    renderCurrentIntervalSVG();
  });

  // Controles Vista 2 (Campana)
  document.querySelectorAll('#bell-conf-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#bell-conf-pills .pill-btn').forEach((b) => b.classList.toggle('active', b === btn));
      state.bellConf = Number(btn.getAttribute('data-bconf'));
      renderBellSVG();
    });
  });

  document.querySelectorAll('#bell-focus-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#bell-focus-pills .pill-btn').forEach((b) => b.classList.toggle('active', b === btn));
      state.bellFocus = btn.getAttribute('data-bfocus');
      renderBellSVG();
    });
  });

  document.getElementById('chk-show-sample-t').addEventListener('change', (e) => {
    state.showSampleOnBell = e.target.checked;
    renderBellSVG();
  });

  // Controles Vista 3 (Z vs t)
  document.querySelectorAll('.branch-card').forEach((card) => {
    card.addEventListener('click', () => {
      document.querySelectorAll('.branch-card').forEach((c) => c.classList.toggle('active', c === card));
      state.ztChoice = card.getAttribute('data-choice');
      updateDecisionSummary();
    });
  });

  const sliderN = document.getElementById('slider-df-n');
  sliderN.addEventListener('input', () => {
    state.ztSampleN = Number(sliderN.value);
    document.querySelectorAll('.chip-n').forEach((c) => {
      c.classList.toggle('active', Number(c.getAttribute('data-qn')) === state.ztSampleN);
    });
    renderZTCompareSVG();
  });

  document.querySelectorAll('.chip-n').forEach((chip) => {
    chip.addEventListener('click', () => {
      const qn = Number(chip.getAttribute('data-qn'));
      state.ztSampleN = qn;
      sliderN.value = String(qn);
      document.querySelectorAll('.chip-n').forEach((c) => c.classList.toggle('active', c === chip));
      renderZTCompareSVG();
    });
  });
}

function scrollHistoryToBottom() {
  const container = document.getElementById('history-container');
  if (container) {
    container.scrollTop = container.scrollHeight;
  }
}

document.addEventListener('DOMContentLoaded', () => {
  generatePopulation(true);
  initEvents();
  updateAllViews();
  updateDecisionSummary();
  renderAllMath();
});
