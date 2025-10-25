// ---------- DOM ----------
const form = document.getElementById("calc-form");
const resultsEl = document.getElementById("results");
const gcsLT15El = document.getElementById("gcs_lt15");
const dnRatioEl = document.getElementById("dn_ratio");
const neckGT4El = document.getElementById("neck_gt4");
const resetBtn = document.getElementById("reset");

// ---------- Helpers ----------
function valOrNull(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  const v = el.value.trim();
  if (v === "") return null;
  if (["age", "gcs", "dome", "neck"].includes(id)) return Number(v);
  if (["htn","cvd","smoke","famHist","wfns","hemiparesis","ruptured","dm","daughter","ptosis","seizure","multiple","iom"].includes(id)) {
    return Number(v);
  }
  if (id === "location") return v;
  return v;
}

function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  } else {
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }
}
const round1 = (x) => Math.round(x * 10) / 10;

// Model cutoffs (logit) & performance
const CUTOFFS = {
  mortality_coil:   -2.4120,
  mortality_clip:   -1.876,
  good_gose_coil:   -0.334,
  good_gose_clip:   -0.19,
  gcs_recovery_coil: 1.646,
  gcs_recovery_clip: 0.37,
};
const PERF = {
  mortality_coil:    { auc: 0.826, sens: 0.96,  spec: 0.608 },
  mortality_clip:    { auc: 0.818, sens: 0.846, spec: 0.699 },
  good_gose_coil:    { auc: 0.707, sens: 0.83,  spec: 0.50  },
  good_gose_clip:    { auc: 0.793, sens: 0.675, spec: 0.773 },
  gcs_recovery_coil: { auc: 0.768, sens: 0.497, spec: 0.915 },
  gcs_recovery_clip: { auc: 0.765, sens: 0.761, spec: 0.635 },
};

// Location coefficient for outcome 4
function locCoef(loc) {
  const m = { acha: 1.272, acom: -0.608, basilar: 0.383, ica: -0.019, mca: -1.061, pcoa: -0.411 };
  return m[loc] ?? 0;
}

// ---------- Core compute entirely in JS ----------
function compute() {
  const age = valOrNull("age");
  const gcs = valOrNull("gcs");
  const dome = valOrNull("dome");
  const neck = valOrNull("neck");

  const htn = valOrNull("htn") ?? 0;
  const cvd = valOrNull("cvd") ?? 0;
  const smoke = valOrNull("smoke") ?? 0;
  const fam = valOrNull("famHist") ?? 0;
  const wfns = valOrNull("wfns") ?? 0;
  const hemi = valOrNull("hemiparesis") ?? 0;
  const rupt = valOrNull("ruptured") ?? 0;
  const dm = valOrNull("dm") ?? 0;
  const daughter = valOrNull("daughter") ?? 0;
  const ptosis = valOrNull("ptosis") ?? 0;
  const seizure = valOrNull("seizure") ?? 0;
  const multiple = valOrNull("multiple") ?? 0;
  const iom = valOrNull("iom") ?? 0;
  const loc = valOrNull("location");

  // Derived
  const gcs_lt15 = (gcs != null && gcs <= 14) ? 1 : 0;
  const dn_ratio = (dome != null && neck != null && neck > 0) ? (dome / neck) : 0;
  const neck_gt4 = (neck != null && neck > 4) ? 1 : 0;

  // Show derived in UI
  gcsLT15El.textContent = (gcs == null) ? "—" : (gcs_lt15 ? "Yes" : "No");
  dnRatioEl.textContent = (dome != null && neck != null && neck > 0) ? (Math.round(dn_ratio * 100) / 100) : "—";
  neckGT4El.textContent = (neck == null) ? "—" : (neck_gt4 ? "Yes" : "No");

  // Logits (same formulas)
  const z1 = -5.073 + 0.022* (age ?? 0) + 1.008*htn + 0.525*wfns + 0.061*(dome ?? 0);
  const z2 = -1.198 + (-0.019)*(age ?? 0) + 1.678*cvd + (-1.878)*smoke + 2.157*fam + 1.653*gcs_lt15 + (-1.119)*iom + 0.059*(dome ?? 0) + (-0.233)*dn_ratio;
  const z3 =  2.19  + (-0.013)*(age ?? 0) + (-0.626)*hemi + (-0.493)*wfns + (-0.703)*rupt;
  const z4 =  2.781 + (-0.043)*(age ?? 0) + 1.439*dm + (-1.363)*gcs_lt15 + locCoef(loc) + (-0.856)*daughter;
  const z5 =  3.198 + (-0.033)*(age ?? 0) + (-1.143)*dm + (-0.94)*ptosis + (-0.977)*seizure + 0.621*multiple + (-0.029)*(dome ?? 0) + (-0.232)*dn_ratio;
  const z6 =  3.334 + (-0.033)*(age ?? 0) + (-1.0)*cvd + (-0.517)*gcs_lt15 + 0.843*iom + (-1.542)*rupt + (-0.179)*(dome ?? 0) + 0.646*neck_gt4;

  const p1 = sigmoid(z1), p2 = sigmoid(z2), p3 = sigmoid(z3), p4 = sigmoid(z4), p5 = sigmoid(z5), p6 = sigmoid(z6);

  // Packaging with cutoffs & labels
  function outcome(key, prob, logit, goodText, badText, highIsGood) {
    const cutoff = CUTOFFS[key];
    const isHigh = logit >= cutoff;
    const label = isHigh ? goodText : badText;
    let color;
    if (highIsGood) {
      color = isHigh ? "green" : "red";
    } else {
      // mortality: "goodText" actually says "High Risk", which should be red
      color = isHigh ? "red" : "green";
    }
    const perf = PERF[key];
    return {
      percent: round1(prob * 100),
      logit: Math.round(logit * 1000) / 1000,
      cutoff,
      label,
      color,
      auc: perf.auc,
      sensitivity: round1(perf.sens * 100),
      specificity: round1(perf.spec * 100),
    };
  }

  return {
    mortality_coil:    outcome("mortality_coil",    p1, z1, "High Risk of Mortality", "Low Risk of Mortality", false),
    mortality_clip:    outcome("mortality_clip",    p2, z2, "High Risk of Mortality", "Low Risk of Mortality", false),
    good_gose_coil:    outcome("good_gose_coil",    p3, z3, "High Chance of Good GOSE", "Low Chance of Good GOSE", true),
    good_gose_clip:    outcome("good_gose_clip",    p4, z4, "High Chance of Good GOSE", "Low Chance of Good GOSE", true),
    gcs_recovery_coil: outcome("gcs_recovery_coil", p5, z5, "High Chance of GCS Recovery to Baseline", "Low Chance of GCS Recovery to Baseline", true),
    gcs_recovery_clip: outcome("gcs_recovery_clip", p6, z6, "High Chance of GCS Recovery to Baseline", "Low Chance of GCS Recovery to Baseline", true),
  };
}

// ---------- UI rendering ----------
function chip(label) { return `<span class="badge">${label}</span>`; }
function flag(label, color) { return `<span class="flag ${color}">${label}</span>`; }

function resultCard(title, obj) {
  return `
    <div class="card result">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
        <h3>${title}</h3>
        <div class="badges">${chip(`AUC ${obj.auc}`)}</div>
      </div>

      ${flag(obj.label, obj.color)}

      <div class="percent">${obj.percent}%</div>
      <div>logit: ${obj.logit} (cutoff ${obj.cutoff})</div>
      <div class="muted">Sensitivity ${obj.sensitivity}% • Specificity ${obj.specificity}%</div>
    </div>
  `;
}

function renderResults(o) {
  const html = [
    resultCard("Mortality if COIL", o.mortality_coil),
    resultCard("Mortality if CLIP", o.mortality_clip),
    resultCard("Good GOSE (5–8) if COIL", o.good_gose_coil),
    resultCard("Good GOSE (5–8) if CLIP", o.good_gose_clip),
    resultCard("GCS baseline if COIL", o.gcs_recovery_coil),
    resultCard("GCS baseline if CLIP", o.gcs_recovery_clip),
  ].join("");
  resultsEl.innerHTML = html;
}

// ---------- Events ----------
form.addEventListener("submit", (e) => {
  e.preventDefault();
  const outputs = compute();
  renderResults(outputs);
});
resetBtn.addEventListener("click", () => {
  form.reset();
  resultsEl.innerHTML = "";
  gcsLT15El.textContent = "—";
  dnRatioEl.textContent = "—";
  neckGT4El.textContent = "—";
});

// Initial derived state
gcsLT15El.textContent = "—";
dnRatioEl.textContent = "—";
neckGT4El.textContent = "—";
