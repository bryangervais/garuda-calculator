from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import math

app = FastAPI(title="NBC GARUDA Calculator")

# Serve frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def root():
    return FileResponse("static/index.html")

class InputPayload(BaseModel):
    age: Optional[float] = Field(None, ge=0, le=120)
    gcs: Optional[int] = Field(None, ge=3, le=15)
    dome: Optional[float] = Field(None, ge=0, le=50)
    neck: Optional[float] = Field(None, ge=0, le=20)

    htn: Optional[int] = None
    cvd: Optional[int] = None
    smoke: Optional[int] = None
    famHist: Optional[int] = None
    wfns: Optional[int] = None
    hemiparesis: Optional[int] = None
    ruptured: Optional[int] = None
    dm: Optional[int] = None
    location: Optional[str] = None     # acha, acom, basilar, ica, mca, pcoa, other
    daughter: Optional[int] = None
    ptosis: Optional[int] = None
    seizure: Optional[int] = None
    multiple: Optional[int] = None
    iom: Optional[int] = None

def _val(x):
    if x is None:
        return 0.0, True
    try:
        return float(x), False
    except:
        return 0.0, True

def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    else:
        ez = math.exp(z)
        return ez / (1.0 + ez)

def _loc_coef(loc: Optional[str]):
    m = {"acha": 1.272, "acom": -0.608, "basilar": 0.383, "ica": -0.019, "mca": -1.061, "pcoa": -0.411}
    if not loc or loc not in m:
        return 0.0, True
    return m[loc], False

def _round_pct(p: float) -> float:
    return round(p * 100.0, 1)

# CONSTANTS: model cutoffs (logit), performance
CUTOFFS = {
    "mortality_coil":   -2.4120,
    "mortality_clip":   -1.876,
    "good_gose_coil":   -0.334,
    "good_gose_clip":   -0.19,
    "gcs_recovery_coil": 1.646,
    "gcs_recovery_clip": 0.37,
}
PERF = {
    "mortality_coil":   {"auc": 0.826, "sens": 0.96,  "spec": 0.608},
    "mortality_clip":   {"auc": 0.818, "sens": 0.846, "spec": 0.699},
    "good_gose_coil":   {"auc": 0.707, "sens": 0.83,  "spec": 0.50},
    "good_gose_clip":   {"auc": 0.793, "sens": 0.675, "spec": 0.773},
    "gcs_recovery_coil":{"auc": 0.768, "sens": 0.497, "spec": 0.915},
    "gcs_recovery_clip":{"auc": 0.765, "sens": 0.761, "spec": 0.635},
}

def compute_outcomes(p: InputPayload) -> Dict[str, Any]:
    # Base numeric
    age, m_age = _val(p.age)
    gcs, m_gcs = _val(p.gcs)
    dome, m_dome = _val(p.dome)
    neck, m_neck = _val(p.neck)

    # Categorical 0/1
    htn, _ = _val(p.htn); cvd, _ = _val(p.cvd); smoke, _ = _val(p.smoke); fam, _ = _val(p.famHist)
    wfns, _ = _val(p.wfns); hemi, _ = _val(p.hemiparesis); rupt, _ = _val(p.ruptured)
    dm, _ = _val(p.dm); daughter, _ = _val(p.daughter); ptosis, _ = _val(p.ptosis)
    seizure, _ = _val(p.seizure); multiple, _ = _val(p.multiple); iom, _ = _val(p.iom)

    # Derived
    gcs_lt15 = 1.0 if (not m_gcs and gcs <= 14) else 0.0
    dn_ratio = (dome / neck) if (not m_dome and not m_neck and neck > 0) else 0.0
    neck_gt4 = 1.0 if (not m_neck and neck > 4) else 0.0
    loc_coef, _ = _loc_coef(p.location)

    # Logits
    z1 = -5.073 + 0.022*age + 1.008*htn + 0.525*wfns + 0.061*dome
    z2 = -1.198 + (-0.019)*age + 1.678*cvd + (-1.878)*smoke + 2.157*fam + 1.653*gcs_lt15 + (-1.119)*iom + 0.059*dome + (-0.233)*dn_ratio
    z3 =  2.19  + (-0.013)*age + (-0.626)*hemi + (-0.493)*wfns + (-0.703)*rupt
    z4 =  2.781 + (-0.043)*age + 1.439*dm + (-1.363)*gcs_lt15 + loc_coef + (-0.856)*daughter
    z5 =  3.198 + (-0.033)*age + (-1.143)*dm + (-0.94)*ptosis + (-0.977)*seizure + 0.621*multiple + (-0.029)*dome + (-0.232)*dn_ratio
    z6 =  3.334 + (-0.033)*age + (-1.0)*cvd + (-0.517)*gcs_lt15 + 0.843*iom + (-1.542)*rupt + (-0.179)*dome + 0.646*neck_gt4

    # Probabilities
    p1, p2, p3, p4, p5, p6 = map(_sigmoid, [z1, z2, z3, z4, z5, z6])

    # Helper to package an outcome with cutoff + label + perf
    def pack(key, prob, logit, good_text, bad_text, high_is_good=True):
        cutoff = CUTOFFS[key]
        if high_is_good:
            is_high = logit >= cutoff
            label = good_text if is_high else bad_text
            color = "green" if is_high else "red"
        else:
            # mortality outcomes: higher logit => higher risk
            is_high = logit >= cutoff
            label = good_text if is_high else bad_text  # we pass texts accordingly
            color = "red" if is_high else "green"
        perf = PERF[key]
        return {
            "percent": _round_pct(prob),
            "logit": round(logit, 3),
            "cutoff": cutoff,
            "label": label,
            "color": color,
            "auc": perf["auc"],
            "sensitivity": round(perf["sens"]*100, 1),
            "specificity": round(perf["spec"]*100, 1),
        }

    outcomes = {
        # mortality: high logit = high risk (red)
        "mortality_coil": pack("mortality_coil", p1, z1,
                               "High Risk of Mortality", "Low Risk of Mortality",
                               high_is_good=False),
        "mortality_clip": pack("mortality_clip", p2, z2,
                               "High Risk of Mortality", "Low Risk of Mortality",
                               high_is_good=False),
        # good outcomes: high logit = high chance (green)
        "good_gose_coil": pack("good_gose_coil", p3, z3,
                               "High Chance of Good GOSE", "Low Chance of Good GOSE",
                               high_is_good=True),
        "good_gose_clip": pack("good_gose_clip", p4, z4,
                               "High Chance of Good GOSE", "Low Chance of Good GOSE",
                               high_is_good=True),
        "gcs_recovery_coil": pack("gcs_recovery_coil", p5, z5,
                                  "High Chance of GCS Recovery to Baseline", "Low Chance of GCS Recovery to Baseline",
                                  high_is_good=True),
        "gcs_recovery_clip": pack("gcs_recovery_clip", p6, z6,
                                  "High Chance of GCS Recovery to Baseline", "Low Chance of GCS Recovery to Baseline",
                                  high_is_good=True),
    }

    return {
        "outcomes": outcomes,
        "derived": {
            "gcs_lt15": int(gcs_lt15) if not m_gcs else None,
            "dn_ratio": round(dn_ratio, 2) if (not (m_dome or m_neck) and neck>0) else None,
            "neck_gt4": int(neck_gt4) if not m_neck else None,
        },
    }

@app.post("/api/predict")
async def predict(inp: InputPayload):
    return compute_outcomes(inp)
