"""
Diagnostic script: inspect why ENFA + Amoxicillin + Urine predicts 82% S
instead of the population-level 99.7% S.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config, load_and_prepare
from backend.feature_engineering import build_feature_row

cfg = load_config()

# ---- 1. Load model ----
model_path = Path(cfg["data"]["models_dir"]) / "Urine__Amoxicillin.pkl"
print(f"\n{'='*70}")
print(f"Model: {model_path}")
with open(model_path, "rb") as f:
    bundle = pickle.load(f)

print(f"  n_train={bundle.get('n_train')}  n_pos(R)={bundle.get('n_pos')}  n_neg(S)={bundle.get('n_neg')}")
print(f"  val_auc={bundle.get('val_auc'):.4f}  threshold={bundle.get('threshold'):.4f}")
print(f"  feature_names: {bundle.get('feature_names')}")

print(f"  Bundle keys: {list(bundle.keys())}")
te  = bundle.get("target_encoder")
we  = bundle.get("ward_encoder")
wre = bundle.get("ward_resist_enc") or bundle.get("ward_resist_encoder") or bundle.get("ward_resist_rate_encoder")
he  = bundle.get("hospital_encoder") or bundle.get("hospital_freq_encoder")
feature_names = bundle["feature_names"]
raw_model = bundle["model"]
print(f"  te={type(te).__name__ if te else None}  we={type(we).__name__ if we else None}  wre={type(wre).__name__ if wre else None}  he={type(he).__name__ if he else None}")

# ---- 2. Inspect encoders (correct attribute names) ----
print(f"\n{'='*70}")
print("OrganismTargetEncoder")
print(f"  freq_threshold={te.freq_threshold}  smoothing={te.smoothing}")
print(f"  _global_rate={te._global_rate:.4f}")
print(f"  _rate_map size={len(te._rate_map)}  _freq_map size={len(te._freq_map)}")
print(f"  ENFA in _rate_map? {'ENFA' in te._rate_map}")
print(f"  ENFA in _freq_map? {'ENFA' in te._freq_map}  freq={te._freq_map.get('ENFA','-')}")
if 'ENFA' in te._rate_map:
    print(f"  ENFA _rate_map[ENFA]={te._rate_map['ENFA']:.6f}")
print(f"  All organisms in _rate_map (sorted by R rate):")
for k, v in sorted(te._rate_map.items(), key=lambda x: x[1]):
    n = te._freq_map.get(k, "-")
    print(f"    {k:30s} R-rate={v:.4f}  n_train={n}")

# Direct ENFA encode
te.fallback_keys_used = set()
te.other_bucketed_keys_used = set()
enfa_enc = te.transform(pd.Series(["ENFA"])).values[0]
print(f"  ENFA -> {enfa_enc:.6f}")
print(f"    fallback_keys_used: {te.fallback_keys_used}")
print(f"    other_bucketed_keys_used: {te.other_bucketed_keys_used}")

print(f"\n{'='*70}")
print("WardFrequencyEncoder")
print(f"  _default={we._default:.6f}  _freq_map size={len(we._freq_map)}")
print(f"  GPR in _freq_map? {'GPR' in we._freq_map}  freq={we._freq_map.get('GPR','-')}")
print(f"  All wards (sorted by freq desc, top 30):")
for k, v in sorted(we._freq_map.items(), key=lambda x: -x[1])[:30]:
    print(f"    {k:25s} {v:.6f}")
print(f"  GPR/empty/None encode: {we.transform(pd.Series(['GPR', '', None])).values}")

print(f"\n{'='*70}")
print("WardResistanceRateEncoder")
if wre is None:
    print("  (encoder is None — bundle key missing)")
else:
    print(f"  _global_rate={wre._global_rate:.4f}  _rate_map size={len(wre._rate_map)}")
    print(f"  GPR in _rate_map? {'GPR' in wre._rate_map}  Gpr? {'Gpr' in wre._rate_map}")
    if 'GPR' in wre._rate_map:
        print(f"  GPR _rate_map[GPR]={wre._rate_map['GPR']:.4f}")
    if 'Gpr' in wre._rate_map:
        print(f"  Gpr _rate_map[Gpr]={wre._rate_map['Gpr']:.4f}")
    print(f"  All wards (sorted by R rate desc, top 20):")
    for k, v in sorted(wre._rate_map.items(), key=lambda x: -x[1])[:20]:
        print(f"    {k:25s} R-rate={v:.4f}")
    print(f"  GPR/Gpr/empty/None encode: {wre.transform(pd.Series(['GPR', 'Gpr', '', None])).values}")

print(f"\n{'='*70}")
print("HospitalFrequencyEncoder")
if he is not None:
    print(f"  _freq_map size={len(he._freq_map)}")
    print(f"  PRIVAT in _freq_map? {'PRIVAT' in he._freq_map}  freq={he._freq_map.get('PRIVAT','-')}")
    print(f"  All hospitals (sorted by freq desc, top 30):")
    for k, v in sorted(he._freq_map.items(), key=lambda x: -x[1])[:30]:
        print(f"    {k:25s} {v:.6f}")
    print(f"  PRIVAT/empty/None encode: {he.transform(pd.Series(['PRIVAT', '', None])).values}")

# ---- 3. Load data, find sample, compute feature row ----
print(f"\n{'='*70}")
df_long = load_and_prepare(cfg)
print(f"df_long rows: {len(df_long)}  cols: {list(df_long.columns)}")

sample_rows = df_long[df_long["samp_seq"] == "M863322"]
print(f"M863322 rows: {len(sample_rows)}")
if len(sample_rows) == 0:
    print("Sample not found, exiting")
    sys.exit(0)

row0 = sample_rows.iloc[0]
patient_id = row0["patient_id"]
print(f"  patient_id={patient_id}  episode_date={row0['episode_date']}")
print(f"  organism={row0['organism']}  hospital={row0['hospital']}  ward={row0['ward']}")
print(f"  age={row0['age']}  sex={row0['sex']}")

patient_episodes = df_long[df_long["patient_id"] == patient_id]
print(f"  Total rows for patient: {len(patient_episodes)}")
print(f"  Unique episodes: {patient_episodes['episode_id'].unique().tolist()}")
print(f"  Unique dates: {sorted(patient_episodes['episode_date'].unique())}")

# ---- 4. Build raw feature row (compute_patient_features path) ----
sex_binary = 1.0 if str(row0["sex"]).upper() in ("M", "MALE") else (0.0 if str(row0["sex"]).upper() in ("F", "FEMALE") else np.nan)

feat_actual = build_feature_row(
    organism=row0["organism"],
    sample_type="Urine",
    antibiotic_lower="amoxicillin",
    episode_date=row0["episode_date"],
    cfg=cfg,
    df_long=df_long,
    patient_id=patient_id,
    hospital_id=row0["hospital"],
    ward=row0["ward"],
    age=row0["age"] if not pd.isna(row0["age"]) else None,
    sex_binary=sex_binary,
)
print(f"\n{'='*70}")
print("Feature row (actual ward/hospital):")
for k, v in feat_actual.items():
    print(f"  {k:35s} = {v}")

feat_all = build_feature_row(
    organism=row0["organism"],
    sample_type="Urine",
    antibiotic_lower="amoxicillin",
    episode_date=row0["episode_date"],
    cfg=cfg,
    df_long=df_long,
    patient_id=patient_id,
    hospital_id=None,
    ward=None,
    age=row0["age"] if not pd.isna(row0["age"]) else None,
    sex_binary=sex_binary,
)
print(f"\nFeature row (All hospitals/wards = None):")
for k, v in feat_all.items():
    print(f"  {k:35s} = {v}")


# ---- 5. Apply encoders to produce X for model ----
def encode_to_X(feat_series):
    f = dict(feat_series)
    org = f.get("organism", "")
    ward = f.get("ward", None)
    hosp = f.get("hospital", "UNKNOWN")
    te.fallback_keys_used = set()
    te.other_bucketed_keys_used = set()
    org_enc = te.transform(pd.Series([org])).values[0]
    print(f"  organism '{org}' -> organism_encoded={org_enc:.6f}  "
          f"fallback={te.fallback_keys_used} other_bucketed={te.other_bucketed_keys_used}")
    ward_freq = we.transform(pd.Series([ward])).values[0] if we is not None else 0.0
    ward_resist = wre.transform(pd.Series([ward])).values[0] if wre is not None else 0.5
    print(f"  ward '{ward}' -> ward_freq_encoded={ward_freq:.6f}  ward_resist_encoded={ward_resist:.6f}")
    hosp_enc = he.transform(pd.Series([hosp])).values[0] if he is not None else 0.0
    print(f"  hospital '{hosp}' -> hospital_encoded={hosp_enc:.6f}")
    f["organism_encoded"]    = org_enc
    f["ward_freq_encoded"]   = ward_freq
    f["ward_resist_encoded"] = ward_resist
    f["hospital_encoded"]    = hosp_enc
    if "prior_discordant_flag_1y" not in f:
        f["prior_discordant_flag_1y"] = 0
    return pd.DataFrame([f])[feature_names]


def predict_and_explain(X, label):
    print(f"\n{'='*70}")
    print(f"Prediction ({label})")
    print(f"  X = {X.iloc[0].to_dict()}")
    raw_p = raw_model.predict_proba(X)[0]
    print(f"  Raw model:  P(S)={raw_p[0]:.4f}  P(R)={raw_p[1]:.4f}")
    cal = bundle.get("calibrated_model")
    if cal is not None:
        cp = cal.predict_proba(X)[0]
        print(f"  Calibrated: P(S)={cp[0]:.4f}  P(R)={cp[1]:.4f}")

    explainer = shap.TreeExplainer(raw_model)
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list):
        sv = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
    else:
        sv = shap_vals
    sv_flat = sv[0] if sv.ndim > 1 else sv
    print(f"  SHAP base value (logit space, class=R): {explainer.expected_value}")
    print(f"  SHAP breakdown (sorted by |impact|, R direction):")
    pairs = list(zip(feature_names, sv_flat, X.iloc[0].values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    for fname, sval, fval in pairs:
        arrow = "UP-R" if sval > 0 else "DN-R"
        print(f"    {fname:30s}  value={float(fval):>12.4f}  SHAP={float(sval):+.4f}  {arrow}")
    print(f"  Sum of SHAP values: {float(sv_flat.sum()):+.4f}")


print(f"\n{'='*70}")
print("ENCODE -- actual ward/hospital")
X_actual = encode_to_X(feat_actual)
predict_and_explain(X_actual, "actual (ward=GPR, hosp=PRIVAT)")

print(f"\n{'='*70}")
print("ENCODE -- All hospitals/wards (None)")
X_all = encode_to_X(feat_all)
predict_and_explain(X_all, "All (ward=None, hosp=None)")

# ---- 6. Population stats ----
print(f"\n{'='*70}")
print("Population stats: ENFA + Amoxicillin + Urine (released)")
m = (
    (df_long["organism_code"] == "ENFA") &
    (df_long["antibiotic"].str.lower() == "amoxicillin") &
    (df_long["sample_type"] == "Urine") &
    (df_long["released"])
)
sub = df_long[m]
print(f"  Total: {len(sub)}  S: {(sub['result_clean']=='S').sum()}  R: {(sub['result_clean']=='R').sum()}  I: {(sub['result_clean']=='I').sum()}")
if len(sub) > 0:
    print(f"  %S = {(sub['result_clean']=='S').sum()/len(sub)*100:.2f}%")

cutoff_val = pd.Timestamp(cfg["split"]["cutoff_val"])
sub_train = sub[sub["episode_date"] < cutoff_val]
print(f"  Training subset (before {cutoff_val.date()}): {len(sub_train)}")
if len(sub_train) > 0:
    print(f"    %S = {(sub_train['result_clean']=='S').sum()/len(sub_train)*100:.2f}%")
    print(f"    %R = {(sub_train['result_clean']=='R').sum()/len(sub_train)*100:.2f}%")
