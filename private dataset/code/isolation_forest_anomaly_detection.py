"""Train on public GeoLife only; compare on the private synthetic experiment.

Run from the project root: python cybersecurity/isolation_forest_anomaly_detection.py
Requires pandas, NumPy, scikit-learn and joblib.
"""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)

SEED = 42
FEATURES = ["speed_kmh", "distance_m", "time_delta_sec"]
CALIBRATION_ALERT_RATE = 0.01
TRAIN_MAX = 100_000
RULE_SPEED = 160.0


def valid_edges(df):
    x = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    return (np.isfinite(x).all(axis=1) & x.time_delta_sec.gt(0)
            & x.time_delta_sec.le(300) & x.distance_m.ge(0)
            & x.speed_kmh.ge(0))


def features(df):
    # Only the current edge; acceleration and rolling features can be
    # affected by an injection beyond the two explicitly labelled edges.
    return np.log1p(df[FEATURES].to_numpy(dtype=float))


def score(model, df, mask):
    scores = pd.Series(np.nan, index=df.index, dtype=float)
    scores.loc[mask] = -model.score_samples(features(df.loc[mask]))
    return scores


def paired_metrics(name, baseline, synthetic, valid, bp, sp):
    y = synthetic.loc[valid, "affected_edge"].astype(int)
    p = sp.loc[valid].astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    injected = synthetic.is_injected_anomaly.eq(1)
    next_alert = sp.groupby([synthetic.recording_id, synthetic.segment_id],
                            sort=False).shift(-1, fill_value=False)
    caught = injected & (sp | next_alert)
    return dict(
        model=name, evaluated_edges=int(valid.sum()),
        excluded_edges=int((~valid).sum()), TP=int(tp), FP=int(fp),
        TN=int(tn), FN=int(fn), accuracy=accuracy_score(y,p),
        precision=precision_score(y,p,zero_division=0),
        recall=recall_score(y,p,zero_division=0),
        f1=f1_score(y,p,zero_division=0),
        apparent_false_positive_rate=fp/max(1,fp+tn),
        baseline_valid_edges=int(valid.sum()),
        baseline_alerts=int((bp & valid).sum()),
        baseline_alert_rate=float((bp & valid).sum()/valid.sum()),
        injected_points=int(injected.sum()),
        injected_points_detected=int(caught.sum()),
        injected_point_recall=float(caught.sum()/max(1,injected.sum()))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path,
                        default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    public_path = args.project_root / "output" / "geolife_driving_features_v2.csv"
    out = args.project_root / "cybersecurity" / "output"
    out.mkdir(parents=True,exist_ok=True)

    print("ISOLATION FOREST ANOMALY EVALUATION", flush=True)
    public = pd.read_csv(public_path, usecols=["user_id","track_id"]+FEATURES,
                         dtype={"user_id":str,"track_id":str})
    reference = public.loc[valid_edges(public) &
                           public[["user_id","track_id"]].notna().all(axis=1)].copy()
    # Public tracks are separated before model fitting and threshold calibration.
    # No assumption that all unmodified public edges are truly normal.
    groups = reference.user_id + "/" + reference.track_id
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fit_indices, cal_indices = next(split.split(reference,groups=groups))
    train = reference.iloc[fit_indices]
    calibration = reference.iloc[cal_indices]
    assert set(groups.iloc[fit_indices]).isdisjoint(groups.iloc[cal_indices])
    train = train.sample(n=min(TRAIN_MAX,len(train)),random_state=SEED)
    print(f"Public reference edges: {len(reference):,}",flush=True)
    print(f"Public training edges: {len(train):,}",flush=True)
    print(f"Public calibration edges: {len(calibration):,}",flush=True)

    model = IsolationForest(n_estimators=100,max_samples=512,
                            contamination="auto",random_state=SEED,n_jobs=-1)
    model.fit(features(train))
    cal_scores = -model.score_samples(features(calibration))
    threshold = float(np.quantile(cal_scores,1-CALIBRATION_ALERT_RATE))
    cal_alert_rate = float((cal_scores > threshold).mean())
    print(f"Public-only calibrated threshold: {threshold:.8f}",flush=True)
    print(f"Public calibration alert rate: {cal_alert_rate:.4%}",flush=True)

    print("Loading independent private baseline and synthetic test data...",flush=True)
    baseline = pd.read_csv(out/"anomaly_baseline.csv",low_memory=False)
    synthetic = pd.read_csv(out/"synthetic_gps_anomalies.csv",low_memory=False)
    if (not baseline._original_row_id.is_unique or
        not synthetic._original_row_id.is_unique or
        set(baseline._original_row_id) != set(synthetic._original_row_id)):
        raise ValueError("Baseline and synthetic row IDs must match uniquely.")
    baseline = baseline.set_index("_original_row_id").loc[synthetic._original_row_id].reset_index()
    for c in ["recording_id","segment_id","point_index"]:
        if not baseline[c].equals(synthetic[c]):
            raise ValueError(f"Baseline/synthetic mismatch in {c}")
    bt = pd.to_datetime(baseline.timestamp_utc, utc=True, format="mixed")
    st = pd.to_datetime(synthetic.timestamp_utc, utc=True, format="mixed")
    if not bt.equals(st):
        raise ValueError("Baseline/synthetic timestamp mismatch")
    for c in ["affected_edge","is_injected_anomaly"]:
        if not synthetic[c].isin([0,1]).all():
            raise ValueError(f"Missing or invalid binary labels: {c}")
    valid = valid_edges(baseline) & valid_edges(synthetic)
    if not valid.any():
        raise ValueError("No evaluable matched edges.")
    if (synthetic.affected_edge.eq(1) & ~valid).any():
        raise ValueError("Positive affected edges were excluded; review experiment.")

    print("Scoring private datasets (no fitting or tuning)...",flush=True)
    baseline_score = score(model, baseline, valid)
    synthetic_score = score(model, synthetic, valid)
    if_base = valid & baseline_score.gt(threshold)
    if_synth = valid & synthetic_score.gt(threshold)
    rule_base = valid & baseline.speed_kmh.gt(RULE_SPEED)
    rule_synth = valid & synthetic.speed_kmh.gt(RULE_SPEED)

    rule = paired_metrics("Rule_based",baseline,synthetic,valid,rule_base,rule_synth)
    forest = paired_metrics("Isolation_Forest",baseline,synthetic,valid,if_base,if_synth)
    pd.DataFrame([forest]).to_csv(out/"isolation_forest_metrics.csv",index=False)
    pd.DataFrame([rule,forest]).to_csv(out/"anomaly_detector_comparison.csv",index=False)
    predictions = synthetic[["_original_row_id","recording_id","segment_id","point_index",
                              "timestamp_utc","affected_edge","is_injected_anomaly"]].copy()
    predictions["evaluation_eligible"] = valid.astype(int)
    predictions["baseline_anomaly_score"] = baseline_score
    predictions["synthetic_anomaly_score"] = synthetic_score
    predictions["baseline_if_alert"] = if_base.astype(int).where(valid)
    predictions["isolation_forest_alert"] = if_synth.astype(int).where(valid)
    predictions["rule_alert"] = rule_synth.astype(int).where(valid)
    predictions.to_csv(out/"isolation_forest_predictions.csv",index=False)
    settings = dict(seed=SEED,features=FEATURES,transform="log1p",
                    threshold=threshold,calibration_target_alert_rate=CALIBRATION_ALERT_RATE,
                    calibration_observed_alert_rate=cal_alert_rate,
                    public_training_edges=len(train),public_calibration_edges=len(calibration),
                    public_training_tracks=groups.iloc[fit_indices].nunique(),
                    public_calibration_tracks=groups.iloc[cal_indices].nunique(),
                    rule_speed_kmh=RULE_SPEED, training_reference="valid public edges; not verified normal")
    pd.DataFrame([{**settings,"features":",".join(FEATURES)}]).to_csv(
        out/"isolation_forest_training_report.csv",index=False)
    joblib.dump({"model":model,**settings},out/"isolation_forest_anomaly_model.pkl")
    print("\nANOMALY DETECTOR COMPARISON COMPLETE")
    print(pd.DataFrame([rule,forest]).to_string(index=False))
    print("\nOutputs:",out)
    print("Metrics evaluate synthetic affected-edge labels, not real-world spoofing accuracy.")


if __name__ == "__main__":
    main()
