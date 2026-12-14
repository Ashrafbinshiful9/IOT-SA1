"""Offline synthetic GPS drift robustness experiment using the existing detectors.

Run from project root: python cybersecurity/evaluate_gps_drift.py
The baseline and existing model are read only. No model fitting occurs.
"""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

SEED = 43
TARGET_EVENTS = 100
WINDOW_EDGES = 40
EARTH_RADIUS_M = 6_371_000.0
FEATURES = ["speed_kmh", "distance_m", "time_delta_sec"]


def valid_edges(d):
    x = d[FEATURES]
    return (np.isfinite(x).all(axis=1) & x.time_delta_sec.gt(0)
            & x.time_delta_sec.le(300) & x.distance_m.ge(0) & x.speed_kmh.ge(0))


def displaced(lat, lon, metres, angle):
    lat, lon = np.radians(lat), np.radians(lon)
    delta = metres / EARTH_RADIUS_M
    newlat = np.arcsin(np.clip(np.sin(lat)*np.cos(delta) +
                      np.cos(lat)*np.sin(delta)*np.cos(angle), -1, 1))
    newlon = lon + np.arctan2(np.sin(angle)*np.sin(delta)*np.cos(lat),
                         np.cos(delta)-np.sin(lat)*np.sin(newlat))
    return np.degrees(newlat), (np.degrees(newlon)+180)%360-180


def edge_distances(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    a = np.sin(np.diff(lat)/2)**2 + np.cos(lat[:-1])*np.cos(lat[1:])*np.sin(np.diff(lon)/2)**2
    return 2*EARTH_RADIUS_M*np.arcsin(np.sqrt(np.clip(a,0,1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path,
                        default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    out = args.project_root / "cybersecurity" / "output"
    rng = np.random.default_rng(SEED)
    print("CONTROLLED GPS DRIFT EVALUATION", flush=True)
    b = pd.read_csv(out/"anomaly_baseline.csv",low_memory=False)
    # Load only the locally produced, trusted model from the previous experiment.
    bundle = joblib.load(out/"isolation_forest_anomaly_model.pkl")
    if bundle["features"] != FEATURES or bundle["transform"] != "log1p":
        raise ValueError("Unexpected saved feature configuration")
    if not b._original_row_id.is_unique:
        raise ValueError("Duplicate row IDs")
    b["_time"] = pd.to_datetime(b.timestamp_utc, utc=True, format="mixed")
    if b._time.isna().any():
        raise ValueError("Missing baseline timestamp")
    b = b.sort_values(["recording_id","segment_id","_time","point_index"],
                      kind="stable").drop(columns="_time").reset_index(drop=True)
    valid = valid_edges(b)
    # Select uninterrupted windows with 1–10 second sampling, plausible original
    # speed, and 40–240 seconds total duration. Endpoints stay unchanged.
    ok = valid & b.time_delta_sec.between(1,10) & b.speed_kmh.between(0,120)
    candidates = []
    for _, g in b.groupby(["recording_id","segment_id"],sort=False):
        if len(g) <= WINDOW_EDGES:
            continue
        ed = ok.loc[g.index].astype(int)
        dt = g.time_delta_sec
        ends = g.index[(ed.rolling(WINDOW_EDGES).sum().eq(WINDOW_EDGES) &
                       dt.rolling(WINDOW_EDGES).sum().between(40,240)).to_numpy()]
        candidates.extend(int(e) for e in ends if e-WINDOW_EDGES>=g.index[0])
    blocked = np.zeros(len(b), dtype=bool)
    selected = []
    for end in rng.permutation(candidates):
        start = end-WINDOW_EDGES
        if blocked[start:end+1].any():
            continue
        selected.append((start,end))
        blocked[max(0,start-1):min(len(b),end+2)] = True
        if len(selected) == TARGET_EVENTS:
            break
    if len(selected) != TARGET_EVENTS:
        raise RuntimeError(f"Insufficient eligible nonoverlapping windows: {len(selected)}")
    # Keep only consistent edge features, not stale derived rolling or bearing features.
    cols = ["_original_row_id","recording_id","segment_id","point_index",
            "timestamp_utc","latitude","longitude"]+FEATURES
    s = b[cols].copy()
    s["is_injected_anomaly"] = 0
    s["affected_edge"] = 0
    s["drift_event_id"] = 0
    s["injected_displacement_m"] = 0.0
    events = []
    for event,(start,end) in enumerate(sorted(selected),1):
        rows = np.arange(start,end+1)
        edge_rows = rows[1:]
        t = np.r_[0.,np.cumsum(b.loc[edge_rows,"time_delta_sec"].to_numpy())]
        # Smooth rise and recovery; no artificial step at either boundary.
        peak = float(rng.uniform(100,300))
        shape = np.sin(np.pi*t/t[-1])**2
        shift = peak*shape
        shift[[0,-1]] = 0
        angle = float(rng.uniform(0,2*np.pi))
        lat,lon = displaced(b.loc[rows,"latitude"].to_numpy(),
                            b.loc[rows,"longitude"].to_numpy(),shift,angle)
        lat[[0,-1]] = b.loc[[start,end],"latitude"]
        lon[[0,-1]] = b.loc[[start,end],"longitude"]
        s.loc[rows,"latitude"] = lat
        s.loc[rows,"longitude"] = lon
        dist = edge_distances(lat,lon)
        s.loc[edge_rows,"distance_m"] = dist
        s.loc[edge_rows,"speed_kmh"] = dist/b.loc[edge_rows,"time_delta_sec"].to_numpy()*3.6
        s.loc[rows[1:-1],"is_injected_anomaly"] = 1
        s.loc[edge_rows,"affected_edge"] = 1
        s.loc[edge_rows,"drift_event_id"] = event
        s.loc[rows,"injected_displacement_m"] = shift
        events.append(dict(drift_event_id=event, duration_sec=t[-1],
                           modified_positions=len(rows)-2,affected_edges=len(edge_rows),
                           peak_displacement_m=float(shift.max())))
    s["anomaly_type"] = np.where(s.is_injected_anomaly.eq(1),"gradual_drift","unmodified")
    mask = valid & valid_edges(s)
    if (s.affected_edge.eq(1)&~mask).any():
        raise ValueError("Affected edges excluded")
    print(f"Drift events: {len(events)}",flush=True)
    print(f"Modified positions: {s.is_injected_anomaly.sum():,}",flush=True)
    print(f"Affected edges: {s.affected_edge.sum():,}",flush=True)
    print("Scoring with existing fixed detectors (no retraining)...",flush=True)
    y = s.loc[mask,"affected_edge"].astype(int)
    threshold = float(bundle["threshold"])
    score_b = pd.Series(np.nan,index=s.index)
    score_s = score_b.copy()
    score_b.loc[mask] = -bundle["model"].score_samples(np.log1p(b.loc[mask,FEATURES].to_numpy()))
    # Unchanged edges have identical detector inputs and scores.
    score_s.loc[mask] = score_b.loc[mask]
    changed = mask & s.affected_edge.eq(1)
    score_s.loc[changed] = -bundle["model"].score_samples(np.log1p(s.loc[changed,FEATURES].to_numpy()))
    event_df = pd.DataFrame(events).set_index("drift_event_id")
    metrics = []
    for name,bp,sp in [
        ("Rule_based",mask & b.speed_kmh.gt(float(bundle["rule_speed_kmh"])),
         mask & s.speed_kmh.gt(float(bundle["rule_speed_kmh"]))),
        ("Isolation_Forest",mask & score_b.gt(threshold),mask & score_s.gt(threshold))
    ]:
        p = sp.loc[mask].astype(int)
        tn,fp,fn,tp = confusion_matrix(y,p,labels=[0,1]).ravel()
        pos = s.drift_event_id.gt(0)
        ids = s.loc[pos,"drift_event_id"]
        detected = sp.loc[pos].groupby(ids).any()
        baseline_detected = bp.loc[pos].groupby(ids).any()
        new = (sp & ~bp).loc[pos].groupby(ids).any()
        event_df[name+"_detected"] = detected.astype(int)
        event_df[name+"_baseline_alert"] = baseline_detected.astype(int)
        event_df[name+"_new_alert"] = new.astype(int)
        s[name+"_alert"] = sp.astype(int).where(mask)
        s[name+"_baseline_alert"] = bp.astype(int).where(mask)
        metrics.append(dict(model=name,evaluated_edges=int(mask.sum()),excluded_edges=int((~mask).sum()),
                            TP=int(tp),FP=int(fp),TN=int(tn),FN=int(fn),
                            accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),
                            recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),
                            apparent_false_positive_rate=fp/max(1,fp+tn),
                            baseline_alerts=int(bp.sum()),baseline_alert_rate=float(bp.sum()/mask.sum()),
                            drift_events=len(events),events_detected=int(detected.sum()),
                            event_recall=float(detected.mean()),baseline_events_with_alert=int(baseline_detected.sum()),
                            events_with_new_alert=int(new.sum())))
    s["evaluation_eligible"] = mask.astype(int)
    s["baseline_anomaly_score"] = score_b
    s["synthetic_anomaly_score"] = score_s
    s.to_csv(out/"synthetic_gps_drift.csv",index=False)
    event_df.reset_index().to_csv(out/"gps_drift_event_report.csv",index=False)
    report = pd.DataFrame(metrics)
    report.to_csv(out/"gps_drift_detector_comparison.csv",index=False)
    pd.DataFrame([dict(seed=SEED,target_events=TARGET_EVENTS,actual_events=len(events),
                       eligible_candidate_windows=len(candidates),modified_positions=int(s.is_injected_anomaly.sum()),
                       affected_edges=int(s.affected_edge.sum()),window_edges=WINDOW_EDGES,
                       peak_target_min_m=100,peak_target_max_m=300,
                       rule_threshold_kmh=bundle["rule_speed_kmh"],isolation_threshold=threshold)]).to_csv(
                           out/"gps_drift_experiment_settings.csv",index=False)
    print("\nGPS DRIFT EVALUATION COMPLETE")
    print(report.to_string(index=False))
    print("\nOutputs:",out)
    print("Labels denote simulated changes, not independently verified real-world spoofing.")


if __name__ == "__main__":
    main()
