"""Offline synthetic GPS replay robustness experiment using the existing detectors.

Run from project root: python cybersecurity/evaluate_gps_replay.py
The baseline and existing model are read only. No model fitting occurs.
"""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

SEED = 45
TARGET_EVENTS = 100
WINDOW_EDGES = 40
EARTH_RADIUS_M = 6_371_000.0
FEATURES = ["speed_kmh", "distance_m", "time_delta_sec"]


def valid_edges(d):
    x = d[FEATURES]
    return (np.isfinite(x).all(axis=1) & x.time_delta_sec.gt(0)
            & x.time_delta_sec.le(300) & x.distance_m.ge(0) & x.speed_kmh.ge(0))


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
    print("CONTROLLED GPS REPLAY EVALUATION", flush=True)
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
    # Use uninterrupted one-second samples to make donor and target timing
    # comparable. Both are selected from originally moving reference windows.
    ok = valid & np.isclose(b.time_delta_sec,1.0,rtol=0,atol=1e-6) & b.speed_kmh.between(10,120)
    candidates = []
    group_candidates = {}
    end_to_group = {}
    for key, g in b.groupby(["recording_id","segment_id"],sort=False):
        if len(g) <= WINDOW_EDGES:
            continue
        ed = ok.loc[g.index].astype(int)
        ends = g.index[ed.rolling(WINDOW_EDGES).sum().eq(WINDOW_EDGES).to_numpy()]
        ends = np.array([int(e) for e in ends if e-WINDOW_EDGES>=g.index[0]],dtype=int)
        if not len(ends):
            continue
        group_candidates[key] = ends
        for e in ends:
            # At least one earlier nonoverlapping donor window is required.
            if e-WINDOW_EDGES > ends[0]:
                candidates.append(int(e))
                end_to_group[int(e)] = key
    blocked = np.zeros(len(b), dtype=bool)
    selected = []
    for end in rng.permutation(candidates):
        start = end-WINDOW_EDGES
        if blocked[start:end+1].any():
            continue
        donors = group_candidates[end_to_group[int(end)]]
        earlier = donors[:np.searchsorted(donors,start,side="left")]
        if not len(earlier):
            continue
        donor_end = int(rng.choice(earlier))
        selected.append((start,end,donor_end))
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
    s["replay_event_id"] = 0
    s["replay_phase"] = "unmodified"
    events = []
    for event,(start,end,donor_end) in enumerate(sorted(selected),1):
        rows = np.arange(start,end+1)
        edge_rows = rows[1:]
        t = np.r_[0.,np.cumsum(b.loc[edge_rows,"time_delta_sec"].to_numpy())]
        # Substitute an earlier 39-point coordinate sequence from the same
        # recording in this offline test copy. Keep target timestamps and
        # bounding points unchanged. Donor data comes from the untouched baseline.
        donor = np.arange(donor_end-WINDOW_EDGES+1,donor_end)
        lat = b.loc[rows,"latitude"].to_numpy(copy=True)
        lon = b.loc[rows,"longitude"].to_numpy(copy=True)
        lat[1:-1] = b.loc[donor,"latitude"].to_numpy()
        lon[1:-1] = b.loc[donor,"longitude"].to_numpy()
        s.loc[rows,"latitude"] = lat
        s.loc[rows,"longitude"] = lon
        dist = edge_distances(lat,lon)
        s.loc[edge_rows,"distance_m"] = dist
        s.loc[edge_rows,"speed_kmh"] = dist/b.loc[edge_rows,"time_delta_sec"].to_numpy()*3.6
        s.loc[rows[1:-1],"is_injected_anomaly"] = 1
        s.loc[edge_rows,"affected_edge"] = 1
        s.loc[edge_rows,"replay_event_id"] = event
        s.loc[rows[1],"replay_phase"] = "entry"
        s.loc[rows[2:-1],"replay_phase"] = "interior"
        s.loc[end,"replay_phase"] = "exit"
        events.append(dict(replay_event_id=event, duration_sec=t[-1],
                           substituted_positions=len(rows)-2,affected_edges=len(edge_rows),
                           donor_first_row_id=int(b.loc[donor[0],"_original_row_id"]),
                           target_first_row_id=int(b.loc[rows[1],"_original_row_id"]),
                           entry_distance_m=float(dist[0]), exit_distance_m=float(dist[-1])))
    s["anomaly_type"] = np.where(s.is_injected_anomaly.eq(1),"trajectory_replay","unmodified")
    mask = valid & valid_edges(s)
    if (s.affected_edge.eq(1)&~mask).any():
        raise ValueError("Affected edges excluded")
    print(f"Replay events: {len(events)}",flush=True)
    print(f"Substituted positions: {s.is_injected_anomaly.sum():,}",flush=True)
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
    event_df = pd.DataFrame(events).set_index("replay_event_id")
    metrics = []
    for name,bp,sp in [
        ("Rule_based",mask & b.speed_kmh.gt(float(bundle["rule_speed_kmh"])),
         mask & s.speed_kmh.gt(float(bundle["rule_speed_kmh"]))),
        ("Isolation_Forest",mask & score_b.gt(threshold),mask & score_s.gt(threshold))
    ]:
        p = sp.loc[mask].astype(int)
        tn,fp,fn,tp = confusion_matrix(y,p,labels=[0,1]).ravel()
        pos = s.replay_event_id.gt(0)
        ids = s.loc[pos,"replay_event_id"]
        detected = sp.loc[pos].groupby(ids).any()
        baseline_detected = bp.loc[pos].groupby(ids).any()
        new = (sp & ~bp).loc[pos].groupby(ids).any()
        event_df[name+"_detected"] = detected.astype(int)
        event_df[name+"_baseline_alert"] = baseline_detected.astype(int)
        event_df[name+"_new_alert"] = new.astype(int)
        interior = s.replay_phase.eq("interior")
        boundary = s.replay_phase.isin(["entry","exit"])
        during = sp.loc[interior].groupby(s.loc[interior,"replay_event_id"]).any()
        at_boundary = sp.loc[boundary].groupby(s.loc[boundary,"replay_event_id"]).any()
        event_df[name+"_during_replay"] = during.astype(int)
        event_df[name+"_at_boundary"] = at_boundary.astype(int)
        s[name+"_alert"] = sp.astype(int).where(mask)
        s[name+"_baseline_alert"] = bp.astype(int).where(mask)
        metrics.append(dict(model=name,evaluated_edges=int(mask.sum()),excluded_edges=int((~mask).sum()),
                            TP=int(tp),FP=int(fp),TN=int(tn),FN=int(fn),
                            accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),
                            recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),
                            apparent_false_positive_rate=fp/max(1,fp+tn),
                            baseline_alerts=int(bp.sum()),baseline_alert_rate=float(bp.sum()/mask.sum()),
                            replay_events=len(events),events_detected=int(detected.sum()),
                            event_recall=float(detected.mean()),baseline_events_with_alert=int(baseline_detected.sum()),
                            events_with_new_alert=int(new.sum()),
                            interior_edges=int(interior.sum()),
                            interior_edges_detected=int((sp & interior).sum()),
                            interior_edge_recall=float((sp & interior).sum()/interior.sum()),
                            boundary_edges=int(boundary.sum()),
                            boundary_edges_detected=int((sp & boundary).sum()),
                            events_detected_during_replay=int(during.sum()),
                            events_detected_at_boundary=int(at_boundary.sum())))
    s["evaluation_eligible"] = mask.astype(int)
    s["baseline_anomaly_score"] = score_b
    s["synthetic_anomaly_score"] = score_s
    s.to_csv(out/"synthetic_gps_replay.csv",index=False)
    event_df.reset_index().to_csv(out/"gps_replay_event_report.csv",index=False)
    report = pd.DataFrame(metrics)
    report.to_csv(out/"gps_replay_detector_comparison.csv",index=False)
    pd.DataFrame([dict(seed=SEED,target_events=TARGET_EVENTS,actual_events=len(events),
                       eligible_candidate_windows=len(candidates),modified_positions=int(s.is_injected_anomaly.sum()),
                       affected_edges=int(s.affected_edge.sum()),window_edges=WINDOW_EDGES,
                       baseline_speed_min_kmh=10,baseline_speed_max_kmh=120,sampling_interval_sec=1,
                       rule_threshold_kmh=bundle["rule_speed_kmh"],isolation_threshold=threshold)]).to_csv(
                           out/"gps_replay_experiment_settings.csv",index=False)
    print("\nGPS REPLAY EVALUATION COMPLETE")
    print(report.to_string(index=False))
    print("\nOutputs:",out)
    print("Replay interior and entry/exit detections are reported separately; labels are synthetic, not verified real-world attacks.")


if __name__ == "__main__":
    main()
