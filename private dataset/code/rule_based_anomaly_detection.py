from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

OUT = Path(__file__).resolve().parent / 'output'

def detect(d):
    valid = d.time_delta_sec.gt(0) & d.time_delta_sec.le(300) & d.speed_kmh.notna()
    # Edge-level detector: a project-defined physical plausibility threshold.
    pred = valid & d.speed_kmh.gt(160)
    return valid, pred

def main():
    b = pd.read_csv(OUT / 'anomaly_baseline.csv')
    s = pd.read_csv(OUT / 'synthetic_gps_anomalies.csv')
    assert b._original_row_id.is_unique and s._original_row_id.is_unique
    b = b.set_index('_original_row_id').loc[s._original_row_id].reset_index()
    valid, pred = detect(s)
    bv, bp = detect(b)
    mask = valid & bv
    y = s.loc[mask, 'affected_edge'].astype(int)
    p = pred[mask].astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0,1]).ravel()
    # An injected point is detected if either adjacent edge is flagged.
    next_flag = pred.groupby([s.recording_id,s.segment_id], sort=False).shift(-1, fill_value=False)
    injected = s.is_injected_anomaly.eq(1)
    caught = (pred | next_flag) & injected
    report = dict(evaluated_edges=int(mask.sum()), excluded_edges=int((~mask).sum()), TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn), accuracy=accuracy_score(y,p), precision=precision_score(y,p,zero_division=0), recall=recall_score(y,p,zero_division=0), f1=f1_score(y,p,zero_division=0), apparent_false_positive_rate=fp/(fp+tn), baseline_valid_edges=int(bv.sum()), baseline_alerts=int(bp.sum()), baseline_alert_rate=bp.sum()/bv.sum(), injected_points=int(injected.sum()), injected_points_detected=int(caught.sum()), injected_point_recall=caught.sum()/injected.sum())
    pd.DataFrame([report]).to_csv(OUT/'rule_based_metrics.csv',index=False)
    s['rule_alert']=pred.astype(int); s['evaluation_eligible']=mask.astype(int); s['baseline_rule_alert']=bp.astype(int)
    s.to_csv(OUT/'rule_based_predictions.csv',index=False)
    print('RULE-BASED EVALUATION COMPLETE')
    for k,v in report.items(): print(f'{k}: {v}')

if __name__ == '__main__': main()
