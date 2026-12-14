"""Create restricted, pseudonymised GPS features and group-level summaries.

The original evaluation dataset remains unchanged. The detailed output is still
potentially identifying and is NOT approved for public release or anonymous sharing.
Run: python cybersecurity/prepare_private_data_privacy.py
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import hmac
import json
import secrets
import uuid

import numpy as np
import pandas as pd

FEATURES = ["elevation_m", "time_delta_sec", "distance_m", "speed_kmh",
            "acceleration_mps2", "bearing_deg", "elevation_change_m",
            "rolling_speed_kmh"]
FLAGS = ["recording_gap_flag", "invalid_time_difference_flag",
         "gps_jump_flag", "invalid_coordinate_flag", "first_point_flag"]
MODELS = {
    "Random_Forest": ("random_forest_prediction", "random_forest_confidence"),
    "LSTM": ("lstm_prediction", "lstm_confidence"),
    "1D_CNN": ("cnn_prediction", "cnn_confidence"),
}
CLASSES = ["Stationary", "Slow_Traffic", "Cruising"]
MIN_RECORDINGS = 5
MIN_PREDICTIONS = 20


def token(key, namespace, *parts):
    message = json.dumps([namespace,*parts],separators=(",",":"),
                         ensure_ascii=False).encode("utf-8")
    return hmac.new(key,message,hashlib.sha256).hexdigest()[:32]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root",type=Path,
                        default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    source = args.project_root/"private data"/"output"/"private_gps_model_predictions.csv"
    out = args.project_root/"cybersecurity"/"output"/(
        "privacy_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
    fields = [c for pair in MODELS.values() for c in pair]
    required = ["recording_id","segment_id"]+FEATURES+FLAGS+fields
    original_columns = pd.read_csv(source,nrows=0).columns.tolist()
    missing = set(required)-set(original_columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    # Do not even load raw coordinates, filenames, original row IDs or timestamps.
    d = pd.read_csv(source,usecols=required,dtype={"recording_id":str,"segment_id":str})
    if d[["recording_id","segment_id"]].isna().any().any():
        raise ValueError("Missing recording or segment identifier")
    print("PRIVATE GPS DATA PRIVACY PREPARATION",flush=True)
    print(f"Source rows: {len(d):,}",flush=True)
    key = secrets.token_bytes(32)  # ephemeral HMAC key; no mapping or key exported
    rec_ids = {r:token(key,"recording",r) for r in d.recording_id.unique()}
    pair_ids = {(r,s):token(key,"segment",r,s)
                for r,s in d[["recording_id","segment_id"]].drop_duplicates().itertuples(index=False,name=None)}
    if len(set(rec_ids.values()))!=len(rec_ids) or len(set(pair_ids.values()))!=len(pair_ids):
        raise RuntimeError("Pseudonym collision")
    restricted = pd.DataFrame({
        "recording_pseudonym": d.recording_id.map(rec_ids),
        "segment_pseudonym": [pair_ids[(r,s)] for r,s in d[["recording_id","segment_id"]].itertuples(index=False,name=None)],
        # Preserve the order already used by the private evaluation output.
        "within_segment_sequence": d.groupby(["recording_id","segment_id"],sort=False).cumcount()+1,
    })
    for col in FEATURES+FLAGS+fields:
        restricted[col] = d[col]
    del key
    # Validate retained features/predictions before changing inter-recording order.
    assert all(restricted[c].equals(d[c]) for c in FEATURES+FLAGS+fields)
    assert len(restricted)==len(d)
    assert restricted.recording_pseudonym.nunique()==d.recording_id.nunique()
    assert restricted.segment_pseudonym.nunique()==len(pair_ids)
    assert not restricted.duplicated(["segment_pseudonym","within_segment_sequence"]).any()
    restricted = restricted.sort_values(["recording_pseudonym","segment_pseudonym","within_segment_sequence"],
                                        kind="stable").reset_index(drop=True)
    out.mkdir(parents=True,exist_ok=False)
    restricted.to_csv(out/"restricted_pseudonymised_features.csv",index=False)
    summary = []
    suppressed_models = []
    # One row per model and class for the whole dataset; no identifiers, locations,
    # journey-specific timestamps, small-group breakdowns or individual data.
    for model,(pred,conf) in MODELS.items():
        valid = d[pred].notna()
        if not d.loc[valid,pred].isin(CLASSES).all():
            raise ValueError(f"Unexpected movement label in {pred}")
        counts = d.loc[valid,pred].value_counts()
        cell_sizes = [int(counts.get(c,0)) for c in CLASSES]
        rec_sizes = [d.loc[d[pred].eq(c),"recording_id"].nunique() for c in CLASSES]
        # Suppress the entire model breakdown if a class falls below either
        # floor, to avoid revealing a small cell by subtraction.
        if any(n<MIN_PREDICTIONS for n in cell_sizes) or any(n<MIN_RECORDINGS for n in rec_sizes):
            suppressed_models.append(model)
            print(f"{model}: breakdown suppressed (small cell)",flush=True)
            continue
        for c,n in zip(CLASSES,cell_sizes):
            summary.append(dict(model=model,predicted_class=c,count=n,
                                percentage=round(100*n/int(valid.sum()),3),
                                prediction_unit="point" if model=="Random_Forest" else "sequence_endpoint"))
    group_summary = pd.DataFrame(summary,columns=["model","predicted_class","count","percentage","prediction_unit"])
    group_summary.to_csv(out/"group_aggregate_summary_for_review.csv",index=False)
    removed = [c for c in original_columns if c not in restricted.columns]
    audit = [
        ("source_rows",len(d)),
        ("restricted_rows",len(restricted)),
        ("source_columns",len(original_columns)),
        ("restricted_columns",len(restricted.columns)),
        ("original_recordings",len(rec_ids)),
        ("pseudonymous_recordings",restricted.recording_pseudonym.nunique()),
        ("original_recording_segment_pairs",len(pair_ids)),
        ("pseudonymous_segments",restricted.segment_pseudonym.nunique()),
        ("raw_latitude_and_longitude_present","NO"),
        ("absolute_timestamps_present","NO"),
        ("original_source_filenames_present","NO"),
        ("original_row_identifiers_present","NO"),
        ("identifier_mapping_exported","NO"),
        ("HMAC_key_exported","NO"),
        ("all_retained_feature_prediction_values_preserved","YES"),
        ("aggregate_rows",len(group_summary)),
        ("aggregate_min_recordings_per_cell",MIN_RECORDINGS),
        ("aggregate_min_predictions_per_cell",MIN_PREDICTIONS),
        ("suppressed_model_breakdowns",",".join(suppressed_models) or "None"),
        ("formal_anonymity_or_differential_privacy_claim","NO"),
    ]
    for model,(pred,_) in MODELS.items():
        audit.append((model+"_predictions_preserved",int(restricted[pred].notna().sum())))
    pd.DataFrame(audit,columns=["check","value"]).to_csv(out/"privacy_audit.csv",index=False)
    (out/"privacy_readme.txt").write_text(
        "PRIVATE RESEARCH DATA - HANDLE WITH CARE\n\n"
        "restricted_pseudonymised_features.csv: retains detailed movement sequences, "
        "exact model features, quality flags and predictions. Raw coordinates, absolute "
        "timestamps, source filenames and original IDs are omitted. Recording/segment "
        "identifiers use fresh keyed HMAC pseudonyms per run. No key or lookup table is "
        "exported. These records may remain re-identifiable (for example, via the shape "
        "and timing of trajectories or bearing/elevation). Keep under restricted access; "
        "do not publish or describe as anonymous.\n\n"
        "group_aggregate_summary_for_review.csv: pooled predicted class counts and percentages. "
        "No per-person, per-journey or location detail. A model breakdown is suppressed "
        "if any class is based on fewer than 5 recordings or 20 predictions. Recordings "
        "are not independent people; the threshold is not an anonymity guarantee. "
        "Review consent, institutional policy and re-identification risk before release. "
        "Do not treat prediction distributions as verified activity labels.\n\n"
        "Original data and model outputs are unchanged. Existing signatures are for "
        "the original canonical records, not these transformed records. Keep raw data "
        "and research outputs in authorised access-controlled storage. Seek lecturer "
        "approval for the dataset format before submitting or sharing.\n",
        encoding="utf-8")
    print("\nPRIVACY PREPARATION COMPLETE")
    for check,value in audit:
        print(f"{check}: {value}")
    print("Outputs:",out)
    print("Restricted features are pseudonymised, NOT guaranteed anonymous.")
    print("Review the aggregate summary before sharing; no files are sent externally.")


if __name__=="__main__":
    main()
