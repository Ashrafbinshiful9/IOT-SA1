"""Offline ECDSA P-256/SHA-256 integrity experiment on already-collected GPS data.

Original files read only. Demo signing key is ephemeral (not saved).
A trusted public key is required for meaningful verification.
Run: python cybersecurity/evaluate_ecdsa_integrity.py
"""
from pathlib import Path
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import time
import uuid

import numpy as np
import pandas as pd
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

SEED = 46
CONTROL_COUNT = 1000
EXTRA_TEST_COUNT = 100
ID = "_original_row_id"
FIELDS = [ID, "recording_id", "segment_id", "point_index",
          "timestamp_utc", "latitude", "longitude"]
SCENARIOS = {
    "position_jump": "synthetic_gps_anomalies.csv",
    "gradual_drift": "synthetic_gps_drift.csv",
    "location_freeze": "synthetic_gps_freeze.csv",
    "trajectory_replay": "synthetic_gps_replay.csv",
}
ALGORITHM = ec.ECDSA(hashes.SHA256())


def read_rows(path, synthetic=False):
    d = pd.read_csv(path,usecols=FIELDS+(["is_injected_anomaly"] if synthetic else []),
                    dtype={"recording_id":str,"segment_id":str},
                    float_precision="round_trip")
    if not d[ID].is_unique or d[FIELDS].isna().any().any():
        raise ValueError(f"Missing values or duplicate row IDs in {path.name}")
    d["timestamp_utc"] = pd.to_datetime(d.timestamp_utc,format="mixed",utc=True)
    if not (d.latitude.between(-90,90).all() and d.longitude.between(-180,180).all()):
        raise ValueError(f"Invalid coordinates: {path.name}")
    if synthetic and not d.is_injected_anomaly.isin([0,1]).all():
        raise ValueError(f"Invalid labels: {path.name}")
    return d.set_index(ID,drop=False)


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),
                      ensure_ascii=False,allow_nan=False).encode("utf-8")


def payload(row, experiment_id):
    # Fixed schema; decimal normalization handles harmless CSV float formatting
    # differences. The signed coordinate precision is nine decimal places.
    def coordinate(x):
        v = round(float(x),9)
        return format(v if v else 0.0,".9f")
    return encode(dict(schema="gps-record-v1",experiment_id=experiment_id,
                       row_id=int(row[ID]),recording_id=row.recording_id,
                       segment_id=row.segment_id,point_index=int(row.point_index),
                       timestamp_utc=row.timestamp_utc.isoformat(),
                       latitude=coordinate(row.latitude),longitude=coordinate(row.longitude)))


def valid_signature(public_key, message, signature):
    try:
        public_key.verify(signature,message,ALGORITHM)
        return True
    except InvalidSignature:
        return False


class DemoReceiver:
    """In-memory duplicate detection, scoped to one trusted key/experiment.
    Production replay prevention requires authenticated session context and
    durable receiver-side freshness state across restarts.
    """
    def __init__(self,key,experiment_id):
        self.key = key
        self.experiment_id = experiment_id
        self.seen = set()

    def accept(self,message,signature):
        if not valid_signature(self.key,message,signature):
            return False
        obj = json.loads(message)
        if obj["schema"] != "gps-record-v1" or obj["experiment_id"] != self.experiment_id:
            return False
        row_id = obj["row_id"]
        if row_id in self.seen:
            return False
        self.seen.add(row_id)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root",type=Path,
                        default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    out = args.project_root/"cybersecurity"/"output"
    rng = np.random.default_rng(SEED)
    experiment_id = str(uuid.uuid4())
    # Keep each run's public key and signatures together; do not overwrite old runs.
    run_dir = out/("ecdsa_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+"_"+experiment_id[:8])
    run_dir.mkdir(parents=True,exist_ok=False)
    print("ECDSA GPS INTEGRITY EVALUATION",flush=True)
    baseline = read_rows(out/"anomaly_baseline.csv")
    altered = {}
    changed_ids = set()
    for scenario, file in SCENARIOS.items():
        d = read_rows(out/file,synthetic=True)
        if set(d.index) != set(baseline.index):
            raise ValueError(f"Row identity mismatch in {file}")
        ids = d.index[d.is_injected_anomaly.eq(1)].to_numpy(dtype=int)
        if not len(ids):
            raise ValueError(f"No modified positions in {file}")
        changed_ids.update(ids.tolist())
        altered[scenario] = d.loc[ids].copy()
        # Stash only control candidates later; full data re-read for actual controls.
    clean_candidates = np.array(sorted(set(baseline.index)-changed_ids),dtype=int)
    controls = rng.choice(clean_candidates,size=CONTROL_COUNT,replace=False)
    sign_ids = sorted(changed_ids|set(controls.tolist()))
    print(f"Unique original records selected for signing: {len(sign_ids):,}",flush=True)
    print(f"Shared unmodified control records: {len(controls):,}",flush=True)
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_pem = private_key.public_key().public_bytes(
        serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo)
    # Keep this public key associated with the reference signer, not supplied
    # by an untrusted sender as part of the message.
    (run_dir/"ecdsa_public_key.pem").write_bytes(public_pem)
    public_key = serialization.load_pem_public_key((run_dir/"ecdsa_public_key.pem").read_bytes())
    fingerprint = hashlib.sha256(public_pem).hexdigest()
    messages = {i:payload(baseline.loc[i],experiment_id) for i in sign_ids}
    start = time.perf_counter()
    signatures = {i:private_key.sign(m,ALGORITHM) for i,m in messages.items()}
    sign_seconds = time.perf_counter()-start
    del private_key
    # Retain signed messages and signatures only; do not export the private key.
    with (run_dir/"signed_gps_records.jsonl").open("w",encoding="utf-8") as f:
        for i in sign_ids:
            f.write(json.dumps({"payload":json.loads(messages[i]),
                       "signature_base64":base64.b64encode(signatures[i]).decode("ascii")},
                       ensure_ascii=False)+"\n")
    start = time.perf_counter()
    original_accepted = sum(valid_signature(public_key,messages[i],signatures[i]) for i in sign_ids)
    verify_seconds = time.perf_counter()-start
    if original_accepted != len(sign_ids):
        raise RuntimeError("Original signature verification failed")
    print(f"Original signatures verified: {original_accepted:,}/{len(sign_ids):,}",flush=True)
    result = []
    details = []
    for scenario,file in SCENARIOS.items():
        d = read_rows(out/file,synthetic=True)
        tested = altered[scenario].index.tolist()+controls.tolist()
        n_changed = n_changed_rejected = n_same = n_same_accepted = injected_unchanged = 0
        for i in tested:
            candidate = payload(d.loc[i],experiment_id)
            changed = candidate != messages[i]
            accepted = valid_signature(public_key,candidate,signatures[i])
            if changed:
                n_changed += 1
                n_changed_rejected += int(not accepted)
            else:
                n_same += 1
                n_same_accepted += int(accepted)
                injected_unchanged += int(d.loc[i,"is_injected_anomaly"]==1)
            details.append(dict(scenario=scenario,row_id=i,
                     injected_label=int(d.loc[i,"is_injected_anomaly"]),
                     signed_payload_changed=int(changed),signature_valid=int(accepted)))
        result.append(dict(scenario=scenario,tested_records=len(tested),
                    changed_payloads=n_changed,changed_rejected=n_changed_rejected,
                    changed_payload_rejection_rate=n_changed_rejected/max(1,n_changed),
                    unchanged_payloads=n_same,unchanged_accepted=n_same_accepted,
                    unchanged_acceptance_rate=n_same_accepted/max(1,n_same),
                    injected_but_canonical_payload_unchanged=injected_unchanged))
        print(f"{scenario}: {n_changed_rejected:,}/{n_changed:,} changed payloads rejected; "
              f"{n_same_accepted:,}/{n_same:,} unchanged accepted",flush=True)
    # Additional tests on distinct authentic messages.
    sample = controls[:EXTRA_TEST_COUNT].tolist()
    wrong_key = ec.generate_private_key(ec.SECP256R1()).public_key()
    timestamp_rejected = swapped_rejected = wrong_key_rejected = 0
    for k,i in enumerate(sample):
        obj = json.loads(messages[i])
        obj["timestamp_utc"] = (pd.Timestamp(obj["timestamp_utc"])+pd.Timedelta(seconds=1)).isoformat()
        timestamp_rejected += int(not valid_signature(public_key,encode(obj),signatures[i]))
        other = sample[(k+1)%len(sample)]
        swapped_rejected += int(not valid_signature(public_key,messages[i],signatures[other]))
        wrong_key_rejected += int(not valid_signature(wrong_key,messages[i],signatures[i]))
    receiver = DemoReceiver(public_key,experiment_id)
    first_accepted = sum(receiver.accept(messages[i],signatures[i]) for i in sample)
    replay_sig_valid = sum(valid_signature(public_key,messages[i],signatures[i]) for i in sample)
    duplicate_rejected = sum(not receiver.accept(messages[i],signatures[i]) for i in sample)
    extras = [
        ("timestamp_modified",len(sample),timestamp_rejected),
        ("signature_swapped",len(sample),swapped_rejected),
        ("wrong_public_key",len(sample),wrong_key_rejected),
        ("exact_replay_signature_only_ACCEPTED",len(sample),replay_sig_valid),
        ("first_delivery_receiver_ACCEPTED",len(sample),first_accepted),
        ("duplicate_delivery_receiver_REJECTED",len(sample),duplicate_rejected),
    ]
    extra_df = pd.DataFrame(extras,columns=["test","tested","expected_outcome_count"])
    extra_df["expected_outcome_rate"] = extra_df.expected_outcome_count/extra_df.tested
    summary = pd.DataFrame(result)
    summary.to_csv(run_dir/"ecdsa_integrity_metrics.csv",index=False)
    pd.DataFrame(details).to_csv(run_dir/"ecdsa_verification_details.csv",index=False)
    extra_df.to_csv(run_dir/"ecdsa_additional_tests.csv",index=False)
    pd.DataFrame([dict(experiment_id=experiment_id,seed=SEED,algorithm="ECDSA P-256 SHA-256",
                public_pem_sha256=fingerprint,original_records_signed=len(sign_ids),
                original_signatures_valid=original_accepted,control_count=len(controls),
                coordinate_decimal_places=9,sign_total_sec=sign_seconds,
                verify_total_sec=verify_seconds,sign_ms_per_record=1000*sign_seconds/len(sign_ids),
                verify_ms_per_record=1000*verify_seconds/len(sign_ids),
                signature_mean_bytes=np.mean([len(x) for x in signatures.values()]),
                scope="retrospective offline integrity demonstration; no sensor authenticity claim")]).to_csv(
                    run_dir/"ecdsa_experiment_report.csv",index=False)
    print("\nECDSA INTEGRITY EVALUATION COMPLETE")
    print(summary.to_string(index=False))
    print("\nADDITIONAL TESTS")
    print(extra_df.to_string(index=False))
    print(f"\nSigning: {sign_seconds:.3f}s; verifying originals: {verify_seconds:.3f}s")
    print("Outputs:",run_dir)
    print("Only the canonical signed fields are protected; no sensor-truth or live deployment claim.")
    print("Signature-only verification accepts authentic replays; duplicate-state check is separate.")


if __name__ == "__main__":
    main()
