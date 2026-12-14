"""Local TLS 1.3 + ECDSA telemetry proof of concept (loopback only).
Requires Python 3.12+ with TLS 1.3 and the cryptography package.
Run: python cybersecurity/evaluate_tls13_telemetry.py
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import socket
import ssl
import struct
import tempfile
import time
import uuid
import csv

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID

HOST = "127.0.0.1"
SERVER_NAME = "localhost"
MAX_FRAME = 8 * 1024 * 1024
TIMEOUT = 20
ALGO = ec.ECDSA(hashes.SHA256())


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def tls_context(protocol, version=ssl.TLSVersion.TLSv1_3):
    ctx = ssl.SSLContext(protocol)
    ctx.minimum_version = version
    ctx.maximum_version = version
    return ctx


def make_contexts():
    # Local ephemeral CA and leaf certificate; never install a system root.
    now = datetime.now(timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,"Telemetry demo local CA")])
    ca = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now-timedelta(minutes=5)).not_valid_after(now+timedelta(days=1))
          .add_extension(x509.BasicConstraints(ca=True,path_length=0),critical=True)
          .add_extension(x509.KeyUsage(False,False,False,False,False,True,True,None,None),critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),critical=False)
          .sign(ca_key,hashes.SHA256()))
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,SERVER_NAME)]))
            .issuer_name(ca.subject).public_key(leaf_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now-timedelta(minutes=5)).not_valid_after(now+timedelta(hours=1))
            .add_extension(x509.BasicConstraints(ca=False,path_length=None),critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(SERVER_NAME)]),critical=False)
            .add_extension(x509.KeyUsage(True,False,False,False,False,False,False,None,None),critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),critical=False)
            .sign(ca_key,hashes.SHA256()))
    ca_pem = ca.public_bytes(serialization.Encoding.PEM)
    server = tls_context(ssl.PROTOCOL_TLS_SERVER)
    # The SSL API loads PEM files; they exist only inside this private temp directory.
    with tempfile.TemporaryDirectory(prefix="tls_demo_") as tmp:
        cert = Path(tmp)/"certificate.pem"
        key = Path(tmp)/"server_key.pem"
        cert.write_bytes(leaf.public_bytes(serialization.Encoding.PEM)+ca_pem)
        key.write_bytes(leaf_key.private_bytes(serialization.Encoding.PEM,
                  serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        server.load_cert_chain(str(cert),str(key))
    def trusted_client(version=ssl.TLSVersion.TLSv1_3):
        ctx = tls_context(ssl.PROTOCOL_TLS_CLIENT,version)
        ctx.load_verify_locations(cadata=ca_pem.decode("ascii"))
        assert ctx.check_hostname and ctx.verify_mode == ssl.CERT_REQUIRED
        return ctx
    return server,trusted_client,ca_pem,leaf


def recv_exact(sock,n):
    chunks = bytearray()
    while len(chunks)<n:
        block = sock.recv(min(n-len(chunks),65536))
        if not block:
            raise EOFError("Unexpected end of stream")
        chunks.extend(block)
    return bytes(chunks)


def send_frame(sock,data):
    if not 0<len(data)<=MAX_FRAME:
        raise ValueError("Invalid frame size")
    sock.sendall(struct.pack("!I",len(data))+data)


def recv_frame(sock):
    size = struct.unpack("!I",recv_exact(sock,4))[0]
    if not 0<size<=MAX_FRAME:
        raise ValueError("Invalid frame size")
    return recv_exact(sock,size)


class Receiver:
    def __init__(self,key,experiment_id):
        self.key = key
        self.experiment_id = experiment_id
        self.seen = set()  # same receiver state across demo connections

    def process(self,data):
        records = json.loads(data)
        if not isinstance(records,list) or not 1<=len(records)<=2000:
            raise ValueError("Invalid batch")
        results = {"accepted":0,"invalid_signature":0,"duplicate":0,"malformed":0}
        for obj in records:
            try:
                p = obj["payload"]
                sig = base64.b64decode(obj["signature_base64"],validate=True)
                self.key.verify(sig,encode(p),ALGO)
                if p["experiment_id"]!=self.experiment_id or p["schema"]!="gps-record-v1":
                    raise ValueError("Wrong context")
                row_id = int(p["row_id"])
            except InvalidSignature:
                results["invalid_signature"]+=1
                continue
            except (KeyError,TypeError,ValueError):
                results["malformed"]+=1
                continue
            if row_id in self.seen:
                results["duplicate"]+=1
            else:
                self.seen.add(row_id)
                results["accepted"]+=1
        return dict(results,received_records=len(records),
                    received_payload_sha256=hashlib.sha256(data).hexdigest())


def exchange(server_ctx,client_ctx,hostname,receiver,records=None):
    """One real TCP connection on loopback, no external network access."""
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener:
        listener.bind((HOST,0))
        listener.listen(1)
        listener.settimeout(TIMEOUT)
        port = listener.getsockname()[1]
        def serve():
            raw,_ = listener.accept()
            with raw:
                raw.settimeout(TIMEOUT)
                try:
                    with server_ctx.wrap_socket(raw,server_side=True) as tls:
                        data = recv_frame(tls)
                        reply = receiver.process(data)
                        send_frame(tls,encode(reply))
                        return {"version":tls.version(),"cipher":tls.cipher()[0],"error":""}
                except (ssl.SSLError,EOFError,ConnectionError,OSError) as e:
                    return {"error":type(e).__name__+": "+str(e)}
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(serve)
            start = time.perf_counter()
            try:
                with socket.create_connection((HOST,port),timeout=TIMEOUT) as raw:
                    with client_ctx.wrap_socket(raw,server_hostname=hostname) as tls:
                        handshake_ms = (time.perf_counter()-start)*1000
                        if records is None:
                            # Negative handshake test must never reach this branch.
                            raise RuntimeError("Unexpected successful handshake")
                        data = encode(records)
                        transfer_start = time.perf_counter()
                        send_frame(tls,data)
                        answer = json.loads(recv_frame(tls))
                        elapsed = time.perf_counter()-transfer_start
                        result = dict(handshake_ok=True,tls_version=tls.version(),
                                      cipher=tls.cipher()[0],handshake_ms=handshake_ms,
                                      application_bytes=len(data),batch_roundtrip_ms=elapsed*1000,
                                      effective_application_bytes_per_sec=len(data)/max(elapsed,1e-9),
                                      sha256_match=answer["received_payload_sha256"]==hashlib.sha256(data).hexdigest(),
                                      **answer)
            except ssl.SSLError as e:
                result = dict(handshake_ok=False,error_type=type(e).__name__,error=str(e))
            server_result = future.result(timeout=TIMEOUT+2)
            return dict(result,server_error=server_result.get("error",""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root",type=Path,
                        default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--ecdsa-dir",type=Path,default=None)
    args = parser.parse_args()
    out = args.project_root/"cybersecurity"/"output"
    if not ssl.HAS_TLSv1_3:
        raise RuntimeError("Current Python/OpenSSL does not support TLS 1.3")
    complete = [p for p in out.glob("ecdsa_*") if p.is_dir() and
                all((p/n).is_file() for n in ["signed_gps_records.jsonl","ecdsa_public_key.pem","ecdsa_experiment_report.csv"])]
    source = args.ecdsa_dir or max(complete,key=lambda p:p.stat().st_mtime,default=None)
    if source is None:
        raise FileNotFoundError("Run the ECDSA experiment first")
    with (source/"ecdsa_experiment_report.csv").open(newline="",encoding="utf-8") as f:
        report = next(csv.DictReader(f))
    pub_bytes = (source/"ecdsa_public_key.pem").read_bytes()
    if hashlib.sha256(pub_bytes).hexdigest()!=report["public_pem_sha256"]:
        raise ValueError("Local signing public key does not match experiment report")
    pub = serialization.load_pem_public_key(pub_bytes)
    if not isinstance(pub,ec.EllipticCurvePublicKey) or pub.curve.name!="secp256r1":
        raise ValueError("Expected trusted local P-256 signing key")
    records=[]
    with (source/"signed_gps_records.jsonl").open(encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
            if len(records)==1100:
                break
    if len(records)!=1100:
        raise ValueError("Need at least 1,100 original signed records")
    for r in records:
        pub.verify(base64.b64decode(r["signature_base64"],validate=True),encode(r["payload"]),ALGO)
        if r["payload"]["experiment_id"]!=report["experiment_id"]:
            raise ValueError("Signing experiment mismatch")
    print("TLS 1.3 SECURE TELEMETRY EVALUATION",flush=True)
    print("ECDSA source:",source.name,flush=True)
    print("Host: loopback only; no GPS data sent outside this computer",flush=True)
    server,trusted_client,ca_pem,leaf = make_contexts()
    receiver = Receiver(pub,report["experiment_id"])
    tests=[]
    def run(name,ctx,host,rows=None,expected_accept=None,expected_bad=0,expected_dup=0):
        r = exchange(server,ctx,host,receiver,rows)
        if rows is None:
            passed = not r["handshake_ok"]
        else:
            passed = (r["handshake_ok"] and r.get("tls_version")=="TLSv1.3" and
                      r.get("sha256_match") and r.get("accepted")==expected_accept and
                      r.get("invalid_signature")==expected_bad and r.get("duplicate")==expected_dup and
                      r.get("malformed")==0 and r.get("received_records")==len(rows))
        tests.append(dict(test=name,passed=bool(passed),**r))
        if rows is None:
            print(f"{name}: {'REJECTED as expected' if passed else 'FAILED'}",flush=True)
        elif r["handshake_ok"]:
            print(f"{name}: {r['tls_version']} / {r['cipher']}; "
                  f"accepted={r['accepted']}, invalid_signatures={r['invalid_signature']}, "
                  f"duplicates={r['duplicate']}, hash_match={r['sha256_match']}",flush=True)
        else:
            print(f"{name}: handshake failed: {r.get('error')}",flush=True)
    run("original_signed_batch",trusted_client(),SERVER_NAME,records[:1000],1000)
    run("duplicate_replay_new_connection",trusted_client(),SERVER_NAME,records[:100],0,expected_dup=100)
    tampered = json.loads(json.dumps(records[1000:]))
    for r in tampered:
        r["payload"]["timestamp_utc"] += "TAMPERED"
    run("post_signing_timestamp_tamper",trusted_client(),SERVER_NAME,tampered,0,expected_bad=100)
    run("fresh_untampered_control",trusted_client(),SERVER_NAME,records[1000:],100)
    run("untrusted_certificate",tls_context(ssl.PROTOCOL_TLS_CLIENT),SERVER_NAME)
    run("hostname_mismatch",trusted_client(),"wrong.invalid")
    run("TLS_1_2_only_client",trusted_client(ssl.TLSVersion.TLSv1_2),SERVER_NAME)
    run_dir = out/("tls13_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True,exist_ok=False)
    columns=["test","passed"]+sorted(set().union(*(row.keys() for row in tests))-{"test","passed"})
    with (run_dir/"tls13_test_results.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(tests)
    (run_dir/"tls_demo_ca_public.pem").write_bytes(ca_pem)
    (run_dir/"tls_demo_server_public.pem").write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    (run_dir/"tls13_experiment_settings.json").write_text(json.dumps(dict(
        transport="TCP loopback on 127.0.0.1",protocol="TLSv1.3 only",
        server_auth="local ephemeral CA and hostname verification",
        client_auth="application-layer ECDSA record verification, not mutual TLS",
        source_ecdsa_directory=source.name,source_signer_public_pem_sha256=report["public_pem_sha256"],
        openssl=ssl.OPENSSL_VERSION,duplicate_state="in memory across connections during demo only",
        measurement_scope="local loopback, includes receiver signature verification and response",
        tests_passed=sum(r["passed"] for r in tests),tests_total=len(tests)),indent=2),encoding="utf-8")
    print("\nTLS 1.3 EVALUATION COMPLETE")
    print(f"Tests passed: {sum(r['passed'] for r in tests)}/{len(tests)}")
    first=tests[0]
    if first.get("handshake_ok"):
        print(f"Handshake: {first['handshake_ms']:.3f} ms")
        print(f"Batch round-trip: {first['batch_roundtrip_ms']:.3f} ms")
        print(f"Application bytes: {first['application_bytes']}")
    print("Outputs:",run_dir)
    print("Local proof of concept only; not production PKI, durable replay state or sensor authenticity.")
    if not all(r["passed"] for r in tests):
        raise SystemExit(1)


if __name__=="__main__":
    main()
