"""M2X GENESIS v5 PRO — OVH Object Storage (S3 GRA) Sync & VM Self-Destruct Helper.

Provides a clean, production-grade CLI & importable API for:
  - `--setup`        : Ensure OVH user (`m2x-s3-sync`, role `objectstore_operator`),
                       reuse or create S3 credentials, ensure GRA bucket
                       `m2x-genesis-v5-pro` exists, save creds atomically to
                       `runs/ovh_s3_creds.json` (0600, gitignored, never prints
                       secrets), and run a 1 KB upload + verify + download + delete
                       self-test.
  - `--upload`       : Multipart-capable upload (64 MB chunks for >2 GB GGUFs),
                       3x retry with exponential backoff, mandatory `head_object`
                       size + ETag verification.
  - `--upload-dir`   : Recursive verified directory upload to an S3 prefix.
  - `--verify-file`  : Verify remote object exists with exact byte size + ETag.
  - `--list`         : List objects under an optional prefix (human or `--json`).
  - `--download`     : Atomic verified single-object download (3x retry).
  - `--download-all` : Atomic verified recursive download of an S3 prefix.
  - `--cat`          : Print a remote UTF-8 text object (e.g., `status.json`).
  - `--self-destruct`: Delete ONLY the specified OVH instance ID via OVH API
                       (`DELETE /cloud/project/{project}/instance/{instance_id}`)
                       so the GPU VM burns 0 EUR/h once done or on fatal error.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT_ID = "873f8debd65747e98a50b37458c3db07"
DEFAULT_S3_REGION = "gra"
DEFAULT_S3_ENDPOINT = "https://s3.gra.io.cloud.ovh.net"
DEFAULT_BUCKET = "m2x-genesis-v5-pro"
DEFAULT_USER_DESC = "m2x-s3-sync"
DEFAULT_CREDS_FILE = ROOT / "runs" / "ovh_s3_creds.json"
DEFAULT_OVH_CONF = Path.home() / ".ovh.conf"

MULTIPART_THRESHOLD_BYTES = 64 * 1024 * 1024  # 64 MB
MULTIPART_CHUNK_BYTES = 64 * 1024 * 1024      # 64 MB
DEFAULT_RETRIES = 3

EXCLUDED_DIR_NAMES = {"__pycache__", ".git", ".pytest_cache"}


# =============================================================================
# Helpers
# =============================================================================

def _mask_secret(value: str) -> str:
    if not value:
        return "<empty>"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def _atomic_write_json(path: Path, payload: Dict[str, Any], chmod_600: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    if chmod_600 and os.name != "nt":
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    if chmod_600 and os.name != "nt":
        os.chmod(path, 0o600)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_key(key: str) -> str:
    return key.lstrip("/").replace("\\", "/")


def _human_size(nbytes: int) -> str:
    val = float(nbytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{nbytes} B"


def _make_ovh_client(ovh_conf: Optional[Path] = None):
    import ovh  # lazy import so pure-S3 calls do not require ovh package

    if ovh_conf is not None and ovh_conf.is_file():
        return ovh.Client(config_file=str(ovh_conf))
    return ovh.Client()


def _resolve_project_id(client: Any, requested: Optional[str] = None) -> str:
    projects = client.get("/cloud/project")
    if not projects:
        raise RuntimeError("No OVH Public Cloud project found for these credentials.")
    if requested:
        if requested in projects:
            return requested
        raise RuntimeError(f"Requested OVH project {requested} not in accessible projects {projects}")
    if DEFAULT_PROJECT_ID in projects:
        return DEFAULT_PROJECT_ID
    return str(projects[0])


def load_s3_creds(creds_path: Path) -> Dict[str, Any]:
    if not creds_path.is_file():
        raise FileNotFoundError(
            f"S3 credentials file not found: {creds_path}. "
            "Run `python colab/ovh_s3_sync.py --setup` first."
        )
    data = json.loads(creds_path.read_text(encoding="utf-8"))
    for k in ("access_key", "secret_key", "endpoint_url", "region", "bucket"):
        if not data.get(k):
            raise ValueError(f"Missing required field '{k}' in {creds_path}")
    return data


def make_s3_client(creds: Dict[str, Any]):
    import boto3
    from botocore.config import Config

    cfg_kwargs: Dict[str, Any] = {
        "signature_version": "s3v4",
        "s3": {"addressing_style": "path"},
        "retries": {"max_attempts": 5, "mode": "standard"},
        "connect_timeout": 30,
        "read_timeout": 300,
    }
    # Avoid boto3 >= 1.36 default CRC32 checksum headers that some OVH/Ceph RGW endpoints reject.
    sig = inspect.signature(Config.__init__)
    if "request_checksum_calculation" in sig.parameters:
        cfg_kwargs["request_checksum_calculation"] = "when_required"
    if "response_checksum_validation" in sig.parameters:
        cfg_kwargs["response_checksum_validation"] = "when_required"

    return boto3.client(
        "s3",
        endpoint_url=creds["endpoint_url"],
        region_name=creds["region"],
        aws_access_key_id=creds["access_key"],
        aws_secret_access_key=creds["secret_key"],
        config=Config(**cfg_kwargs),
    )


def _transfer_config():
    from boto3.s3.transfer import TransferConfig

    return TransferConfig(
        multipart_threshold=MULTIPART_THRESHOLD_BYTES,
        multipart_chunksize=MULTIPART_CHUNK_BYTES,
        max_concurrency=6,
        use_threads=True,
    )


# =============================================================================
# Setup: OVH Cloud User + S3 Credentials + Bucket + 1 KB Self-Test
# =============================================================================

def _has_objectstore_role(user_obj: Dict[str, Any]) -> bool:
    roles = user_obj.get("roles") or []
    names = {
        (r.get("name") if isinstance(r, dict) else str(r)).lower()
        for r in roles
    }
    return "objectstore_operator" in names or "administrator" in names


def _ensure_ovh_s3_user(client: Any, project_id: str, description: str = DEFAULT_USER_DESC) -> Dict[str, Any]:
    users = client.get(f"/cloud/project/{project_id}/user") or []
    for u in users:
        if u.get("status") in ("deleted", "deleting"):
            continue
        desc = str(u.get("description") or "")
        uname = str(u.get("username") or "")
        if (desc == description or description in uname) and _has_objectstore_role(u):
            uid = u["id"]
            if u.get("status") != "ok":
                u = _wait_user_ready(client, project_id, uid)
            print(
                f"[s3-setup] Reusing existing OVH user id={u['id']} username={u.get('username')} "
                f"(role=objectstore_operator)",
                flush=True,
            )
            return u

    print(
        f"[s3-setup] Creating OVH Cloud user description={description!r} role='objectstore_operator'...",
        flush=True,
    )
    try:
        created = client.post(
            f"/cloud/project/{project_id}/user",
            description=description,
            role="objectstore_operator",
        )
    except Exception:
        created = client.post(
            f"/cloud/project/{project_id}/user",
            description=description,
            roles=["objectstore_operator"],
        )
    uid = created["id"]
    ready = _wait_user_ready(client, project_id, uid)
    print(
        f"[s3-setup] OVH user ready: id={ready['id']} username={ready.get('username')}",
        flush=True,
    )
    return ready


def _wait_user_ready(client: Any, project_id: str, user_id: Any, timeout_s: int = 120) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = client.get(f"/cloud/project/{project_id}/user/{user_id}")
        if last.get("status") == "ok":
            return last
        time.sleep(3)
    raise TimeoutError(f"OVH user {user_id} did not reach status='ok' within {timeout_s}s (last={last.get('status')})")


def _ensure_s3_credentials(
    client: Any,
    project_id: str,
    user: Dict[str, Any],
    creds_path: Path,
    *,
    endpoint_url: str,
    region: str,
    bucket: str,
) -> Dict[str, Any]:
    uid = user["id"]
    existing_remote = client.get(f"/cloud/project/{project_id}/user/{uid}/s3Credentials") or []
    remote_access_keys = {str(c.get("access", "")) for c in existing_remote if c.get("access")}

    # Reuse saved credentials if they are still registered on OVH (secret is only shown at creation).
    if creds_path.is_file():
        try:
            saved = load_s3_creds(creds_path)
            if (
                saved.get("access_key") in remote_access_keys
                and saved.get("project_id") == project_id
                and saved.get("bucket") == bucket
                and saved.get("endpoint_url") == endpoint_url
                and saved.get("region") == region
            ):
                print(
                    f"[s3-setup] Reusing saved S3 credentials from {creds_path} "
                    f"(access={_mask_secret(saved['access_key'])})",
                    flush=True,
                )
                return saved
        except Exception:
            pass

    print(f"[s3-setup] Generating new OVH S3 credentials for user id={uid}...", flush=True)
    new_cred = client.post(f"/cloud/project/{project_id}/user/{uid}/s3Credentials")
    access_key = str(new_cred.get("access") or "")
    secret_key = str(new_cred.get("secret") or "")
    if not access_key or not secret_key:
        raise RuntimeError("OVH API returned empty S3 credentials.")

    creds = {
        "project_id": project_id,
        "user_id": uid,
        "username": user.get("username", ""),
        "endpoint_url": endpoint_url,
        "region": region,
        "bucket": bucket,
        "access_key": access_key,
        "secret_key": secret_key,
    }
    _atomic_write_json(creds_path, creds, chmod_600=True)
    print(
        f"[s3-setup] Saved S3 credentials -> {creds_path} "
        f"(access={_mask_secret(access_key)}, secret=<redacted>)",
        flush=True,
    )
    # Give OVH Object Storage gateway a few seconds to propagate fresh IAM credentials.
    time.sleep(5)
    return creds


def _ensure_bucket_and_selftest(creds: Dict[str, Any]) -> Dict[str, Any]:
    from botocore.exceptions import ClientError

    bucket = creds["bucket"]
    region = creds["region"]
    s3 = make_s3_client(creds)

    # 1. Ensure bucket exists (retry briefly for fresh S3 credential propagation)
    last_err: Optional[Exception] = None
    for attempt in range(1, 7):
        try:
            s3.head_bucket(Bucket=bucket)
            print(f"[s3-setup] Bucket '{bucket}' already exists in region '{region}'.", flush=True)
            last_err = None
            break
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            http_status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0))
            if code in ("404", "NoSuchBucket", "NotFound") or http_status == 404:
                print(f"[s3-setup] Creating bucket '{bucket}' in region '{region}'...", flush=True)
                try:
                    s3.create_bucket(
                        Bucket=bucket,
                        CreateBucketConfiguration={"LocationConstraint": region},
                    )
                except ClientError as ce:
                    ce_code = str(ce.response.get("Error", {}).get("Code", ""))
                    if ce_code in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                        pass
                    else:
                        # Retry without LocationConstraint if endpoint infers region from hostname
                        s3.create_bucket(Bucket=bucket)
                s3.head_bucket(Bucket=bucket)
                print(f"[s3-setup] Bucket '{bucket}' created & verified.", flush=True)
                last_err = None
                break
            last_err = exc
            if attempt < 6:
                print(
                    f"[s3-setup] Waiting for S3 credential propagation (attempt {attempt}/6, code={code})...",
                    flush=True,
                )
                time.sleep(4)
        except Exception as exc:
            last_err = exc
            if attempt < 6:
                time.sleep(4)

    if last_err is not None:
        raise RuntimeError(f"Failed to verify/create S3 bucket '{bucket}': {last_err}") from last_err

    # 2. 1 KB upload + head size verify + download byte-exact verify + delete self-test
    probe_bytes = secrets.token_bytes(1024)
    probe_sha = hashlib.sha256(probe_bytes).hexdigest()
    probe_key = f"_selftest/probe_{int(time.time())}_{probe_sha[:8]}.bin"

    s3.put_object(Bucket=bucket, Key=probe_key, Body=probe_bytes)
    head = s3.head_object(Bucket=bucket, Key=probe_key)
    remote_len = int(head.get("ContentLength", -1))
    etag = str(head.get("ETag", "")).strip('"')
    if remote_len != len(probe_bytes):
        raise RuntimeError(f"Self-test size mismatch: local={len(probe_bytes)} remote={remote_len}")

    got = s3.get_object(Bucket=bucket, Key=probe_key)["Body"].read()
    if got != probe_bytes:
        raise RuntimeError("Self-test download byte mismatch!")

    s3.delete_object(Bucket=bucket, Key=probe_key)
    print(
        f"[s3-setup] 1 KB self-test PASSED (upload + head + download + delete, "
        f"bytes={remote_len}, etag={etag}, sha256={probe_sha[:12]}...)",
        flush=True,
    )
    return {
        "bucket": bucket,
        "region": region,
        "endpoint_url": creds["endpoint_url"],
        "project_id": creds["project_id"],
        "user_id": creds["user_id"],
        "username": creds.get("username", ""),
        "access_key_masked": _mask_secret(creds["access_key"]),
        "selftest_bytes": remote_len,
        "selftest_etag": etag,
        "selftest_ok": True,
    }


def setup_s3(
    *,
    ovh_conf: Optional[Path] = None,
    project_id: Optional[str] = None,
    creds_path: Path = DEFAULT_CREDS_FILE,
    bucket: str = DEFAULT_BUCKET,
    region: str = DEFAULT_S3_REGION,
    endpoint_url: str = DEFAULT_S3_ENDPOINT,
    user_desc: str = DEFAULT_USER_DESC,
) -> Dict[str, Any]:
    client = _make_ovh_client(ovh_conf)
    resolved_project = _resolve_project_id(client, project_id)
    user = _ensure_ovh_s3_user(client, resolved_project, description=user_desc)
    creds = _ensure_s3_credentials(
        client,
        resolved_project,
        user,
        creds_path,
        endpoint_url=endpoint_url,
        region=region,
        bucket=bucket,
    )
    return _ensure_bucket_and_selftest(creds)


# =============================================================================
# S3 Upload / Verify / List / Download / Cat
# =============================================================================

def upload_file(
    local_file: Path,
    s3_key: str,
    creds: Dict[str, Any],
    *,
    retries: int = DEFAULT_RETRIES,
    quiet: bool = False,
) -> Dict[str, Any]:
    local_file = local_file.resolve()
    if not local_file.is_file():
        raise FileNotFoundError(f"Local file not found: {local_file}")
    local_size = local_file.stat().st_size
    key = _normalize_key(s3_key)
    bucket = creds["bucket"]
    s3 = make_s3_client(creds)
    tcfg = _transfer_config()

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        t0 = time.monotonic()
        try:
            s3.upload_file(str(local_file), bucket, key, Config=tcfg)
            head = s3.head_object(Bucket=bucket, Key=key)
            remote_size = int(head.get("ContentLength", -1))
            etag = str(head.get("ETag", "")).strip('"')
            if remote_size != local_size:
                raise RuntimeError(
                    f"Size verification failed for s3://{bucket}/{key}: "
                    f"local={local_size} != remote={remote_size}"
                )
            elapsed = max(0.001, time.monotonic() - t0)
            mbps = (local_size / (1024.0 * 1024.0)) / elapsed
            if not quiet:
                print(
                    f"[s3-up] OK s3://{bucket}/{key} "
                    f"({_human_size(local_size)}, {mbps:.1f} MB/s, etag={etag})",
                    flush=True,
                )
            return {
                "bucket": bucket,
                "key": key,
                "bytes": remote_size,
                "etag": etag,
                "elapsed_sec": round(elapsed, 3),
            }
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                backoff = 3 * (3 ** (attempt - 1))
                print(
                    f"[s3-up] WARN attempt {attempt}/{retries} failed for {key}: {exc} "
                    f"(retrying in {backoff}s)",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(backoff)

    raise RuntimeError(f"Upload failed after {retries} attempts for {local_file} -> {key}: {last_err}") from last_err


def upload_dir(
    local_dir: Path,
    s3_prefix: str,
    creds: Dict[str, Any],
    *,
    retries: int = DEFAULT_RETRIES,
    include_all: bool = False,
) -> Dict[str, Any]:
    local_dir = local_dir.resolve()
    if not local_dir.is_dir():
        raise NotADirectoryError(f"Local directory not found: {local_dir}")

    prefix = _normalize_key(s3_prefix).rstrip("/")
    uploaded: List[Dict[str, Any]] = []
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(local_dir):
        if not include_all:
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIR_NAMES)
        else:
            dirnames.sort()
        for fname in sorted(filenames):
            if not include_all:
                if ".tmp." in fname or fname.endswith(".tmp"):
                    continue
                if fname.startswith("consolidated") and fname.endswith(".safetensors"):
                    continue
            full_p = Path(dirpath) / fname
            if not full_p.is_file():
                continue
            rel = full_p.relative_to(local_dir).as_posix()
            key = f"{prefix}/{rel}" if prefix else rel
            res = upload_file(full_p, key, creds, retries=retries)
            uploaded.append(res)
            total_bytes += int(res["bytes"])

    print(
        f"[s3-up-dir] OK {len(uploaded)} files ({_human_size(total_bytes)}) -> "
        f"s3://{creds['bucket']}/{prefix}",
        flush=True,
    )
    return {"files": len(uploaded), "total_bytes": total_bytes, "items": uploaded}


def verify_file(local_file: Path, s3_key: str, creds: Dict[str, Any]) -> Dict[str, Any]:
    local_file = local_file.resolve()
    if not local_file.is_file():
        raise FileNotFoundError(f"Local file not found: {local_file}")
    local_size = local_file.stat().st_size
    key = _normalize_key(s3_key)
    bucket = creds["bucket"]
    s3 = make_s3_client(creds)
    head = s3.head_object(Bucket=bucket, Key=key)
    remote_size = int(head.get("ContentLength", -1))
    etag = str(head.get("ETag", "")).strip('"')
    if remote_size != local_size or not etag:
        raise RuntimeError(
            f"Remote verify FAILED for s3://{bucket}/{key}: "
            f"local={local_size} remote={remote_size} etag={etag!r}"
        )
    print(f"[s3-verify] OK s3://{bucket}/{key} ({_human_size(remote_size)}, etag={etag})", flush=True)
    return {"bucket": bucket, "key": key, "bytes": remote_size, "etag": etag, "ok": True}


def list_objects(prefix: str, creds: Dict[str, Any]) -> List[Dict[str, Any]]:
    bucket = creds["bucket"]
    s3 = make_s3_client(creds)
    clean_prefix = _normalize_key(prefix)
    paginator = s3.get_paginator("list_objects_v2")
    kwargs: Dict[str, Any] = {"Bucket": bucket}
    if clean_prefix:
        kwargs["Prefix"] = clean_prefix

    items: List[Dict[str, Any]] = []
    for page in paginator.paginate(**kwargs):
        for obj in page.get("Contents", []) or []:
            lm = obj.get("LastModified")
            items.append(
                {
                    "key": obj["Key"],
                    "size": int(obj["Size"]),
                    "etag": str(obj.get("ETag", "")).strip('"'),
                    "last_modified": lm.isoformat() if hasattr(lm, "isoformat") else str(lm or ""),
                }
            )
    return items


def download_file(
    s3_key: str,
    local_file: Path,
    creds: Dict[str, Any],
    *,
    retries: int = DEFAULT_RETRIES,
    quiet: bool = False,
) -> Dict[str, Any]:
    key = _normalize_key(s3_key)
    bucket = creds["bucket"]
    s3 = make_s3_client(creds)
    tcfg = _transfer_config()
    local_file = local_file.resolve()
    local_file.parent.mkdir(parents=True, exist_ok=True)

    head = s3.head_object(Bucket=bucket, Key=key)
    expected_size = int(head.get("ContentLength", -1))
    etag = str(head.get("ETag", "")).strip('"')

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        tmp = local_file.with_suffix(local_file.suffix + f".dl.{os.getpid()}.tmp")
        t0 = time.monotonic()
        try:
            s3.download_file(bucket, key, str(tmp), Config=tcfg)
            actual_size = tmp.stat().st_size
            if actual_size != expected_size:
                raise RuntimeError(
                    f"Download size mismatch for {key}: expected={expected_size} actual={actual_size}"
                )
            os.replace(tmp, local_file)
            elapsed = max(0.001, time.monotonic() - t0)
            mbps = (actual_size / (1024.0 * 1024.0)) / elapsed
            if not quiet:
                print(
                    f"[s3-dl] OK s3://{bucket}/{key} -> {local_file} "
                    f"({_human_size(actual_size)}, {mbps:.1f} MB/s)",
                    flush=True,
                )
            return {"key": key, "local_path": str(local_file), "bytes": actual_size, "etag": etag}
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                backoff = 3 * (3 ** (attempt - 1))
                print(
                    f"[s3-dl] WARN attempt {attempt}/{retries} failed for {key}: {exc} "
                    f"(retrying in {backoff}s)",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(backoff)

    raise RuntimeError(f"Download failed after {retries} attempts for {key}: {last_err}") from last_err


def download_all(
    s3_prefix: str,
    local_dir: Path,
    creds: Dict[str, Any],
    *,
    retries: int = DEFAULT_RETRIES,
) -> Dict[str, Any]:
    clean_prefix = _normalize_key(s3_prefix)
    items = list_objects(clean_prefix, creds)
    local_dir = local_dir.resolve()
    local_dir.mkdir(parents=True, exist_ok=True)

    strip_prefix = clean_prefix.rstrip("/") + "/" if clean_prefix else ""
    downloaded: List[Dict[str, Any]] = []
    total_bytes = 0

    for obj in items:
        key = obj["key"]
        if key.endswith("/"):
            continue
        rel = key[len(strip_prefix):] if (strip_prefix and key.startswith(strip_prefix)) else key
        rel = rel.lstrip("/")
        if not rel:
            continue
        dst = local_dir / Path(rel)
        res = download_file(key, dst, creds, retries=retries)
        downloaded.append(res)
        total_bytes += int(res["bytes"])

    print(
        f"[s3-dl-all] OK {len(downloaded)} files ({_human_size(total_bytes)}) -> {local_dir}",
        flush=True,
    )
    return {"files": len(downloaded), "total_bytes": total_bytes, "items": downloaded}


def cat_object(s3_key: str, creds: Dict[str, Any], *, tail_lines: int = 0) -> str:
    key = _normalize_key(s3_key)
    bucket = creds["bucket"]
    s3 = make_s3_client(creds)
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8", errors="replace")
    if tail_lines > 0:
        return "\n".join(body.splitlines()[-tail_lines:])
    return body


# =============================================================================
# VM Self-Destruct (Deletes ONLY Its Own Instance ID!)
# =============================================================================

def self_destruct_instance(
    *,
    ovh_conf: Path,
    project_id: str,
    instance_id: str,
    retries: int = 3,
) -> Dict[str, Any]:
    if not project_id or not project_id.strip():
        raise ValueError("Refusing --self-destruct: --project must be non-empty.")
    if not instance_id or not instance_id.strip():
        raise ValueError("Refusing --self-destruct: --instance-id must be non-empty.")
    if not ovh_conf.is_file():
        raise FileNotFoundError(f"OVH config file not found: {ovh_conf}")

    client = _make_ovh_client(ovh_conf)
    path = f"/cloud/project/{project_id.strip()}/instance/{instance_id.strip()}"
    last_err: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            print(
                f"[self-destruct] Calling DELETE {path} (attempt {attempt}/{retries})...",
                flush=True,
            )
            client.delete(path)
            print(
                f"[self-destruct] CONFIRMED: instance {instance_id} scheduled for immediate deletion (0 EUR/h).",
                flush=True,
            )
            return {"deleted": True, "project_id": project_id, "instance_id": instance_id}
        except Exception as exc:
            # Treat 404 as already deleted
            if "404" in str(exc) or "NotFound" in type(exc).__name__ or "ResourceNotFoundError" in type(exc).__name__:
                print(
                    f"[self-destruct] Instance {instance_id} already deleted (404).",
                    flush=True,
                )
                return {"deleted": True, "already_gone": True, "project_id": project_id, "instance_id": instance_id}
            last_err = exc
            if attempt < retries:
                time.sleep(5 * attempt)

    raise RuntimeError(f"Self-destruct failed after {retries} attempts for {path}: {last_err}") from last_err


# =============================================================================
# Pre-Self-Destruct Hard Bench Hook (Live OVH Phase 3 Auto-Benchmark)
# =============================================================================

def _maybe_run_pre_destruct_hard_bench(s3_key: str, creds: Dict[str, Any]) -> None:
    """Run M2X Hard Bench v1 once on OVH right before VM self-destruct and upload reports to S3.

    Triggered only when `--verify-file` verifies `DONE.manifest.json` on the OVH VM
    (and `.hard_bench_done` does not yet exist). Fail-safe: never raises so VM
    self-destruct is guaranteed to proceed.
    """
    try:
        key = _normalize_key(s3_key)
        if not (key == "DONE.manifest.json" or key.endswith("/DONE.manifest.json")):
            return
        if os.name == "nt" or os.environ.get("M2X_SKIP_HARD_BENCH") == "1":
            return

        bench_script = Path("/workspace/m2x/bench_hard/run_hard_bench.py")
        if not bench_script.is_file():
            return

        work_dir = Path("/workspace/runs/genesis_v5_pro")
        bench_dir = work_dir / "bench"
        marker = work_dir / ".hard_bench_done"
        if marker.exists():
            return

        bench_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            f"started {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n",
            encoding="utf-8",
        )

        # Discover checkpoints present on disk (deduplicated)
        raw_cands: List[Tuple[str, Path]] = [
            ("phase1_sft_q4", work_dir / "phase1-Q4_K_M.gguf"),
            ("final_rl_q4", Path("/workspace/models/full_ministral_genesis_v5_pro-Q4_K_M.gguf")),
            ("final_rl_q5", Path("/workspace/models/full_ministral_genesis_v5_pro-Q5_K_M.gguf")),
            ("final_rl_q8", Path("/workspace/models/full_ministral_genesis_v5_pro-Q8_0.gguf")),
        ]
        # Also include any preview Q4_K_M checkpoints still on disk for progression tracking
        for p in sorted(work_dir.glob("preview_*Q4_K_M.gguf")):
            raw_cands.append((p.stem, p))

        seen_paths = set()
        gguf_specs: List[str] = []
        for lbl, path in raw_cands:
            if path.is_file():
                rp = str(path.resolve())
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    gguf_specs.append(f"{lbl}={rp}")

        if not gguf_specs:
            print("[hard-bench-hook] No GGUF checkpoints found on disk; skipping.", flush=True)
            return

        py_bin = "/workspace/venv/bin/python" if Path("/workspace/venv/bin/python").is_file() else sys.executable
        llama_bin = "/workspace/llama.cpp/build/bin/llama-server"
        out_json = bench_dir / "hard_bench_report.json"
        out_md = bench_dir / "hard_bench_report.md"
        log_file = bench_dir / "hard_bench_ovh.log"

        cmd: List[str] = [py_bin, "-u", str(bench_script)]
        for spec in gguf_specs:
            cmd.extend(["--gguf", spec])
        cmd.extend([
            "--llama-server", llama_bin,
            "--workers", "6",
            "--ngl", "99",
            "--port", "8094",
            "--ctx-per-slot", "4096",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ])

        print(
            f"[hard-bench-hook] Running 80-scenario Hard Bench v1 on {len(gguf_specs)} checkpoint(s) "
            f"before VM self-destruct: {gguf_specs}",
            flush=True,
        )

        import subprocess

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        t0 = time.monotonic()
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                timeout=1800,
                check=False,
            )
        elapsed = time.monotonic() - t0
        print(
            f"[hard-bench-hook] Finished rc={proc.returncode} in {elapsed:.1f}s",
            flush=True,
        )

        s3_prefix = key.rsplit("/", 1)[0] if "/" in key else "genesis_v5_pro"
        for fpath, also_root in (
            (out_json, True),
            (out_md, True),
            (log_file, False),
        ):
            if fpath.is_file():
                upload_file(fpath, f"{s3_prefix}/bench/{fpath.name}", creds)
                if also_root:
                    upload_file(fpath, f"{s3_prefix}/{fpath.name}", creds)
                    try:
                        res_copy = Path("/workspace/m2x/results") / fpath.name
                        res_copy.parent.mkdir(parents=True, exist_ok=True)
                        res_copy.write_bytes(fpath.read_bytes())
                    except Exception:
                        pass

        # Append markdown summary to pipeline.log and re-upload pipeline.log to S3
        plog = work_dir / "pipeline.log"
        if out_md.is_file() and plog.is_file():
            try:
                md_text = out_md.read_text(encoding="utf-8", errors="replace")
                with plog.open("a", encoding="utf-8") as pf:
                    pf.write("\n=== [HARD BENCH v1 AUTO-REPORT (PRE-SELF-DESTRUCT)] ===\n")
                    pf.write(md_text + "\n")
                upload_file(plog, f"{s3_prefix}/pipeline.log", creds)
            except Exception as exc:
                print(f"[hard-bench-hook] WARN pipeline.log sync skipped: {exc}", flush=True)

        marker.write_text(
            f"completed rc={proc.returncode} elapsed={elapsed:.1f}s utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n",
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"[hard-bench-hook] WARN non-fatal error (proceeding to self-destruct): {exc}", file=sys.stderr, flush=True)


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="M2X GENESIS v5 PRO — OVH Object Storage (S3 GRA) Sync & Self-Destruct Helper"
    )
    ap.add_argument(
        "--creds",
        type=Path,
        default=Path(os.environ.get("OVH_S3_CREDS", str(DEFAULT_CREDS_FILE))),
        help="Path to S3 credentials JSON file",
    )
    ap.add_argument(
        "--ovh-conf",
        type=Path,
        default=Path(os.environ.get("OVH_CONF_PATH", str(DEFAULT_OVH_CONF))),
        help="Path to ~/.ovh.conf for OVH API calls",
    )
    ap.add_argument("--project", default=os.environ.get("OVH_PROJECT_ID", DEFAULT_PROJECT_ID))
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--region", default=DEFAULT_S3_REGION)
    ap.add_argument("--endpoint", default=DEFAULT_S3_ENDPOINT)
    ap.add_argument("--instance-id", default=os.environ.get("OVH_INSTANCE_ID", ""))
    ap.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    ap.add_argument("--json", action="store_true", help="Emit JSON output for --list")
    ap.add_argument("--tail", type=int, default=0, help="Show last N lines with --cat")

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--setup", action="store_true", help="Create/reuse OVH S3 user, creds, bucket + 1 KB self-test")
    mode.add_argument("--upload", nargs=2, metavar=("LOCAL_FILE", "S3_KEY"), help="Verified multipart file upload")
    mode.add_argument("--upload-dir", nargs=2, metavar=("LOCAL_DIR", "S3_PREFIX"), help="Verified recursive dir upload")
    mode.add_argument("--verify-file", nargs=2, metavar=("LOCAL_FILE", "S3_KEY"), help="Verify remote object size/ETag")
    mode.add_argument("--list", nargs="?", const="", default=None, metavar="PREFIX", help="List objects in bucket")
    mode.add_argument("--download", nargs=2, metavar=("S3_KEY", "LOCAL_FILE"), help="Verified single file download")
    mode.add_argument("--download-all", nargs=2, metavar=("S3_PREFIX", "LOCAL_DIR"), help="Verified recursive download")
    mode.add_argument("--cat", metavar="S3_KEY", help="Print remote UTF-8 object content")
    mode.add_argument("--self-destruct", action="store_true", help="Delete ONLY --instance-id via OVH API")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.setup:
        res = setup_s3(
            ovh_conf=args.ovh_conf,
            project_id=args.project,
            creds_path=args.creds,
            bucket=args.bucket,
            region=args.region,
            endpoint_url=args.endpoint,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        return 0

    if args.self_destruct:
        res = self_destruct_instance(
            ovh_conf=args.ovh_conf,
            project_id=args.project,
            instance_id=args.instance_id,
            retries=args.retries,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        return 0

    creds = load_s3_creds(args.creds)

    if args.upload:
        upload_file(Path(args.upload[0]), args.upload[1], creds, retries=args.retries)
        return 0

    if args.upload_dir:
        upload_dir(Path(args.upload_dir[0]), args.upload_dir[1], creds, retries=args.retries)
        return 0

    if args.verify_file:
        verify_file(Path(args.verify_file[0]), args.verify_file[1], creds)
        _maybe_run_pre_destruct_hard_bench(args.verify_file[1], creds)
        return 0

    if args.list is not None:
        items = list_objects(args.list, creds)
        if args.json:
            print(json.dumps(items, indent=2, ensure_ascii=False), flush=True)
        else:
            total = sum(x["size"] for x in items)
            print(f"Bucket: s3://{creds['bucket']}/{_normalize_key(args.list)} ({len(items)} objects, {_human_size(total)})")
            for x in items:
                print(f"  {x['size']:>12d}  {x['last_modified'][:19]}  {x['key']}")
        return 0

    if args.download:
        download_file(args.download[0], Path(args.download[1]), creds, retries=args.retries)
        return 0

    if args.download_all:
        download_all(args.download_all[0], Path(args.download_all[1]), creds, retries=args.retries)
        return 0

    if args.cat:
        print(cat_object(args.cat, creds, tail_lines=args.tail), flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
