#!/usr/bin/env python3
"""Generate a zero-creds presigned GET restore & auto-resume command for Phase B 1.2B from OVH2 S3.

Usage (local Windows, where runs/ovh2_s3_creds.json lives safely):
    python colab/restore_phase_b_from_s3.py --out runs/phase_b_restore_urls.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict

import boto3
from botocore.config import Config


def main() -> int:
    ap = argparse.ArgumentParser(description="Build presigned GET bundle to restore Phase B 1.2B from OVH2 S3")
    ap.add_argument("--creds", type=pathlib.Path, default=pathlib.Path("runs/ovh2_s3_creds.json"))
    ap.add_argument("--prefix", default="lumen_ovh2/phase_b_1b")
    ap.add_argument("--ttl", type=int, default=86400)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs/phase_b_restore_urls.json"))
    args = ap.parse_args()

    creds = json.loads(args.creds.read_text(encoding="utf-8"))
    s3 = boto3.client(
        "s3",
        endpoint_url=creds["endpoint_url"],
        region_name=creds.get("region", "gra"),
        aws_access_key_id=creds["access_key"],
        aws_secret_access_key=creds["secret_key"],
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    bucket = creds["bucket"]

    def get_url(key: str) -> str:
        return s3.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=args.ttl
        )

    # Read latest_ckpt_manifest.json directly from S3 to know exact part list
    meta_key = f"{args.prefix}/meta/latest_ckpt_manifest.json"
    obj = s3.get_object(Bucket=bucket, Key=meta_key)
    latest_manifest: Dict[str, Any] = json.loads(obj["Body"].read().decode("utf-8"))

    # List uploaded shards
    shard_urls: Dict[str, str] = {}
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{args.prefix}/shards/"):
        for item in page.get("Contents") or ():
            key = item["Key"]
            fname = key.rsplit("/", 1)[-1]
            if fname:
                shard_urls[fname] = get_url(key)

    part_urls = [
        {
            "name": p["name"],
            "size_bytes": p["size_bytes"],
            "sha256": p["sha256"],
            "url": get_url(f"{args.prefix}/latest_ckpt/latest_ckpt.tar.{p['name']}"),
        }
        for p in latest_manifest.get("parts", [])
    ]

    bundle = {
        "prefix": args.prefix,
        "latest_manifest": latest_manifest,
        "bench_blackwell_url": get_url(f"{args.prefix}/meta/bench_blackwell.json"),
        "shards": shard_urls,
        "latest_ckpt_parts": part_urls,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(
        f"[restore-bundle] Wrote {args.out} | shards={len(shard_urls)} | "
        f"ckpt={latest_manifest.get('ckpt_name')} | tokens_seen={latest_manifest.get('tokens_seen'):,} | "
        f"parts={len(part_urls)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
