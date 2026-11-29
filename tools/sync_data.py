#!/usr/bin/env python3
"""
tools/sync_data.py

Downloads the latest active competition test dataset from S3 to local data/ directory.

Usage:
    python tools/sync_data.py
"""

from __future__ import annotations
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:
    boto3 = None
    BotoCoreError = Exception
    ClientError = Exception

DEFAULT_BUCKET = "aic-quant-model-competition-2027"
DEFAULT_TABLE = "aic-quant-model-competition-2027-results"
DEFAULT_REGION = "eu-central-1"


def sync_data() -> None:
    region = os.environ.get("AWS_REGION", DEFAULT_REGION)
    bucket = os.environ.get("SUBMISSIONS_BUCKET", DEFAULT_BUCKET)
    table_name = os.environ.get("DDB_TABLE", DEFAULT_TABLE)

    print(f"Connecting to AWS (Region: {region})...")
    ddb = boto3.resource("dynamodb", region_name=region)
    s3 = boto3.client("s3", region_name=region)

    dest_dir = Path(__file__).resolve().parents[1] / "data"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Check DynamoDB SYSTEM_CONFIG for current active test data key
    key = None
    try:
        table = ddb.Table(table_name)
        item = table.get_item(Key={"participant_id": "SYSTEM_CONFIG", "submission_id": "ACTIVE_TEST_KEY"}).get("Item")
        if item:
            key = item.get("active_test_key")
            bucket = item.get("active_test_bucket", bucket)
    except Exception as e:
        print(f"[sync_data] Notice: DynamoDB config lookup skipped ({e}). Checking standard S3 paths...")

    if not key:
        key = "eval_data/latest_train_data.csv"

    dest_file = dest_dir / Path(key).name
    print(f"Downloading s3://{bucket}/{key} -> {dest_file} ...")

    try:
        s3.download_file(bucket, key, str(dest_file))
        print(f"✓ Download complete: {dest_file}")
    except (BotoCoreError, ClientError) as e:
        print(f"❌ Failed to download {key} from {bucket}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    sync_data()
