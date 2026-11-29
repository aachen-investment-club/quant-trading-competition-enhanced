#!/usr/bin/env python3
"""
tools/submit.py

Validates and uploads participant strategy code and model artifacts to the competition S3 bucket.

Usage:
    export AWS_ACCESS_KEY_ID=...
    export AWS_SECRET_ACCESS_KEY=...
    export PARTICIPANT_ID=my_team_name

    python tools/submit.py
"""

from __future__ import annotations
import os
import sys
import time
import importlib.util
import traceback
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import boto3
    from botocore.exceptions import BotoCoreError, NoCredentialsError, ClientError
except ImportError:
    boto3 = None
    BotoCoreError = Exception
    NoCredentialsError = Exception
    ClientError = Exception

DEFAULT_BUCKET = "aic-quant-model-competition-2027"
DEFAULT_REGION = "eu-central-1"


def die(msg: str, code: int = 2) -> None:
    print(f"\n[submit] ❌ ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def validate_submission(src_dir: Path) -> bool:
    """
    Validates submission structure, model artifacts, and execution interface.
    """
    print("[submit] Validating submission files and interfaces...")
    submission_file = src_dir / "submission.py"
    if not submission_file.exists():
        die(f"submission.py not found in {src_dir}")

    # Check weights / metadata if present
    weights_dir = src_dir / "weights"
    if weights_dir.exists():
        weight_files = list(weights_dir.glob("*"))
        print(f"[submit] Detected {len(weight_files)} model weight artifact(s) in weights/")
    else:
        print("[submit] Notice: No weights/ directory detected. Assuming rule-based or embedded weights.")

    metadata_file = src_dir / "metadata.json"
    if metadata_file.exists():
        print("[submit] ✓ metadata.json detected.")

    # Mock evaluation environment for pre-flight test
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))

    try:
        from src.pricing.Market import Market
        from src.pricing.Portfolio import Portfolio
        from src.pricing.BaseStrategy import BaseStrategy
        import src.pricing as pricing_mod
        import src.features as features_mod

        sys.modules["pricing"] = pricing_mod
        sys.modules["pricing.Market"] = sys.modules.get("src.pricing.Market", pricing_mod)
        sys.modules["pricing.Portfolio"] = sys.modules.get("src.pricing.Portfolio", pricing_mod)
        sys.modules["pricing.BaseStrategy"] = sys.modules.get("src.pricing.BaseStrategy", pricing_mod)
        sys.modules["features"] = features_mod

        spec = importlib.util.spec_from_file_location("submission", str(submission_file))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module spec from {submission_file}")

        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        if not hasattr(mod, "build_trader"):
            die("submission.py must define 'build_trader(universe=None, model_dir=None)'")

        # Test building trader
        trader = mod.build_trader(universe=["BTCUSDT", "ETHUSDT"], model_dir=weights_dir if weights_dir.exists() else None)
        if not hasattr(trader, "on_quote"):
            die("The trader instance built by build_trader() must have an 'on_quote(market, portfolio)' method")

        # Test 1 mock quote call to ensure no runtime syntax/key crashes
        market = Market(["BTCUSDT", "ETHUSDT"])
        market.update({"id": "BTCUSDT", "price": 65000.0, "timestep": "2027-01-01T00:00:00Z", "data": {"volume": 100.0}})
        market.update({"id": "ETHUSDT", "price": 3500.0, "timestep": "2027-01-01T00:00:00Z", "data": {"volume": 50.0}})
        portfolio = Portfolio(cash=100000.0, market=market, leverage_limit=10.0)

        trader.on_quote(market, portfolio)
        print("[submit] ✓ Strategy successfully executed pre-flight test step without errors.")
        return True

    except Exception as e:
        print("[submit] Pre-flight validation failed:")
        traceback.print_exc()
        die(f"Pre-flight validation error: {e}")
        return False


def main() -> None:
    participant_id = os.environ.get("PARTICIPANT_ID")
    if not participant_id:
        die("PARTICIPANT_ID environment variable is required (e.g. export PARTICIPANT_ID=team_alpha)")

    bucket = os.environ.get("SUBMISSIONS_BUCKET", DEFAULT_BUCKET)
    region = os.environ.get("AWS_REGION", DEFAULT_REGION)
    submission_id = os.environ.get("SUBMISSION_ID", time.strftime("%Y%m%d-%H%M%S"))

    src_dir = Path(__file__).resolve().parents[1] / "submission"
    validate_submission(src_dir)

    if boto3 is None:
        die("boto3 is not installed. Please install it (pip install boto3) or run via Docker.")

    print(f"\n[submit] Connecting to AWS S3 (Bucket: {bucket}, Region: {region})...")
    s3 = boto3.client("s3", region_name=region)

    prefix = f"{participant_id}/{submission_id}/"

    # Separate non-trigger files from submission.py
    # submission.py is uploaded last so cloud trigger starts only after all weights are present
    all_files = [p for p in src_dir.rglob("*") if p.is_file()]
    non_trigger_files = [p for p in all_files if p.name != "submission.py"]
    trigger_file = src_dir / "submission.py"

    print(f"[submit] Uploading {len(all_files)} file(s) to s3://{bucket}/{prefix} ...")

    def upload_file(p: Path) -> None:
        rel_path = str(p.relative_to(src_dir)).replace("\\", "/")
        key = prefix + rel_path
        try:
            s3.upload_file(str(p), bucket, key)
            print(f"  -> Uploaded s3://{bucket}/{key}")
        except (BotoCoreError, ClientError, NoCredentialsError) as e:
            die(f"Failed to upload {p}: {e}")

    # 1. Upload dependencies & weights first
    for f in non_trigger_files:
        upload_file(f)

    # 2. Upload trigger submission.py last
    upload_file(trigger_file)

    print("\n" + "=" * 60)
    print("  🚀 SUBMISSION SUCCESSFULLY UPLOADED!")
    print("=" * 60)
    print(f"  Participant ID : {participant_id}")
    print(f"  Submission ID  : {submission_id}")
    print(f"  S3 Target      : s3://{bucket}/{prefix}")
    print("=" * 60)
    print("  You can monitor evaluation status with:")
    print(f"    python tools/check_status.py {submission_id}\n")


if __name__ == "__main__":
    main()
