#!/usr/bin/env python3
"""
tools/check_status.py

Checks submission evaluation status and metrics in the DynamoDB results table.

Usage:
    python tools/check_status.py [SUBMISSION_ID]
"""

from __future__ import annotations
import os
import sys
from typing import Any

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

DEFAULT_TABLE = "aic-quant-model-competition-2027-results"
DEFAULT_REGION = "eu-central-1"


def check_status(submission_id: str) -> None:
    participant_id = os.environ.get("PARTICIPANT_ID")
    region = os.environ.get("AWS_REGION", DEFAULT_REGION)
    table_name = os.environ.get("DDB_TABLE", DEFAULT_TABLE)

    if not participant_id:
        print("❌ Error: PARTICIPANT_ID environment variable not set (e.g. export PARTICIPANT_ID=team_alpha)")
        sys.exit(1)

    print(f"Querying status for Participant: {participant_id}, Submission: {submission_id}")
    print(f"Region: {region} | Table: {table_name}")

    try:
        ddb = boto3.resource("dynamodb", region_name=region)
        table = ddb.Table(table_name)
        response = table.get_item(
            Key={
                "participant_id": participant_id,
                "submission_id": submission_id,
            }
        )
    except Exception as e:
        print(f"❌ Error querying DynamoDB: {e}")
        return

    item = response.get("Item")
    if not item:
        print("\n⏳ Submission record not found yet.")
        print("   - Evaluation may be currently running.")
        print("   - Or check if the submission ID is correct.")
        return

    print("\n" + "=" * 55)
    status = item.get("status", "UNKNOWN")
    if status == "FAILED" or "error" in item:
        print("  ❌ EVALUATION FAILED")
        print("=" * 55)
        print(f"  Error message:\n  {item.get('error', 'Unknown error')}")
    else:
        print("  ✅ EVALUATION COMPLETED")
        print("=" * 55)
        print(f"  Week / Round         : {item.get('week_id', 'N/A')}")
        print(f"  🏆 Competition Score : {item.get('score', 'N/A')}  [avg(x_d)/std(x_d)]")
        print(f"  Mean Daily Excess (x): {item.get('avg_daily_excess_return', 'N/A')}")
        print(f"  Std Daily Excess     : {item.get('std_daily_excess_return', 'N/A')}")
        print(f"  Live Evaluated Days  : {item.get('live_days_count', 'N/A')}")
        print("-" * 55)
        print(f"  Annualized Sharpe    : {item.get('sharpe_ratio', 'N/A')} (reference)")
        print(f"  Annualized Sortino   : {item.get('sortino_ratio', 'N/A')}")
        print(f"  Max Drawdown (%)     : {item.get('max_drawdown_pct', 'N/A')}%")
        print(f"  Total Return (%)     : {item.get('total_return_pct', 'N/A')}%")
        print(f"  Net PnL ($)          : {item.get('total_pnl', 'N/A')}")
        print(f"  Final NAV ($)        : {item.get('final_nav', 'N/A')}")
        print(f"  Trades Executed      : {item.get('trade_count', 'N/A')}")
        print(f"  Total Trade Costs    : {item.get('total_trade_costs', 'N/A')}")
        print(f"  Timestamp            : {item.get('timestamp', 'N/A')}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/check_status.py <SUBMISSION_ID>")
        sys.exit(1)
    check_status(sys.argv[1])
