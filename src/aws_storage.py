import boto3
import json
import os
import sys
import uuid

from datetime import datetime, timezone
from src.replay import process_video


def upload_report(summary):

    bucket = os.environ["FOGWATCH_BUCKET"]

    s3 = boto3.client("s3")

    run_id = str(uuid.uuid4())

    report = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis": summary
    }

    key = f"reports/{run_id}.json"

    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(report).encode("utf-8"),
        ContentType="application/json"
    )

    # Verify that the uploaded report matches
    response = s3.get_object(Bucket=bucket, Key=key)

    saved = json.loads(response["Body"].read())

    if saved != report:
        raise RuntimeError("Report verification failed")

    print("Report successfully uploaded and verified!")
    print(f"S3 location: s3://{bucket}/{key}")

    return key


if __name__ == "__main__":
    summary = process_video(sys.argv[1], sys.argv[2])
    upload_report(summary)