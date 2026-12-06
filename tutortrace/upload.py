import argparse
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

from botocore.exceptions import ClientError

from tutortrace.data import make_s3_client, parse_s3_uri

UPSTREAM = (
    "https://raw.githubusercontent.com/divadbaroon/TutorTrace_dataset_and_benchmark/"
    "bc7990370da18a611a122255ebc3e475bd8a3fc6/dataset/observable_metrics/window_level"
)
CHECKSUMS = {
    1: "1134055a2210c002a6cf65aa24d2003496fec2e81954f2aa84e56efb91ba1ed4",
    2: "77fcc3a8eb60391380b1558a0d6148718b580ea09ff299cd3ae2b1f35dcdc7e3",
}


def main():
    parser = argparse.ArgumentParser(description="Seed S3 with the two TutorTrace window CSVs.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument(
        "--source-dir", type=Path,
        default=Path("TutorTrace_dataset_and_benchmark/dataset/observable_metrics/window_level"),
    )
    sources.add_argument("--from-upstream", action="store_true")
    parser.add_argument("--create-bucket", action="store_true")
    args = parser.parse_args()
    client = make_s3_client()
    uploads = []
    for deployment_id, env_name in ((1, "S3_TRAIN_URI"), (2, "S3_TEST_URI")):
        uri = os.environ[env_name]
        bucket, key = parse_s3_uri(uri)
        source = args.source_dir / f"deployment_{deployment_id}_windows.csv"
        if not args.from_upstream and not source.is_file():
            parser.error(f"Missing input file: {source}. Use --from-upstream to fetch it.")
        uploads.append((bucket, key, source, uri, deployment_id))
    if (uploads[0][0], uploads[0][1]) == (uploads[1][0], uploads[1][1]):
        parser.error("Set distinct S3_TRAIN_URI and S3_TEST_URI values")

    if args.create_bucket:
        for bucket in {upload[0] for upload in uploads}:
            try:
                client.head_bucket(Bucket=bucket)
            except ClientError as error:
                if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                    raise
                options = {"Bucket": bucket}
                if client.meta.region_name != "us-east-1":
                    options["CreateBucketConfiguration"] = {
                        "LocationConstraint": client.meta.region_name
                    }
                client.create_bucket(**options)

    for bucket, key, source, uri, deployment_id in uploads:
        if args.from_upstream:
            with urlopen(f"{UPSTREAM}/{source.name}", timeout=30) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != CHECKSUMS[deployment_id]:
                raise ValueError(f"Unexpected SHA-256 for source file {source.name}")
            client.put_object(Bucket=bucket, Key=key, Body=content, ContentType="text/csv")
        else:
            client.upload_file(str(source), bucket, key)
        print(f"Uploaded {source.name} to {uri}")


if __name__ == "__main__":
    main()
