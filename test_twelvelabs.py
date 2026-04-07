import os
import uuid
import subprocess
import boto3
import json
from pathlib import Path
from fastapi import FastAPI, File, UploadFile

# ----------------------------
# AWS CONFIG
# ----------------------------
AWS_REGION = "us-east-1"
S3_BUCKET = "healthsribe-live-transcription"  # bucket must exist already
BUCKET_OWNER = "992382417943"      # your AWS account ID
PEGASUS_MODEL_ID = "twelvelabs.pegasus-1-2-v1:0"

s3 = boto3.client("s3", region_name=AWS_REGION)
bedrock = boto3.client("bedrock-runtime", region_name=AWS_REGION)

app = FastAPI()


# ----------------------------
# 1. Split Video Into Segments
# ----------------------------
def split_video(filename: str, output_dir: str):
    """
    Split video into <1-hour segments using re-encoding.
    Guarantees Pegasus compatibility.
    """
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-i", filename,

        # Re-encode (IMPORTANT)
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",

        "-c:a", "aac",
        "-b:a", "128k",

        # Hard limits
        "-reset_timestamps", "1",
        "-map", "0",
        "-f", "segment",
        "-segment_time", "3300",   # 55 minutes
        "-segment_format", "mp4",

        os.path.join(output_dir, "segment_%03d.mp4")
    ]

    subprocess.run(cmd, check=True)

def validate_segment(path: str):
    """Ensure segment meets Pegasus limits"""
    import subprocess
    import json
    import os

    # Duration
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            path
        ],
        capture_output=True,
        text=True
    )
    duration = float(json.loads(result.stdout)["format"]["duration"])

    # Size
    size_gb = os.path.getsize(path) / (1024 ** 3)

    if duration > 3600:
        raise RuntimeError(f"{Path(path).name} duration {duration:.1f}s exceeds 1 hour")

    if size_gb > 2:
        raise RuntimeError(f"{Path(path).name} size {size_gb:.2f}GB exceeds 2GB")

    print(f"✔ {Path(path).name}: {duration:.1f}s, {size_gb:.2f}GB")


# ----------------------------
# 2. Upload Segment to S3
# ----------------------------
def upload_segment_to_s3(local_path: str):
    print(f"................ Uploading {local_path} to S3...")
    key = f"video_segmentation/surgery/{uuid.uuid4()}_{Path(local_path).name}"
    s3.upload_file(local_path, S3_BUCKET, key)
    return f"s3://{S3_BUCKET}/{key}"


# ----------------------------
# 3. Call Pegasus per Segment
# ----------------------------
def analyze_with_pegasus(s3_uri: str):
    prompt = """
You are a medical AI assistant analyzing a surgical video.
Provide structured surgical notes including:
- Procedure name
- Step-by-step actions
- Instruments used
- Key anatomy involved
- Complications
- Post-operative summary
"""
    payload = {
        "inputPrompt": prompt,
        "mediaSource": {"s3Location": {"uri": s3_uri, "bucketOwner": BUCKET_OWNER}},
        "temperature": 0.2,
        "maxOutputTokens": 4096
    }
    response = bedrock.invoke_model(
        modelId=PEGASUS_MODEL_ID,
        body=json.dumps(payload),
        contentType="application/json",
        accept="application/json"
    )
    body = json.loads(response["body"].read())
    return body.get("message", "")


# ----------------------------
# 4. API Endpoint
# ----------------------------
@app.post("/analyze_video")
async def analyze_video(file: UploadFile = File(...)):
    # Save original upload to a temp file
    temp_dir = "/Users/omchikhaliya/Documents/Ambient-temp/TwelveLabs/tmp/"
    os.makedirs(temp_dir, exist_ok=True)

    temp_video_path = f"{temp_dir}{uuid.uuid4()}_{file.filename}"
    with open(temp_video_path, "wb") as f:
        f.write(await file.read())

    # Split video
    seg_dir = f"/tmp/segments_{uuid.uuid4()}"
    split_video(temp_video_path, seg_dir)

    # Iterate through segments
    results = []
    for seg_file in sorted(Path(seg_dir).glob("segment_*.mp4")):
        validate_segment(str(seg_file))

        s3_uri = upload_segment_to_s3(str(seg_file))
        print(f"Uploaded to S3: {s3_uri}")

        notes = analyze_with_pegasus(s3_uri)
        results.append({
            "segment": seg_file.name,
            "notes": notes
        })


    # Clean up temp files
    os.remove(temp_video_path)
    for seg_file in Path(seg_dir).glob("*"):
        os.remove(seg_file)
    os.rmdir(seg_dir)

    return {"analysis_results": results}
