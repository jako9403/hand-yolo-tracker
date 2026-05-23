#!/usr/bin/env python3
"""Download the EgoHands-generic dataset in YOLOv8 format via Roboflow.

Usage:
    python datasets/download_egohands.py [--api-key YOUR_KEY]

If no API key is supplied, the script tries the ROBOFLOW_API_KEY
environment variable.  A free Roboflow account gives you a key.

The dataset is placed under  datasets/hand_yolo/  which is the path
referenced by  datasets/hand_detect.yaml.
"""

import argparse
import os
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Download EgoHands for YOLO training")
    parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY", ""),
                        help="Roboflow API key (or set ROBOFLOW_API_KEY env var)")
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: No Roboflow API key provided.")
        print("  Pass --api-key <KEY>  or  set ROBOFLOW_API_KEY env var.")
        print("  Sign up free at https://app.roboflow.com to get one.")
        sys.exit(1)

    try:
        from roboflow import Roboflow
    except ImportError:
        print("Installing roboflow package...")
        os.system(f"{sys.executable} -m pip install roboflow")
        from roboflow import Roboflow

    dest = Path(__file__).resolve().parent / "hand_yolo"
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Downloading EgoHands (generic) to {dest} ...")
    rf = Roboflow(api_key=args.api_key)
    project = rf.workspace("brad-dwyer").project("egohands-public")
    version = project.version(1)
    dataset = version.download("yolov8", location=str(dest))

    print(f"\nDone!  Dataset saved to: {dest}")
    print("You can now train with:")
    print("  yolo detect train data=datasets/hand_detect.yaml model=yolo11n.pt epochs=50 imgsz=640")


if __name__ == "__main__":
    main()
