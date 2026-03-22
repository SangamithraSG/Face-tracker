"""
main.py - Entry point for the Intelligent Face Tracker.

Usage:
    python main.py                        # uses config.json defaults
    python main.py --config my_cfg.json  # custom config file
    python main.py --rtsp                # force RTSP mode
    python main.py --video path/to.mp4  # override video file
    python main.py --summary             # print DB summary and exit
"""

import argparse
import json
import sys
import logging

from pipeline import FaceTrackingPipeline
from database import DatabaseManager


def parse_args():
    parser = argparse.ArgumentParser(description="Intelligent Face Tracker")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--rtsp", action="store_true", help="Use RTSP stream instead of video file")
    parser.add_argument("--video", type=str, help="Override video file path from config")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV display window")
    parser.add_argument("--summary", action="store_true", help="Print visitor summary from DB and exit")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    try:
        with open(args.config, "r") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        print(f"[ERROR] Config file not found: {args.config}")
        sys.exit(1)

    # CLI overrides
    if args.rtsp:
        cfg["use_rtsp"] = True
    if args.video:
        cfg["video_source"] = args.video
        cfg["use_rtsp"] = False
    if args.no_display:
        cfg["display"]["show_video"] = False

    # Summary mode – just print stats and exit
    if args.summary:
        db = DatabaseManager(cfg["database"]["path"])
        s = db.get_summary()
        print("\n=== Visitor Summary ===")
        print(f"  Unique Visitors : {s['total_unique_visitors']}")
        print(f"  Total Entries   : {s['total_entries']}")
        print(f"  Total Exits     : {s['total_exits']}")
        return

    # Save potentially modified config back so pipeline reads it
    import tempfile, os
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(cfg, tmp)
    tmp.close()

    try:
        pipeline = FaceTrackingPipeline(config_path=tmp.name)
        pipeline.run()
    finally:
        os.unlink(tmp.name)


if __name__ == "__main__":
    main()
