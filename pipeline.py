"""
pipeline.py - Orchestrates the full face tracking pipeline.

Flow per frame:
  1. Read frame from video/RTSP source.
  2. Every N frames (configurable), run InsightFace detection + embedding.
  3. For each detected face:
       a. Attempt recognition against known embeddings.
       b. If match found → use existing face_id.
       c. If no match → register new face, assign new face_id.
  4. Pass (face_id, bbox, centroid) list to the centroid tracker.
  5. Tracker fires entry/exit callbacks which trigger logging + DB writes.
  6. Optionally render annotated frame to display window.
"""

import cv2
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from database import DatabaseManager
from event_logger import EventLogger, setup_logger
from face_recognition_module import FaceRecognizer
from tracker import CentroidTracker, compute_centroid

logger = logging.getLogger("face_tracker")


class FaceTrackingPipeline:
    """End-to-end face detection, recognition, tracking and logging pipeline."""

    def __init__(self, config_path: str = "config.json"):
        with open(config_path, "r") as f:
            self.cfg = json.load(f)

        # Setup logging first
        setup_logger(self.cfg["logging"]["events_log"])

        logger.info("=" * 60)
        logger.info("Face Tracker starting up")
        logger.info("=" * 60)

        # Ensure output directories exist
        for key in ("entries_dir", "exits_dir", "log_dir"):
            Path(self.cfg["logging"][key]).mkdir(parents=True, exist_ok=True)
        Path(self.cfg["database"]["path"]).parent.mkdir(parents=True, exist_ok=True)

        # Initialize subsystems
        self.db = DatabaseManager(self.cfg["database"]["path"])
        self.event_logger = EventLogger(self.cfg)
        self.recognizer = FaceRecognizer(self.cfg)
        self.tracker = CentroidTracker(self.cfg)

        # Wire tracker callbacks
        self.tracker.on_entry = self._on_face_entry
        self.tracker.on_exit = self._on_face_exit

        # Runtime state
        self._frame_no = 0
        self._skip_frames = self.cfg["detection"]["detection_skip_frames"]
        self._last_detections = []     # cached detections when skipping
        self._current_frame = None     # latest frame (for exit snapshots)

        logger.info("Pipeline initialized. Detection skip: every %d frames.", self._skip_frames)

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #

    def run(self):
        """Open video source and run tracking loop."""
        source = self._open_source()
        if source is None:
            logger.error("Cannot open video source. Exiting.")
            return

        show = self.cfg["display"]["show_video"]
        win_name = self.cfg["display"]["window_name"]

        logger.info("Processing started. Press 'q' to quit.")

        try:
            while True:
                ret, frame = source.read()
                if not ret:
                    logger.info("End of video stream reached.")
                    break

                self._current_frame = frame
                self._process_frame(frame)

                if show:
                    annotated = self._annotate_frame(frame)
                    cv2.imshow(win_name, annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("User requested quit.")
                        break

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            source.release()
            if show:
                cv2.destroyAllWindows()
            self._print_summary()

    # ------------------------------------------------------------------ #
    #  Frame processing
    # ------------------------------------------------------------------ #

    def _process_frame(self, frame):
        self._frame_no += 1

        # Only run full detection every N frames
        if self._frame_no % (self._skip_frames + 1) == 0:
            self._last_detections = self._detect_and_recognize(frame)

        # Update tracker with latest detections
        self.tracker.update(self._last_detections)

        # Log tracking updates for debug
        for face_id in self.tracker.get_active_face_ids():
            self.event_logger.log_tracking(face_id, self._frame_no)

    def _detect_and_recognize(self, frame) -> list:
        """
        Run detection + recognition on frame.
        Returns list of dicts suitable for the tracker.
        """
        raw_faces = self.recognizer.detect_and_embed(frame)
        detections = []

        for face in raw_faces:
            embedding = face["embedding"]
            bbox = face["bbox"]
            centroid = compute_centroid(bbox).tolist()

            # Try to match against known faces
            face_id, similarity = self.recognizer.find_match(embedding)

            if face_id is None:
                # New face – register it
                face_id = self.recognizer.register_embedding(embedding)
                now = datetime.now()

                # Crop and save thumbnail
                crop = self.recognizer.crop_face(frame, bbox)
                img_path = self.event_logger.save_face_image(crop, face_id, "entry", now)

                self.db.register_face(face_id, now, img_path)
                self.event_logger.log_registration(face_id, now)
            else:
                self.event_logger.log_recognition(face_id, similarity, datetime.now())
                self.db.update_face_last_seen(face_id, datetime.now())

            detections.append({
                "face_id": face_id,
                "bbox": bbox,
                "centroid": centroid
            })

        return detections

    # ------------------------------------------------------------------ #
    #  Tracker callbacks
    # ------------------------------------------------------------------ #

    def _on_face_entry(self, face_id: str, centroid, bbox: list):
        """Called by tracker when a face enters or re-enters the frame."""
        now = datetime.now()
        frame = self._current_frame

        crop = None
        img_path = None
        if frame is not None:
            crop = self.recognizer.crop_face(frame, bbox)
            img_path = self.event_logger.save_face_image(crop, face_id, "entry", now)

        self.db.log_event(face_id, "entry", now, img_path)
        self.event_logger.log_entry(face_id, now, img_path)

    def _on_face_exit(self, face_id: str):
        """Called by tracker when a face exits the frame (track removed)."""
        now = datetime.now()
        frame = self._current_frame

        img_path = None
        # Attempt to save last seen crop (may not have fresh bbox; skip if unavailable)
        if frame is not None:
            # Use last known bbox from the track if available
            img_path = None  # Exit image not always available cleanly

        self.db.log_event(face_id, "exit", now, img_path)
        self.event_logger.log_exit(face_id, now, img_path)

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def _open_source(self) -> Optional[cv2.VideoCapture]:
        """Open the configured video source."""
        if self.cfg.get("use_rtsp", False):
            url = self.cfg["rtsp_url"]
            logger.info("Opening RTSP stream: %s", url)
            cap = cv2.VideoCapture(url)
        else:
            path = self.cfg["video_source"]
            logger.info("Opening video file: %s", path)
            cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            return None
        return cap

    def _annotate_frame(self, frame):
        """Draw bounding boxes and face IDs on the frame."""
        annotated = frame.copy()
        for det in self._last_detections:
            bbox = det["bbox"]
            face_id = det["face_id"]
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated, face_id[:12],
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
            )

        # Overlay unique visitor count
        count = self.db.get_unique_visitor_count()
        cv2.putText(
            annotated, f"Unique Visitors: {count}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2
        )
        return annotated

    def _print_summary(self):
        """Print final summary to log and console."""
        summary = self.db.get_summary()
        logger.info("=" * 60)
        logger.info("SESSION SUMMARY")
        logger.info("  Unique visitors : %d", summary["total_unique_visitors"])
        logger.info("  Total entries   : %d", summary["total_entries"])
        logger.info("  Total exits     : %d", summary["total_exits"])
        logger.info("  Total frames    : %d", self._frame_no)
        logger.info("=" * 60)
