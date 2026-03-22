"""
event_logger.py - Handles structured file-based logging of all face tracking events.
Logs events to both a rotating log file and saves cropped face images.
"""

import os
import logging
import logging.handlers
from datetime import datetime
from pathlib import Path
from typing import Optional
import cv2
import numpy as np


def setup_logger(log_file: str) -> logging.Logger:
    """
    Configure the root application logger with both file and console handlers.
    
    Args:
        log_file: Path to the events.log file.
    
    Returns:
        Configured logger instance.
    """
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("face_tracker")
    logger.setLevel(logging.DEBUG)

    # Prevent duplicate handlers on re-init
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Rotating file handler – max 10 MB, keep 5 backups
    fh = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


class EventLogger:
    """
    Handles saving face images and writing structured event logs.
    """

    def __init__(self, config: dict):
        self.entries_dir = config["logging"]["entries_dir"]
        self.exits_dir = config["logging"]["exits_dir"]
        self.image_quality = config["logging"].get("image_quality", 95)
        self.logger = logging.getLogger("face_tracker")

        # Ensure base directories exist
        Path(self.entries_dir).mkdir(parents=True, exist_ok=True)
        Path(self.exits_dir).mkdir(parents=True, exist_ok=True)

    def _get_dated_dir(self, base_dir: str) -> str:
        """Return a date-partitioned subdirectory (YYYY-MM-DD), creating if needed."""
        date_str = datetime.now().strftime("%Y-%m-%d")
        dated = os.path.join(base_dir, date_str)
        Path(dated).mkdir(parents=True, exist_ok=True)
        return dated

    def save_face_image(
        self,
        face_crop: np.ndarray,
        face_id: str,
        event_type: str,
        timestamp: datetime
    ) -> Optional[str]:
        """
        Save a cropped face image to the appropriate event directory.

        Args:
            face_crop:   Cropped face as a NumPy array (BGR).
            face_id:     Unique identifier for the face.
            event_type:  'entry' or 'exit'.
            timestamp:   Event timestamp.

        Returns:
            Absolute path to the saved image, or None on failure.
        """
        try:
            base_dir = self.entries_dir if event_type == "entry" else self.exits_dir
            dated_dir = self._get_dated_dir(base_dir)
            ts_str = timestamp.strftime("%H%M%S_%f")[:13]  # HHmmss_ms
            filename = f"{face_id}_{event_type}_{ts_str}.jpg"
            filepath = os.path.join(dated_dir, filename)

            encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.image_quality]
            success = cv2.imwrite(filepath, face_crop, encode_params)
            if not success:
                self.logger.error("Failed to write image: %s", filepath)
                return None

            self.logger.debug("Saved face image: %s", filepath)
            return filepath

        except Exception as exc:
            self.logger.error("Error saving face image for %s: %s", face_id, exc)
            return None

    def log_entry(self, face_id: str, timestamp: datetime, image_path: Optional[str] = None):
        """Log a face entry event."""
        self.logger.info(
            "ENTRY | face_id=%s | timestamp=%s | image=%s",
            face_id, timestamp.isoformat(), image_path or "N/A"
        )

    def log_exit(self, face_id: str, timestamp: datetime, image_path: Optional[str] = None):
        """Log a face exit event."""
        self.logger.info(
            "EXIT  | face_id=%s | timestamp=%s | image=%s",
            face_id, timestamp.isoformat(), image_path or "N/A"
        )

    def log_registration(self, face_id: str, timestamp: datetime):
        """Log a new face registration event."""
        self.logger.info(
            "REGISTER | face_id=%s | timestamp=%s | Embedding generated and stored.",
            face_id, timestamp.isoformat()
        )

    def log_recognition(self, face_id: str, similarity: float, timestamp: datetime):
        """Log successful face recognition."""
        self.logger.debug(
            "RECOGNIZED | face_id=%s | similarity=%.4f | timestamp=%s",
            face_id, similarity, timestamp.isoformat()
        )

    def log_tracking(self, face_id: str, frame_no: int):
        """Log a tracking update."""
        self.logger.debug(
            "TRACKING | face_id=%s | frame=%d",
            face_id, frame_no
        )
