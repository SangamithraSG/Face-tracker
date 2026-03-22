"""
tracker.py - Centroid-based face tracker with disappearance handling.
Tracks faces across frames and signals entry/exit events.
"""

import logging
import numpy as np
from collections import OrderedDict
from typing import Dict, List, Tuple, Optional
from scipy.spatial import distance as dist

logger = logging.getLogger("face_tracker")


class TrackState:
    """Holds state for a single tracked face."""

    def __init__(self, face_id: str, centroid: np.ndarray, bbox: list):
        self.face_id = face_id
        self.centroid = centroid
        self.bbox = bbox
        self.disappeared = 0       # frames since last detection
        self.in_frame = True       # whether currently visible
        self.registered = False    # whether first entry event fired


class CentroidTracker:
    """
    Tracks faces across frames using centroid distance matching.

    - Each detection is matched to an existing track if the centroid
      distance is within max_tracking_distance pixels.
    - Tracks that exceed max_disappeared_frames without a match are
      removed and an EXIT event is triggered.
    """

    def __init__(self, config: dict):
        self.max_disappeared = config["tracking"]["max_disappeared_frames"]
        self.max_distance = config["tracking"]["max_tracking_distance"]

        # active tracks: track_id (int) -> TrackState
        self._tracks: OrderedDict[int, TrackState] = OrderedDict()
        self._next_track_id = 0

        # callbacks – set by main pipeline
        self.on_entry = None   # callable(face_id, centroid, bbox)
        self.on_exit = None    # callable(face_id)

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def update(self, detections: List[dict]) -> Dict[int, TrackState]:
        """
        Update tracks with new detections.

        Args:
            detections: List of dicts with keys 'face_id', 'bbox', 'centroid'.

        Returns:
            Current dict of active tracks.
        """
        if not detections:
            # Increment disappearance for all tracks
            for tid in list(self._tracks.keys()):
                self._tracks[tid].disappeared += 1
                if self._tracks[tid].disappeared > self.max_disappeared:
                    self._deregister(tid)
            return dict(self._tracks)

        input_centroids = np.array([d["centroid"] for d in detections])

        if not self._tracks:
            # Register all as new tracks
            for i, det in enumerate(detections):
                self._register(det)
            return dict(self._tracks)

        # Match detections to existing tracks by centroid distance
        track_ids = list(self._tracks.keys())
        track_centroids = np.array([self._tracks[tid].centroid for tid in track_ids])

        D = dist.cdist(track_centroids, input_centroids)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue

            tid = track_ids[row]
            det = detections[col]
            self._update_track(tid, det)
            used_rows.add(row)
            used_cols.add(col)

        # Increment disappeared for unmatched tracks
        for row, tid in enumerate(track_ids):
            if row not in used_rows:
                self._tracks[tid].disappeared += 1
                if self._tracks[tid].disappeared > self.max_disappeared:
                    self._deregister(tid)

        # Register new detections that had no match
        for col, det in enumerate(detections):
            if col not in used_cols:
                self._register(det)

        return dict(self._tracks)

    def get_active_face_ids(self) -> List[str]:
        return [t.face_id for t in self._tracks.values()]

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    def _register(self, det: dict):
        """Start a new track for a detected face."""
        centroid = np.array(det["centroid"])
        state = TrackState(det["face_id"], centroid, det["bbox"])
        self._tracks[self._next_track_id] = state
        self._next_track_id += 1

        # Fire entry callback
        if self.on_entry:
            self.on_entry(det["face_id"], centroid, det["bbox"])
        state.registered = True
        logger.debug("Track registered: face_id=%s", det["face_id"])

    def _update_track(self, tid: int, det: dict):
        """Update an existing track with a new detection."""
        track = self._tracks[tid]
        track.centroid = np.array(det["centroid"])
        track.bbox = det["bbox"]
        track.disappeared = 0
        track.in_frame = True

        # If face_id changed (re-ID from recognizer), update it
        if track.face_id != det["face_id"]:
            logger.debug("Re-ID: track %d updated from %s -> %s", tid, track.face_id, det["face_id"])
            track.face_id = det["face_id"]

    def _deregister(self, tid: int):
        """Remove track and fire exit callback."""
        face_id = self._tracks[tid].face_id
        del self._tracks[tid]
        if self.on_exit:
            self.on_exit(face_id)
        logger.debug("Track deregistered: face_id=%s", face_id)


def compute_centroid(bbox: list) -> np.ndarray:
    """Compute centroid from [x1, y1, x2, y2] bounding box."""
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])
