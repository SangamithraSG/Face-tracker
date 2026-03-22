"""
face_recognition_module.py - Face detection and recognition using InsightFace.
Generates high-quality facial embeddings via ArcFace/buffalo_l model.
"""

import logging
import uuid
import numpy as np
from typing import Optional, List, Tuple
from datetime import datetime

logger = logging.getLogger("face_tracker")


class FaceRecognizer:
    """
    Wraps InsightFace for face detection and embedding generation.
    Maintains an in-memory embedding store for fast similarity search.
    """

    def __init__(self, config: dict):
        self.model_name = config["recognition"]["model_name"]
        self.similarity_threshold = config["recognition"]["similarity_threshold"]
        self.app = None
        self._load_model()

        # In-memory store: face_id -> embedding vector
        self._embeddings: dict[str, np.ndarray] = {}

    def _load_model(self):
        """Load InsightFace model. Raises RuntimeError if unavailable."""
        try:
            import insightface
            from insightface.app import FaceAnalysis

            self.app = FaceAnalysis(
                name=self.model_name,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            logger.info("InsightFace model '%s' loaded successfully.", self.model_name)

        except ImportError:
            raise RuntimeError(
                "InsightFace is not installed. Run: pip install insightface onnxruntime"
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to load InsightFace model: {exc}") from exc

    def detect_and_embed(self, frame: np.ndarray) -> List[dict]:
        """
        Run face detection and embedding on a frame.

        Args:
            frame: BGR image as NumPy array.

        Returns:
            List of dicts with keys: bbox, embedding, kps, det_score.
        """
        if self.app is None:
            return []

        try:
            faces = self.app.get(frame)
        except Exception as exc:
            logger.error("InsightFace inference error: %s", exc)
            return []

        results = []
        for face in faces:
            if face.embedding is None:
                continue
            results.append({
                "bbox": face.bbox.astype(int).tolist(),   # [x1, y1, x2, y2]
                "embedding": face.embedding,               # shape (512,)
                "kps": face.kps,
                "det_score": float(face.det_score)
            })
        return results

    def find_match(self, embedding: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Search the in-memory store for the closest matching face.

        Args:
            embedding: Query embedding vector.

        Returns:
            Tuple of (face_id, similarity_score). face_id is None if no match found.
        """
        best_id = None
        best_sim = -1.0

        norm_query = self._normalize(embedding)

        for face_id, stored_emb in self._embeddings.items():
            sim = float(np.dot(norm_query, self._normalize(stored_emb)))
            if sim > best_sim:
                best_sim = sim
                best_id = face_id

        if best_sim >= self.similarity_threshold:
            return best_id, best_sim
        return None, best_sim

    def register_embedding(self, embedding: np.ndarray) -> str:
        """
        Register a new embedding and return its unique face ID.

        Args:
            embedding: Face embedding vector.

        Returns:
            Newly generated face_id string.
        """
        face_id = f"face_{uuid.uuid4().hex[:8]}"
        self._embeddings[face_id] = embedding
        logger.info("Registered new face: %s", face_id)
        return face_id

    def load_embeddings_from_db(self, faces: List[dict]):
        """
        Pre-populate the in-memory store from persisted embeddings.
        Each dict should have 'face_id' and 'embedding' (np.ndarray or list).
        """
        for record in faces:
            face_id = record["face_id"]
            emb = np.array(record["embedding"], dtype=np.float32)
            self._embeddings[face_id] = emb
        logger.info("Loaded %d embeddings from database.", len(faces))

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(v)
        if norm == 0:
            return v
        return v / norm

    def crop_face(self, frame: np.ndarray, bbox: list, padding: float = 0.2) -> np.ndarray:
        """
        Crop and return a face region from the frame with optional padding.

        Args:
            frame:   Full BGR frame.
            bbox:    [x1, y1, x2, y2] bounding box.
            padding: Fractional padding around the face.

        Returns:
            Cropped face as NumPy array.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pw = int((x2 - x1) * padding)
        ph = int((y2 - y1) * padding)
        x1 = max(0, x1 - pw)
        y1 = max(0, y1 - ph)
        x2 = min(w, x2 + pw)
        y2 = min(h, y2 + ph)
        return frame[y1:y2, x1:x2].copy()
