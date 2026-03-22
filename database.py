"""
database.py - Handles all SQLite database operations for the face tracker system.
"""

import sqlite3
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages SQLite database for face tracking events and visitor records."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Create and return a new database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Initialize database schema if not already present."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Table for registered faces
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS faces (
                    face_id TEXT PRIMARY KEY,
                    first_seen TIMESTAMP NOT NULL,
                    last_seen TIMESTAMP NOT NULL,
                    visit_count INTEGER DEFAULT 1,
                    thumbnail_path TEXT
                )
            """)

            # Table for entry/exit events
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    face_id TEXT NOT NULL,
                    event_type TEXT NOT NULL CHECK(event_type IN ('entry', 'exit')),
                    timestamp TIMESTAMP NOT NULL,
                    image_path TEXT,
                    FOREIGN KEY (face_id) REFERENCES faces(face_id)
                )
            """)

            # Table for unique visitor count summary
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS visitor_summary (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_start TIMESTAMP NOT NULL,
                    total_unique_visitors INTEGER DEFAULT 0,
                    last_updated TIMESTAMP NOT NULL
                )
            """)

            conn.commit()
            logger.info("Database initialized at: %s", self.db_path)

    def register_face(self, face_id: str, timestamp: datetime, thumbnail_path: Optional[str] = None):
        """Register a new face in the database."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO faces (face_id, first_seen, last_seen, visit_count, thumbnail_path)
                VALUES (?, ?, ?, 1, ?)
            """, (face_id, timestamp, timestamp, thumbnail_path))
            conn.commit()
        logger.debug("Registered face: %s", face_id)

    def update_face_last_seen(self, face_id: str, timestamp: datetime):
        """Update last seen timestamp for a face."""
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE faces SET last_seen = ?, visit_count = visit_count + 1
                WHERE face_id = ?
            """, (timestamp, face_id))
            conn.commit()

    def log_event(self, face_id: str, event_type: str, timestamp: datetime, image_path: Optional[str] = None):
        """Log an entry or exit event."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO events (face_id, event_type, timestamp, image_path)
                VALUES (?, ?, ?, ?)
            """, (face_id, event_type, timestamp, image_path))
            conn.commit()
        logger.debug("Logged event: face=%s type=%s", face_id, event_type)

    def get_unique_visitor_count(self) -> int:
        """Return the total number of unique faces registered."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM faces")
            return cursor.fetchone()[0]

    def get_all_events(self) -> List[Dict[str, Any]]:
        """Retrieve all logged events."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM events ORDER BY timestamp DESC
            """)
            return [dict(row) for row in cursor.fetchall()]

    def get_face_events(self, face_id: str) -> List[Dict[str, Any]]:
        """Retrieve all events for a specific face."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM events WHERE face_id = ? ORDER BY timestamp
            """, (face_id,))
            return [dict(row) for row in cursor.fetchall()]

    def face_exists(self, face_id: str) -> bool:
        """Check if a face ID is already registered."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT 1 FROM faces WHERE face_id = ?", (face_id,))
            return cursor.fetchone() is not None

    def get_summary(self) -> Dict[str, Any]:
        """Return a high-level summary of visitor stats."""
        with self._get_connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
            entries = conn.execute("SELECT COUNT(*) FROM events WHERE event_type='entry'").fetchone()[0]
            exits = conn.execute("SELECT COUNT(*) FROM events WHERE event_type='exit'").fetchone()[0]
            return {
                "total_unique_visitors": total,
                "total_entries": entries,
                "total_exits": exits
            }
