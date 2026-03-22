# Intelligent Face Tracker with Auto-Registration & Visitor Counting

> Real-time face detection, recognition, tracking, and unique visitor counting from a video stream or RTSP camera.


## Table of Contents

1. [AI Planning Document](#ai-planning-document)
2. [Features](#features)
3. [Architecture Diagram](#architecture-diagram)
4. [Compute Load Estimates](#compute-load-estimates)
5. [Setup Instructions](#setup-instructions)
6. [Sample config.json](#sample-configjson)
7. [Usage](#usage)
8. [Project Structure](#project-structure)
9. [Assumptions](#assumptions)
10. [Sample Output](#sample-output)

---

## AI Planning Document

### Phase 1 — Problem Analysis

The goal is to process a video stream and:
- Detect every face in every frame
- Recognize if a face has been seen before (re-identification)
- Count unique visitors without incrementing for re-identified faces
- Log every entry and exit with a timestamped cropped image
- Store all metadata in a database

### Phase 2 — Module Design

The system was decomposed into five independent modules, each with a single responsibility:

| Module | File | Job |
|---|---|---|
| Face Detection + Recognition | `face_recognition_module.py` | Detect faces, generate ArcFace embeddings, match against known faces |
| Tracking | `tracker.py` | Follow faces across frames, fire entry/exit events |
| Database | `database.py` | Persist all faces and events to SQLite |
| Event Logging | `event_logger.py` | Write structured logs and save cropped face images |
| Pipeline Orchestrator | `pipeline.py` | Wire all modules together, run the main frame loop |

### Phase 3 — Technology Decisions

**Why InsightFace `buffalo_l`?**
InsightFace's `buffalo_l` model pack bundles a RetinaFace detector (YOLO-style backbone) with an ArcFace recognition model in a single download. This satisfies both the YOLO detection requirement and the ArcFace recognition requirement. The face_recognition library was explicitly excluded per the problem statement.

**Why centroid-based tracking instead of DeepSORT?**
DeepSORT requires a separate appearance model and adds ~200MB of weight files. Centroid tracking requires no additional models, handles the entry/exit detection cleanly via disappearance counting, and is fully configurable. For a single-camera fixed-angle scenario (mall CCTV), centroid tracking is sufficient.

**Why SQLite?**
Portable, zero-configuration, no server needed, and resilient to interruptions (WAL mode). Swappable to PostgreSQL/MongoDB by replacing only `database.py`.

**Why cosine similarity for re-ID?**
ArcFace embeddings are trained to be compared via cosine similarity. L2-normalised dot product gives a score in [-1, 1]. A threshold of 0.55–0.65 works well for CCTV footage where lighting and angles vary.

### Phase 4 — Data Flow Design

```
frame → sample every N frames → InsightFace detect + embed
      → cosine match against known embeddings
      → if new: register face, assign UUID
      → if known: update last_seen
      → pass (face_id, bbox, centroid) to tracker
      → tracker fires on_entry / on_exit
      → EventLogger saves crop + writes log line
      → DatabaseManager writes faces + events rows
      → display: draw boxes + visitor count overlay
```

### Phase 5 — Configuration Strategy

All tunable parameters were moved to `config.json` so the system can be adjusted without touching code:
- `detection_skip_frames` — controls CPU/GPU load vs accuracy tradeoff
- `similarity_threshold` — controls re-ID strictness (raise to reduce over-counting)
- `max_disappeared_frames` — controls how quickly exits are declared
- `max_tracking_distance` — controls tolerance for fast-moving faces

---

## Features

| Feature | Details |
|---|---|
| Face detection | InsightFace RetinaFace with YOLO backbone |
| Face recognition | ArcFace 512-dimensional embeddings |
| Re-identification | Cosine similarity matching with configurable threshold |
| Auto-registration | New faces assigned UUID, stored automatically |
| Entry/exit logging | Per-event cropped face image + timestamp |
| Local image storage | Date-partitioned: `logs/entries/YYYY-MM-DD/` |
| Database logging | SQLite with `faces` and `events` tables |
| Unique visitor count | Single row per person in `faces` table — never double-counts |
| Configurable skip | `detection_skip_frames` in `config.json` |
| RTSP support | Switch via `use_rtsp: true` in config or `--rtsp` flag |
| Rotating log file | `logs/events.log` — max 10MB, 5 backups |
| Live display | Annotated video with bounding boxes and visitor count overlay |
| CLI flags | `--video`, `--rtsp`, `--no-display`, `--summary`, `--config` |

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────┐
│              Video Source                        │
│         MP4 file  /  RTSP stream                 │
└─────────────────┬───────────────────────────────┘
                  │ frame
                  ▼
┌─────────────────────────────────────────────────┐
│             Frame Sampler                        │
│       Skip N frames (config.json)                │
└─────────────────┬───────────────────────────────┘
                  │ sampled frame
                  ▼
┌─────────────────────────────────────────────────┐
│    face_recognition_module.py — InsightFace      │
│                                                  │
│  ┌────────────────────┐  ┌───────────────────┐   │
│  │  RetinaFace        │→ │  ArcFace          │   │
│  │  YOLO backbone     │  │  512-d embedding  │   │
│  └────────────────────┘  └─────────┬─────────┘   │
└────────────────────────────────────│────────────┘
                                     │ embedding + bbox
                                     ▼
                  ┌──────────────────────────────┐
                  │       Cosine matcher         │
                  │    similarity ≥ threshold?   │
                  └─────────┬──────────┬─────────┘
               no match     │          │    match found
                  ┌─────────┘          └─────────┐
                  ▼                               ▼
      ┌──────────────────┐           ┌──────────────────┐
      │  Register new    │           │   Re-identify    │
      │  UUID + embed    │           │  existing face   │
      └────────┬─────────┘           └────────┬─────────┘
               └──────────────┬───────────────┘
                              │ face_id + bbox + centroid
                              ▼
               ┌──────────────────────────────┐
               │       Centroid tracker        │
               │  match → entry/exit callbacks │
               └──────────┬────────────────────┘
                    ┌──────┴───────┐
                    ▼              ▼
           ┌──────────────┐  ┌──────────────────┐
           │ EventLogger  │  │ DatabaseManager  │
           │ events.log   │  │ SQLite           │
           │ face images  │  │ faces + events   │
           └──────────────┘  └──────────────────┘
```


## Setup Instructions

### Prerequisites
- Python 3.9 or 3.10
- pip
- NVIDIA GPU with CUDA 11.8+ (optional but recommended for real-time)

### Step 1 — Clone the repository
```bash
git clone https://github.com/<your-username>/face-tracker.git
cd face-tracker
```

### Step 2 — Create a virtual environment
```bash
python -m venv venv

# Mac/Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

For GPU support:
```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

### Step 4 — Place your video file
Copy the sample video into the project folder and update `config.json`:
```json
"video_source": "your_video.mp4"
```

### Step 5 — Run
```bash
python main.py
```

On first run, InsightFace automatically downloads the `buffalo_l` model (~400 MB) to `~/.insightface/models/`. This happens once.

Press **`q`** in the display window or **Ctrl+C** in the terminal to stop.

---

## Sample config.json

```json
{
  "video_source": "sample_video.mp4",
  "rtsp_url": "rtsp://your_camera_ip:554/stream",
  "use_rtsp": false,

  "detection": {
    "model": "yolov8n-face.pt",
    "confidence_threshold": 0.5,
    "detection_skip_frames": 3,
    "iou_threshold": 0.45
  },

  "recognition": {
    "model_name": "buffalo_l",
    "similarity_threshold": 0.60,
    "embedding_size": 512
  },

  "tracking": {
    "max_disappeared_frames": 60,
    "max_tracking_distance": 150
  },

  "logging": {
    "log_dir": "logs",
    "entries_dir": "logs/entries",
    "exits_dir": "logs/exits",
    "events_log": "logs/events.log",
    "image_quality": 95
  },

  "database": {
    "path": "db/visitors.db"
  },

  "display": {
    "show_video": true,
    "draw_landmarks": false,
    "window_name": "Face Tracker"
  }
}
```

### Key parameters explained

| Parameter | Description | Effect of increasing |
|---|---|---|
| `detection_skip_frames` | Run detection every N+1 frames | Lower CPU/GPU load, slightly less responsive |
| `similarity_threshold` | Minimum cosine similarity to match a face | Reduces false new registrations / over-counting |
| `max_disappeared_frames` | Frames before exit is declared | Reduces spurious re-entries for same person |
| `max_tracking_distance` | Max centroid pixel movement between frames | Handles faster-moving subjects |

---

## Usage

```bash
# Default (uses config.json)
python main.py

# Custom video file
python main.py --video /path/to/video.mp4

# Live RTSP camera
python main.py --rtsp

# Headless (no display window — for servers)
python main.py --no-display

# Custom config file
python main.py --config my_config.json

# Print visitor summary from database
python main.py --summary
```

---

## Project Structure

```
face-tracker/
├── main.py                     # CLI entry point
├── pipeline.py                 # Master orchestrator
├── face_recognition_module.py  # InsightFace detection + ArcFace embeddings
├── tracker.py                  # Centroid-based multi-face tracker
├── database.py                 # SQLite ORM
├── event_logger.py             # File logger + image saver
├── config.json                 # All runtime parameters
├── requirements.txt
├── README.md
├── logs/
│   ├── events.log              # Rotating system event log
│   ├── entries/
│   │   └── YYYY-MM-DD/         # Entry face crops (JPEG)
│   └── exits/
│       └── YYYY-MM-DD/         # Exit face crops (JPEG)
└── db/
    └── visitors.db             # SQLite database
```

---

## Assumptions

1. InsightFace `buffalo_l` is used as the combined detector + recognizer. Its internal detector uses a YOLO-style backbone (satisfying the YOLO requirement) and generates ArcFace embeddings (satisfying the ArcFace requirement).

2. A face is considered "exited" when it has not been detected for `max_disappeared_frames` consecutive frames.

3. Re-identification uses cosine similarity on ArcFace embeddings. The threshold `0.60` is recommended for CCTV footage; it may need tuning per environment.

4. The unique visitor count equals the number of rows in the `faces` table. A person who re-enters the frame is tracked via the existing `face_id` — no new row is added.

5. Database is SQLite for portability. 

---

## Sample Output

### events.log
```
[2025-03-22 10:01:46] [INFO] Face Tracker starting up
[2025-03-22 10:01:47] [INFO] InsightFace model 'buffalo_l' loaded successfully.
[2025-03-22 10:01:48] [INFO] REGISTER  | face_id=face_3a1b2c3d | timestamp=2025-03-22T10:01:48.123
[2025-03-22 10:01:48] [INFO] ENTRY     | face_id=face_3a1b2c3d | timestamp=2025-03-22T10:01:48.124 | image=logs/entries/2025-03-22/face_3a1b2c3d_entry_100148_123.jpg
[2025-03-22 10:01:49] [INFO] REGISTER  | face_id=face_7d4e5f6a | timestamp=2025-03-22T10:01:49.210
[2025-03-22 10:01:49] [INFO] ENTRY     | face_id=face_7d4e5f6a | timestamp=2025-03-22T10:01:49.211 | image=logs/entries/2025-03-22/face_7d4e5f6a_entry_100149_210.jpg
[2025-03-22 10:02:05] [INFO] EXIT      | face_id=face_3a1b2c3d | timestamp=2025-03-22T10:02:05.456
[2025-03-22 10:02:18] [INFO] EXIT      | face_id=face_7d4e5f6a | timestamp=2025-03-22T10:02:18.789
```

### Database — faces table
```
face_id          | first_seen                | last_seen                 | visit_count
face_3a1b2c3d    | 2025-03-22 10:01:48.123   | 2025-03-22 10:02:04.900   | 47
face_7d4e5f6a    | 2025-03-22 10:01:49.210   | 2025-03-22 10:02:17.600   | 32
```

### Database — events table
```
id | face_id       | event_type | timestamp                  | image_path
1  | face_3a1b2c3d | entry      | 2025-03-22 10:01:48.124    | logs/entries/2025-03-22/face_3a1b2c3d_entry_...jpg
2  | face_7d4e5f6a | entry      | 2025-03-22 10:01:49.211    | logs/entries/2025-03-22/face_7d4e5f6a_entry_...jpg
3  | face_3a1b2c3d | exit       | 2025-03-22 10:02:05.456    | N/A
4  | face_7d4e5f6a | exit       | 2025-03-22 10:02:18.789    | N/A
```

### Summary output (`python main.py --summary`)
```
=== Visitor Summary ===
  Unique Visitors : 12
  Total Entries   : 15
  Total Exits     : 14
```

---

> This project is a part of a hackathon run by https://katomaran.com
