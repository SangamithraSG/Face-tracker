# AI Planning Document — Intelligent Face Tracker

## Step 1 — Understanding the Problem

Before writing any code, the problem was broken down into clear sub-problems:

### What the system must do
1. Accept a video file or RTSP stream as input
2. Detect faces in each frame
3. Generate a unique mathematical representation (embedding) for each face
4. Compare new faces against all previously seen faces
5. If the face is new — register it, assign an ID, count it as a new visitor
6. If the face has been seen before — recognize it, do NOT increment the visitor count
7. Log every time a face enters or exits the camera view
8. Save a cropped image of the face at each entry and exit
9. Store all data in a database
10. Be configurable without changing source code

### What the system must NOT do
- Use the `face_recognition` Python library (too inaccurate per problem statement)
- Increment the visitor count when the same person is seen again
- Lose data if interrupted unexpectedly

---

## Step 2 — Feature List

### Core features (mandatory)

| # | Feature | Module | Status |
|---|---|---|---|
| 1 | Real-time face detection using YOLO-based model | face_recognition_module.py | ✅ |
| 2 | ArcFace 512-d embedding generation | face_recognition_module.py | ✅ |
| 3 | Cosine similarity re-identification | face_recognition_module.py | ✅ |
| 4 | Auto-registration of new faces with UUID | face_recognition_module.py + database.py | ✅ |
| 5 | Unique visitor count (non-incrementing on re-ID) | database.py | ✅ |
| 6 | Entry event logging with cropped image | event_logger.py + pipeline.py | ✅ |
| 7 | Exit event logging with timestamp | event_logger.py + pipeline.py | ✅ |
| 8 | Date-partitioned image folder structure | event_logger.py | ✅ |
| 9 | Mandatory events.log file with rotation | event_logger.py | ✅ |
| 10 | SQLite database (faces + events tables) | database.py | ✅ |
| 11 | Configurable detection skip frames | config.json + pipeline.py | ✅ |
| 12 | Video file input support | pipeline.py | ✅ |
| 13 | RTSP stream support | pipeline.py | ✅ |
| 14 | Centroid-based multi-face tracking | tracker.py | ✅ |
| 15 | config.json for all parameters | config.json | ✅ |


## Step 3 — Architecture Planning

### Design principle: separation of concerns

Each module was designed to have exactly one job:

```
face_recognition_module.py  →  "I detect faces and generate embeddings"
tracker.py                  →  "I follow faces across frames and fire events"
database.py                 →  "I store and retrieve data persistently"
event_logger.py             →  "I write logs and save images to disk"
pipeline.py                 →  "I orchestrate everything in the right order"
main.py                     →  "I handle CLI args and start the pipeline"
config.json                 →  "I hold all tunable parameters"
```

This means: if recognition accuracy is wrong, only `face_recognition_module.py` needs changing. If the database needs to be swapped from SQLite to PostgreSQL, only `database.py` changes. No other file is affected.

### Key design decisions

**Decision 1: InsightFace buffalo_l over separate YOLO + model**
- buffalo_l bundles RetinaFace (YOLO backbone) + ArcFace in one download
- No separate YOLO weight file management required
- Satisfies both the YOLO detection and ArcFace recognition requirements

**Decision 2: Centroid tracker over DeepSORT**
- DeepSORT adds ~200MB of extra model weights
- Centroid tracking requires no additional models
- Configurable disappearance window handles blink/occlusion naturally
- Entry/exit detection via track creation/deletion is clean and testable

**Decision 3: In-memory embedding store with SQLite persistence**
- Embeddings are kept in a Python dict during the session for O(n) cosine search
- SQLite stores all metadata persistently
- On restart, embeddings could be loaded from DB (extendable)

**Decision 4: Frame-skipping for performance**
- Running InsightFace on every frame is expensive (300–500ms CPU / 20–40ms GPU)
- Frame-skipping reuses last detection result for N frames
- Configurable via detection_skip_frames in config.json
- Tracker handles interpolation between detection cycles

## Step 4 — Compute Load Estimation

### Variables affecting load
1. Resolution of input video
2. Number of faces in frame
3. GPU vs CPU inference
4. detection_skip_frames setting

### CPU-only scenario (Intel Core i7)

| Operation | Time per call | Calls per second | CPU load |
|---|---|---|---|
| InsightFace detect + embed (1 face) | 300–500 ms | 2–3 (with skip=3) | ~60–70% |
| Centroid tracker update | < 5 ms | 30 | < 1% |
| SQLite write | < 2 ms | event-driven | negligible |
| Image JPEG save | < 10 ms | event-driven | negligible |
| **Total** | | | **~60–75% CPU** |

Effective FPS with skip=3: **6–8 FPS**

### GPU scenario (NVIDIA RTX 3060 / T4)

| Operation | Time per call | Calls per second | GPU load |
|---|---|---|---|
| InsightFace detect + embed (1 face) | 20–40 ms | 25–50 (with skip=3) | ~30–50% |
| All other operations | negligible | — | < 1% |
| **Total** | | | **~30–50% GPU** |

Effective FPS with skip=3: **25–30 FPS**
VRAM: ~600 MB for buffalo_l model
RAM: ~300–500 MB total

---

## Step 5 — Risk Assessment & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Same person counted multiple times | High (core requirement broken) | similarity_threshold tuning + INSERT OR IGNORE in DB |
| Track lost on brief occlusion | Medium (false exit logged) | max_disappeared_frames buffer (default 60) |
| Database corruption on crash | Medium | SQLite WAL mode + INSERT OR IGNORE idempotency |
| Low FPS on CPU | Medium | Frame skipping (detection_skip_frames) |
| Model download fails on first run | Low | Clear error message + manual download instructions in README |

---

## Step 6 — Testing Plan

| Test | Method | Pass criteria |
|---|---|---|
| Same person not double-counted | Walk person out and back into frame | visitor count stays same |
| New person increments count | Walk new person into frame | count +1 |
| Entry image saved | Check logs/entries/YYYY-MM-DD/ | JPEG file exists with face crop |
| Exit logged | Walk person out | events table has exit row |
| events.log written | Open log file | Structured lines with timestamps |
| DB persists across restart | Stop and restart pipeline | DB retains all rows |
| RTSP mode works | Connect to camera | Same behaviour as file mode |

---
