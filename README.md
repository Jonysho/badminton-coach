# Badminton Coach 🏸

A computer-vision system for analyzing badminton footage and providing coaching feedback on technique, movement, and tactics.

---

## Project Structure

```text
badminton-coach/
├── src/
│   ├── video_reader.py       # Step 1: Basic OpenCV video reader
│   ├── pose_estimator.py     # Step 2: MediaPipe 33-landmark pose tracker
│   └── contact_detector.py   # Shuttlecock & Contact Point Detection Module
├── data/
│   ├── raw/                  # Input videos (e.g. data/raw/smash.mp4)
│   └── processed/            # Exported JSON artifacts (contact_data.json)
├── requirements.txt          # Python dependencies
├── .gitignore                # Version control exclusions
└── README.md                 # Project documentation
```

---

## Setup & Installation

```bash
cd /Users/jon/Documents/Y3/badminton-coach
source venv/bin/activate
pip install -r requirements.txt
```

---

## Step 1: Basic Video Reader

```bash
python src/video_reader.py --video data/raw/smash.mp4
```

---

## Step 2: MediaPipe Pose Estimation

```bash
python src/pose_estimator.py --video data/raw/smash.mp4
```

---

## Contact Point Detection Module

Detect the exact **Impact / Contact Point Frame** where the racket strikes the shuttlecock using spatial computer vision and motion differencing:

```bash
python src/contact_detector.py --video data/raw/smash.mp4
```

### Computer Vision Features:
1. **Player-Anchored Spatial ROI**: Restricts shuttle search to a dynamic box surrounding the player's upper body and reach area, filtering out 90% of background clutter (spectators, adjacent court players).
2. **Temporal Motion Subtraction ($\Delta I = |I_t - I_{t-1}|$)**: Isolates moving objects from the static court background.
3. **HSV Color Thresholding & Contour Filtering**: Filters bright white/yellow shuttle motion blobs by contour area ($8 - 400\text{px}$).
4. **Shuttle-to-Wrist Proximity**: Calculates Euclidean distance $d(t)$ between shuttle centroid and Racket Wrist landmark (MediaPipe Landmark 16).
5. **Interactive Controls**:
   - **`SPACE`**: Pause / Resume video playback.
   - **`d` / `a`** (or **Right/Left Arrows**): Step forward / backward **1 frame at a time**.
   - **`c`**: Mark and confirm current frame as the **Confirmed Contact Point**.
   - **`q`**: Save contact data to `data/processed/contact_data.json` and exit.
