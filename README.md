# Badminton Coach 🏸

A computer-vision system for analyzing badminton footage and providing coaching feedback on technique, movement, and tactics.

---

## Step 1: Video Reader Foundation

Step 1 establishes the basic Python and OpenCV pipeline for loading video files, inspecting container metadata, reading frames sequentially, and displaying them in an interactive GUI window.

### Project Structure

```text
badminton-coach/
├── src/
│   └── video_reader.py    # Main script for loading and reading videos
├── data/
│   ├── raw/               # Store input video files (.mp4, .mov, .avi)
│   └── processed/         # Reserved for future step outputs
├── requirements.txt       # Python dependencies (OpenCV)
├── .gitignore             # Version control exclusions
└── README.md              # Project documentation
```

---

## 1. Setup & Installation

### Prerequisites
- Python **3.8+** (Python 3.12 recommended)
- macOS, Linux, or Windows

### Create Virtual Environment

It is recommended to use a virtual environment to manage dependencies cleanly.

1. Open your terminal and navigate to the project directory:
   ```bash
   cd /Users/jon/Documents/Y3/badminton-coach
   ```

2. Create a virtual environment named `venv`:
   ```bash
   python3 -m venv venv
   ```

3. Activate the virtual environment:
   - **macOS / Linux**:
     ```bash
     source venv/bin/activate
     ```
   - **Windows**:
     ```bash
     venv\Scripts\activate
     ```

4. Upgrade `pip` and install project dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 2. How to Run

Place your test video file inside the `data/raw/` directory (or specify any valid local video path).

Run `video_reader.py` with the `--video` (or `-v`) flag:

```bash
python src/video_reader.py --video data/raw/your_video.mp4
```

### Keyboard Controls
- Press **`q`** inside the video display window to stop playback and exit early.

---

## 3. How the Code Works

The core pipeline in [`src/video_reader.py`](file:///Users/jon/Documents/Y3/badminton-coach/src/video_reader.py) consists of 8 key steps:

1. **File Validation**: Checks `os.path.exists()` to ensure the video file exists before attempting playback.
2. **OpenCV Video Capture**: Calls `cap = cv2.VideoCapture(video_path)`, which opens the file and initializes the decoder backend.
3. **Stream Verification**: Checks `cap.isOpened()` to verify the file format and container header are valid.
4. **Metadata Extraction**: Reads container properties using `cap.get(cv2.CAP_PROP_*)`:
   - `CAP_PROP_FRAME_WIDTH` & `CAP_PROP_FRAME_HEIGHT` (Resolution)
   - `CAP_PROP_FPS` (Frames per second)
   - `CAP_PROP_FRAME_COUNT` (Total frames)
5. **Frame Reading**: Executes a `while True` loop calling `ret, frame = cap.read()`.
   - `ret` is a boolean indicating if the frame was successfully fetched.
   - `frame` is a 3D NumPy array containing color pixels in Blue-Green-Red (**BGR**) order.
6. **Frame Display**: Renders the current image array using `cv2.imshow(window_name, frame)`.
7. **Playback Timing & Input Handling**: Calls `cv2.waitKey(delay_ms) & 0xFF` to pause briefly between frames (calculated as `1000 / FPS` ms) and check if the user pressed `'q'` to exit.
8. **Resource Cleanup**: Calls `cap.release()` to free file locks and system decoders, followed by `cv2.destroyAllWindows()` to close GUI windows safely.

---

## 4. Test & Verification Procedure

Follow this test procedure to verify that **Step 1** is functioning correctly:

### Test A: Error Handling (Missing File)
Run the script with a non-existent file path:
```bash
python src/video_reader.py --video data/raw/non_existent.mp4
```
**Expected Output:**
```text
Error: Video file 'data/raw/non_existent.mp4' does not exist.
Please check the path and try again.
```

### Test B: Successful Video Playback & Metadata Verification
1. Copy any sample video file (e.g. `badminton_rally.mp4`) into `data/raw/`.
2. Execute:
   ```bash
   python src/video_reader.py --video data/raw/badminton_rally.mp4
   ```
**Expected Behavior:**
- Terminal prints a metadata header with filename, resolution, FPS, total frames, and duration.
- A popup window titled `Badminton Coach - Step 1 (...)` opens and plays the video smoothly at native speed.
- Pressing **`q`** immediately closes the window and returns to the command prompt with:
  `User stopped playback at frame X/Y.`
  `Video capture released and display windows closed.`
