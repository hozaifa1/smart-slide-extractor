# Smart Slide Extractor

Extract **only the presentation slides** from a video while **skipping face-focused frames** (e.g. talking head shots). The script uses scene-change detection, face detection, and perceptual hashing to produce a clean slide deck (PNG images + a PDF).

---

## Features

- 🎯 Finds real slide changes using **scene-change detection**
- 🚫 **Skips frames with faces** so you don't get speaker close-ups
- 🧠 Uses **perceptual hashing** to avoid near-duplicate slides
- 📊 Outputs: individual slide PNGs **and** a combined PDF
- 🚀 Tuned to be **forgiving** so it rarely misses slides

---

## 1. Prerequisites

- Python **3.9+** installed
- OpenCV can be installed via pip (`opencv-python`)
- Basic command-line familiarity

---

## 2. Installation

1. **Clone or download** this repository into any folder.
2. Open a terminal in the repo directory:

   ```bash
   cd smart-slide-extractor
   ```

3. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

4. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## 3. Usage: "Drop a video, get the slides"

You can either specify a video path explicitly, or let the script auto-pick the first `*.mp4` in the current folder.

### Option A – Explicit video path

From any folder:

```bash
python path/to/smart-slide-extractor/smart_slide_extractor.py "Day1_Part2.mp4"
```

### Option B – Auto-detect video in current folder

1. Go to the folder that contains your video:

   ```bash
   cd "F:/CenSE Winter School/Day1"
   ```

2. Run the script without arguments:

   ```bash
   python "F:/CenSE Winter School/smart-slide-extractor/smart_slide_extractor.py"
   ```

The script will:

- Open the video
- Sample frames at regular intervals (default: every 30 frames ≈ 1 sec at 30fps)
- Detect scene changes and discard near-identical frames
- Filter out frames with significant face area
- Save each accepted slide as a PNG into `extracted_slides_v2/`
- Build a `*_slides.pdf` that contains all extracted slides in order

---

## 4. Output

For a video named `Part 2.mp4`, you will get:

- A directory: `extracted_slides_v2/`
  - Files like: `Part 2_slide_0000.png`, `Part 2_slide_0001.png`, ...
- A PDF: `Part 2_slides.pdf` in the same `extracted_slides_v2/` folder

This makes it easy to:

- Share slides with students or colleagues
- Annotate slides in a PDF editor
- Quickly scroll through all visual content from a long lecture

---

## 5. Configuration

Key parameters live at the top of `smart_slide_extractor.py`:

- `SCENE_CHANGE_THRESHOLD` – how different two frames must be to count as a new slide
- `SAMPLE_INTERVAL` – how many frames to skip between checks (higher = faster, less precise)
- `FACE_AREA_THRESHOLD` – if faces cover more than this fraction of the frame, it is skipped
- `HASH_SIZE` / `HASH_THRESHOLD` – control how strict duplicate detection is
- `OUTPUT_DIR` – directory name where extracted slides and PDFs are saved

Feel free to tweak these values if you want **more** or **fewer** slides.

---

## 6. Tips & Best Practices

- For very long videos, keep `SAMPLE_INTERVAL` around 30–60 to balance quality and speed.
- If you are getting too many similar slides, lower `HASH_THRESHOLD` (more strict).
- If you are missing slides, try reducing `SCENE_CHANGE_THRESHOLD` slightly.
- Make sure the video has a **clear slide region** and reasonable lighting.

---

## 7. Publishing & Tags

If you host this project on GitHub, a good repo name is `smart-slide-extractor` and tags like these help discoverability:

- `slides`, `opencv`, `computer-vision`, `lecture-capture`, `python`

Contributions are welcome – for example, adding:

- CLI flags for thresholds
- Multi-threaded extraction
- Support for non-MP4 formats
