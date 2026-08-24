# Real-time Face Recognition

Real-time face recognition with **DeepFace** that greets people by name over your system speakers. Built around OpenCV's camera capture, DeepFace's recognition pipeline, and `pyttsx3` for the voice greeting.

![demo](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue) ![opencv](https://img.shields.io/badge/opencv-4.x-green) ![deepface](https://img.shields.io/badge/deepface-latest-orange)

## Features

- Live webcam face detection and recognition
- Per-folder identity database (no labels or JSON to maintain)
- Voice greeting via offline TTS (works on Windows without extra setup)
- Non-blocking speech: the camera loop never freezes while the speaker plays
- Mirror-friendly frame, configurable recognition cadence, distance-based match threshold

## Requirements

- **Python 3.10 or 3.11** (TensorFlow 2.x has the most reliable wheels on those versions)
- A webcam
- macOS users need `espeak` (`brew install espeak`) for `pyttsx3`; Windows users need nothing extra

## Installation

```bash
# Clone, then inside the project folder:
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

On the first run DeepFace will download the chosen model weights (Facenet, ~95 MB) into `~/.deepface/weights/` and build the embeddings cache inside `db/`.

## Usage

```bash
python proyecto.py
```

A window named **Face Recognition** opens. The script greets each newly-detected person once. Press `q` to quit.

## Adding a new person to the database

DeepFace matches a face against every subfolder of `db/`. The folder name becomes the person's label and what gets spoken aloud.

1. Create a new folder under `db/` named **exactly as you want it to be spoken**. For example, `db/Ada Lovelace/` makes the app greet "Hello, Ada Lovelace".
2. Drop **3–5 clear, well-lit photos** of that person's face into the folder.
   - Front-facing, neutral expression works best for the first reference.
   - Variations (smiling, slight angle, different lighting) help generalization.
   - JPG or PNG; keep each image under a few MB.
3. Run `python proyecto.py`. DeepFace builds the embedding cache automatically the first time and the new person is recognized on subsequent runs.

To rename someone, rename their folder. To remove someone, delete their folder. Remove any cached pickles (they are in `.gitignore`) if you keep the repo under version control.

### Tips for better recognition

- More reference photos = better, especially across lighting and angles.
- Keep one person per folder. Mixed folders produce wrong labels.
- Crop the face so it occupies at least a third of the image.

## Configuration

All tunables live at the top of `proyecto.py`:

| Constant | Default | Purpose |
|---|---|---|
| `MODEL_NAME` | `"Facenet"` | DeepFace recognition model. Try `"ArcFace"` or `"Facenet512"` for sharper comparisons; each will rebuild its own cache under `db/`. |
| `DETECTOR_BACKEND` | `"opencv"` | Face detector used inside DeepFace. Lighter alternatives: `"yunet"`, `"mtcnn"`. |
| `PROCESS_EVERY_N_FRAMES` | `10` | Run recognition every N frames. Lower = snappier recognition, higher CPU. |
| `DISTANCE_THRESHOLD` | `0.80` | Facenet euclidean L2 threshold. Lower = stricter (fewer false positives), higher = more lenient (catches harder matches). |
| `MIRROR_FRAME` | `True` | Display the frame as a selfie-style mirror flip. |
| `VOICE_RATE` | `125` | Speech rate passed to `pyttsx3`. |

## Project layout

```
.
├── proyecto.py            # Main script
├── requirements.txt       # Pinned dependencies
├── .gitignore
├── README.md
└── db/                    # One folder per person, multiple photos each
    ├── Ada Lovelace/
    │   ├── photo_1.jpg
    │   └── photo_2.jpg
    ├── Alan Turing/
    │   └── ...
    └── ...
```

The DeepFace cache (`db/representations_facenet.pkl`) is generated next to your photos on the first recognition run and is excluded from git.

## Troubleshooting

- **`RuntimeError: Could not open webcam on device 0`** — another app is using the camera, or your camera index is not 0. Change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` etc.
- **No greeting even though the name appears** — make sure the speaker volume is up and that the folder name doesn't contain characters `pyttsx3` mispronounces badly.
- **`No face detected` flashes constantly** — try a different `DETECTOR_BACKEND` (e.g. `mtcnn`) or move to better lighting.
- **Wrong matches or everything looks similar** — increase `DISTANCE_THRESHOLD` slightly, or add more reference photos per person.
- **TensorFlow installation fails on Windows** — fall back to conda:
  ```bash
  conda create -n reconocimiento python=3.10 -y
  conda activate reconocimiento
  conda install -c conda-forge tensorflow opencv
  pip install deepface pyttsx3
  ```

## Acknowledgements

- [DeepFace](https://github.com/serengil/deepface) — face recognition pipeline.
- [OpenCV](https://opencv.org/) — camera capture and display.
- [pyttsx3](https://github.com/nateshmbhat/pyttsx3) — offline text-to-speech.
