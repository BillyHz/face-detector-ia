"""Real-time face recognition that greets detected people by name."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Tuple

import cv2
import pyttsx3
from deepface import DeepFace

# --- Configuration ---------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "db"
MODEL_NAME = "Facenet"          # regenerates db/representations_facenet.pkl on first run
DETECTOR_BACKEND = "opencv"
PROCESS_EVERY_N_FRAMES = 10
# Facenet uses euclidean L2 distance; lower means a closer match.
# Lower this (e.g. 0.6) to be stricter, raise it (e.g. 1.0) to be more lenient.
DISTANCE_THRESHOLD = 0.80
MIRROR_FRAME = True
VOICE_RATE = 125
WINDOW_NAME = "Face Recognition"


# --- Recognition -----------------------------------------------------------
def identity_to_name(identity_path: str) -> str:
    """Pull the person's folder name out of the matched image path."""
    return Path(identity_path).parent.name


def recognize(frame) -> Tuple[str, float]:
    """Return the closest match `(name, distance)` or a fallback sentinel."""
    try:
        results = DeepFace.find(
            img=frame,
            db_path=str(DB_PATH),
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            silent=True,
        )
    except Exception:
        return "No face detected", 0.0

    if not results or results[0].empty:
        return "No face detected", 0.0

    row = results[0].iloc[0]
    distance = float(row["distance"])
    name = identity_to_name(row["identity"])
    if distance > DISTANCE_THRESHOLD:
        return "Unknown", distance
    return name, distance


# --- Speech ----------------------------------------------------------------
class Greeter:
    """Run text-to-speech on a daemon thread to keep the capture loop snappy."""

    def __init__(self, rate: int = VOICE_RATE):
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", rate)

    def greet(self, name: str) -> None:
        if name and name not in ("No face detected", "Unknown"):
            threading.Thread(target=self._announce, args=(name,), daemon=True).start()

    def _announce(self, name: str) -> None:
        self._engine.say(f"Hello, {name}")
        self._engine.runAndWait()


# --- Display ---------------------------------------------------------------
def draw_label(frame, text: str, origin=(20, 50)) -> None:
    cv2.putText(frame, text, origin,
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)


# --- Main loop -------------------------------------------------------------
def run() -> None:
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError("Could not open webcam on device 0")

    greeter = Greeter()
    previous_name = ""
    frame_index = 0
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if MIRROR_FRAME:
                frame = cv2.flip(frame, 1)

            label = previous_name
            if frame_index % PROCESS_EVERY_N_FRAMES == 0:
                new_label, _ = recognize(frame)
                if new_label != previous_name:
                    greeter.greet(new_label)
                    previous_name = new_label
                    label = new_label

            draw_label(frame, label)
            cv2.imshow(WINDOW_NAME, frame)
            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
