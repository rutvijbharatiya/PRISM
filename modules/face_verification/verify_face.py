import warnings
warnings.filterwarnings("ignore")

import json
import pickle
from pathlib import Path
import cv2
import numpy as np
from deepface import DeepFace

BASE_DIR = Path(__file__).parent
DATASET_DIR = Path(__file__).resolve().parents[2] / "samples" / "passports"
CACHE_FILE = BASE_DIR / "face_embeddings.pkl"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "face_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def capture_live_frame(camera_index: int = 0) -> str:
    cap = cv2.VideoCapture(camera_index)
    frame_path = str(OUTPUT_DIR / "live_capture.jpg")
    print("SPACE: Capture  |  Q: Quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        cv2.putText(display, "SPACE: Capture | Q: Quit", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("PRISM - Live Face Capture", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            cv2.imwrite(frame_path, frame)
            break
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return frame_path


def load_or_build_db(model_name: str = "ArcFace", detector_backend: str = "retinaface") -> list:
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)

    records = []
    images = list(DATASET_DIR.rglob("*.jpg")) + list(DATASET_DIR.rglob("*.png"))
    print(f"Building face database from {len(images)} passports (one-time setup)...")

    for img_path in images:
        try:
            rep = DeepFace.represent(
                img_path=str(img_path),
                model_name=model_name,
                detector_backend=detector_backend,
                enforce_detection=True,
            )[0]["embedding"]
            vec = np.array(rep, dtype=np.float32)
            vec /= np.linalg.norm(vec) + 1e-10
            records.append({
                "id": img_path.stem,
                "path": str(img_path),
                "embedding": vec,
            })
        except ValueError:
            # Skip images where no face is detected
            continue

    with open(CACHE_FILE, "wb") as f:
        pickle.dump(records, f)
    print(f"Saved {len(records)} face embeddings to {CACHE_FILE.name}")
    return records


def verify_against_all(
    live_image_path: str,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
    threshold: float = 0.68,
) -> dict:
    # 1. Anti-spoofing on live frame only
    live_faces = DeepFace.extract_faces(
        img_path=live_image_path,
        detector_backend=detector_backend,
        anti_spoofing=True,
        enforce_detection=True,
    )
    is_live = all(face.get("is_real", False) for face in live_faces)

    if not is_live:
        return {
            "status": "rejected",
            "is_match": False,
            "is_live": False,
            "spoof_detected": True,
            "matched_id": None,
            "similarity_score": 0.0,
        }

    # 2. Extract embedding for live frame
    live_rep = DeepFace.represent(
        img_path=live_image_path,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=True,
    )[0]["embedding"]
    live_vec = np.array(live_rep, dtype=np.float32)
    live_vec /= np.linalg.norm(live_vec) + 1e-10

    # 3. Cross-check against every passport in the cache
    db = load_or_build_db(model_name, detector_backend)
    best_match = None
    best_distance = float("inf")

    for rec in db:
        cosine_dist = 1.0 - float(np.dot(live_vec, rec["embedding"]))
        if cosine_dist < best_distance:
            best_distance = cosine_dist
            best_match = rec

    is_match = bool(best_distance <= threshold)
    similarity_score = round(max(0.0, min(1.0, 1.0 - best_distance)) * 100, 2)

    # 4. Save annotated output
    annotated_path = str(OUTPUT_DIR / "verified_result.jpg")
    frame = cv2.imread(live_image_path)
    label = f"MATCH: {best_match['id']} ({similarity_score}%)" if is_match else f"NO MATCH ({similarity_score}%)"
    color = (0, 200, 0) if is_match else (0, 0, 255)
    cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.imwrite(annotated_path, frame)

    return {
        "status": "ok",
        "is_match": is_match,
        "is_live": True,
        "spoof_detected": False,
        "checked_passports": len(db),
        "matched_id": best_match["id"] if is_match else None,
        "closest_id": best_match["id"] if best_match else None,
        "similarity_score": similarity_score,
        "distance": round(best_distance, 4),
        "threshold": threshold,
        "annotated_frame_path": annotated_path,
    }

