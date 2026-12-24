import warnings
warnings.filterwarnings("ignore")

import json
import pickle
from pathlib import Path
import cv2
import numpy as np
from deepface import DeepFace

BASE_DIR = Path(__file__).parent
DATASET_DIR = Path(__file__).resolve().parents[2] / "db" / "registered_passports"
CACHE_FILE = BASE_DIR / "face_embeddings.pkl"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "face_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def capture_live_frame(camera_index: int = 0) -> str:
    frame_path = str(OUTPUT_DIR / "live_capture.jpg")
    Path(frame_path).unlink(missing_ok=True)
    cap = None
    captured = False
    window_open = False
    try:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            return ""
        print("SPACE: Capture  |  Q: Quit")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()
            cv2.putText(display, "SPACE: Capture | Q: Quit", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("PRISM - Live Face Capture", display)
            window_open = True

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                captured = bool(cv2.imwrite(frame_path, frame))
                break
            elif key == ord("q"):
                break
    except cv2.error as exc:
        raise RuntimeError(
            "PRISM could not open the live camera preview. Close other camera apps, "
            "then reinstall GUI-enabled OpenCV with `pip install -r requirements.txt`."
        ) from exc
    finally:
        if cap is not None:
            cap.release()
        if window_open:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
    return frame_path if captured else ""


def load_or_build_db(model_name: str = "ArcFace", detector_backend: str = "retinaface") -> list:
    images = list(DATASET_DIR.rglob("*.jpg")) + list(DATASET_DIR.rglob("*.png")) if DATASET_DIR.exists() else []
    # Duplicate search is optional. Do not build a cache from test fixtures or
    # persist uploaded passport portraits when no enrolled gallery is present.
    if not images:
        return []
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)

    records = []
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


def _crop_detected_face(
    image_path: str,
    output_path: Path,
    detector_backends: tuple[str, ...] = ("retinaface", "opencv"),
) -> tuple[str | None, str | None]:
    """Detect the largest face, crop with margin, and upscale small portraits."""
    image = cv2.imread(str(image_path))
    if image is None:
        return None, None

    for backend in detector_backends:
        try:
            faces = DeepFace.extract_faces(
                img_path=str(image_path),
                detector_backend=backend,
                enforce_detection=True,
                align=True,
            )
        except Exception:
            continue
        if not faces:
            continue

        areas = [face.get("facial_area") or {} for face in faces]
        best_idx = max(
            range(len(faces)),
            key=lambda idx: int(areas[idx].get("w", 0)) * int(areas[idx].get("h", 0)),
        )
        area = areas[best_idx]
        x, y, width, height = (int(area.get(k, 0)) for k in ("x", "y", "w", "h"))
        if width <= 0 or height <= 0:
            continue

        margin_x = max(4, int(width * 0.15))
        margin_y = max(4, int(height * 0.15))
        image_h, image_w = image.shape[:2]
        left = max(0, x - margin_x)
        top = max(0, y - margin_y)
        right = min(image_w, x + width + margin_x)
        bottom = min(image_h, y + height + margin_y)
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            continue
        if min(crop.shape[:2]) < 112:
            scale = 112 / min(crop.shape[:2])
            crop = cv2.resize(
                crop,
                (max(112, int(crop.shape[1] * scale)), max(112, int(crop.shape[0] * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), crop):
            continue
        return str(output_path), backend
    return None, None


def verify_live_against_document(
    doc_path: str,
    selfie_path: str,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
    threshold: float = 0.68,
) -> dict:
    """Compare a live selfie with a detected card portrait and check duplicates."""
    doc_crop, doc_backend = _crop_detected_face(
        doc_path,
        OUTPUT_DIR / "document_face_crop.jpg",
        (detector_backend, "opencv") if detector_backend != "opencv" else ("opencv",),
    )
    if not doc_crop:
        return {
            "status": "review",
            "is_match": False,
            "is_live": None,
            "duplicate_id_hit": False,
            "similarity_score": 0.0,
            "summary": "No document portrait could be detected.",
        }

    live_faces = []
    spoof_supported = True
    live_backend = None
    for backend in tuple(dict.fromkeys((detector_backend, "opencv"))):
        try:
            live_faces = DeepFace.extract_faces(
                img_path=str(selfie_path),
                detector_backend=backend,
                anti_spoofing=True,
                enforce_detection=True,
            )
            live_backend = backend
            spoof_supported = True
            break
        except Exception:
            # Some DeepFace installations do not include an anti-spoof model.
            spoof_supported = False
            try:
                live_faces = DeepFace.extract_faces(
                    img_path=str(selfie_path),
                    detector_backend=backend,
                    enforce_detection=True,
                )
                live_backend = backend
                break
            except Exception:
                continue
    if not live_faces:
        return {
            "status": "review",
            "is_match": False,
            "is_live": None if not spoof_supported else False,
            "duplicate_id_hit": False,
            "similarity_score": 0.0,
            "summary": "No face could be detected in the live selfie.",
        }

    is_live = (
        all(bool(face.get("is_real", False)) for face in live_faces)
        if spoof_supported else None
    )
    if is_live is False:
        return {
            "status": "rejected",
            "is_match": False,
            "is_live": False,
            "spoof_detected": True,
            "duplicate_id_hit": False,
            "similarity_score": 0.0,
            "summary": "The live selfie failed anti-spoofing checks.",
        }

    live_crop, crop_backend = _crop_detected_face(
        selfie_path,
        OUTPUT_DIR / "live_face_crop.jpg",
        (live_backend or detector_backend, "opencv"),
    )
    if not live_crop:
        return {
            "status": "review",
            "is_match": False,
            "is_live": is_live,
            "duplicate_id_hit": False,
            "similarity_score": 0.0,
            "summary": "A face crop could not be prepared from the selfie.",
        }

    comparison = DeepFace.verify(
        img1_path=doc_crop,
        img2_path=live_crop,
        model_name=model_name,
        detector_backend="skip",
        enforce_detection=False,
        distance_metric="cosine",
    )
    distance = float(comparison.get("distance", 1.0))
    # Use PRISM's configured threshold consistently for both the displayed
    # distance and the final decision; DeepFace's built-in threshold varies by
    # model and could otherwise silently override this parameter.
    is_match = bool(distance <= threshold)

    duplicate_id = None
    duplicate_distance = None
    indexed_document = False
    try:
        doc_embedding = DeepFace.represent(
            img_path=doc_crop,
            model_name=model_name,
            detector_backend="skip",
            enforce_detection=False,
        )[0]["embedding"]
        doc_vector = np.asarray(doc_embedding, dtype=np.float32)
        doc_vector /= np.linalg.norm(doc_vector) + 1e-10
        doc_resolved = Path(doc_path).resolve()
        records = load_or_build_db(model_name, detector_backend)
        for record in records:
            if Path(str(record.get("path", ""))).resolve() == doc_resolved:
                continue
            distance_to_record = 1.0 - float(np.dot(doc_vector, record["embedding"]))
            if distance_to_record <= threshold and (
                duplicate_distance is None or distance_to_record < duplicate_distance
            ):
                duplicate_distance = distance_to_record
                duplicate_id = record.get("id")
    except Exception:
        # Duplicate search is an additional signal; a failed cache must not hide
        # the direct document-to-selfie comparison result.
        pass

    similarity_score = round(max(0.0, min(1.0, 1.0 - distance)) * 100, 2)
    return {
        "status": "ok",
        "is_match": is_match,
        "is_live": is_live,
        "anti_spoof_supported": spoof_supported,
        "doc_detector_backend": doc_backend,
        "live_detector_backend": crop_backend,
        "similarity_score": similarity_score,
        "distance": round(distance, 4),
        "threshold": threshold,
        "duplicate_id_hit": duplicate_id is not None,
        "duplicate_id": duplicate_id,
        "duplicate_distance": round(duplicate_distance, 4) if duplicate_distance is not None else None,
        "indexed_document": indexed_document,
        "document_face_crop": doc_crop,
        "live_face_crop": live_crop,
        "summary": "Face comparison completed.",
    }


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

