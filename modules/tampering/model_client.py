import base64, json, os, sys, cv2, requests
import numpy as np
from pathlib import Path

TRUFOR_TIMEOUT_SEC = 15


def check_trufor(file_path: str | Path, server_url: str | None = None):
    url = (server_url or os.environ.get("TRUFOR_URL") or "").strip().rstrip("/")
    if not url:
        return {
            "score": None,
            "available": False,
            "confidence": None,
            "heatmap": None,
            "flags": ["trufor_url_not_set"],
        }

    try:
        with open(file_path, "rb") as f:
            resp = requests.post(
                f"{url}/predict",
                files={"file": (Path(file_path).name, f)},
                timeout=TRUFOR_TIMEOUT_SEC,
            )
        resp.raise_for_status()
        data = resp.json()

        raw = base64.b64decode(data["heatmap_b64"])
        gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        heatmap = (gray.astype(np.float32) / 255.0) if gray is not None else None
        score = round(float(data["score"]), 2)
        confidence = round(float(data["confidence"]), 2) if data.get("confidence") is not None else None

        flags = []
        if score >= 0.6:
            flags.append(f"trufor_tampering_detected (score={score:.2f})")
        elif score >= 0.35:
            flags.append(f"trufor_moderate_anomaly (score={score:.2f})")

        return {
            "score": score,
            "available": True,
            "confidence": confidence,
            "heatmap": heatmap,
            "flags": flags,
        }
    except Exception as exc:
        return {
            "score": None,
            "available": False,
            "confidence": None,
            "heatmap": None,
            "flags": [f"trufor_unavailable ({type(exc).__name__})"],
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 modules/tampering/model_client.py <image_path> [trufor_url]", file=sys.stderr)
        sys.exit(2)
    res = check_trufor(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    res["heatmap"] = f"array{res['heatmap'].shape}" if res["heatmap"] is not None else None
    print(json.dumps(res, indent=2))
