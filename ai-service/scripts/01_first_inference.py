import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="First baseline inference script")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--conf", default=0.25, type=float)
    parser.add_argument("--expected-sha256", default="", type=str)
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    if not args.images.exists():
        raise FileNotFoundError(f"Images directory not found: {args.images}")

    args.out.mkdir(parents=True, exist_ok=True)
    annotated_dir = args.out / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    model_hash = sha256_file(args.model)
    if args.expected_sha256:
        if model_hash.lower().startswith(args.expected_sha256.lower()):
            print(f"OK: model file is identical to the original checkpoint ({model_hash[:12]}...).")
        else:
            print(f"WARNING: SHA-256 mismatch! Got {model_hash}")
    else:
        print(f"Model SHA-256: {model_hash}")

    model = YOLO(str(args.model))
    print(f"Task : {model.task}")
    print(f"Names: {model.names}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    image_files = sorted([p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not image_files:
        raise RuntimeError(f"No supported images found in {args.images}")

    rows = []
    for img_path in image_files:
        results = model.predict(source=str(img_path), conf=args.conf, verbose=False)
        r = results[0]
        plotted = r.plot()
        cv2.imwrite(str(annotated_dir / img_path.name), plotted)

        if r.boxes is not None and len(r.boxes) > 0:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                conf_val = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                rows.append({
                    "image": img_path.name,
                    "class_id": cls_id,
                    "class_name": model.names.get(cls_id, str(cls_id)),
                    "confidence": round(conf_val, 6),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                })

    csv_path = args.out / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"],
        )
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(args.model),
        "model_sha256": model_hash,
        "task": model.task,
        "names": model.names,
        "conf_threshold": args.conf,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "images_dir": str(args.images),
        "num_images": len(image_files),
        "num_detections": len(rows),
        "outputs": {
            "predictions_csv": str(csv_path),
            "annotated_dir": str(annotated_dir),
        },
    }
    manifest_path = args.out / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(rows)} detections across {len(image_files)} images to {args.out}")


if __name__ == "__main__":
    main()
