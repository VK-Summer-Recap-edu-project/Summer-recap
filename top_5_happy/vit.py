import os
import csv
import time
import json
import cv2
import tempfile
import numpy as np
from pathlib import Path
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from feat import Detectorv2

INPUT_DIR   = Path("images")
OUTPUT_DIR  = Path("answer")
CSV_LOG     = Path("results.csv")
OUTPUT_DIR.mkdir(exist_ok=True)

FACE_WEIGHTS = "weights/yolov11n-face.pt"
IMG_SIZE        = 640
MIN_FACE_CONF   = 0.25
HAPPY_THRESHOLD = 0.50
MIN_FACE_PX     = 30
TOP_N           = 5

if not os.path.exists(FACE_WEIGHTS):
    raise FileNotFoundError(
        f"Не найден файл весов: {FACE_WEIGHTS}\n"
        f"Скачайте его один раз или укажите правильный путь."
    )

face_model = YOLO(FACE_WEIGHTS)
detector = Detectorv2(device="cpu")

def load_processed(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    processed = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            processed.add(row["filename"])
    return processed


def append_result(csv_path: Path, row: dict):
    file_exists = csv_path.exists()
    fieldnames = ["filename", "n_faces", "all_happy",
                  "mean_happy_conf", "min_happy_conf", "faces_json"]
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def analyze_photo(img_path: Path):
    t_start = time.perf_counter()
    t0 = time.perf_counter()
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t_read = time.perf_counter() - t0

    t0 = time.perf_counter()
    results = face_model(str(img_path), imgsz=IMG_SIZE, conf=MIN_FACE_CONF, iou=0.7)
    t_yolo = time.perf_counter() - t0

    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    faces_info = []
    happy_confs = []
    all_happy = True

    t_crop = 0.0
    t_feat = 0.0
    n_faces_used = 0

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        pad = 15
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(img_rgb.shape[1], x2 + pad); y2 = min(img_rgb.shape[0], y2 + pad)

        if (x2 - x1) < MIN_FACE_PX or (y2 - y1) < MIN_FACE_PX:
            continue

        t0 = time.perf_counter()
        face_crop = img_rgb[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR))
        t_crop += time.perf_counter() - t0

        t0 = time.perf_counter()
        try:
            fex = detector.detect(tmp_path, data_type="image")
        except Exception:
            t_feat += time.perf_counter() - t0
            continue
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        t_feat += time.perf_counter() - t0
        n_faces_used += 1

        if len(fex.emotions) == 0:
            continue

        probs = fex.emotions.iloc[0]
        if probs.isna().all():
            continue
        valid = probs.dropna()
        if len(valid) == 0:
            continue

        happy_col = None
        for c in probs.index:
            if c.lower() in ("happy", "happiness"):
                happy_col = c
                break

        if happy_col is None:
            all_happy = False
            top_emotion = valid.idxmax()
            top_conf = float(valid.max())
            faces_info.append((x1, y1, x2, y2, top_emotion, top_conf))
            continue

        happy_conf = float(probs[happy_col])
        if np.isnan(happy_conf):
            continue
        happy_confs.append(happy_conf)

        top_emotion = valid.idxmax()
        top_conf = float(valid.max())

        if not (top_emotion.lower() in ("happy", "happiness") and happy_conf >= HAPPY_THRESHOLD):
            all_happy = False

        faces_info.append((x1, y1, x2, y2, top_emotion, top_conf))

    t_total = time.perf_counter() - t_start

    timing = {
        "read": t_read,
        "yolo": t_yolo,
        "crop": t_crop,
        "feat": t_feat,
        "total": t_total,
        "n_faces": n_faces_used,
    }

    if not happy_confs:
        return {
            "path": img_path,
            "n_faces": len(faces_info),
            "all_happy": False,
            "mean_happy_conf": 0.0,
            "min_happy_conf": 0.0,
            "faces": faces_info,
            "_timing": timing,
        }

    return {
        "path": img_path,
        "n_faces": len(faces_info),
        "all_happy": all_happy,
        "mean_happy_conf": float(np.mean(happy_confs)),
        "min_happy_conf": float(np.min(happy_confs)),
        "faces": faces_info,
        "_timing": timing,
    }


def visualize_top(items, output_dir: Path):
    for i, item in enumerate(items, 1):
        img = cv2.imread(str(item["path"]))
        if img is None:
            continue
        for (x1, y1, x2, y2, emo, conf) in item["faces"]:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{emo} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, f"mean_happy={item['mean_happy_conf']:.3f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        out_path = output_dir / f"top{i}_{item['path'].name}"
        cv2.imwrite(str(out_path), img)
        print(f"Сохранено: {out_path}")

def main():
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_photos = sorted([p for p in INPUT_DIR.iterdir() if p.suffix.lower() in exts])
    print(f"Всего фото в {INPUT_DIR}: {len(all_photos)}")

    processed = load_processed(CSV_LOG)
    if processed:
        print(f"Уже обработано ранее: {len(processed)} — они будут пропущены.")
    photos = [p for p in all_photos if p.name not in processed]
    print(f"К обработке: {len(photos)}")

    sum_read = sum_yolo = sum_crop = sum_feat = sum_total = 0.0
    total_faces = 0
    n_photos_with_faces = 0

    t_main_start = time.perf_counter()

    for idx, p in enumerate(photos, 1):
        info = analyze_photo(p)

        if info is None:
            append_result(CSV_LOG, {
                "filename": p.name, "n_faces": 0, "all_happy": False,
                "mean_happy_conf": 0.0, "min_happy_conf": 0.0, "faces_json": "[]",
            })
            print(f"[{idx}/{len(photos)}] {p.name}: лиц не найдено")
            continue

        append_result(CSV_LOG, {
            "filename": info["path"].name,
            "n_faces": info["n_faces"],
            "all_happy": info["all_happy"],
            "mean_happy_conf": round(info["mean_happy_conf"], 6),
            "min_happy_conf": round(info["min_happy_conf"], 6),
            "faces_json": json.dumps(info["faces"], ensure_ascii=False),
        })

        tm = info["_timing"]
        sum_read  += tm["read"]
        sum_yolo  += tm["yolo"]
        sum_crop  += tm["crop"]
        sum_feat  += tm["feat"]
        sum_total += tm["total"]
        total_faces += tm["n_faces"]
        if tm["n_faces"] > 0:
            n_photos_with_faces += 1

        status = "✅ все счастливы" if info["all_happy"] else "—"
        print(f"[{idx}/{len(photos)}] {p.name}: лиц={info['n_faces']}, "
              f"mean_happy={info['mean_happy_conf']:.3f}, "
              f"min_happy={info['min_happy_conf']:.3f} {status} | "
              f"total={tm['total']*1000:.0f}ms "
              f"(yolo={tm['yolo']*1000:.0f}ms, feat={tm['feat']*1000:.0f}ms)")

    t_main_total = time.perf_counter() - t_main_start

    if photos:
        print("\n=== СВОДКА ПО ВРЕМЕНИ ===")
        print(f"Всего фото обработано: {len(photos)}")
        print(f"Общее время: {t_main_total:.1f}s "
              f"({len(photos)/t_main_total:.1f} фото/с)")
        print(f"  YOLO:    {sum_yolo:.1f}s ({sum_yolo/t_main_total*100:.0f}%)")
        print(f"  py-feat: {sum_feat:.1f}s ({sum_feat/t_main_total*100:.0f}%)")
        print(f"  crop+tmp:{sum_crop:.1f}s ({sum_crop/t_main_total*100:.0f}%)")
        print(f"  read:    {sum_read:.1f}s ({sum_read/t_main_total*100:.0f}%)")
        print(f"  (сумма этапов: {sum_total:.1f}s, "
              f"прочее: {t_main_total - sum_total:.1f}s)")
        if n_photos_with_faces > 0:
            print(f"  Среднее на фото с лицами: {sum_total/n_photos_with_faces*1000:.0f}ms")
        if total_faces > 0:
            print(f"  Среднее на лицо (py-feat): {sum_feat/total_faces*1000:.0f}ms")
            print(f"  Всего лиц обработано: {total_faces}")

    print("\n=== ОТБОР ТОП-%d ===" % TOP_N)
    happy_rows = []
    with open(CSV_LOG, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["all_happy"].lower() == "true" and int(row["n_faces"]) > 0:
                happy_rows.append(row)

    if not happy_rows:
        print("Не найдено фото, где все люди счастливы (по заданному порогу).")
        return

    happy_rows.sort(key=lambda r: float(r["mean_happy_conf"]), reverse=True)
    top = happy_rows[:TOP_N]

    print(f"Найдено {len(happy_rows)} фото, где все счастливы. Топ-{TOP_N}:")
    for i, row in enumerate(top, 1):
        print(f"{i}. {row['filename']} — лиц: {row['n_faces']}, "
              f"mean_happy: {row['mean_happy_conf']}, "
              f"min_happy: {row['min_happy_conf']}")

    top_items = []
    for row in top:
        top_items.append({
            "path": INPUT_DIR / row["filename"],
            "faces": json.loads(row["faces_json"]),
            "mean_happy_conf": float(row["mean_happy_conf"]),
        })
    visualize_top(top_items, OUTPUT_DIR)

if __name__ == "__main__":
    main()