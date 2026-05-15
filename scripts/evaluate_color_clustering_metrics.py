import sys
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.extractor.segmentation import LijinPatternSegmentor


def fixed_k_quantize(seg, image, foreground_mask, k):
    ys, xs = np.where(foreground_mask > 0)
    if ys.size == 0:
        return np.zeros(foreground_mask.shape, dtype=np.uint8)

    smoothed = seg.smooth_regions(image)
    lab_image = cv2.cvtColor(smoothed, cv2.COLOR_RGB2LAB)
    pixels = lab_image[ys, xs].reshape(-1, 3).astype(np.float32)

    k = min(k, len(pixels))

    _, labels, centers = cv2.kmeans(
        pixels,
        k,
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
        5,
        cv2.KMEANS_PP_CENTERS,
    )

    label_map = np.zeros(foreground_mask.shape, dtype=np.uint8)
    label_map[ys, xs] = labels.flatten().astype(np.uint8) + 1

    label_map = cv2.medianBlur(label_map, 5)
    label_map[foreground_mask == 0] = 0
    return label_map


def count_color_blocks(label_map, foreground_mask):
    labels = np.unique(label_map[foreground_mask > 0])
    labels = labels[labels > 0]
    return len(labels)


def count_small_pieces(label_map, foreground_mask, ratio=0.01):
    foreground_area = np.count_nonzero(foreground_mask)
    small_thresh = foreground_area * ratio

    small_count = 0
    for lab in np.unique(label_map):
        if lab == 0:
            continue

        mask = (label_map == lab).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < small_thresh:
                small_count += 1

    return small_count


def label_map_to_preview(label_map):
    h, w = label_map.shape
    preview = np.full((h, w, 3), 255, dtype=np.uint8)

    rng = np.random.default_rng(2026)
    colors = {
        lab: rng.integers(40, 230, size=3, dtype=np.uint8)
        for lab in np.unique(label_map)
        if lab != 0
    }

    for lab, color in colors.items():
        preview[label_map == lab] = color

    return preview


def run_one_image(seg, image_path, output_dir):
    image = np.array(Image.open(image_path).convert("RGB"))
    foreground_mask = seg.extract_foreground_mask(image)

    results = []

    settings = [
        ("固定K-Means", "K=3", 3),
        ("固定K-Means", "K=5", 5),
        ("固定K-Means", "K=8", 8),
        ("固定K-Means", "K=10", 10),
    ]

    previews = [image]
    preview_titles = ["original"]

    for method, k_name, k in settings:
        label_map = fixed_k_quantize(seg, image, foreground_mask, k)
        regions = seg.collect_regions(image, label_map)

        color_blocks = count_color_blocks(label_map, foreground_mask)
        small_pieces = count_small_pieces(label_map, foreground_mask)
        svg_layers = len(regions)

        results.append({
            "sample": image_path.stem,
            "method": method,
            "k_setting": k_name,
            "color_blocks": color_blocks,
            "small_pieces": small_pieces,
            "svg_layers": svg_layers,
        })

        previews.append(label_map_to_preview(label_map))
        preview_titles.append(k_name)

    # 本文方法：自适应K + LAB合并
    adaptive_label_map = seg.quantize_foreground_regions(image, foreground_mask)
    adaptive_regions = seg.collect_regions(image, adaptive_label_map)

    results.append({
        "sample": image_path.stem,
        "method": "本文方法",
        "k_setting": "自适应K(3~6)+LAB合并",
        "color_blocks": count_color_blocks(adaptive_label_map, foreground_mask),
        "small_pieces": count_small_pieces(adaptive_label_map, foreground_mask),
        "svg_layers": len(adaptive_regions),
    })

    previews.append(label_map_to_preview(adaptive_label_map))
    preview_titles.append("adaptive")

    # 保存对比图
    target_h = 260
    resized = []
    for img in previews:
        h, w = img.shape[:2]
        scale = target_h / h
        new_w = int(w * scale)
        resized.append(cv2.resize(img, (new_w, target_h)))

    gap = np.full((target_h, 12, 3), 255, dtype=np.uint8)
    canvas = resized[0]
    for img in resized[1:]:
        canvas = np.hstack([canvas, gap, img])

    out_img = output_dir / f"{image_path.stem}_clustering_compare.png"
    Image.fromarray(canvas).save(out_img)

    return results


def main():
    image_dir = ROOT / "samples"
    output_dir = ROOT / "outputs" / "color_cluster_eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        list(image_dir.glob("*.png")) +
        list(image_dir.glob("*.jpg")) +
        list(image_dir.glob("*.jpeg"))
    )

    seg = LijinPatternSegmentor(use_sam=False)

    all_results = []
    for image_path in image_paths:
        all_results.extend(run_one_image(seg, image_path, output_dir))

    csv_path = output_dir / "color_clustering_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample",
                "method",
                "k_setting",
                "color_blocks",
                "small_pieces",
                "svg_layers",
            ],
        )
        writer.writeheader()
        writer.writerows(all_results)

    print(f"Done. Results saved to: {csv_path}")


if __name__ == "__main__":
    main()