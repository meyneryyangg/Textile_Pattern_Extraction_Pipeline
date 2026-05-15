"""Tests for line-art extraction and export."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.extractor.segmentation import LijinPatternSegmentor
from src.extractor.vectorize import PatternVectorizer


def create_test_image(path: Path) -> None:
    image = Image.new("RGB", (240, 240), color=(245, 235, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 30, 210, 210), outline=(120, 40, 20), width=8)
    draw.line((40, 180, 200, 60), fill=(30, 30, 30), width=6)
    draw.ellipse((80, 80, 160, 160), outline=(180, 60, 40), width=6)
    image.save(path)


def create_colored_partition_image(path: Path) -> None:
    image = Image.new("RGB", (220, 220), color=(244, 236, 224))
    draw = ImageDraw.Draw(image)
    draw.ellipse((30, 30, 190, 190), outline=(20, 20, 20), width=8, fill=(235, 228, 216))
    draw.polygon(
        [(110, 48), (145, 100), (110, 152), (75, 100)],
        outline=(20, 20, 20),
        fill=(188, 62, 42),
        width=6,
    )
    draw.ellipse((85, 85, 135, 135), outline=(20, 20, 20), fill=(110, 116, 124), width=6)
    image.save(path)


def create_low_contrast_flower_image(path: Path) -> None:
    image = Image.new("RGB", (240, 240), color=(156, 170, 52))
    draw = ImageDraw.Draw(image)
    petals = [
        (72, 86, 136, 146),
        (108, 72, 170, 132),
        (138, 96, 198, 156),
        (112, 126, 176, 188),
        (76, 132, 138, 192),
    ]
    for bbox in petals:
        draw.ellipse(bbox, fill=(238, 214, 198), outline=(245, 236, 228), width=4)

    centers = [
        (92, 108, 118, 132),
        (130, 92, 152, 116),
        (156, 116, 180, 140),
        (130, 146, 152, 170),
        (100, 152, 124, 176),
    ]
    for bbox in centers:
        draw.ellipse(bbox, fill=(181, 32, 45))

    draw.arc((30, 20, 210, 220), start=18, end=98, fill=(242, 242, 232), width=4)
    draw.arc((16, 42, 190, 232), start=188, end=266, fill=(242, 242, 232), width=4)
    image.save(path)


def test_extract_line_art_returns_non_empty_mask(tmp_path):
    image_path = tmp_path / "pattern.jpg"
    create_test_image(image_path)

    segmentor = LijinPatternSegmentor(use_sam=False)
    result = segmentor.extract_line_art(str(image_path))

    assert result["image_size"] == (240, 240)
    assert result["mask"].shape == (240, 240)
    assert result["image"].shape == (240, 240, 3)
    assert np.count_nonzero(result["mask"]) > 0
    assert result["image"][0, 0].tolist() == [255, 255, 255]


def test_extract_foreground_mask_keeps_low_contrast_flower(tmp_path):
    image_path = tmp_path / "low_contrast_flower.png"
    create_low_contrast_flower_image(image_path)

    segmentor = LijinPatternSegmentor(use_sam=False)
    image = np.array(Image.open(image_path).convert("RGB"))
    foreground = segmentor.extract_foreground_mask(image)

    assert foreground.shape == (240, 240)
    assert np.count_nonzero(foreground) > 8000


def test_export_line_art_svg_creates_svg_file(tmp_path):
    image_path = tmp_path / "pattern.jpg"
    create_test_image(image_path)

    segmentor = LijinPatternSegmentor(use_sam=False)
    vectorizer = PatternVectorizer()
    result = segmentor.extract_line_art(str(image_path))

    output_path = tmp_path / "line_art.svg"
    vectorizer.export_line_art_svg(result["mask"], str(output_path))

    assert output_path.exists()
    content = output_path.read_text(encoding="utf-8")
    assert "<svg" in content
    assert "stroke" in content


def test_extract_colored_pattern_returns_colored_preview(tmp_path):
    image_path = tmp_path / "colored_pattern.png"
    create_colored_partition_image(image_path)

    segmentor = LijinPatternSegmentor(use_sam=False)
    result = segmentor.extract_colored_pattern(str(image_path))

    assert result["image_size"] == (220, 220)
    assert len(result["regions"]) > 0
    unique_colors = np.unique(result["image"].reshape(-1, 3), axis=0)
    assert any((color != [255, 255, 255]).any() for color in unique_colors)
    assert np.count_nonzero(result["line_mask"]) > 0


def test_export_colored_pattern_svg_creates_filled_svg(tmp_path):
    image_path = tmp_path / "colored_pattern.png"
    create_colored_partition_image(image_path)

    segmentor = LijinPatternSegmentor(use_sam=False)
    vectorizer = PatternVectorizer()
    result = segmentor.extract_colored_pattern(str(image_path))

    output_path = tmp_path / "colored_pattern.svg"
    vectorizer.export_colored_pattern_svg(
        result["regions"],
        result["line_mask"],
        str(output_path),
        result["image_size"],
    )

    assert output_path.exists()
    content = output_path.read_text(encoding="utf-8")
    assert "<svg" in content
    assert "<path" in content
    assert "stroke=\"#111111\"" in content


def test_export_pattern_sheet_renders_pattern_shapes(tmp_path):
    vectorizer = PatternVectorizer(pattern_sheet_cols=1, pattern_sheet_cell_size=140)

    crop = np.full((40, 60, 3), 255, dtype=np.uint8)
    crop[8:32, 12:48] = [160, 80, 40]

    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[8:32, 12:48] = 255

    output_path = tmp_path / "pattern_sheet.svg"
    vectorizer.export_pattern_sheet(
        [
            {
                "crop": crop,
                "mask": mask,
                "dominant_color": [160, 80, 40],
            }
        ],
        str(output_path),
    )

    assert output_path.exists()
    content = output_path.read_text(encoding="utf-8")
    assert "<svg" in content
    assert "<path" in content
    assert "rgb(160,80,40)" in content
