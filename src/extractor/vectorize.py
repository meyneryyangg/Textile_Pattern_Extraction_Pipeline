"""
纹样矢量化导出模块
将提取的纹样转换为 SVG 矢量图
"""
import base64
import io
import numpy as np
from PIL import Image
import svgwrite
import cv2
from typing import Dict, List, Optional


class PatternVectorizer:
    """将位图纹样转换为 SVG 矢量图"""

    def __init__(
        self,
        pattern_sheet_cols: int = 4,
        pattern_sheet_cell_size: int = 120,
        pattern_sheet_padding: int = 10,
        line_art_svg_min_path_length: int = 20,
        line_art_svg_stroke_width: float = 1.2,
    ):
        self.pattern_sheet_cols = pattern_sheet_cols
        self.pattern_sheet_cell_size = pattern_sheet_cell_size
        self.pattern_sheet_padding = pattern_sheet_padding
        self.line_art_svg_min_path_length = line_art_svg_min_path_length
        self.line_art_svg_stroke_width = line_art_svg_stroke_width

    def bitmap_to_svg_paths(self, mask: np.ndarray, color: List[int]) -> List[str]:
        """将二值 mask 转换为 SVG path 数据"""
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        paths = []
        for cnt in contours:
            if len(cnt) < 3:
                continue
            # 简化轮廓点
            # wyy 实验一 原始数据0.02
            epsilon = 0.01 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            points = approx.reshape(-1, 2)
            if len(points) < 3:
                continue
            d = f"M {points[0][0]} {points[0][1]} "
            d += " ".join(f"L {p[0]} {p[1]}" for p in points[1:])
            d += " Z"
            paths.append(d)
        return paths

    def export_pattern_svg(self, pattern: Dict, output_path: str) -> str:
        """
        导出单个纹样为 SVG

        Args:
            pattern: 纹样数据字典（来自 segmentation 模块）
            output_path: 输出 SVG 文件路径

        Returns:
            SVG 文件路径
        """
        crop = pattern["crop"]
        mask = pattern.get("mask")
        h, w = crop.shape[:2]
        color = pattern.get("dominant_color", [100, 100, 100])

        dwg = svgwrite.Drawing(output_path, size=(w, h))
        dwg.add(dwg.rect(insert=(0, 0), size=(w, h), fill="white"))

        if mask is not None:
            svg_color = f"rgb({color[0]},{color[1]},{color[2]})"
            paths = self.bitmap_to_svg_paths(mask, color)
            for path_d in paths:
                dwg.add(dwg.path(d=path_d, fill=svg_color, stroke="none"))
        else:
            # 无 mask 时直接嵌入位图
            import base64, io
            img_pil = Image.fromarray(crop)
            buf = io.BytesIO()
            img_pil.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            dwg.add(dwg.image(
                href=f"data:image/png;base64,{b64}",
                insert=(0, 0), size=(w, h)
            ))

        dwg.save()
        return output_path

    # def export_pattern_sheet(self, patterns: List[Dict], output_path: str, cols: int | None = None) -> str:
    def export_pattern_sheet(self, patterns: List[Dict], output_path: str, cols: Optional[int] = None) -> str:
        """
        将多个纹样导出为一张纹样图谱 SVG

        Args:
            patterns: 纹样列表
            output_path: 输出路径
            cols: 每行列数

        Returns:
            SVG 文件路径
        """
        if cols is None:
            cols = self.pattern_sheet_cols
        cell_size = self.pattern_sheet_cell_size
        padding = self.pattern_sheet_padding
        title_height = 40
        rows = (len(patterns) + cols - 1) // cols
        total_w = cols * (cell_size + padding) + padding
        total_h = title_height + rows * (cell_size + padding) + padding

        dwg = svgwrite.Drawing(output_path, size=(total_w, total_h))
        dwg.add(dwg.rect(insert=(0, 0), size=(total_w, total_h), fill="#f5f0e8"))

        # 标题
        dwg.add(dwg.text(
            "纹样图谱",
            insert=(total_w // 2, 30),
            text_anchor="middle",
            font_size="18px",
            font_family="serif",
            fill="#333"
        ))

        for idx, pattern in enumerate(patterns):
            row = idx // cols
            col = idx % cols
            x = padding + col * (cell_size + padding)
            y = padding + row * (cell_size + padding) + title_height

            # 纹样背景框
            dwg.add(dwg.rect(
                insert=(x, y), size=(cell_size, cell_size),
                fill="white", stroke="#ccc", stroke_width=1,
                rx=4, ry=4
            ))

            # 纹样编号
            dwg.add(dwg.text(
                f"#{idx+1}",
                insert=(x + 5, y + 15),
                font_size="10px",
                fill="#999"
            ))

            # 颜色块
            color = pattern.get("dominant_color", [150, 100, 80])
            svg_color = f"rgb({color[0]},{color[1]},{color[2]})"
            dwg.add(dwg.rect(
                insert=(x + cell_size - 20, y + 5),
                size=(15, 15),
                fill=svg_color,
                rx=2, ry=2
            ))

            crop = pattern.get("crop")
            if crop is None:
                continue

            crop_h, crop_w = crop.shape[:2]
            if crop_h == 0 or crop_w == 0:
                continue

            content_padding = 10
            label_reserved_height = 18
            content_x = x + content_padding
            content_y = y + label_reserved_height + content_padding
            content_w = cell_size - content_padding * 2
            content_h = cell_size - label_reserved_height - content_padding * 2
            if content_w <= 0 or content_h <= 0:
                continue

            scale = min(content_w / crop_w, content_h / crop_h)
            scaled_w = crop_w * scale
            scaled_h = crop_h * scale
            offset_x = content_x + (content_w - scaled_w) / 2
            offset_y = content_y + (content_h - scaled_h) / 2

            mask = pattern.get("mask")
            if mask is not None:
                paths = self.bitmap_to_svg_paths(mask, color)
                if paths:
                    pattern_group = dwg.g(
                        transform=f"translate({offset_x},{offset_y}) scale({scale})"
                    )
                    for path_d in paths:
                        pattern_group.add(dwg.path(d=path_d, fill=svg_color, stroke="none"))
                    dwg.add(pattern_group)
                    continue

            img_pil = Image.fromarray(crop)
            buf = io.BytesIO()
            img_pil.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            dwg.add(dwg.image(
                href=f"data:image/png;base64,{b64}",
                insert=(offset_x, offset_y),
                size=(scaled_w, scaled_h)
            ))

        dwg.save()
        return output_path

    def add_line_art_paths(self, dwg: svgwrite.Drawing, line_mask: np.ndarray) -> None:
        """将线稿轮廓作为描边路径添加到现有 SVG。"""
        contours, _ = cv2.findContours(
            line_mask.astype(np.uint8),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_NONE,
        )

        for contour in contours:
            if cv2.arcLength(contour, False) < self.line_art_svg_min_path_length:
                continue

            epsilon = max(1.0, 0.003 * cv2.arcLength(contour, False))
            approx = cv2.approxPolyDP(contour, epsilon, False)
            points = approx.reshape(-1, 2)
            if len(points) < 2:
                continue

            d = f"M {points[0][0]} {points[0][1]} "
            d += " ".join(f"L {point[0]} {point[1]}" for point in points[1:])
            dwg.add(dwg.path(
                d=d,
                fill="none",
                stroke="#111111",
                stroke_width=self.line_art_svg_stroke_width,
                stroke_linecap="round",
                stroke_linejoin="round",
            ))

    def export_colored_pattern_svg(
        self,
        regions: List[Dict],
        line_mask: np.ndarray,
        output_path: str,
        image_size: tuple[int, int],
    ) -> str:
        """导出带颜色填充和轮廓线的纹样 SVG。"""
        width, height = image_size
        dwg = svgwrite.Drawing(output_path, size=(width, height))
        dwg.add(dwg.rect(insert=(0, 0), size=(width, height), fill="white"))

        for region in sorted(regions, key=lambda item: item["area"], reverse=True):
            x, y, _, _ = region["bbox"]
            color = region.get("dominant_color", [255, 255, 255])
            svg_color = f"rgb({color[0]},{color[1]},{color[2]})"
            paths = self.bitmap_to_svg_paths(region["mask"], color)
            if not paths:
                continue

            group = dwg.g(transform=f"translate({x},{y})")
            for path_d in paths:
                group.add(dwg.path(d=path_d, fill=svg_color, stroke="none"))
            dwg.add(group)

        self.add_line_art_paths(dwg, line_mask)
        dwg.save()
        return output_path

    def export_line_art_svg(self, line_mask: np.ndarray, output_path: str) -> str:
        """将轮廓线稿 mask 导出为 SVG 线稿。"""
        h, w = line_mask.shape[:2]
        dwg = svgwrite.Drawing(output_path, size=(w, h))
        dwg.add(dwg.rect(insert=(0, 0), size=(w, h), fill="white"))
        self.add_line_art_paths(dwg, line_mask)
        dwg.save()
        return output_path
