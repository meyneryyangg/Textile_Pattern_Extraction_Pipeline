"""
纺织品纹样分割提取模块
基于 SAM (Segment Anything Model) 精准分割纹样区域
"""
import numpy as np
from PIL import Image
from typing import List, Dict
import cv2


class LijinPatternSegmentor:
    """纺织品纹样分割器"""

    def __init__(
        self,
        use_sam: bool = True,
        sam_model_path: str = "models/sam_vit_b.pth",
        sam_points_per_side: int = 32,
        sam_pred_iou_thresh: float = 0.88,
        sam_stability_score_thresh: float = 0.95,
        sam_min_mask_region_area: int = 500,
        classical_kmeans_clusters: int = 8,
        classical_min_contour_area: int = 1000,
        line_art_canny_low: int = 60,
        line_art_canny_high: int = 160,
        line_art_adaptive_block_size: int = 31,
        line_art_adaptive_c: int = 8,
        line_art_min_contour_area: int = 40,
        line_art_min_contour_perimeter: int = 30,
        line_art_contour_thickness: int = 1,
    ):
        self.use_sam = use_sam
        self.sam_model_path = sam_model_path
        self.sam_points_per_side = sam_points_per_side
        self.sam_pred_iou_thresh = sam_pred_iou_thresh
        self.sam_stability_score_thresh = sam_stability_score_thresh
        self.sam_min_mask_region_area = sam_min_mask_region_area
        self.classical_kmeans_clusters = classical_kmeans_clusters
        self.classical_min_contour_area = classical_min_contour_area
        self.line_art_canny_low = line_art_canny_low
        self.line_art_canny_high = line_art_canny_high
        self.line_art_adaptive_block_size = max(3, line_art_adaptive_block_size)
        if self.line_art_adaptive_block_size % 2 == 0:
            self.line_art_adaptive_block_size += 1
        self.line_art_adaptive_c = line_art_adaptive_c
        self.line_art_min_contour_area = line_art_min_contour_area
        self.line_art_min_contour_perimeter = line_art_min_contour_perimeter
        self.line_art_contour_thickness = max(1, line_art_contour_thickness)
        self._sam_model = None

    def _load_sam(self):
        """懒加载 SAM 模型"""
        if self._sam_model is None:
            try:
                from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
                print("Loading SAM model...")
                # 使用轻量级 vit_b 版本
                sam = sam_model_registry["vit_b"](checkpoint=self.sam_model_path)
                self._sam_model = SamAutomaticMaskGenerator(
                    sam,
                    points_per_side=self.sam_points_per_side,
                    pred_iou_thresh=self.sam_pred_iou_thresh,
                    stability_score_thresh=self.sam_stability_score_thresh,
                    min_mask_region_area=self.sam_min_mask_region_area,
                )
            except Exception:
                print("SAM not available, falling back to classical CV")
                self._sam_model = None
        return self._sam_model

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """图像预处理：增强对比度，突出纹样"""
        # 转换到 LAB 色彩空间
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        # CLAHE 自适应直方图均衡化
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        # wyy 实验一测试
        # cv2.imwrite("debug_foreground.png", image)
        # return image
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

    def smooth_regions(self, image: np.ndarray) -> np.ndarray:
        """保边平滑，优先压制织物纹理而保留大结构边界。"""
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        # wyy 实验一测试
        smoothed = cv2.pyrMeanShiftFiltering(bgr, sp=25, sr=35)
        return cv2.cvtColor(smoothed, cv2.COLOR_BGR2RGB)

    def extract_patterns_classical(self, image: np.ndarray) -> List[Dict]:
        """经典路径改为基于区域分区的主体纹样提取。"""
        return self.analyze_image_array(image)["patterns"]

    def extract_patterns_sam(self, image: np.ndarray) -> List[Dict]:
        """使用 SAM 提取纹样区域"""
        mask_generator = self._load_sam()
        if mask_generator is None:
            return self.extract_patterns_classical(image)

        masks = mask_generator.generate(image)
        patterns = []
        for mask_data in masks:
            mask = mask_data["segmentation"].astype(np.uint8)
            x, y, w, h = cv2.boundingRect(mask)
            crop = image[y:y+h, x:x+w]
            # 应用 mask
            mask_crop = mask[y:y+h, x:x+w]
            crop_masked = crop.copy()
            crop_masked[mask_crop == 0] = 255  # 背景填白

            patterns.append({
                "bbox": [x, y, w, h],
                "area": mask_data["area"],
                "stability_score": mask_data["stability_score"],
                "crop": crop_masked,
                "mask": mask_crop,
            })

        patterns.sort(key=lambda p: p["area"], reverse=True)
        return patterns

    def extract(self, image_path: str) -> Dict:
        """
        主入口：从图片中提取所有纹样

        Returns:
            {
                "patterns": [...],
                "count": int,
                "dominant_colors": [...],
                "image_size": (w, h)
            }
        """
        img = Image.open(image_path).convert("RGB")
        image = np.array(img)
        analysis = self.analyze_image_array(image)

        if self.use_sam:
            patterns = self.extract_patterns_sam(image)
        else:
            patterns = analysis["patterns"]

        return {
            "patterns": patterns,
            "count": len(patterns),
            "dominant_colors": analysis["dominant_colors"],
            "image_size": img.size,
        }

    def choose_cluster_count(self, foreground_area: int) -> int:
        """根据主体面积估计颜色分区数量。"""
        if foreground_area < 10_000:
            return 3
        if foreground_area < 60_000:
            return 4
        if foreground_area < 140_000:
            return 5
        return 6

    def merge_similar_centers(
        self,
        centers: np.ndarray,
        merge_threshold: float = 24.0,
    ) -> np.ndarray:
        """按 LAB 距离合并相近颜色中心，减少同色碎层。"""
        groups: list[dict[str, np.ndarray | int]] = []
        mapping = []
        for center in centers.astype(np.float32):
            assigned_group = None
            for idx, group in enumerate(groups):
                if np.linalg.norm(center - group["center"]) < merge_threshold:
                    assigned_group = idx
                    break

            if assigned_group is None:
                groups.append({"center": center.copy(), "count": 1})
                mapping.append(len(groups) - 1)
                continue

            group = groups[assigned_group]
            count = int(group["count"])
            group["center"] = (group["center"] * count + center) / (count + 1)
            group["count"] = count + 1
            mapping.append(assigned_group)

        return np.array(mapping, dtype=np.int32)

    def estimate_background_color(self, image: np.ndarray) -> np.ndarray:
        """使用边缘像素的中位数估计背景色。"""
        border = np.concatenate(
            [image[0], image[-1], image[:, 0], image[:, -1]],
            axis=0,
        )
        return np.median(border, axis=0)

    def build_structure_mask(self, image: np.ndarray) -> np.ndarray:
        """
        提取细线和局部结构显著性。

        用亮/暗细结构和梯度共同构造结构掩码，避免只靠颜色差异。
        """
        lab_image = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lightness = lab_image[:, :, 0]
        blurred = cv2.GaussianBlur(lightness, (0, 0), 1.2)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        top_hat = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, kernel)
        black_hat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)

        sobel_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(sobel_x, sobel_y)
        gradient = np.clip(
            gradient / (float(gradient.max()) + 1e-6) * 255.0,
            0,
            255,
        ).astype(np.uint8)

        structure_score = np.maximum(np.maximum(top_hat, black_hat), gradient)
        otsu_threshold, structure_mask = cv2.threshold(
            structure_score,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        min_threshold = 24
        effective_threshold = max(int(otsu_threshold), min_threshold)
        structure_mask = (structure_score >= effective_threshold).astype(np.uint8) * 255
        structure_mask = cv2.morphologyEx(
            structure_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        return structure_mask

    def extract_foreground_mask(self, image: np.ndarray) -> np.ndarray:
        """
        提取纹样主体区域。

        结合两类线索：
        1. 与背景色差异明显的对象型前景；
        2. 亮/暗细线与局部梯度形成的结构型前景。

        这样既能覆盖大色块纹样，也能保住低对比、纤细的花纹结构。
        """
        smoothed = self.smooth_regions(image)
        lab_image = cv2.cvtColor(smoothed, cv2.COLOR_RGB2LAB)
        background = self.estimate_background_color(lab_image).astype(np.float32)
        distance = np.linalg.norm(
            lab_image.astype(np.float32) - background.reshape(1, 1, 3),
            axis=2,
        )
        distance_u8 = np.clip(
            distance / (float(distance.max()) + 1e-6) * 255.0,
            0,
            255,
        ).astype(np.uint8)

        otsu_threshold, strong_foreground = cv2.threshold(
            distance_u8,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        relaxed_threshold = max(12, int(round(float(otsu_threshold) * 0.72)))
        relaxed_foreground = (distance_u8 >= relaxed_threshold).astype(np.uint8) * 255

        structure_mask = self.build_structure_mask(smoothed)
        support_mask = cv2.bitwise_or(
            cv2.dilate(
                strong_foreground,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
                iterations=1,
            ),
            cv2.dilate(
                structure_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                iterations=1,
            ),
        )
        foreground = cv2.bitwise_or(
            strong_foreground,
            cv2.bitwise_and(relaxed_foreground, support_mask),
        )
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
            iterations=2,
        )
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            (foreground > 0).astype(np.uint8),
            connectivity=8,
        )
        h, w = foreground.shape
        image_area = h * w
        min_component_area = max(500, image_area // 1200)
        selected_labels: list[int] = []
        fallback_label = None
        fallback_area = 0

        for label in range(1, num_labels):
            x, y, width, height, area = stats[label]
            if area < min_component_area:
                continue

            if area > fallback_area:
                fallback_area = int(area)
                fallback_label = label

            component_mask = labels == label
            mean_distance = float(distance_u8[component_mask].mean()) / 255.0
            structure_density = float(structure_mask[component_mask].mean()) / 255.0
            seed_density = float(strong_foreground[component_mask].mean()) / 255.0
            touches_border = x == 0 or y == 0 or x + width >= w or y + height >= h
            coverage = area / float(image_area)

            score = (0.55 * mean_distance) + (0.30 * structure_density) + (0.15 * seed_density)
            if coverage > 0.92:
                continue

            if score >= 0.15 or (touches_border and score >= 0.12):
                selected_labels.append(label)

        cleaned = np.zeros_like(foreground)
        if selected_labels:
            for label in selected_labels:
                cleaned[labels == label] = 255
        elif fallback_label is not None:
            cleaned[labels == fallback_label] = 255

        # wyy 测试添加
        # 👇【为了论文实验，临时插入这三行保存代码】👇
        cv2.imwrite("outputs/exp2_only_color_mask.png", strong_foreground)
        cv2.imwrite("outputs/exp2_only_structure_mask.png", structure_mask)
        cv2.imwrite("outputs/exp2_fused_final_mask.png", foreground)
        # 👆【临时代码结束】👆
        return cleaned

    def quantize_foreground_regions(self, image: np.ndarray, foreground_mask: np.ndarray) -> np.ndarray:
        """在主体区域内做颜色分区，并清理小碎层。"""
        ys, xs = np.where(foreground_mask > 0)
        if ys.size == 0:
            return np.zeros(foreground_mask.shape, dtype=np.uint8)

        smoothed = self.smooth_regions(image)
        lab_image = cv2.cvtColor(smoothed, cv2.COLOR_RGB2LAB)
        pixels = lab_image[ys, xs].reshape(-1, 3).astype(np.float32)

        cluster_count = min(
            6,
            max(3, self.choose_cluster_count(int(np.count_nonzero(foreground_mask)))),
        )
        cluster_count = min(cluster_count, len(pixels))

        _, labels, centers = cv2.kmeans(
            pixels,
            cluster_count,
            None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
            5,
            cv2.KMEANS_PP_CENTERS,
        )
        merged_mapping = self.merge_similar_centers(centers)
        merged_labels = merged_mapping[labels.flatten()] + 1

        label_map = np.zeros(foreground_mask.shape, dtype=np.uint8)
        label_map[ys, xs] = merged_labels.astype(np.uint8)
        label_map = cv2.medianBlur(label_map, 5)
        label_map[foreground_mask == 0] = 0

        cleaned = np.zeros_like(label_map)
        for label in range(1, int(label_map.max()) + 1):
            mask = (label_map == label).astype(np.uint8)
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                iterations=1,
            )
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                iterations=2,
            )
            cleaned[mask > 0] = label

        cleaned[foreground_mask == 0] = 0
        return cleaned

    def sample_region_color(self, image: np.ndarray, region_mask: np.ndarray) -> List[int]:
        """从区域内部采样代表色，尽量避开边界。"""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sample_mask = cv2.erode(region_mask, kernel, iterations=1)
        if int(np.count_nonzero(sample_mask)) < 20:
            sample_mask = region_mask

        pixels = image[sample_mask > 0]
        if pixels.size == 0:
            pixels = image[region_mask > 0]
        if pixels.size == 0:
            return [255, 255, 255]

        return np.median(pixels, axis=0).astype(int).tolist()

    def collect_regions(self, image: np.ndarray, label_map: np.ndarray) -> List[Dict]:
        """将颜色标签图拆成可导出的区域。"""
        regions = []
        min_region_area = max(80, (label_map.shape[0] * label_map.shape[1]) // 6000)
        for label in range(1, int(label_map.max()) + 1):
            cluster_mask = (label_map == label).astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cluster_mask, 8)
            for region_label in range(1, num_labels):
                area = int(stats[region_label, cv2.CC_STAT_AREA])
                if area < min_region_area:
                    continue

                region_mask = np.zeros_like(cluster_mask, dtype=np.uint8)
                region_mask[labels == region_label] = 255
                x, y, w, h = cv2.boundingRect(region_mask)
                color = self.sample_region_color(image, region_mask)
                regions.append({
                    "bbox": [x, y, w, h],
                    "area": area,
                    "dominant_color": color,
                    "mask": region_mask[y:y+h, x:x+w],
                })

        regions.sort(key=lambda region: region["area"], reverse=True)
        return regions

    def build_line_mask_from_regions(self, label_map: np.ndarray) -> np.ndarray:
        """从分区结果生成结构线稿。"""
        line_mask = np.zeros(label_map.shape, dtype=np.uint8)
        min_region_area = max(40, (label_map.shape[0] * label_map.shape[1]) // 10000)

        for label in range(1, int(label_map.max()) + 1):
            mask = (label_map == label).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < min_region_area:
                    continue
                cv2.drawContours(
                    line_mask,
                    [contour],
                    -1,
                    255,
                    thickness=self.line_art_contour_thickness,
                    lineType=cv2.LINE_AA,
                )

        line_mask = cv2.morphologyEx(
            line_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )
        return line_mask

    def collect_patterns(self, image: np.ndarray, foreground_mask: np.ndarray, regions: List[Dict]) -> List[Dict]:
        """将主体连通域整理成纹样对象。"""
        patterns = []
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            (foreground_mask > 0).astype(np.uint8),
            connectivity=8,
        )
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.classical_min_contour_area:
                continue

            object_mask = np.zeros_like(foreground_mask, dtype=np.uint8)
            object_mask[labels == label] = 255
            x, y, w, h = cv2.boundingRect(object_mask)
            crop = image[y:y+h, x:x+w].copy()
            crop_mask = object_mask[y:y+h, x:x+w]
            crop[crop_mask == 0] = 255

            dominant_color = self.sample_region_color(image, object_mask)
            best_overlap = 0
            for region in regions:
                rx, ry, rw, rh = region["bbox"]
                overlap_x1 = max(x, rx)
                overlap_y1 = max(y, ry)
                overlap_x2 = min(x + w, rx + rw)
                overlap_y2 = min(y + h, ry + rh)
                if overlap_x2 <= overlap_x1 or overlap_y2 <= overlap_y1:
                    continue
                overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
                if overlap_area > best_overlap:
                    best_overlap = overlap_area
                    dominant_color = region["dominant_color"]

            patterns.append({
                "bbox": [x, y, w, h],
                "area": area,
                "dominant_color": dominant_color,
                "crop": crop,
                "mask": crop_mask,
            })

        patterns.sort(key=lambda pattern: pattern["area"], reverse=True)
        return patterns

    def analyze_image_array(self, image: np.ndarray) -> Dict:
        """对图像做统一的主体分区分析，供纹样和彩色线稿共用。"""
        foreground_mask = self.extract_foreground_mask(image)
        label_map = self.quantize_foreground_regions(image, foreground_mask)
        regions = self.collect_regions(image, label_map)
        line_mask = self.build_line_mask_from_regions(label_map)

        line_image = np.full((*line_mask.shape, 3), 255, dtype=np.uint8)
        line_image[line_mask > 0] = [0, 0, 0]

        colored_image = np.full_like(image, 255)
        for region in regions:
            x, y, w, h = region["bbox"]
            region_mask = region["mask"] > 0
            colored_image[y:y+h, x:x+w][region_mask] = region["dominant_color"]
        colored_image[line_mask > 0] = [0, 0, 0]

        patterns = self.collect_patterns(image, foreground_mask, regions)
        dominant_colors = [region["dominant_color"] for region in regions[:5]]

        return {
            "patterns": patterns,
            "count": len(patterns),
            "dominant_colors": dominant_colors,
            "regions": regions,
            "line_mask": line_mask,
            "line_image": line_image,
            "foreground_mask": foreground_mask,
            "colored_image": colored_image,
        }

    def analyze_image(self, image_path: str) -> Dict:
        """从磁盘读取图片并执行统一分析。"""
        img = Image.open(image_path).convert("RGB")
        image = np.array(img)
        analysis = self.analyze_image_array(image)
        analysis["image_size"] = img.size
        return analysis

    def extract_line_art_mask(self, image: np.ndarray) -> np.ndarray:
        """从分区边界生成黑底白线线稿 mask。"""
        return self.analyze_image_array(image)["line_mask"]

    def extract_line_art(self, image_path: str) -> Dict:
        """
        从图片中提取黑线白底的轮廓线稿。

        Returns:
            {
                "mask": np.ndarray,   # 黑底白线，便于轮廓向量化
                "image": np.ndarray,  # 白底黑线，便于前端预览
                "image_size": (w, h),
            }
        """
        analysis = self.analyze_image(image_path)
        return {
            "mask": analysis["line_mask"],
            "image": analysis["line_image"],
            "image_size": analysis["image_size"],
        }

    def extract_colored_pattern(self, image_path: str) -> Dict:
        """
        基于线稿分区生成彩色纹样预览。

        Returns:
            {
                "regions": [...],    # 彩色区域列表
                "line_mask": np.ndarray,
                "foreground_mask": np.ndarray,
                "image": np.ndarray, # 白底彩色纹样 + 黑色轮廓
                "image_size": (w, h),
            }
        """
        analysis = self.analyze_image(image_path)
        return {
            "regions": analysis["regions"],
            "line_mask": analysis["line_mask"],
            "foreground_mask": analysis["foreground_mask"],
            "image": analysis["colored_image"],
            "image_size": analysis["image_size"],
        }
