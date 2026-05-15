"""Project configuration loaded from environment variables."""
from dataclasses import dataclass
import os

from dotenv import load_dotenv


load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _get_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip() or default


def _get_list(name: str, default: str) -> list[str]:
    raw_value = os.getenv(name, default)
    return [item.strip() for item in raw_value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    reload: bool
    cors_allow_origins: list[str]
    upload_dir: str
    output_dir: str
    use_sam: bool
    sam_model_path: str
    sam_points_per_side: int
    sam_pred_iou_thresh: float
    sam_stability_score_thresh: float
    sam_min_mask_region_area: int
    classical_kmeans_clusters: int
    classical_min_contour_area: int
    line_art_canny_low: int
    line_art_canny_high: int
    line_art_adaptive_block_size: int
    line_art_adaptive_c: int
    line_art_min_contour_area: int
    line_art_min_contour_perimeter: int
    line_art_contour_thickness: int
    dedup_hash_threshold: int
    dedup_similarity_threshold: float
    dedup_keep_strategy: str
    export_sheet_cols: int
    export_cell_size: int
    export_cell_padding: int
    line_art_svg_min_path_length: int
    line_art_svg_stroke_width: float


def get_settings() -> Settings:
    return Settings(
        host=_get_str("HOST", "127.0.0.1"),
        port=_get_int("PORT", 8000),
        reload=_get_bool("RELOAD", False),
        cors_allow_origins=_get_list("CORS_ALLOW_ORIGINS", "*"),
        upload_dir=_get_str("UPLOAD_DIR", "uploads"),
        output_dir=_get_str("OUTPUT_DIR", "outputs"),
        use_sam=_get_bool("USE_SAM", False),
        sam_model_path=_get_str("SAM_MODEL_PATH", "models/sam_vit_b.pth"),
        sam_points_per_side=_get_int("SAM_POINTS_PER_SIDE", 32),
        sam_pred_iou_thresh=_get_float("SAM_PRED_IOU_THRESH", 0.88),
        sam_stability_score_thresh=_get_float("SAM_STABILITY_SCORE_THRESH", 0.95),
        sam_min_mask_region_area=_get_int("SAM_MIN_MASK_REGION_AREA", 500),
        classical_kmeans_clusters=_get_int("CLASSICAL_KMEANS_CLUSTERS", 8),
        classical_min_contour_area=_get_int("CLASSICAL_MIN_CONTOUR_AREA", 1000),
        line_art_canny_low=_get_int("LINE_ART_CANNY_LOW", 60),
        line_art_canny_high=_get_int("LINE_ART_CANNY_HIGH", 160),
        line_art_adaptive_block_size=_get_int("LINE_ART_ADAPTIVE_BLOCK_SIZE", 31),
        line_art_adaptive_c=_get_int("LINE_ART_ADAPTIVE_C", 8),
        line_art_min_contour_area=_get_int("LINE_ART_MIN_CONTOUR_AREA", 40),
        line_art_min_contour_perimeter=_get_int("LINE_ART_MIN_CONTOUR_PERIMETER", 30),
        line_art_contour_thickness=_get_int("LINE_ART_CONTOUR_THICKNESS", 1),
        dedup_hash_threshold=_get_int("DEDUP_HASH_THRESHOLD", 8),
        dedup_similarity_threshold=_get_float("DEDUP_SIMILARITY_THRESHOLD", 0.92),
        dedup_keep_strategy=_get_str("DEDUP_KEEP_STRATEGY", "largest"),
        export_sheet_cols=_get_int("EXPORT_SHEET_COLS", 4),
        export_cell_size=_get_int("EXPORT_CELL_SIZE", 120),
        export_cell_padding=_get_int("EXPORT_CELL_PADDING", 10),
        line_art_svg_min_path_length=_get_int("LINE_ART_SVG_MIN_PATH_LENGTH", 20),
        line_art_svg_stroke_width=_get_float("LINE_ART_SVG_STROKE_WIDTH", 1.2),
    )

