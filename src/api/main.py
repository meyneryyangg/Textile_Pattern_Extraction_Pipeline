"""
纹样提取器 - FastAPI 后端
"""
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import aiofiles
from PIL import Image

from src.config import get_settings
from src.extractor.segmentation import LijinPatternSegmentor
from src.extractor.dedup import LijinDeduplicator
from src.extractor.vectorize import PatternVectorizer


settings = get_settings()

app = FastAPI(
    title="纹样智能提取器",
    description="AI 驱动的传统纹样识别与提取工具",
    version="1.0.0",
)



app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(settings.upload_dir)
OUTPUT_DIR = Path(settings.output_dir)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

segmentor = LijinPatternSegmentor(
    use_sam=settings.use_sam,
    sam_model_path=settings.sam_model_path,
    sam_points_per_side=settings.sam_points_per_side,
    sam_pred_iou_thresh=settings.sam_pred_iou_thresh,
    sam_stability_score_thresh=settings.sam_stability_score_thresh,
    sam_min_mask_region_area=settings.sam_min_mask_region_area,
    classical_kmeans_clusters=settings.classical_kmeans_clusters,
    classical_min_contour_area=settings.classical_min_contour_area,
    line_art_canny_low=settings.line_art_canny_low,
    line_art_canny_high=settings.line_art_canny_high,
    line_art_adaptive_block_size=settings.line_art_adaptive_block_size,
    line_art_adaptive_c=settings.line_art_adaptive_c,
    line_art_min_contour_area=settings.line_art_min_contour_area,
    line_art_min_contour_perimeter=settings.line_art_min_contour_perimeter,
    line_art_contour_thickness=settings.line_art_contour_thickness,
)
deduplicator = LijinDeduplicator(
    hash_threshold=settings.dedup_hash_threshold,
    similarity_threshold=settings.dedup_similarity_threshold,
)
vectorizer = PatternVectorizer(
    pattern_sheet_cols=settings.export_sheet_cols,
    pattern_sheet_cell_size=settings.export_cell_size,
    pattern_sheet_padding=settings.export_cell_padding,
    line_art_svg_min_path_length=settings.line_art_svg_min_path_length,
    line_art_svg_stroke_width=settings.line_art_svg_stroke_width,
)


@app.get("/", response_class=HTMLResponse)
async def index():
    """返回前端页面"""
    html_path = Path("src/web/index.html")
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<h1>纹样提取器 API 运行中</h1><p>访问 /docs 查看 API 文档</p>"


@app.post("/extract")
async def extract_patterns(file: UploadFile = File(...)):
    """
    上传图片，提取纹样

    - **file**: 图片文件 (JPG/PNG/WEBP)
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "请上传图片文件")

    # 保存上传文件
    file_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix or ".jpg"
    upload_path = UPLOAD_DIR / f"{file_id}{ext}"

    async with aiofiles.open(upload_path, "wb") as f:
        content = await file.read()
        await f.write(content)

    try:
        # 提取纹样
        result = segmentor.extract(str(upload_path))
        line_art = segmentor.extract_line_art(str(upload_path))
        colored_pattern = segmentor.extract_colored_pattern(str(upload_path))

        # 导出纹样图谱 SVG
        svg_path = OUTPUT_DIR / f"{file_id}_patterns.svg"
        if result["patterns"]:
            vectorizer.export_pattern_sheet(result["patterns"], str(svg_path))

        line_art_png_path = OUTPUT_DIR / f"{file_id}_lineart.png"
        line_art_svg_path = OUTPUT_DIR / f"{file_id}_lineart.svg"
        Image.fromarray(line_art["image"]).save(line_art_png_path)
        vectorizer.export_line_art_svg(line_art["mask"], str(line_art_svg_path))

        colored_pattern_png_path = OUTPUT_DIR / f"{file_id}_colored_pattern.png"
        colored_pattern_svg_path = OUTPUT_DIR / f"{file_id}_colored_pattern.svg"
        Image.fromarray(colored_pattern["image"]).save(colored_pattern_png_path)
        vectorizer.export_colored_pattern_svg(
            colored_pattern["regions"],
            colored_pattern["line_mask"],
            str(colored_pattern_svg_path),
            colored_pattern["image_size"],
        )

        return {
            "id": file_id,
            "pattern_count": result["count"],
            "image_size": result["image_size"],
            "dominant_colors": result["dominant_colors"],
            "svg_url": f"/export/{file_id}" if svg_path.exists() else None,
            "line_art_png_url": f"/lineart/{file_id}" if line_art_png_path.exists() else None,
            "line_art_svg_url": f"/lineart-svg/{file_id}" if line_art_svg_path.exists() else None,
            "colored_pattern_png_url": (
                f"/colored-pattern/{file_id}" if colored_pattern_png_path.exists() else None
            ),
            "colored_pattern_svg_url": (
                f"/colored-pattern-svg/{file_id}" if colored_pattern_svg_path.exists() else None
            ),
            "patterns": [
                {
                    "index": i,
                    "bbox": p["bbox"],
                    "area": p["area"],
                    "dominant_color": p.get("dominant_color"),
                }
                for i, p in enumerate(result["patterns"][:20])
            ],
        }
    except Exception as e:
        raise HTTPException(500, f"提取失败: {str(e)}")


@app.post("/dedup")
async def deduplicate_folder(
    folder_path: str,
    keep_strategy: str = Query(default=settings.dedup_keep_strategy),
):
    """
    对指定文件夹中的图片进行去重清理

    - **folder_path**: 图片文件夹路径
    - **keep_strategy**: 保留策略，支持 `largest` / `newest` / `oldest`
    """
    if not Path(folder_path).exists():
        raise HTTPException(404, "文件夹不存在")

    try:
        report = deduplicator.clean_duplicates(folder_path, keep_strategy=keep_strategy)
        return report
    except Exception as e:
        raise HTTPException(500, f"去重失败: {str(e)}")


@app.get("/export/{file_id}")
async def export_svg(file_id: str):
    """下载提取的纹样 SVG 图谱"""
    svg_path = OUTPUT_DIR / f"{file_id}_patterns.svg"
    if not svg_path.exists():
        raise HTTPException(404, "SVG 文件不存在")
    return FileResponse(svg_path, media_type="image/svg+xml")


@app.get("/lineart/{file_id}")
async def export_line_art_png(file_id: str):
    """下载提取的轮廓线稿 PNG"""
    png_path = OUTPUT_DIR / f"{file_id}_lineart.png"
    if not png_path.exists():
        raise HTTPException(404, "线稿 PNG 文件不存在")
    return FileResponse(png_path, media_type="image/png")


@app.get("/lineart-svg/{file_id}")
async def export_line_art_svg(file_id: str):
    """下载提取的轮廓线稿 SVG"""
    svg_path = OUTPUT_DIR / f"{file_id}_lineart.svg"
    if not svg_path.exists():
        raise HTTPException(404, "线稿 SVG 文件不存在")
    return FileResponse(svg_path, media_type="image/svg+xml")


@app.get("/colored-pattern/{file_id}")
async def export_colored_pattern_png(file_id: str):
    """下载彩色纹样 PNG 预览图"""
    png_path = OUTPUT_DIR / f"{file_id}_colored_pattern.png"
    if not png_path.exists():
        raise HTTPException(404, "彩色纹样 PNG 文件不存在")
    return FileResponse(png_path, media_type="image/png")


@app.get("/colored-pattern-svg/{file_id}")
async def export_colored_pattern_svg(file_id: str):
    """下载彩色纹样 SVG"""
    svg_path = OUTPUT_DIR / f"{file_id}_colored_pattern.svg"
    if not svg_path.exists():
        raise HTTPException(404, "彩色纹样 SVG 文件不存在")
    return FileResponse(svg_path, media_type="image/svg+xml")


@app.get("/patterns")
async def list_patterns():
    """获取已提取的纹样列表"""
    svgs = list(OUTPUT_DIR.glob("*_patterns.svg"))
    return {
        "count": len(svgs),
        "patterns": [
            {
                "id": f.stem.replace("_patterns", ""),
                "url": f"/export/{f.stem.replace('_patterns', '')}",
            }
            for f in svgs
        ]
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "lijin-pattern-extractor",
        "use_sam": settings.use_sam,
        "upload_dir": str(UPLOAD_DIR),
        "output_dir": str(OUTPUT_DIR),
    }


if __name__ == "__main__":
    import uvicorn

    target = "src.api.main:app" if settings.reload else app
    uvicorn.run(target, host=settings.host, port=settings.port, reload=settings.reload)
