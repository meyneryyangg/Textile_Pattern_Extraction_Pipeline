# 纺织品纹样提取器

一个面向纺织品图像的本地原型项目，提供：

- 图片上传与前端预览
- 纹样主体提取
- 彩色纹样 PNG / SVG 生成
- 轮廓线稿 PNG / SVG 生成
- 纹样图谱 SVG 导出
- 图片去重

项目默认使用一套共享的经典视觉 pipeline 来同时生成前景、分区、线稿和彩色纹样；可选接入 SAM 作为单个纹样对象提取的补充路径。

## 本次打包说明

当前打包版本会包含：

- `src/`
- `tests/`
- `scripts/`
- `samples/`：示例输入图片
- `outputs/`：示例输出结果
- `.env.example`
- `requirements.txt`
- `README.md`
- `LICENSE`

当前打包版本不会包含：

- `datasets_for_silk/`
- `datasets_for_silk.zip`
- 上次的大包 `dist/lijin-pattern-extractor-20260409-135043.zip`
- `.git/`
- `.venv/`
- `uploads/`
- `dist/` 中旧的构建产物
- Python 缓存文件

说明：

- 为了减小体积，打包脚本默认也不携带 `models/sam_vit_b.pth`。项目默认 `USE_SAM=false`，所以不影响基础运行。
- 如果你需要一个“带 SAM 权重”的完整版压缩包，可以再单独打一次。

## 目录结构

```text
wyy/
├── src/
│   ├── api/
│   │   └── main.py
│   ├── extractor/
│   │   ├── segmentation.py
│   │   ├── vectorize.py
│   │   └── dedup.py
│   ├── web/
│   │   └── index.html
│   └── config.py
├── scripts/
│   └── package_project.sh
├── tests/
│   ├── test_dedup.py
│   └── test_line_art.py
├── samples/
├── outputs/
├── .env.example
├── requirements.txt
└── README.md
```

## 环境要求

- Python 3.11 或 3.12
- macOS / Linux / Windows 均可
- 建议至少 4 GB 可用内存

主要依赖：

- `fastapi` / `uvicorn`
- `numpy` / `opencv-python` / `Pillow`
- `svgwrite`
- `imagehash`
- `scikit-learn` / `scipy`
- `transformers` / `torch` / `torchvision`（主要用于去重里的 CLIP，和可选的 SAM 扩展）

## 安装与启动

### 1. 解压或克隆项目

进入项目根目录：

```bash
cd wyy
```

### 2. 创建虚拟环境

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

复制一份模板：

```bash
cp .env.example .env
```

如果只是本地直接体验，通常不改也可以运行。

### 5. 启动服务

方式一：

```bash
python -m src.api.main
```

方式二：

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

启动后访问：

```text
http://127.0.0.1:8000
```

### 6. 运行测试

```bash
PYTHONPATH=. pytest tests/test_line_art.py tests/test_dedup.py
```

## 可选：启用 SAM

默认配置为：

```env
USE_SAM=false
```

如果你要尝试 SAM：

1. 下载 `sam_vit_b.pth`
2. 放到 `models/sam_vit_b.pth`
3. 在 `.env` 中设置：

```env
USE_SAM=true
SAM_MODEL_PATH=models/sam_vit_b.pth
```

说明：

- 当前项目里，`/extract` 返回的 `patterns` 在 `USE_SAM=true` 时会优先来自 SAM。
- 线稿和彩色纹样仍然主要使用共享的经典分析 pipeline 生成。

## 前端使用方式

首页支持点击上传和拖拽上传。

基本流程：

1. 点击“选择图片”或直接拖入一张图片
2. 前端调用 `/extract`
3. 页面显示：
   - 原图
   - 彩色纹样 PNG 预览
   - 轮廓线稿 PNG 预览
   - 主色调
   - 纹样数量
4. 可下载：
   - 纹样图谱 SVG
   - 彩色纹样 SVG
   - 轮廓线稿 PNG
   - 轮廓线稿 SVG

## 主要接口

### `GET /`

返回前端页面。

### `POST /extract`

上传单张图片并生成完整结果。

返回字段包括：

- `pattern_count`
- `image_size`
- `dominant_colors`
- `svg_url`
- `line_art_png_url`
- `line_art_svg_url`
- `colored_pattern_png_url`
- `colored_pattern_svg_url`
- `patterns`

### `POST /dedup`

对一个目录里的图片执行去重清理。

参数：

- `folder_path`
- `keep_strategy`

### `GET /health`

返回服务状态、是否启用 SAM、上传目录、输出目录。

## 核心算法 / Pipeline

当前主流程集中在 [src/extractor/segmentation.py](/Users/jingyuli/Desktop/xcode_workspace/wyy/src/extractor/segmentation.py)。

### 1. 保边平滑

函数：`smooth_regions()`

方法：

- 使用 `cv2.pyrMeanShiftFiltering`
- 抑制织物表面的细碎纹理噪声
- 尽量保留大区域边界和图案转折

这一步的目标不是做最终分割，而是先把“织物底纹噪声”和“真正纹样结构”分开。

### 2. 前景主体提取

函数：`extract_foreground_mask()`

这是当前最关键的一步，采用“双线索融合”：

#### 2.1 对象型前景线索

- 将图像转到 LAB 空间
- 用边缘像素中位数估计背景色
- 计算每个像素到背景色的距离
- 用 Otsu 阈值生成 `strong_foreground`
- 再生成一个更宽松的 `relaxed_foreground`

适合抓住大色块、主体花型、与底布颜色差异明显的区域。

#### 2.2 结构型前景线索

函数：`build_structure_mask()`

方法：

- 在 LAB 的亮度通道上做高斯平滑
- 使用 `top-hat` 抓亮细线
- 使用 `black-hat` 抓暗细线
- 使用 `Sobel` 梯度抓局部结构边缘
- 将三者合成结构响应图
- 再用 Otsu 阈值 + 小尺度开运算得到 `structure_mask`

适合保住低对比、纤细、但形状连续的纹样线条。

#### 2.3 融合与清理

- 用膨胀后的 `strong_foreground` 与 `structure_mask` 组成 `support_mask`
- 只允许“宽松前景”在支持区域中扩张
- 之后做闭运算、开运算
- 最后按连通域打分筛选：
  - 背景色距离
  - 结构密度
  - 强前景种子密度
  - 是否贴边
  - 是否覆盖过大面积

这样做的目的，是兼顾：

- `p1` 这类结构清晰、主体明确的纹样
- `p2` 这类大块色区
- `image36` 这类低对比但线条细的花纹

### 3. 前景内颜色分区

函数：`quantize_foreground_regions()`

方法：

- 仅在前景 mask 内做聚类
- 图像转 LAB
- 使用 `cv2.kmeans` 进行颜色量化
- 聚类数随前景面积自适应变化，通常在 3 到 6 之间
- 对颜色中心按 LAB 距离做二次合并
- 再做中值滤波、开闭运算，清理碎层

目的：

- 不直接拿原图做像素级描摹
- 而是先得到更稳定、可导出的“颜色面”

### 4. 区域收集

函数：`collect_regions()`

方法：

- 对每个颜色标签单独做连通域分析
- 小于阈值的碎区直接丢弃
- 对每个区域记录：
  - `bbox`
  - `area`
  - `dominant_color`
  - `mask`

其中代表色使用区域内部采样的中位色，尽量避开边界混色。

### 5. 线稿生成

函数：`build_line_mask_from_regions()`

当前线稿不是直接跑 Canny，而是：

- 以颜色分区结果为基础
- 提取各区域的外轮廓
- 用抗锯齿描边方式画到 `line_mask`
- 再做一次闭运算让线条更连续

这也是为什么当前线稿会更接近“区域边界线稿”，而不是照片纹理边缘图。

### 6. 纹样对象收集

函数：`collect_patterns()`

方法：

- 对整个前景 mask 做连通域分析
- 每个足够大的连通域视为一个纹样对象
- 生成白底裁切图与对象 mask
- 同时根据与颜色区域的重叠关系，给对象绑定代表色

### 7. SVG 导出

文件：[src/extractor/vectorize.py](/Users/jingyuli/Desktop/xcode_workspace/wyy/src/extractor/vectorize.py)

包括三类导出：

- 单个纹样 SVG
- 纹样图谱 SVG
- 彩色纹样 SVG
- 轮廓线稿 SVG

主要做法：

- 先用 `cv2.findContours` 从二值 mask 中提取轮廓
- 再转成 SVG path
- 彩色纹样 SVG 先填充各颜色区域，再叠加黑色线稿路径

### 8. 去重

文件：[src/extractor/dedup.py](/Users/jingyuli/Desktop/xcode_workspace/wyy/src/extractor/dedup.py)

当前去重采用两级策略：

1. `pHash` 做粗筛
2. `CLIP` 特征余弦相似度做精筛

如果本地没有成功加载 CLIP，会自动回退成只用感知哈希。

## 参数说明

配置统一来自 `.env`，解析逻辑在 [src/config.py](/Users/jingyuli/Desktop/xcode_workspace/wyy/src/config.py)。

### 服务参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | 服务监听地址 |
| `PORT` | `8000` | 服务端口 |
| `RELOAD` | `false` | 是否开启热重载 |
| `CORS_ALLOW_ORIGINS` | `*` | 允许跨域来源 |

### 路径参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `UPLOAD_DIR` | `uploads` | 上传文件目录 |
| `OUTPUT_DIR` | `outputs` | 输出结果目录 |

### SAM 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `USE_SAM` | `false` | 是否启用 SAM |
| `SAM_MODEL_PATH` | `models/sam_vit_b.pth` | 权重路径 |
| `SAM_POINTS_PER_SIDE` | `32` | 自动分割采样密度 |
| `SAM_PRED_IOU_THRESH` | `0.88` | 预测 IoU 阈值 |
| `SAM_STABILITY_SCORE_THRESH` | `0.95` | 稳定性阈值 |
| `SAM_MIN_MASK_REGION_AREA` | `500` | 最小掩码区域面积 |

### 当前主流程里明确生效的提取参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `CLASSICAL_MIN_CONTOUR_AREA` | `1000` | 纹样对象最小面积，影响 `collect_patterns()` |
| `LINE_ART_MIN_CONTOUR_AREA` | `40` | 构建线稿时保留的最小区域面积 |
| `LINE_ART_CONTOUR_THICKNESS` | `1` | 线稿描边粗细 |
| `LINE_ART_SVG_MIN_PATH_LENGTH` | `20` | SVG 导出最短路径阈值 |
| `LINE_ART_SVG_STROKE_WIDTH` | `1.2` | SVG 线宽 |
| `EXPORT_SHEET_COLS` | `4` | 纹样图谱每行列数 |
| `EXPORT_CELL_SIZE` | `120` | 图谱单元格尺寸 |
| `EXPORT_CELL_PADDING` | `10` | 图谱单元格间距 |
| `DEDUP_HASH_THRESHOLD` | `8` | pHash 阈值 |
| `DEDUP_SIMILARITY_THRESHOLD` | `0.92` | CLIP 相似度阈值 |
| `DEDUP_KEEP_STRATEGY` | `largest` | 去重时保留策略 |

### 已保留但当前主流程未重点使用的历史兼容参数

这些参数仍然会被读取和注入对象，但当前共享 pipeline 基本不依赖它们：

- `CLASSICAL_KMEANS_CLUSTERS`
- `LINE_ART_CANNY_LOW`
- `LINE_ART_CANNY_HIGH`
- `LINE_ART_ADAPTIVE_BLOCK_SIZE`
- `LINE_ART_ADAPTIVE_C`
- `LINE_ART_MIN_CONTOUR_PERIMETER`

原因：

- 当前线稿已经从“照片边缘检测”切到“区域边界构线”
- 当前颜色分区的聚类数也采用面积自适应策略，而不是直接使用固定聚类数参数

如果后续继续清理配置，这一组参数可以考虑下线或重新接入。

## 调参建议

### 纹样被切得过碎

- 增大 `CLASSICAL_MIN_CONTOUR_AREA`
- 增大 `LINE_ART_MIN_CONTOUR_AREA`

### 线稿太细或断裂

- 增大 `LINE_ART_CONTOUR_THICKNESS`
- 适度减小 `LINE_ART_SVG_MIN_PATH_LENGTH`

### 图谱导出太拥挤

- 增大 `EXPORT_CELL_SIZE`
- 减小 `EXPORT_SHEET_COLS`

### 去重过严或过松

- `DEDUP_HASH_THRESHOLD` 越小越严格
- `DEDUP_SIMILARITY_THRESHOLD` 越大越严格

## 打包命令

项目自带脚本：

```bash
bash scripts/package_project.sh
```

脚本会在 `dist/` 下生成一个新的压缩包。

## 已知说明

- `outputs/` 当前包含多批历史示例结果，适合做展示，不一定全部对应当前最新参数。
- `uploads/` 是运行时目录，不建议放进交付包。
- 默认模式不依赖 SAM 权重；如果要启用 SAM，请自行准备模型文件。
