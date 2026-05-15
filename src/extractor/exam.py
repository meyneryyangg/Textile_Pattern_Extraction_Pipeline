import os
import cv2
import numpy as np
from PIL import Image

# 导入你的原始分割器
from segmentation import LijinPatternSegmentor

# ==========================================
# 实验专用类：通过继承来临时篡改参数，不污染源码
# ==========================================
class ExperimentSegmentor(LijinPatternSegmentor):
    def __init__(self, force_k=None, **kwargs):
        super().__init__(**kwargs)
        self.force_k = force_k

    # 重写聚类数选择方法（用于实验三）
    def choose_cluster_count(self, foreground_area: int) -> int:
        if self.force_k is not None:
            return self.force_k
        return super().choose_cluster_count(foreground_area)

# ==========================================
# 辅助函数：安全读取和保存图片
# ==========================================
def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到测试图片: {path}")
    return np.array(Image.open(path).convert("RGB"))

def save_image(filename, img_array, is_rgb=True):
    os.makedirs("outputs", exist_ok=True)
    save_path = os.path.join("outputs", filename)
    if is_rgb and len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, img_array)
    print(f"📸 已保存实验结果 -> {save_path}")

# ==========================================
# 实验执行区
# ==========================================
def run_all_experiments(image_path):
    print(f"\n🚀 开始执行论文对比实验，测试图片: {image_path}")
    
    # 初始化标准分割器
    segmentor = LijinPatternSegmentor()
    image = load_image(image_path)
    
    # 保存原图作为基准
    save_image("0_original.png", image)

    # ------------------------------------------------
    # 🧪 实验一：织物高频噪声抑制 (平滑消融)
    # ------------------------------------------------
    print("\n--- 正在执行 实验一：保边平滑对比 ---")
    smoothed_image = segmentor.smooth_regions(image)
    save_image("exp1_smoothed_result.png", smoothed_image)
    print("💡 提示：请去 outputs 对比 0_original 和 exp1_smoothed_result，截取局部布纹放大的对比图。")

# ------------------------------------------------
    # 🧪 实验三：色彩聚类自适应 K 值 vs 固定 K 值
    # ------------------------------------------------
    print("\n--- 正在执行 实验三：K-Means 聚类对比 ---")
    # 提取前景用于聚类测试
    foreground_mask = segmentor.extract_foreground_mask(image)
    
    # 1. 跑你的自适应算法 (动态 K)
    adaptive_label_map = segmentor.quantize_foreground_regions(image, foreground_mask)
    adaptive_colored = segmentor.collect_regions(image, adaptive_label_map)
    adaptive_preview = np.full_like(image, 255) # 使用白色背景，论文里更清晰
    for r in adaptive_colored:
        x, y, w, h = r["bbox"] # 取出偏移量
        adaptive_preview[y:y+h, x:x+w][r["mask"] > 0] = r["dominant_color"] # 精确贴图
    save_image("exp3_adaptive_k.png", adaptive_preview)

    # 2. 跑死板算法 (强制 K=3)
    bad_segmentor = ExperimentSegmentor(force_k=3)
    fixed_label_map = bad_segmentor.quantize_foreground_regions(image, foreground_mask)
    fixed_colored = bad_segmentor.collect_regions(image, fixed_label_map)
    fixed_preview = np.full_like(image, 255) # 使用白色背景
    for r in fixed_colored:
        x, y, w, h = r["bbox"] # 取出偏移量
        fixed_preview[y:y+h, x:x+w][r["mask"] > 0] = r["dominant_color"] # 精确贴图
    save_image("exp3_fixed_k_8.png", fixed_preview)

    # ------------------------------------------------
    # 🧪 实验四：线稿重构 vs 传统 Canny 边缘提取
    # ------------------------------------------------
    print("\n--- 正在执行 实验四：线稿重构对比 ---")
    # 1. 你的高级区域线稿
    your_line_art = segmentor.extract_line_art_mask(image)
    save_image("exp4_your_line_art.png", your_line_art, is_rgb=False)

    # 2. 传统 Canny 边缘提取 (模拟早期方案)
    gray_smoothed = cv2.cvtColor(smoothed_image, cv2.COLOR_RGB2GRAY)
    canny_edges = cv2.Canny(gray_smoothed, 60, 160)
    save_image("exp4_traditional_canny.png", ~canny_edges, is_rgb=False)

    print("\n🎉 所有自动化实验执行完毕！请前往 outputs 文件夹查看。")

if __name__ == "__main__":
    # 👇 把这里改成你的测试图片路径
    TEST_IMAGE_PATH = "test_image\image6.png" 
    
    try:
        run_all_experiments(TEST_IMAGE_PATH)
    except Exception as e:
        print(f"\n❌ 运行出错: {e}")