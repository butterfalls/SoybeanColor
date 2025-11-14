import os
import glob
import json
import cv2
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO
import shutil
import time 
import multiprocessing
import traceback
from scipy.io import loadmat # 依赖: pip install scipy

# --- 1. 管线配置 ---
script_dir = os.path.dirname(os.path.abspath(__file__))

# 并行工作进程数 (根据CPU核心数调整)
NUM_WORKERS = 10

# 最终输出文件夹
OUTPUT_DIR = os.path.join(script_dir, 'final_results')

# 原始图像输入文件夹
SOURCE_IMAGE_DIR = os.path.join(script_dir, 'origin_image')

# 依赖文件路径 (模型及色卡)
MODEL_CC_PATH = os.path.join(script_dir, 'SOYBEAN_MODEL', 'colorchecker_segmentor_inner', 'weights', 'best.pt') 
MODEL_SB_PATH = os.path.join(script_dir, 'SOYBEAN_MODEL', 'data_soybean', 'weights', 'best.pt') 
MODEL_HL_PATH = os.path.join(script_dir, 'SOYBEAN_MODEL', 'hilum_segmentor_final_multi', 'weights', 'best.pt') 
SRGB_MAT_PATH = os.path.join(script_dir, 'True_Value_sRGB.mat')

# --- 2. 核心算法参数 ---
# 阶段 1: 色卡检测
CONF_CC = 0.7
# 阶段 2: 级联分割
CROP_PADDING = 10     
CONF_SOYBEAN = 0.5    
CONF_HILUM = 0.3      
PREDICT_BATCH_SIZE = 16 
COLOR_HILUM = [0, 0, 255]
COLOR_SOYBEAN = [0, 255, 0]
OVERLAY_ALPHA = 0.6 
MASK_VAL_HILUM = 255     
MASK_VAL_SOYBEAN = 128   
# 阶段 2.5: 掩码后处理
APPLY_MORPHOLOGY_CLOSE = True   
APPLY_CENTER_CORE = True        
CENTER_CORE_RATIO = 0.75        
MORPH_CLOSE_KERNEL_SIZE = 5     
EROSION_KERNEL_SIZE = 3         
MAX_EROSION_ITER = 100          
# 阶段 3: 颜色分析
HILUM_EXPAND_RATIO = 1.5   
DILATE_KERNEL_SIZE = 3     
MAX_DILATE_ITER = 100      
CLOSE_KERNEL_SIZE_COLOR = 5
TRIM_PERCENTILE = 25.0

# --- 3. 全局工作进程变量 ---
model_cc_worker = None
model_sb_worker = None
model_hl_worker = None
srgb_values_worker = None # 24x3 sRGB 矩阵

# --- 4. 颜色校正 (MATLAB 移植) ---

def sample_color_patches(img_cv_bgr, corners):
    """
    移植自 MATLAB 的 colorChecker/measureColor。
    对校正后的色卡图像进行透视变换，并采样24个色块的 BGR 均值。
    
    参数:
        img_cv_bgr (np.array): BGR 格式的原始图像。
        corners (np.array): 色卡的4个角点 (已排序)。
    
    返回:
        np.array: 24x3 的 BGR 均值数组 (范围 0.0 - 1.0)。
    """
    TARGET_W, TARGET_H = 600, 400
    PATCH_W, PATCH_H = 100, 100
    target_corners = np.array([[0, 0], [TARGET_W, 0], [TARGET_W, TARGET_H], [0, TARGET_H]], dtype=np.float32)
    
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target_corners)
    warped_chart = cv2.warpPerspective(img_cv_bgr, matrix, (TARGET_W, TARGET_H))
    warped_chart_float = warped_chart.astype(np.float32) / 255.0
    
    patch_rgb = np.zeros((24, 3))
    for r in range(4): # Row
        for c in range(6): # Col
            idx = r * 6 + c
            x1, y1 = int(c * PATCH_W + PATCH_W * 0.25), int(r * PATCH_H + PATCH_H * 0.25)
            x2, y2 = int(x1 + PATCH_W * 0.5), int(y1 + PATCH_H * 0.5)
            sample_area = warped_chart_float[y1:y2, x1:x2]
            if sample_area.size > 0:
                patch_rgb[idx] = np.mean(sample_area, axis=(0, 1))
    return patch_rgb # 24x3 BGR (0-1)

def calculate_ccm(patch_rgb, srgb_target):
    """
    移植自 MATLAB 的 (X' * X)/(X' * Y) 线性回归。
    使用最小二乘法计算颜色校正矩阵 (CCM)。
    
    参数:
        patch_rgb (np.array): 24x3 的 BGR 采样值 (来自 sample_color_patches)。
        srgb_target (np.array): 24x3 的 sRGB 目标标准值。
    
    返回:
        np.array: 4x3 的 CCM 矩阵。
    """
    patch_rgb_r_g_b = patch_rgb[:, [2, 1, 0]]
    valid_idx = np.all(patch_rgb_r_g_b <= 0.98, axis=1)
    
    X = np.concatenate([patch_rgb_r_g_b[valid_idx], np.ones((np.sum(valid_idx), 1))], axis=1)
    Y = srgb_target[valid_idx, :]
    
    if X.shape[0] < 4:
        print("    -> 警告: 有效色块不足 (<4)，使用单位矩阵。")
        return np.array([[1,0,0], [0,1,0], [0,0,1], [0,0,0]], dtype=np.float32)
    try:
        ccm, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        return ccm # (4, 3)
    except np.linalg.LinAlgError:
        print("    -> 警告: 最小二乘法求解 (lstsq) 失败，使用单位矩阵。")
        return np.array([[1,0,0], [0,1,0], [0,0,1], [0,0,0]], dtype=np.float32)

def apply_ccm(img_cv_bgr, ccm):
    """
    移植自 MATLAB 的 imapplymatrix。
    将 4x3 的 CCM 应用于整个图像。
    
    参数:
        img_cv_bgr (np.array): BGR 格式的原始图像。
        ccm (np.array): 4x3 的 CCM 矩阵。
    
    返回:
        np.array: 校正后的 BGR 图像 (uint8)。
    """
    H, W = img_cv_bgr.shape[:2]
    img_float = img_cv_bgr.astype(np.float32) / 255.0
    img_rgb = img_float[:, :, [2, 1, 0]]
    img_flat = img_rgb.reshape(-1, 3)
    img_flat_aug = np.concatenate([img_flat, np.ones((H * W, 1))], axis=1)
    
    img_cal_flat = img_flat_aug @ ccm
    img_cal_flat = np.clip(img_cal_flat, 0.0, 1.0)
    
    img_cal_rgb = img_cal_flat.reshape(H, W, 3)
    img_cal_bgr = img_cal_rgb[:, :, [2, 1, 0]]
    return (img_cal_bgr * 255).astype(np.uint8)


# --- 5. 辅助函数 ---

def init_worker():
    """
    多进程工作进程 (Worker) 初始化函数。
    在每个子进程启动时，加载所有YOLO模型和sRGB数据到内存。
    """
    global model_cc_worker, model_sb_worker, model_hl_worker, srgb_values_worker
    worker_pid = os.getpid()
    print(f"--- [Worker {worker_pid}] 正在启动... ---")
    try:
        srgb_data = loadmat(SRGB_MAT_PATH)
        # 加载 sRGB 标准值，匹配 MATLAB 逻辑
        srgb_values_worker = srgb_data['True_Values'] / 256.0 
        print(f"    -> [Worker {worker_pid}] 已加载 sRGB 数据。")
        
        print(f"    -> [Worker {worker_pid}] 正在加载色卡模型 (CC)...")
        model_cc_worker = YOLO(MODEL_CC_PATH)
        model_cc_worker.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False) 
        
        print(f"    -> [Worker {worker_pid}] 正在加载大豆模型 (SB)...")
        model_sb_worker = YOLO(MODEL_SB_PATH)
        model_sb_worker.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False) 
        
        print(f"    -> [Worker {worker_pid}] 正在加载豆脐模型 (HL)...")
        model_hl_worker = YOLO(MODEL_HL_PATH)
        model_hl_worker.predict(np.zeros((320, 320, 3), dtype=np.uint8), verbose=False)
        
        print(f"--- [Worker {worker_pid}] 所有模型加载完毕，准备就绪。 ---")
    except Exception as e:
        print(f"    -> [Worker {worker_pid}] 致命错误: 模型加载失败。{e}")
        traceback.print_exc()

def get_patch_brightness_hsv(img_cv, patch_coords):
    """
    辅助函数：提取色块中心 1/4 区域并计算 HSV 的 V (亮度) 通道均值。
    用于在P1阶段确定色卡的“白色”角点。
    """
    x1, y1, x2, y2 = [int(p) for p in patch_coords]
    patch_w, patch_h = x2 - x1, y2 - y1
    sample_x1, sample_y1 = int(x1 + patch_w * 0.25), int(y1 + patch_h * 0.25)
    sample_x2, sample_y2 = int(x2 - patch_w * 0.25), int(y2 - patch_h * 0.25)
    if sample_x1 >= sample_x2 or sample_y1 >= sample_y2: return 0 
    sample_area_bgr = img_cv[sample_y1:sample_y2, sample_x1:sample_x2]
    try: sample_area_hsv = cv2.cvtColor(sample_area_bgr, cv2.COLOR_BGR2HSV)
    except cv2.error: return 0 
    return np.mean(sample_area_hsv[:, :, 2])

def order_corners_by_centroid(corners):
    """
    辅助函数：将 4 个角点按其相对于质心的位置，
    排序为 'TL', 'TR', 'BR', 'BL' (上左, 上右, 下右, 下左) 的字典。
    如果质心法失败（例如角点退化），则回退到 Y 轴排序。
    """
    center = np.mean(corners, axis=0)
    ordered_corners = {}
    for p in corners:
        if p[0] < center[0] and p[1] < center[1]: ordered_corners['TL'] = p
        elif p[0] > center[0] and p[1] < center[1]: ordered_corners['TR'] = p
        elif p[0] > center[0] and p[1] > center[1]: ordered_corners['BR'] = p
        elif p[0] < center[0] and p[1] > center[1]: ordered_corners['BL'] = p
    
    if len(ordered_corners) != 4:
        print(f"    -> [角点排序] 警告: 质心排序失败，回退到 Y 轴排序...")
        corners_sorted_y = sorted(corners, key=lambda p: p[1])
        top_corners = sorted(corners_sorted_y[:2], key=lambda p: p[0])
        bottom_corners = sorted(corners_sorted_y[2:], key=lambda p: p[0])
        
        if len(top_corners) < 2 or len(bottom_corners) < 2:
             print(f"    -> [角点排序] 严重错误: 无法排序退化的角点。")
             fallback_dict = {'TL': corners[0], 'TR': corners[1], 'BR': corners[2], 'BL': corners[3]}
             if len(top_corners) > 0: fallback_dict['TL'] = top_corners[0]
             if len(top_corners) > 1: fallback_dict['TR'] = top_corners[1]
             if len(bottom_corners) > 0: fallback_dict['BL'] = bottom_corners[0]
             if len(bottom_corners) > 1: fallback_dict['BR'] = bottom_corners[1]
             return fallback_dict
             
        ordered_corners = {
            'TL': top_corners[0], 'TR': top_corners[1],
            'BL': bottom_corners[0], 'BR': bottom_corners[1] 
        }
             
    return ordered_corners

def sort_boxes_by_rows(boxes_xyxy):
    """
    辅助函数：对检测到的大豆边界框 (boxes) 进行排序。
    算法：从上到下按“行”分组，每“行”内部从左到右排序。
    """
    if len(boxes_xyxy) == 0: return []
    heights = [b[3] - b[1] for b in boxes_xyxy]
    median_height = np.median(heights)
    row_threshold = median_height * 0.7 
    boxes_sorted_y = sorted(boxes_xyxy, key=lambda b: b[1])
    rows, current_row = [], []
    if boxes_sorted_y:
        current_row.append(boxes_sorted_y[0])
        last_y_center = (boxes_sorted_y[0][1] + boxes_sorted_y[0][3]) / 2
        for box in boxes_sorted_y[1:]:
            current_y_center = (box[1] + box[3]) / 2
            if current_y_center > last_y_center + row_threshold:
                rows.append(sorted(current_row, key=lambda b: b[0]))
                current_row = [box]; last_y_center = current_y_center
            else:
                current_row.append(box)
                last_y_center = (last_y_center * (len(current_row)-1) + current_y_center) / len(current_row)
        rows.append(sorted(current_row, key=lambda b: b[0]))
    return [box for row in rows for box in row]

def calc_robust_averages(color_img, mask_bool):
    """
    辅助函数：计算掩码区域的鲁棒颜色平均值。
    
    参数:
        color_img (np.array): BGR 格式的校正后图像。
        mask_bool (np.array): 目标区域的布尔掩码。
    
    返回:
        (dict, int): 包含B,G,R通道的 'median' 和 'trimmed_mean' 的字典，以及总像素数。
    """
    pixel_count = int(np.sum(mask_bool))
    averages = {'R': {'trimmed_mean': 0.0, 'median': 0.0},
                'G': {'trimmed_mean': 0.0, 'median': 0.0},
                'B': {'trimmed_mean': 0.0, 'median': 0.0}}
    if pixel_count == 0: return averages, 0
    channels_data = [color_img[mask_bool, 0], color_img[mask_bool, 1], color_img[mask_bool, 2]]
    channel_keys = ['B', 'G', 'R']
    for i, key in enumerate(channel_keys):
        pixels = channels_data[i]
        if pixels.size == 0: continue
        median_val = np.median(pixels)
        averages[key]['median'] = float(median_val)
        q_low = np.percentile(pixels, TRIM_PERCENTILE)
        q_high = np.percentile(pixels, 100.0 - TRIM_PERCENTILE)
        trimmed_pixels = pixels[(pixels >= q_low) & (pixels <= q_high)]
        if trimmed_pixels.size == 0: trimmed_mean_val = median_val
        else: trimmed_mean_val = np.mean(trimmed_pixels)
        averages[key]['trimmed_mean'] = float(trimmed_mean_val)
    return averages, pixel_count


# --- 6. 核心处理管线 ---

def process_image_end_to_end(img_path):
    """
    核心管线函数：在单个工作进程中，按顺序执行所有处理阶段。
    
    阶段 1: 加载图像，旋转为横向。
    阶段 2: (P1) 检测色卡，(M1) 计算CCM并应用颜色校正。
    阶段 3: (P2) 运行级联分割 (大豆 -> 豆脐)。
    阶段 4: (P3) "按种子"进行掩码后处理和颜色分析。
    
    参数:
        img_path (str): 待处理的原始图像路径。
    
    返回:
        tuple: (img_name, visual_img, mask_img, image_data, corrected_img)
               或在失败时返回 None。
    """
    global model_cc_worker, model_sb_worker, model_hl_worker, srgb_values_worker
    
    worker_pid = os.getpid()
    img_name_base = os.path.basename(img_path)
    img_name_no_ext = os.path.splitext(img_name_base)[0]
    
    kernel_close_p2 = np.ones((MORPH_CLOSE_KERNEL_SIZE, MORPH_CLOSE_KERNEL_SIZE), np.uint8)
    kernel_erode_p2 = np.ones((EROSION_KERNEL_SIZE, EROSION_KERNEL_SIZE), np.uint8)
    kernel_dilate_p3 = np.ones((DILATE_KERNEL_SIZE, DILATE_KERNEL_SIZE), np.uint8)
    kernel_close_p3 = np.ones((CLOSE_KERNEL_SIZE_COLOR, CLOSE_KERNEL_SIZE_COLOR), np.uint8)

    try:
        if model_cc_worker is None or model_sb_worker is None or model_hl_worker is None:
            return None # 工作进程初始化失败
        
        # P0: 加载图像并标准化方向
        img_pil = Image.open(img_path)
        img_pil_fixed = ImageOps.exif_transpose(img_pil)
        img_pil_final = img_pil_fixed
        if img_pil_fixed.height > img_pil_fixed.width:
            img_pil_final = img_pil_fixed.rotate(-90, expand=True)
        orig_img_cv_bgr = cv2.cvtColor(np.array(img_pil_final), cv2.COLOR_RGB2BGR)
        H, W = orig_img_cv_bgr.shape[:2]

        # --- 阶段 1: 色卡检测与颜色校正 ---
        results_cc = model_cc_worker.predict(orig_img_cv_bgr, conf=CONF_CC, verbose=False)
        final_corners = None
        if results_cc and results_cc[0].masks:
            mask = results_cc[0].masks[0]
            points_cv = mask.xy[0]
            if points_cv.shape[0] >= 4:
                rect = cv2.minAreaRect(points_cv.astype(np.int32))
                corners_raw = cv2.boxPoints(rect)
                area = cv2.contourArea(corners_raw)
                if np.isfinite(area) and area > 100: 
                    # 确定色卡的“白色”角点
                    box = results_cc[0].boxes[0] 
                    x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy().tolist()
                    patch_w, patch_h = (x_max - x_min) / 6.0, (y_max - y_min) / 4.0
                    patch_coords_dict = {
                        'TL': (x_min, y_min, x_min + patch_w, y_min + patch_h),
                        'TR': (x_min + 5 * patch_w, y_min, x_max, y_min + patch_h),
                        'BR': (x_min + 5 * patch_w, y_min + 3 * patch_h, x_max, y_max),
                        'BL': (x_min, y_min + 3 * patch_h, x_min + patch_w, y_max)
                    }
                    brightnesses = {n: get_patch_brightness_hsv(orig_img_cv_bgr, c) for n, c in patch_coords_dict.items()}
                    white_corner_name = max(brightnesses, key=brightnesses.get)
                    
                    ordered_corners_dict = order_corners_by_centroid(corners_raw)
                    
                    CLOCKWISE_KEYS = ['TL', 'TR', 'BR', 'BL']
                    try: white_index = CLOCKWISE_KEYS.index(white_corner_name)
                    except (ValueError, KeyError): white_index = 1 # 默认为 TR
                    
                    # 将白色角点“滚动”到第4位 (索引3)，以匹配MATLAB逻辑
                    shift = 3 - white_index 
                    final_keys = np.roll(CLOCKWISE_KEYS, shift)
                    
                    if all(k in ordered_corners_dict for k in final_keys):
                        final_corners = np.array([ordered_corners_dict[key] for key in final_keys], dtype=np.float32)
                    else:
                        print(f"    -> [Worker {worker_pid}] 警告: {img_name_base} 角点排序不完整，跳过校正。")
        
        if final_corners is not None:
            patch_rgb_bgr = sample_color_patches(orig_img_cv_bgr, final_corners)
            ccm = calculate_ccm(patch_rgb_bgr, srgb_values_worker)
            img_corrected_cv_bgr = apply_ccm(orig_img_cv_bgr, ccm)
            print(f"    -> [Worker {worker_pid}] 完成 P1/M1 (校正): {img_name_base}")
        else:
            print(f"    -> [Worker {worker_pid}] 警告: {img_name_base} 中未找到色卡，跳过校正。")
            img_corrected_cv_bgr = orig_img_cv_bgr.copy()
            
        # --- 阶段 2: 级联分割 (P2) ---
        final_visual_image = img_corrected_cv_bgr.copy() 
        final_mask_image = np.zeros((H, W), dtype=np.uint8) 
        color_overlay = np.zeros_like(final_visual_image, dtype=np.uint8)

        # 3.1 运行大豆定位器
        soybean_results = model_sb_worker.predict(img_corrected_cv_bgr, conf=CONF_SOYBEAN, classes=[0], verbose=False)
        boxes_xyxy = soybean_results[0].boxes.xyxy.cpu().numpy()
        sorted_boxes = sort_boxes_by_rows(boxes_xyxy)
        
        # P3: 准备按种子存储数据
        all_seed_data_list = []
        
        if len(sorted_boxes) == 0:
            print(f"    -> [Worker {worker_pid}] {img_name_base} 中未找到大豆。")
            image_data = {"image_name": img_name_base, "seeds": []}
            # (V8) 即使没找到大豆，也返回结果
            return (img_name_base, final_visual_image, final_mask_image, image_data, img_corrected_cv_bgr)
        
        # 3.2 批量裁剪
        cropped_pil_images, crop_metadata, label_positions = [], [], []
        img_corrected_pil_rgb = Image.fromarray(cv2.cvtColor(img_corrected_cv_bgr, cv2.COLOR_BGR2RGB))
        for i, box in enumerate(sorted_boxes):
            x1, y1, x2, y2 = [int(coord) for coord in box]
            label_positions.append((str(i+1), (x1, y1 - 10))) 
            crop_box = [max(0, x1 - CROP_PADDING), max(0, y1 - CROP_PADDING),
                        min(W, x2 + CROP_PADDING), min(H, y2 + CROP_PADDING)]
            cropped_img_pil = img_corrected_pil_rgb.crop(crop_box)
            cropped_pil_images.append(cropped_img_pil)
            crop_metadata.append({'crop_xmin': crop_box[0], 'crop_ymin': crop_box[1],
                                'h_target': crop_box[3] - crop_box[1], 'w_target': crop_box[2] - crop_box[0]})

        # 3.3 批量预测 (豆脐)
        hilum_results_list = model_hl_worker.predict(
            cropped_pil_images, conf=CONF_HILUM, imgsz=320, verbose=False, batch=PREDICT_BATCH_SIZE
        )

        # --- 阶段 3: 按种子进行掩码处理与颜色分析 (P3) ---
        for i, hilum_result in enumerate(hilum_results_list):
            meta = crop_metadata[i]
            crop_xmin, crop_ymin = meta['crop_xmin'], meta['crop_ymin']
            h_target, w_target = meta['h_target'], meta['w_target']
            
            # 为当前种子创建局部的布尔掩码
            hilum_mask_bool_local = np.zeros((H, W), dtype=bool)
            soybean_mask_bool_local = np.zeros((H, W), dtype=bool)

            if hilum_result.masks and hilum_result.masks.xy:
                class_names, polygons, class_ids = hilum_result.names, hilum_result.masks.xy, hilum_result.boxes.cls.cpu().numpy()
                for j, poly in enumerate(polygons):
                    class_id = int(class_ids[j]); label = class_names[class_id]
                    
                    # 1. 在裁剪坐标系中创建掩码
                    crop_mask_u8 = np.zeros((h_target, w_target), dtype=np.uint8)
                    cv2.fillPoly(crop_mask_u8, [poly.astype(int)], 1)
                    
                    if label == 'soybean':
                        if APPLY_MORPHOLOGY_CLOSE: crop_mask_u8 = cv2.morphologyEx(crop_mask_u8, cv2.MORPH_CLOSE, kernel_close_p2)
                        if APPLY_CENTER_CORE:
                            original_area = np.sum(crop_mask_u8); target_area = original_area * CENTER_CORE_RATIO
                            eroded_mask_u8 = crop_mask_u8.copy()
                            if original_area > 0:
                                for _ in range(MAX_EROSION_ITER):
                                    last_mask = eroded_mask_u8
                                    eroded_mask_u8 = cv2.erode(eroded_mask_u8, kernel_erode_p2, iterations=1)
                                    current_area = np.sum(eroded_mask_u8)
                                    if current_area < target_area: break
                                    if current_area == 0: eroded_mask_u8 = last_mask; break
                            crop_mask_u8 = eroded_mask_u8
                    
                    mask_bool_crop = crop_mask_u8.astype(bool)
                    y_start, y_end = crop_ymin, crop_ymin + h_target
                    x_start, x_end = crop_xmin, crop_xmin + w_target
                    
                    # 2. 将局部掩码粘贴回全图坐标系 (用于分析)
                    if label == 'hilum':
                        if hilum_mask_bool_local[y_start:y_end, x_start:x_end].shape == mask_bool_crop.shape:
                            hilum_mask_bool_local[y_start:y_end, x_start:x_end] = mask_bool_crop
                        color, mask_value = COLOR_HILUM, MASK_VAL_HILUM
                    elif label == 'soybean':
                        if soybean_mask_bool_local[y_start:y_end, x_start:x_end].shape == mask_bool_crop.shape:
                            soybean_mask_bool_local[y_start:y_end, x_start:x_end] = mask_bool_crop
                        color, mask_value = COLOR_SOYBEAN, MASK_VAL_SOYBEAN
                    else: continue
                    
                    # 3. 更新全局掩码 (用于最终可视化)
                    region_mask_bool_full = np.zeros((H, W), dtype=bool)
                    if region_mask_bool_full[y_start:y_end, x_start:x_end].shape == mask_bool_crop.shape:
                        region_mask_bool_full[y_start:y_end, x_start:x_end] = mask_bool_crop
                        color_overlay[region_mask_bool_full] = color
                    mask_region = final_mask_image[y_start:y_end, x_start:x_end]
                    if mask_region.shape == mask_bool_crop.shape:
                        mask_region[mask_bool_crop] = mask_value
            
            # P3.1: 计算豆脐 (Hilum) 颜色
            avg_h, count_h = calc_robust_averages(img_corrected_cv_bgr, hilum_mask_bool_local)
            
            # P3.2: 扩展豆脐掩码 (以创建豆皮区域)
            hilum_mask_u8_local = hilum_mask_bool_local.astype(np.uint8) * 255
            expanded_hilum_mask_u8_local = hilum_mask_u8_local.copy()
            if count_h > 0:
                target_area = count_h * HILUM_EXPAND_RATIO; current_area = count_h
                for _ in range(MAX_DILATE_ITER):
                    if current_area >= target_area: break
                    expanded_hilum_mask_u8_local = cv2.dilate(expanded_hilum_mask_u8_local, kernel_dilate_p3, iterations=1)
                    current_area = np.sum(expanded_hilum_mask_u8_local > 0)
                expanded_hilum_mask_u8_local = cv2.morphologyEx(expanded_hilum_mask_u8_local, cv2.MORPH_CLOSE, kernel_close_p3)

            # P3.3: 从豆皮中减去扩展后的豆脐
            soybean_mask_u8_local = soybean_mask_bool_local.astype(np.uint8) * 255
            final_soybean_mask_u8_local = cv2.subtract(soybean_mask_u8_local, expanded_hilum_mask_u8_local)
            final_soybean_mask_bool_local = (final_soybean_mask_u8_local > 0)
            
            # P3.4: 计算最终豆皮 (Coat) 颜色
            avg_s, count_s = calc_robust_averages(img_corrected_cv_bgr, final_soybean_mask_bool_local)
            
            # P3.5: 保存当前种子的所有数据
            seed_data = {
                "seed_id": i + 1,
                "pixel_counts": {"original_hilum": count_h, "final_soybean_coat": count_s},
                "averages_hilum": avg_h, 
                "averages_soybean_coat": avg_s
            }
            all_seed_data_list.append(seed_data)
            
        # --- 种子循环结束 ---
        
        # --- 阶段 4: 创建最终可视化图像 ---
        all_masks_bool = np.any(color_overlay > 0, axis=-1)
        if np.sum(all_masks_bool) > 0: 
            roi_orig = final_visual_image[all_masks_bool]
            roi_overlay = color_overlay[all_masks_bool]
            blended_roi = cv2.addWeighted(roi_orig, 1.0 - OVERLAY_ALPHA, roi_overlay, OVERLAY_ALPHA, 0)
            final_visual_image[all_masks_bool] = blended_roi
        for text, pos in label_positions:
            cv2.putText(final_visual_image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2) 

        print(f"    -> [Worker {worker_pid}] 完成 P2/P3 (分割与分析): {img_name_base}")

        image_data = {"image_name": img_name_base, "seeds": all_seed_data_list}
        
        # 返回所有处理结果
        return (img_name_base, final_visual_image, final_mask_image, image_data, img_corrected_cv_bgr)

    except Exception as e:
        print(f"!! [Worker {worker_pid}] 致命错误: 处理 {img_name_base} 失败: {e}")
        traceback.print_exc()
        return None

# --- 7. 主函数 (入口) ---
def main():
    print("--- 自动化大豆分析管线 (V8) 启动 ---")
    
    # 1. 清理并创建输出文件夹
    output_visual_dir = os.path.join(OUTPUT_DIR, 'visual_results')
    output_mask_dir = os.path.join(OUTPUT_DIR, 'mask_results')
    output_corrected_dir = os.path.join(OUTPUT_DIR, 'corrected_images') # 颜色校正后图像 (P1 输出)
    
    if os.path.exists(OUTPUT_DIR):
        print(f"正在删除旧的输出文件夹: {OUTPUT_DIR}")
        try:
            shutil.rmtree(OUTPUT_DIR) 
        except Exception as e:
            print(f"!! 致命错误: 无法删除旧的 {OUTPUT_DIR}: {e}。请手动删除后重试。")
            return
            
    os.makedirs(output_visual_dir)
    os.makedirs(output_mask_dir)
    os.makedirs(output_corrected_dir)
    print(f"已创建输出文件夹: {OUTPUT_DIR}")

    # 2. 检查所有必需的依赖文件
    for f in [MODEL_CC_PATH, MODEL_SB_PATH, MODEL_HL_PATH, SRGB_MAT_PATH]:
        if not os.path.exists(f):
            print(f"!! 致命错误: 找不到依赖文件: {f}")
            return

    # 3. 查找所有待处理的图像
    image_paths = glob.glob(os.path.join(SOURCE_IMAGE_DIR, '*.JPG'))
    if not image_paths:
        print(f"错误: 在 {SOURCE_IMAGE_DIR} 中未找到 '*.JPG' 图像。")
        return
        
    print(f"找到 {len(image_paths)} 张待处理图像。")
    print(f"将使用 {NUM_WORKERS} 个并行工作进程。")
    
    total_start_time = time.time()

    # 4. 初始化多进程池并开始处理
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass 

    print("\n--- 正在启动管线工作进程池... ---")
    
    all_json_results = {}
    success_count = 0
    fail_count = 0
    
    with multiprocessing.Pool(processes=NUM_WORKERS, initializer=init_worker) as pool:
        results_iterator = pool.imap_unordered(process_image_end_to_end, image_paths)
        
        for res in results_iterator:
            if res is not None:
                # 结果包含: (img_name, visual_img, mask_img, json_data, corrected_img)
                img_name_base, visual_img, mask_img, json_data, corrected_img = res
                
                output_visual_path = os.path.join(output_visual_dir, img_name_base)
                output_mask_path = os.path.join(output_mask_dir, img_name_base.replace('.JPG', '_mask.png'))
                # 定义校正图的保存路径
                output_corrected_path = os.path.join(output_corrected_dir, img_name_base)
                
                cv2.imwrite(output_visual_path, visual_img)
                cv2.imwrite(output_mask_path, mask_img)
                # 保存校正图
                cv2.imwrite(output_corrected_path, corrected_img)
                
                all_json_results[img_name_base] = json_data
                success_count += 1
            else:
                fail_count += 1
    
    print("\n--- 所有工作进程已完成 ---")

    # 5. 汇总所有结果并保存 JSON 文件
    total_time_taken = time.time() - total_start_time
    
    json_output_path = os.path.join(OUTPUT_DIR, 'color_average_results.json')
    try:
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(all_json_results, f, indent=4)
    except Exception as e:
        print(f"!! 错误: 保存最终 JSON 文件时出错: {e}")

    print(f"\n--- 管线处理全部完成 ---")
    print(f"总耗时: {total_time_taken:.2f} 秒 (共 {len(image_paths)} 张图像)")
    print(f"成功: {success_count}, 失败: {fail_count}")
    if success_count > 0:
        print(f"总吞吐率 (Throughput): {len(image_paths) / total_time_taken :.2f} 张/秒")
    print(f"所有视觉结果已保存到: {output_visual_dir}")
    print(f"所有掩码文件已保存到: {output_mask_dir}")
    print(f"所有颜色校正后图像已保存到: {output_corrected_dir}")
    print(f"所有颜色分析已保存到: {json_output_path}")

if __name__ == '__main__':
    main()