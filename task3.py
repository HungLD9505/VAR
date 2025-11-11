#!/usr/bin/env python3
# task3.py
"""
Pipeline (PHƯƠNG ÁN AI - REFINEMENT - AC 2.37):
1. Dùng pipeline CV-only (MCE 0.7) làm "dự đoán cơ sở" (baseline).
2. Model AI (PointNet) học cách dự đoán "sai số" (delta) để tinh chỉnh (refine)
   dự đoán cơ sở đó.
3. Theo dõi AC Score.
"""

# ====================== IMPORTS ======================
import os
from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
from tqdm import tqdm
import pandas as pd
import numpy as np
import random
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.amp import autocast, GradScaler
import math
import copy
import open3d as o3d
import time
import shutil
import cv2 # Sử dụng OpenCV cho tiền xử lý

# ====================== CONFIG ======================
# --- Paths ---
TRAIN_DIR = "train"
TEST_DIR = "test"
TRAIN_CSV = os.path.join(TRAIN_DIR, "Public train.csv")
# Input Dirs
TRAIN_RGB_DIR = os.path.join(TRAIN_DIR, "rgb")
TRAIN_DEPTH_DIR = os.path.join(TRAIN_DIR, "depth")
TEST_RGB_DIR = os.path.join(TEST_DIR, "rgb")
TEST_DEPTH_DIR = os.path.join(TEST_DIR, "depth")
PREPROCESS_DIR = "preprocessed_v_hybrid_ai" # Thư mục cache mới
MODEL_SAVE_PATH = "best_model_hybrid_ai.pth"

# --- Hyperparameters (Phiên bản AC 2.37) ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
EPOCHS = 200
LR = 3e-4 
VALIDATION_SPLIT = 0.1
PATIENCE = 20
SEED = 42
DROPOUT_RATE = 0.4
WEIGHT_DECAY = 1e-3
NUM_POINTS = 2048
# Evaluation constants
THETA_MAX_DEG = 20.0
THETA_MAX_RAD = math.radians(THETA_MAX_DEG)
XYZ_THRESHOLD = 0.05
# Loss base weights (95/5 - Mất cân bằng nhưng "may mắn" hiệu quả)
BASE_XYZ_WEIGHT = 0.95
BASE_ORIENT_WEIGHT = 0.05
CENTROID_LOSS_WEIGHT = 0.15
# Augmentation
JITTER_STD = 0.0005
JITTER_CLIP = 0.002
SCALE_RANGE = (0.9, 1.1)
POINT_DROPOUT_PROB = 0.1
# Preprocessing params
MIN_POINTS_PREPROCESS = 64
# RÀNG BUỘC ĐỀ BÀI (Từ code CV MCE 0.7)
ROI_X, ROI_Y, ROI_W, ROI_H = 560, 150, 300, 330
DEPTH_INTRINSICS_RAW = {
    "width": 1280, "height": 720,
    "fx": 650.0616455078125, "fy": 650.0616455078125,
    "cx": 649.5928955078125, "cy": 360.9415588378906
}
DEPTH_SCALE = 1000.0
GRADIENT_BLUR_K = 5
GRADIENT_SOBEL_KSIZE = 3
GRADIENT_THRESH = 12
MIN_MASK_AREA = 200
MORPH_KERNEL = (5, 5)
TOP_PERCENT = 20
MIN_POINTS_FOR_PCA = 10
HEIGHT_TIE_THRESH_M = 0.005

# --- Seed ---
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
if DEVICE == "cuda":
    torch.cuda.manual_seed(SEED)

# --- Global vars ---
TARGET_XYZ_MEAN = None
TARGET_XYZ_STD = None

# ====================== BASELINE HELPERS (TỪ CODE MCE 0.7) ======================
# Đây là các hàm từ Phương án A, dùng để tạo "dự đoán cơ sở"

def _baseline_compute_centroid(points: np.ndarray) -> Optional[np.ndarray]:
    """Phiên bản gốc MCE 0.7 (dùng np.mean)"""
    if points is None or len(points) == 0:
        return None
    return np.mean(points, axis=0)

def _baseline_compute_normal_pca(points: np.ndarray, top_percent: float = TOP_PERCENT) -> np.ndarray:
    """Phiên bản gốc MCE 0.7 (dùng PCA)"""
    if points is None or len(points) < MIN_POINTS_FOR_PCA:
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)
        
    sorted_idx = np.argsort(points[:, 2])
    take_n = max(int(len(points) * (top_percent / 100.0)), MIN_POINTS_FOR_PCA)
    top_idx = sorted_idx[:take_n]
    top_pts = points[top_idx, :3]
    
    mu = np.mean(top_pts, axis=0)
    centered = top_pts - mu
    cov = np.cov(centered, rowvar=False)
    
    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0] 
    except np.linalg.LinAlgError:
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)

    norm = np.linalg.norm(normal)
    if norm < 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)
    normal = normal / norm
    return normal.astype(np.float32)

def _baseline_ensure_normal_direction(normal: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """Phiên bản gốc MCE 0.7"""
    v_cam_to_centroid = centroid
    if np.dot(normal, v_cam_to_centroid) > 0:
        return -normal
    return normal
# ==============================================================================


# ====================== PREPROCESSING HELPERS (Lấy từ code AI) ======================
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def read_depth_as_array(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Depth image not found or unreadable: {path}")
    if img.dtype == np.uint16:
        depth_m = img.astype(np.float32) / DEPTH_SCALE
    else:
        depth_m = img.astype(np.float32) / DEPTH_SCALE
    return depth_m

def crop_roi(img: np.ndarray) -> np.ndarray:
    return img[ROI_Y:ROI_Y + ROI_H, ROI_X:ROI_X + ROI_W]

def denoise_depth(depth_m: np.ndarray) -> np.ndarray:
    depth_mm = (depth_m * DEPTH_SCALE).astype(np.float32)
    mask_valid = (depth_mm > 0).astype(np.uint8)
    if mask_valid.sum() == 0:
        return depth_m
    med = np.median(depth_mm[mask_valid == 1])
    depth_mm_f = depth_mm.copy()
    depth_mm_f[mask_valid == 0] = med
    depth_mm_f = cv2.bilateralFilter(depth_mm_f, d=9, sigmaColor=75, sigmaSpace=75)
    depth_mm_f[mask_valid == 0] = 0
    return (depth_mm_f.astype(np.float32) / DEPTH_SCALE)

def depth_based_segmentation(depth_crop_m: np.ndarray) -> List[np.ndarray]:
    H, W = depth_crop_m.shape
    depth_mm = (depth_crop_m * DEPTH_SCALE).astype(np.float32)
    valid_mask = (depth_mm > 0).astype(np.uint8)
    if valid_mask.sum() == 0:
        return []

    depth_blur = cv2.medianBlur(depth_mm, GRADIENT_BLUR_K)
    grad_x = cv2.Sobel(depth_blur, cv2.CV_32F, 1, 0, ksize=GRADIENT_SOBEL_KSIZE)
    grad_y = cv2.Sobel(depth_blur, cv2.CV_32F, 0, 1, ksize=GRADIENT_SOBEL_KSIZE)
    grad = cv2.magnitude(grad_x, grad_y)
    
    _, edge = cv2.threshold(grad, GRADIENT_THRESH, 255, cv2.THRESH_BINARY)
    edge = edge.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, kernel)
    
    inv = cv2.bitwise_not(edge)
    inv[valid_mask == 0] = 0
    
    num_labels, labels = cv2.connectedComponents(inv, connectivity=8)
    masks = []
    for lab in range(1, num_labels):
        mask = (labels == lab)
        area = int(mask.sum())
        if area < MIN_MASK_AREA:
            continue
        if (mask & (valid_mask > 0)).sum() < MIN_MASK_AREA * 0.5:
            continue
        masks.append(mask.astype(bool))
    return masks

def mask_to_pointcloud(mask: np.ndarray, depth_crop_m: np.ndarray, intrinsics: dict, roi_offset: Tuple[int, int]) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    
    x_off, y_off = roi_offset
    us = xs.astype(np.float32) + x_off
    vs = ys.astype(np.float32) + y_off
    zs = depth_crop_m[ys, xs]
    
    valid_mask = zs > 0
    if valid_mask.sum() == 0:
        return np.zeros((0, 3), dtype=np.float32)
        
    us = us[valid_mask]; vs = vs[valid_mask]; zs = zs[valid_mask]
    
    fx, fy, cx, cy = intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]
    
    X = (us - cx) * zs / fx
    Y = (vs - cy) * zs / fy
    Z = zs
    
    pts = np.stack([X, Y, Z], axis=1)
    return pts

def select_topmost_mask(mask_list: List[np.ndarray], depth_crop_m: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[float]]:
    if not mask_list:
        return None, None
        
    medians = []
    mean_zs = []
    valid_masks = []
    
    for m in mask_list:
        mask_b = m.astype(bool)
        depth_vals = depth_crop_m[mask_b]
        depth_vals_valid = depth_vals[depth_vals > 0]
        
        if depth_vals_valid.size == 0:
            medians.append(np.inf)
            mean_zs.append(np.inf)
            valid_masks.append(None)
        else:
            medians.append(float(np.median(depth_vals_valid)))
            mean_zs.append(float(np.mean(depth_vals_valid)))
            valid_masks.append(mask_b)

    if not any(v is not None for v in valid_masks):
        return None, None
        
    medians = np.array(medians)
    mean_zs = np.array(mean_zs)
    
    min_med = np.min(medians)
    close_indices = np.where(np.abs(medians - min_med) <= HEIGHT_TIE_THRESH_M)[0]
    
    if len(close_indices) == 1:
        idx = close_indices[0]
        return valid_masks[idx], medians[idx]
    else:
        tie_break_mean_zs = mean_zs[close_indices]
        winner_relative_idx = np.argmax(tie_break_mean_zs)
        final_winner_idx = close_indices[winner_relative_idx]
        return valid_masks[final_winner_idx], medians[final_winner_idx]

def preprocess_pointcloud_file_for_training(depth_path, out_path_points, out_path_centroid, num_points):
    """
    Hàm này kết hợp pipeline CV (MCE 0.7) VÀ chuẩn hóa của AI
    để tạo cache cho model Hybrid.
    """
    try:
        # 1-4: Chạy pipeline CV-only để lấy mask sạch
        depth_full = read_depth_as_array(depth_path)
        depth_roi = crop_roi(depth_full)
        depth_roi_denoised = denoise_depth(depth_roi)
        masks = depth_based_segmentation(depth_roi_denoised)
        if not masks:
            return False
        chosen_mask, _ = select_topmost_mask(masks, depth_roi_denoised)
        if chosen_mask is None:
            return False
        
        # 5. Tạo Point Cloud "Sạch"
        pts = mask_to_pointcloud(chosen_mask, depth_roi_denoised, DEPTH_INTRINSICS_RAW, (ROI_X, ROI_Y))
        if pts.shape[0] < MIN_POINTS_PREPROCESS:
            return False
            
        # 6. (MỚI) Tính toán và lưu "Dự đoán cơ sở" (từ MCE 0.7)
        centroid_baseline = _baseline_compute_centroid(pts)
        normal_baseline = _baseline_compute_normal_pca(pts)
        if centroid_baseline is None: return False
        normal_baseline = _baseline_ensure_normal_direction(normal_baseline, centroid_baseline)
        
        baseline_guess = np.concatenate([centroid_baseline, normal_baseline]).astype(np.float32)
        out_path_baseline = out_path_points.replace('_pts.npy', '_baseline.npy')
        
        # 7. Lấy mẫu, tính Centroid và Chuẩn hóa (Giống code AI cũ)
        indices = np.random.choice(len(pts), num_points, replace=(len(pts) < num_points))
        sampled_points = pts[indices, :]
        
        centroid_original = np.mean(sampled_points, axis=0).astype(np.float32)
        normalized_points = sampled_points - centroid_original
        max_dist = np.max(np.sqrt(np.sum(normalized_points**2, axis=1)))
        if max_dist < 1e-6: max_dist = 1.0
        points_normed = normalized_points / max_dist

        if np.isnan(points_normed).any() or np.isnan(centroid_original).any() or np.isnan(baseline_guess).any():
            return False

        # 8. Lưu 3 file cache
        np.save(out_path_points, points_normed.astype(np.float32))
        np.save(out_path_centroid, centroid_original.astype(np.float32))
        np.save(out_path_baseline, baseline_guess) # <-- LƯU FILE MỚI
        
        return True
    except Exception as e:
        # print(f"Lỗi preprocess: {e}")
        return False

def preprocess_all(base_dir, out_dir, num_points):
    ensure_dir(out_dir)
    depth_dir = os.path.join(base_dir, "depth")
    if not os.path.isdir(depth_dir):
        print(f"Lỗi: Không tìm thấy thư mục {depth_dir}")
        return
        
    files = sorted([f for f in os.listdir(depth_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    for fname_depth in tqdm(files, desc=f"Preprocessing {os.path.basename(out_dir)}"):
        depth_path = os.path.join(depth_dir, fname_depth)
        
        base_name_ply = fname_depth.replace(".png", ".ply").replace(".jpg", ".ply").replace(".jpeg", ".ply")
        
        out_fname_pts = base_name_ply.replace('.ply', '_pts.npy')
        out_fname_cent = base_name_ply.replace('.ply', '_cent.npy')
        out_fname_base = base_name_ply.replace('.ply', '_baseline.npy') # <-- FILE MỚI
        
        out_path_pts = os.path.join(out_dir, out_fname_pts)
        out_path_cent = os.path.join(out_dir, out_fname_cent)
        out_path_base = os.path.join(out_dir, out_fname_base) # <-- FILE MỚI

        if os.path.exists(out_path_pts) and os.path.exists(out_path_cent) and os.path.exists(out_path_base): # <-- KIỂM TRA CẢ 3
            continue
            
        ok = preprocess_pointcloud_file_for_training(depth_path, out_path_pts, out_path_cent, num_points)
        
        if not ok:
            # Nếu thất bại, tạo 3 file rỗng để không thử lại
            np.save(out_path_pts, np.zeros((0,3), dtype=np.float32))
            np.save(out_path_cent, np.zeros((0,3), dtype=np.float32))
            np.save(out_path_base, np.zeros((0,6), dtype=np.float32)) # <-- TẠO FILE RỖNG

# ====================== DATASET (Đọc NPY Cache) ======================
class PointCloudDataset(Dataset):
    def __init__(self, data_df, preprocessed_dir, is_test=False, is_train=False,
                 num_points=NUM_POINTS,
                 target_xyz_mean=None, target_xyz_std=None, jitter_std=JITTER_STD,
                 scale_range=SCALE_RANGE, point_dropout=POINT_DROPOUT_PROB):
        
        self.preprocessed_dir = preprocessed_dir
        self.num_points = num_points
        self.is_test = is_test
        self.is_train = is_train
        self.target_xyz_mean = target_xyz_mean
        self.target_xyz_std = target_xyz_std
        if target_xyz_mean is not None and target_xyz_std is not None:
            self.std_safe = torch.clamp(self.target_xyz_std, min=1e-6)
        else: self.std_safe = None
        
        self.jitter_std = jitter_std
        self.scale_range = scale_range
        self.point_dropout = point_dropout
        self.data = data_df

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        base_filename_ply, img_filename_out = "", ""
        try:
            row = self.data.iloc[idx]
            if self.is_test:
                base_filename_ply = row['ply_filename']
                img_filename_out = "image_" + base_filename_ply.replace(".ply", ".png")
            else:
                img_filename_out = row["image_filename"]
                base_filename_ply = img_filename_out.replace("image_", "").replace(".png", ".ply")

            npy_pts_path = os.path.join(self.preprocessed_dir, base_filename_ply.replace('.ply', '_pts.npy'))
            npy_cent_path = os.path.join(self.preprocessed_dir, base_filename_ply.replace('.ply', '_cent.npy'))
            npy_baseline_path = os.path.join(self.preprocessed_dir, base_filename_ply.replace('.ply', '_baseline.npy')) # <-- ĐỌC FILE MỚI

            if not (os.path.exists(npy_pts_path) and os.path.exists(npy_cent_path) and os.path.exists(npy_baseline_path)): # <-- KIỂM TRA CẢ 3
                return None

            points_normalized = np.load(npy_pts_path)
            centroid_original = np.load(npy_cent_path)
            baseline_values = np.load(npy_baseline_path) # <-- ĐỌC FILE MỚI
            
            if points_normalized.size == 0 or centroid_original.size == 0 or baseline_values.size == 0: return None
            
            sampled_points = points_normalized.copy()

            if self.is_train:
                if self.jitter_std > 0:
                    jitter = np.random.normal(0, self.jitter_std, sampled_points.shape)
                    jitter = np.clip(jitter, -JITTER_CLIP, JITTER_CLIP)
                    sampled_points += jitter.astype(sampled_points.dtype)
                scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
                sampled_points *= scale
                if self.point_dropout > 0 and len(sampled_points) > 10:
                    if np.random.rand() < self.point_dropout:
                        num_to_drop = int(len(sampled_points) * 0.2)
                        if len(sampled_points) - num_to_drop > 10:
                            drop_indices = np.random.choice(len(sampled_points), num_to_drop, replace=False)
                            sampled_points = np.delete(sampled_points, drop_indices, axis=0)
                
                final_indices = np.random.choice(len(sampled_points), self.num_points, replace=True)
                sampled_points = sampled_points[final_indices, :]
            
            points_tensor = torch.tensor(sampled_points, dtype=torch.float32)
            centroid_tensor = torch.tensor(centroid_original, dtype=torch.float32)
            baseline_tensor = torch.tensor(baseline_values, dtype=torch.float32) # <-- TENSOR MỚI

            if self.target_xyz_mean is not None and self.std_safe is not None:
                centroid_norm_tensor = (centroid_tensor - self.target_xyz_mean) / self.std_safe
            else: centroid_norm_tensor = centroid_tensor

            if self.is_test:
                return points_tensor, centroid_norm_tensor, baseline_tensor, img_filename_out # <-- TRẢ THÊM
            else:
                target_values = row[["x", "y", "z", "Rx", "Ry", "Rz"]].astype(float).values
                target = torch.tensor(target_values, dtype=torch.float32)
                if self.target_xyz_mean is not None and self.std_safe is not None:
                    target[:3] = (target[:3] - self.target_xyz_mean) / self.std_safe
                return points_tensor, centroid_norm_tensor, baseline_tensor, target # <-- TRẢ THÊM

        except Exception as e:
            return None

# ====================== COLLATE FN (Sửa đổi) ======================
def collate_fn_train(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if not batch or len(batch) <= 1: 
        return torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([]) 
    try:
        points = torch.stack([item[0] for item in batch])
        centroids_norm = torch.stack([item[1] for item in batch])
        baselines_raw = torch.stack([item[2] for item in batch]) # <-- LẤY TENSOR MỚI
        targets = torch.stack([item[3] for item in batch]) # <-- Index + 1
        return points, centroids_norm, baselines_raw, targets[:,:3], targets[:,3:]
    except: 
        return torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([])

def collate_fn_test(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if not batch: 
        return torch.tensor([]), torch.tensor([]), torch.tensor([]), [] 
    try:
        points = torch.stack([item[0] for item in batch])
        centroids_norm = torch.stack([item[1] for item in batch])
        baselines_raw = torch.stack([item[2] for item in batch]) # <-- LẤY TENSOR MỚI
        fnames = [item[3] for item in batch] # <-- Index + 1
        return points, centroids_norm, baselines_raw, fnames
    except: 
        return torch.tensor([]), torch.tensor([]), torch.tensor([]), []

# ====================== MODEL (Sửa đổi) ======================
class PointNetWithCentroid(nn.Module):
    def __init__(self, num_points=NUM_POINTS, dropout_rate=DROPOUT_RATE):
        super().__init__()
        self.num_points = num_points
        self.point_mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU()
        )
        self.point_mlp2 = nn.Sequential(
            nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 512, 1), nn.BatchNorm1d(512), nn.ReLU()
        )
        
        # SỬA KÍCH THƯỚC: 1024 (từ PointNet) + 3 (từ Centroid Norm) + 6 (từ Baseline)
        self.final_mlp = nn.Sequential(
            nn.Linear(1024 + 3 + 6, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU()
        )
        # Các lớp này giờ sẽ dự đoán DELTA (sai số)
        self.fc_coords_delta = nn.Linear(128, 3)
        self.fc_orient_delta = nn.Linear(128, 3)
        self.fc_refine_delta = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3)
        )
        
        # Khởi tạo lớp cuối cùng = 0 để MCE bắt đầu từ 0.7
        torch.nn.init.constant_(self.fc_coords_delta.weight, 0)
        torch.nn.init.constant_(self.fc_coords_delta.bias, 0)
        torch.nn.init.constant_(self.fc_orient_delta.weight, 0)
        torch.nn.init.constant_(self.fc_orient_delta.bias, 0)
        torch.nn.init.constant_(self.fc_refine_delta[2].weight, 0) 
        torch.nn.init.constant_(self.fc_refine_delta[2].bias, 0)

    # SỬA FORWARD: Nhận thêm x_baseline_normed
    def forward(self, x_points, x_centroid_norm, x_baseline_normed):
        x_shape = x_points.transpose(1, 2)
        x_shape = self.point_mlp1(x_shape)
        x_shape = self.point_mlp2(x_shape)
        shape_max = torch.max(x_shape, dim=2)[0]
        shape_avg = torch.mean(x_shape, dim=2)
        shape_features = torch.cat([shape_max, shape_avg], dim=1)

        # SỬA FUSED: Ghép cả 3
        fused_features = torch.cat([shape_features, x_centroid_norm, x_baseline_normed], dim=1)
        
        x = self.final_mlp(fused_features)
        
        # SỬA OUTPUT: Dự đoán DELTA
        delta_coords_norm = self.fc_coords_delta(x)
        delta_orient = self.fc_orient_delta(x)
        refine_delta = self.fc_refine_delta(x)
        
        delta_coords_norm = delta_coords_norm + 0.08 * refine_delta
        
        return delta_coords_norm, delta_orient # Trả về sai số

# ====================== METRIC CALCULATION FUNCTIONS ======================
def calculate_ei(preds_xyz, targets_xyz): return torch.sqrt(torch.sum((preds_xyz - targets_xyz)**2, dim=1))

def calculate_theta_oe(preds_r, targets_r, epsilon=1e-7):
    """Hàm metric (dùng torch.abs) đã cho AC 2.37"""
    preds_r_norm = torch.nn.functional.normalize(preds_r, p=2, dim=1); targets_r_norm = torch.nn.functional.normalize(targets_r, p=2, dim=1)
    dot_product = torch.sum(preds_r_norm * targets_r_norm, dim=1); 
    # Dùng torch.abs() vì baseline và target có thể ngược hướng
    cos_theta = torch.clamp(torch.abs(dot_product), -1.0 + epsilon, 1.0 - epsilon)
    return torch.acos(cos_theta)

def calculate_MCEi(ei, threshold=XYZ_THRESHOLD): return torch.clamp(ei / threshold, max=1.0)

def calculate_OEi(theta, theta_max=THETA_MAX_RAD): 
    """Hàm metric (dùng torch.abs) đã cho AC 2.37"""
    return torch.clamp(theta / theta_max, max=1.0)

# ====================== TRAINING (Sửa đổi) ======================
def train_model():
    global TARGET_XYZ_MEAN, TARGET_XYZ_STD
    print(f"Using device: {DEVICE}")

    # 0. Preprocess
    print("Preprocessing train data (if not cached)...")
    train_preprocessed_dir = os.path.join(PREPROCESS_DIR, "train")
    preprocess_all(TRAIN_DIR, train_preprocessed_dir, num_points=NUM_POINTS)
    print("Preprocessing test data (if not cached)...")
    test_preprocessed_dir = os.path.join(PREPROCESS_DIR, "test")
    preprocess_all(TEST_DIR, test_preprocessed_dir, num_points=NUM_POINTS)
    print("Preprocessing done.")
    
    # 1. Load data and calculate Mean/Std
    try:
        full_data_df = pd.read_csv(TRAIN_CSV);
        for col in ["x", "y", "z", "Rx", "Ry", "Rz"]: full_data_df[col] = pd.to_numeric(full_data_df[col], errors='coerce')
        full_data_df = full_data_df.dropna(subset=["x", "y", "z", "Rx", "Ry", "Rz"])
    except Exception as e: print(f"Error reading {TRAIN_CSV}: {e}"); return

    val_size = int(len(full_data_df) * VALIDATION_SPLIT); train_size = len(full_data_df) - val_size
    indices = np.arange(len(full_data_df)); np.random.seed(SEED); np.random.shuffle(indices)
    train_indices, val_indices = indices[:train_size], indices[train_size:]
    train_df_for_stats = full_data_df.iloc[train_indices]
    xyz_values = train_df_for_stats[["x", "y", "z"]].values
    TARGET_XYZ_MEAN = torch.tensor(np.mean(xyz_values, axis=0), dtype=torch.float32).to(DEVICE)
    TARGET_XYZ_STD = torch.tensor(np.std(xyz_values, axis=0), dtype=torch.float32).to(DEVICE)
    TARGET_XYZ_STD = torch.clamp(TARGET_XYZ_STD, min=1e-6) # Đảm bảo STD không phải là 0

    train_df = full_data_df.iloc[train_indices].reset_index(drop=True)
    val_df = full_data_df.iloc[val_indices].reset_index(drop=True)

    # 2. Create Datasets
    train_dataset = PointCloudDataset(
        data_df=train_df, is_train=True,
        target_xyz_mean=TARGET_XYZ_MEAN.cpu(), target_xyz_std=TARGET_XYZ_STD.cpu(),
        preprocessed_dir=train_preprocessed_dir, num_points=NUM_POINTS
    )
    val_dataset = PointCloudDataset(
        data_df=val_df, is_train=False,
        target_xyz_mean=TARGET_XYZ_MEAN.cpu(), target_xyz_std=TARGET_XYZ_STD.cpu(),
        preprocessed_dir=train_preprocessed_dir, num_points=NUM_POINTS
    )
    print(f"Total samples: {len(full_data_df)}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    num_workers = 2 if DEVICE == 'cuda' else 0
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn_train, num_workers=num_workers, pin_memory=(DEVICE == 'cuda'), drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn_train, num_workers=num_workers, pin_memory=(DEVICE == 'cuda'))

    # 3. Initialize Model, Loss, Optimizer, Scheduler, Scaler
    model = PointNetWithCentroid().to(DEVICE)
    criterion_xyz = nn.SmoothL1Loss()
    criterion_r = nn.L1Loss()
    criterion_centroid = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.2, patience=PATIENCE-2, verbose=True)
    use_amp = (DEVICE == 'cuda')
    scaler = GradScaler(DEVICE.split(':')[0], enabled=use_amp)

    best_ac_score = 0.0 # <-- CHỈ THEO DÕI AC SCORE
    epochs_no_improve = 0
    best_model_wts = None

    # 4. Training Loop
    for epoch in range(EPOCHS):
        t = epoch / max(1, EPOCHS - 1)
        XYZ_LOSS_WEIGHT = BASE_XYZ_WEIGHT - 0.12 * t
        ORIENT_LOSS_WEIGHT = BASE_ORIENT_WEIGHT + 0.12 * t
        
        model.train()
        total_train_loss = 0.0
        train_samples_processed = 0
        for batch in train_loader:
            if not all(t.numel() > 0 for t in batch): continue
            points, centroids_norm, baselines_raw, targets_xyz_norm, targets_r = batch
            points, centroids_norm = points.to(DEVICE), centroids_norm.to(DEVICE)
            baselines_raw = baselines_raw.to(DEVICE) 
            targets_xyz_norm, targets_r = targets_xyz_norm.to(DEVICE), targets_r.to(DEVICE)

            # Chuẩn hóa baseline (xyz) để đưa vào model
            baseline_xyz_raw = baselines_raw[:, :3]
            baseline_r_raw = baselines_raw[:, 3:]
            baseline_xyz_norm = (baseline_xyz_raw - TARGET_XYZ_MEAN) / TARGET_XYZ_STD
            
            # --- SỬA LỖI LOGIC NHỎ (TỪ V4) ---
            # Chuẩn hóa R ([-1, 1]) TRƯỚC KHI đưa vào model
            baseline_r_norm = torch.nn.functional.normalize(baseline_r_raw, p=2, dim=1)
            baseline_normed_input = torch.cat([baseline_xyz_norm, baseline_r_norm], dim=1)
            # ---------------------------------
            
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=DEVICE.split(':')[0], enabled=use_amp):
                # Model dự đoán DELTA
                delta_xyz_norm, delta_r = model(points, centroids_norm, baseline_normed_input) # delta_r giờ là delta cho vector (chưa chuẩn hóa)
                
                # Pred = Baseline + Delta
                preds_xyz_norm = baseline_xyz_norm + delta_xyz_norm
                preds_r = baseline_r_raw + delta_r # Áp dụng delta vào baseline thô
                
                # Tính loss trên dự đoán cuối cùng
                loss_xyz = criterion_xyz(preds_xyz_norm, targets_xyz_norm)
                loss_r = criterion_r(preds_r, targets_r) # So sánh với target thô
                
                # (Phần centroid loss giữ nguyên)
                preds_xyz_abs = preds_xyz_norm * TARGET_XYZ_STD + TARGET_XYZ_MEAN
                targets_xyz_abs = targets_xyz_norm * TARGET_XYZ_STD + TARGET_XYZ_MEAN
                centroid_loss = criterion_centroid(preds_xyz_abs, targets_xyz_abs)
                
                loss = (XYZ_LOSS_WEIGHT * loss_xyz) + (ORIENT_LOSS_WEIGHT * loss_r) + (CENTROID_LOSS_WEIGHT * centroid_loss)
            
            if torch.isnan(loss) or torch.isinf(loss): continue

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_train_loss += loss.item() * points.size(0)
            train_samples_processed += points.size(0)
        
        avg_train_loss = total_train_loss / train_samples_processed if train_samples_processed > 0 else 0

        # --- Validation Loop ---
        model.eval()
        total_val_loss, total_mce_i_sum, total_oe_i_sum, num_val_samples = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                if not all(t.numel() > 0 for t in batch): continue
                points, centroids_norm, baselines_raw, targets_xyz_norm, targets_r = batch
                points, centroids_norm = points.to(DEVICE), centroids_norm.to(DEVICE)
                baselines_raw = baselines_raw.to(DEVICE) 
                targets_xyz_norm, targets_r = targets_xyz_norm.to(DEVICE), targets_r.to(DEVICE)

                # Chuẩn hóa baseline (xyz)
                baseline_xyz_raw = baselines_raw[:, :3]
                baseline_r_raw = baselines_raw[:, 3:]
                baseline_xyz_norm = (baseline_xyz_raw - TARGET_XYZ_MEAN) / TARGET_XYZ_STD
                
                # --- SỬA LỖI LOGIC NHỎ (TỪ V4) ---
                baseline_r_norm = torch.nn.functional.normalize(baseline_r_raw, p=2, dim=1)
                baseline_normed_input = torch.cat([baseline_xyz_norm, baseline_r_norm], dim=1)
                # ---------------------------------

                with autocast(device_type=DEVICE.split(':')[0], enabled=use_amp):
                    delta_xyz_norm, delta_r = model(points, centroids_norm, baseline_normed_input)
                    
                    preds_xyz_norm = baseline_xyz_norm + delta_xyz_norm
                    preds_r = baseline_r_raw + delta_r # Áp dụng delta vào baseline thô

                    if torch.isnan(preds_xyz_norm).any() or torch.isnan(preds_r).any(): continue

                    loss_xyz = criterion_xyz(preds_xyz_norm, targets_xyz_norm)
                    loss_r = criterion_r(preds_r, targets_r)
                    
                    preds_xyz_abs = preds_xyz_norm * TARGET_XYZ_STD + TARGET_XYZ_MEAN
                    targets_xyz_abs = targets_xyz_norm * TARGET_XYZ_STD + TARGET_XYZ_MEAN
                    
                    centroid_loss = criterion_centroid(preds_xyz_abs, targets_xyz_abs)
                    loss = (XYZ_LOSS_WEIGHT * loss_xyz) + (ORIENT_LOSS_WEIGHT * loss_r) + (CENTROID_LOSS_WEIGHT * centroid_loss)

                    # Tính Metrics (Dùng hàm gốc, có abs)
                    ei_batch = calculate_ei(preds_xyz_abs, targets_xyz_abs)
                    theta_oe_batch = calculate_theta_oe(preds_r, targets_r)
                    mce_i_batch = calculate_MCEi(ei_batch)
                    oe_i_batch = calculate_OEi(theta_oe_batch)
                    
                    if torch.isnan(ei_batch).any() or torch.isnan(theta_oe_batch).any(): continue

                total_val_loss += loss.item() * points.size(0)
                total_mce_i_sum += torch.sum(mce_i_batch).item()
                total_oe_i_sum += torch.sum(oe_i_batch).item()
                num_val_samples += points.size(0)

        if num_val_samples == 0:
            print(f"Epoch {epoch+1}: CRITICAL ERROR - No valid validation samples processed!")
            avg_val_loss, avg_mce, avg_oe, ac_score = float('inf'), float('inf'), float('inf'), 0.0
        else:
            avg_val_loss = total_val_loss / num_val_samples
            avg_mce = total_mce_i_sum / num_val_samples
            avg_oe = total_oe_i_sum / num_val_samples
            ac_score = ((1 - avg_mce) * 0.7 + (1 - avg_oe) * 0.3)**4 if avg_mce != float('inf') and avg_oe != float('inf') else 0.0

        print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {avg_train_loss:.6f} - Val Loss: {avg_val_loss:.6f}")
        if avg_mce != float('inf') and avg_oe != float('inf'):
            print(f"           => Val MCE: {avg_mce:.4f}, Val OE: {avg_oe:.4f}, Val AC Score: {ac_score:.4f}")
        else:
             print(f"           => Metrics Calculation Error")
        
        scheduler.step(avg_val_loss)

        # --- EARLY STOPPING DỰA TRÊN AC SCORE (CAO HƠN LÀ TỐT HƠN) ---
        if ac_score > best_ac_score:
            best_ac_score = ac_score # <-- CẬP NHẬT AC SCORE TỐT NHẤT
            epochs_no_improve = 0
            best_model_wts = copy.deepcopy(model.state_dict())
            print(f"  -> Validation AC Score improved! Saving weights.")
        else:
            epochs_no_improve += 1
            print(f"  -> Validation AC Score did not improve. Patience: {epochs_no_improve}/{PATIENCE}")
        
        if epochs_no_improve >= PATIENCE:
            print(f"Early Stopping triggered at epoch {epoch+1} (AC Score did not improve).")
            break

    # 5. Save best model
    if best_model_wts is not None:
        save_data = {
            'model_state': best_model_wts,
            'target_mean': TARGET_XYZ_MEAN.cpu().numpy(),
            'target_std': TARGET_XYZ_STD.cpu().numpy()
        }
        torch.save(save_data, MODEL_SAVE_PATH)
        # Sửa lại câu print
        print(f"\nTraining finished. Best model (AC Score) saved to: {MODEL_SAVE_PATH}")
        print(f"(Best Val AC Score: {best_ac_score:.4f})")
    else:
        print("\nTraining finished. No model was saved.")

# ====================== INFERENCE (Sửa đổi) ======================
def inference():
    start_time = time.time()
    
    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"Error: Model file not found at '{MODEL_SAVE_PATH}'."); return
    
    try:
        ckpt = torch.load(MODEL_SAVE_PATH, map_location=DEVICE, weights_only=False)
        target_mean_np = ckpt.get("target_mean")
        target_std_np = ckpt.get("target_std")
        
        global TARGET_XYZ_MEAN, TARGET_XYZ_STD
        TARGET_XYZ_MEAN = torch.tensor(target_mean_np, dtype=torch.float32).to(DEVICE)
        TARGET_XYZ_STD = torch.tensor(target_std_np, dtype=torch.float32).to(DEVICE)
        TARGET_XYZ_STD = torch.clamp(TARGET_XYZ_STD, min=1e-6)
        
        model = PointNetWithCentroid().to(DEVICE)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

    except Exception as e:
        print(f"Error loading checkpoint or Mean/Std: {e}"); return

    print("\nStarting Inference...")
    
    test_preprocessed_dir = os.path.join(PREPROCESS_DIR, "test")

    # (Lấy danh sách file test từ thư mục depth)
    test_files_depth = sorted([f for f in os.listdir(TEST_DEPTH_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    test_df = pd.DataFrame({
        'ply_filename': [f.replace('.png', '.ply').replace('.jpg', '.ply').replace('.jpeg', '.ply') for f in test_files_depth]
    })
    
    testset = PointCloudDataset(
        data_df=test_df, is_test=True,
        target_xyz_mean=TARGET_XYZ_MEAN.cpu(), target_xyz_std=TARGET_XYZ_STD.cpu(),
        preprocessed_dir=test_preprocessed_dir, num_points=NUM_POINTS
    )
    test_batch_size = BATCH_SIZE
    num_workers_inf = 2 if DEVICE == 'cuda' else 0
    testloader = DataLoader(testset, batch_size=test_batch_size, shuffle=False,
                            collate_fn=collate_fn_test, num_workers=num_workers_inf,
                            pin_memory=(DEVICE == 'cuda'))

    results = []
    inference_times = []
    with torch.no_grad():
        for points, centroids_norm, baselines_raw, fnames in tqdm(testloader, desc="Inference"):
            if not fnames: continue
            batch_start_time = time.time()
            points, centroids_norm = points.to(DEVICE), centroids_norm.to(DEVICE)
            baselines_raw = baselines_raw.to(DEVICE) 

            # Chuẩn hóa baseline (xyz)
            baseline_xyz_raw = baselines_raw[:, :3]
            baseline_r_raw = baselines_raw[:, 3:]
            baseline_xyz_norm = (baseline_xyz_raw - TARGET_XYZ_MEAN) / TARGET_XYZ_STD
            
            # --- SỬA LỖI LOGIC NHỎ (TỪ V4) ---
            baseline_r_norm = torch.nn.functional.normalize(baseline_r_raw, p=2, dim=1)
            baseline_normed_input = torch.cat([baseline_xyz_norm, baseline_r_norm], dim=1)
            # ---------------------------------
            
            use_amp_inf = (DEVICE == 'cuda')
            with autocast(device_type=DEVICE.split(':')[0], enabled=use_amp_inf):
                delta_xyz_norm, delta_r = model(points, centroids_norm, baseline_normed_input)
            
            preds_xyz_norm = baseline_xyz_norm + delta_xyz_norm
            preds_r = baseline_r_raw + delta_r
            
            preds_xyz = preds_xyz_norm * TARGET_XYZ_STD + TARGET_XYZ_MEAN
            
            pred_combined = torch.cat((preds_xyz, preds_r), dim=1).cpu().numpy()
            batch_end_time = time.time()
            inference_times.append(batch_end_time - batch_start_time)
            
            for i in range(len(fnames)):
                image_filename = fnames[i] 
                results.append([image_filename, *pred_combined[i]])

    if not results:
        print("No results generated during inference.")
        return

    df = pd.DataFrame(results, columns=["image_filename", "x", "y", "z", "Rx", "Ry", "Rz"])
    df.to_csv("Submission_3D.csv", index=False, float_format="%.6f", encoding="utf-8")
    print("Inference complete. Submission_3D.csv saved.")

    total_inference_time = sum(inference_times)
    processed_count = len(results)
    if processed_count > 0:
         avg_ps_per_sample = total_inference_time / processed_count
         print(f"Total Inference Time: {total_inference_time:.2f} seconds for {processed_count} samples")
         print(f"Average Processing Speed (PS): {avg_ps_per_sample:.4f} seconds/image")
    else:
         print("Could not calculate Processing Speed.")

# ====================== MAIN ======================
if __name__ == "__main__":
    train_model()
    inference()