"""
手眼标定 (眼在手) - Hand-Eye Calibration (Eye-in-Hand)

原理:
  从多组 { 机械臂末端位姿, 相机看到棋盘格的姿态 } → 求解 { 相机到末端的固定变换 }

使用 cv2.calibrateHandEye() 实现 Tsai 方法

流程:
  1. 移臂到某个位姿, 拍摄棋盘格照片, 记录末端位姿
  2. 重复至少 3 次 (建议 6-8 次), 角度/位置要有变化
  3. 求解 cam2gripper 变换矩阵
"""
import json
import os
from typing import List, Optional, Tuple
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np


CALIB_FILE = os.path.join(os.path.dirname(__file__), '..', 'calibration_config.json')


@dataclass
class CalibrationResult:
    """手眼标定结果 (Orbbec Femto Bolt 1920x1080)"""
    cam2gripper_matrix: List[List[float]] = field(default_factory=lambda: [[0]*4 for _ in range(4)])
    fx: float = 1125.3
    fy: float = 1125.0
    cx: float = 964.0
    cy: float = 579.7
    dist_coeffs: List[float] = field(default_factory=lambda: [0.0]*5)
    is_valid: bool = False
    camera_width: int = 1920
    camera_height: int = 1080

    def save(self, path: str = None):
        path = path or CALIB_FILE
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, indent=2)
        print(f"标定结果已保存: {path}")

    @classmethod
    def load(cls, path: str = None):
        path = path or CALIB_FILE
        if not os.path.exists(path):
            return cls()
        with open(path, 'r', encoding='utf-8') as f:
            return cls(**json.load(f))


class HandEyeCalibrator:
    """
    眼在手标定器

    Args:
        chessboard_size: 棋盘格内角点数 (宽, 高) 如 (11, 8)
        square_size_mm: 格子大小 (毫米)
        camera_matrix: 相机内参矩阵 3x3 (或 None 使用默认)
        dist_coeffs: 畸变系数 5x1 (或 None 使用零)
    """

    def __init__(self,
                 chessboard_size: Tuple[int, int] = (11, 8),
                 square_size_mm: float = 20.0,
                 camera_matrix: Optional[np.ndarray] = None,
                 dist_coeffs: Optional[np.ndarray] = None):

        self.chessboard_size = chessboard_size
        self.square_size_m = square_size_mm / 1000.0

        # 相机内参 (Orbbec Femto Bolt 1920x1080 默认值, 可通过 set_intrinsics 更新)
        if camera_matrix is not None:
            self.K = camera_matrix
        else:
            self.K = np.array([
                [1125.3, 0, 964.0],
                [0, 1125.0, 579.7],
                [0, 0, 1]
            ], dtype=np.float64)

        self.dist = dist_coeffs if dist_coeffs is not None else np.zeros(5)
        # 存储样本数据
        self.samples: List[dict] = []  # [{gripper2base_4x4, rvec, tvec}]

    def set_intrinsics(self, fx, fy, cx, cy):
        """更新相机内参"""
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    def add_sample(self, gripper2base: np.ndarray, rgb_frame: np.ndarray) -> Optional[dict]:
        """
        添加一组标定样本

        Args:
            gripper2base: 机械臂末端到基座的变换矩阵 4x4
            rgb_frame: 对应位姿下的相机画面 (BGR)

        Returns:
            样本信息 dict 或 None (检测失败)
        """
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
        if not ret:
            return None

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # 棋盘格角点的三维坐标 (棋盘格坐标系)
        obj_pts = np.zeros((self.chessboard_size[0] * self.chessboard_size[1], 3), np.float64)
        obj_pts[:, :2] = np.mgrid[0:self.chessboard_size[0],
                                   0:self.chessboard_size[1]].T.reshape(-1, 2)
        obj_pts *= self.square_size_m

        # PnP: 计算 target2cam (棋盘格→相机)
        success, rvec, tvec = cv2.solvePnP(obj_pts, corners, self.K, self.dist)
        if not success:
            return None

        # 构建 target2cam 4x4 矩阵
        R, _ = cv2.Rodrigues(rvec)
        target2cam = np.eye(4)
        target2cam[:3, :3] = R
        target2cam[:3, 3] = tvec.flatten()

        sample = {
            'gripper2base': gripper2base.copy(),
            'target2cam': target2cam,
            'rvec': rvec.flatten().tolist(),
            'tvec': tvec.flatten().tolist(),
            'image_size': rgb_frame.shape[:2],
        }

        self.samples.append(sample)
        return sample

    def clear(self):
        self.samples.clear()

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    def solve(self) -> Optional[np.ndarray]:
        """
        求解手眼标定: cam2gripper

        Returns:
            4x4 变换矩阵: camera → end_effector
            或 None (样本不足)
        """
        if len(self.samples) < 3:
            print(f"样本不足: {len(self.samples)}/3")
            return None

        R_gripper2base = [s['gripper2base'][:3, :3] for s in self.samples]
        t_gripper2base = [s['gripper2base'][:3, 3].reshape(3, 1) for s in self.samples]
        R_target2cam = [s['target2cam'][:3, :3] for s in self.samples]
        t_target2cam = [s['target2cam'][:3, 3].reshape(3, 1) for s in self.samples]

        # cv2.calibrateHandEye(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam, method)
        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_gripper2base, t_gripper2base,
            R_target2cam, t_target2cam,
            method=cv2.CALIB_HAND_EYE_TSAI
        )

        cam2gripper = np.eye(4)
        cam2gripper[:3, :3] = R_cam2gripper
        cam2gripper[:3, 3] = t_cam2gripper.flatten()

        # 保存结果
        result = CalibrationResult(
            cam2gripper_matrix=cam2gripper.tolist(),
            fx=float(self.K[0, 0]),
            fy=float(self.K[1, 1]),
            cx=float(self.K[0, 2]),
            cy=float(self.K[1, 2]),
            is_valid=True
        )
        result.save()

        print(f"标定成功! 使用 {len(self.samples)} 组样本")
        print(f"cam2gripper:\n{cam2gripper}")
        return cam2gripper

    def compute_pick_xyz(self, u: float, v: float, depth_m: float,
                         arm_pose_4x4: np.ndarray) -> Tuple[float, float, float]:
        """
        像素坐标 + 深度 → 机械臂基座坐标 (使用标定结果)

        Args:
            u, v: 像素坐标
            depth_m: 深度值 (米)
            arm_pose_4x4: 当前机械臂末端位姿 4x4

        Returns:
            (X, Y, Z): 机械臂基座坐标系下的坐标 (米)
        """
        result = CalibrationResult.load()
        if not result.is_valid:
            return u, v, depth_m

        K = np.array([[result.fx, 0, result.cx],
                       [0, result.fy, result.cy],
                       [0, 0, 1]], dtype=np.float64)
        cam2gripper = np.array(result.cam2gripper_matrix, dtype=np.float64)

        # 像素 → 相机坐标
        x_cam = (u - result.cx) * depth_m / result.fx
        y_cam = (v - result.cy) * depth_m / result.fy
        z_cam = depth_m

        pt_cam = np.array([x_cam, y_cam, z_cam, 1.0])
        # 相机 → 末端 → 基座
        pt_base = arm_pose_4x4 @ cam2gripper @ pt_cam
        return float(pt_base[0]), float(pt_base[1]), float(pt_base[2])
