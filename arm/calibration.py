"""
手眼标定模块 (Hand-Eye Calibration)

用途:
  固定俯拍相机 (Orbbec Femto Bolt) 的像素坐标 + 深度 → 机械臂基座坐标

原理:
  pixel(u, v) + depth(d) → 相机坐标 → 机械臂基座坐标
  
  需要标定的参数:
    1. 相机内参 (fx, fy, cx, cy) - 从 Orbbec SDK 或 OpenCV 标定获得
    2. 相机外参 (R, t) - 相机在机械臂基座坐标系下的位姿

标定方法:
  使用棋盘格，移动机械臂到多个位置，记录:
    - 棋盘格角点的像素坐标 (u, v)
    - 对应点的机械臂基座坐标 (X, Y, Z)
  然后用 PnP 求解相机外参

用法:
    python arm/calibration.py          # 交互式标定
    python arm/calibration.py --check  # 检查标定结果
"""
import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ==================== 标定配置 ====================

CALIBRATION_CONFIG_FILE = os.path.join(os.path.dirname(__file__), '..', 'calibration_config.json')


@dataclass
class CalibrationConfig:
    """标定结果配置"""
    # 相机内参
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    # 畸变参数 [k1, k2, p1, p2, k3]
    dist_coeffs: List[float] = field(default_factory=lambda: [0.0] * 5)
    # 相机外参: 旋转向量 (3,) + 平移向量 (3,)
    rvec: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tvec: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # 相机距桌面高度 (米)
    camera_height: float = 0.0
    # 标定有效性
    is_valid: bool = False

    def save(self, path: str = None):
        """保存标定结果到JSON"""
        path = path or CALIBRATION_CONFIG_FILE
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, indent=2)
        print(f"✅ 标定结果已保存: {path}")

    @classmethod
    def load(cls, path: str = None):
        """从JSON加载标定结果"""
        path = path or CALIBRATION_CONFIG_FILE
        if not os.path.exists(path):
            print(f"❌ 标定文件不存在: {path}")
            return cls()
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return cls(**data)
        except Exception as e:
            print(f"❌ 加载标定文件失败: {e}")
            return cls()


class HandEyeCalibrator:
    """
    手眼标定器

    使用方法:
        1. 打印一张棋盘格 (如 9x6, 格子大小 20mm)
        2. 固定相机俯拍工作台
        3. 运行 calibrate() 交互式标定
        4. 结果保存到 calibration_config.json
    """

    def __init__(self, chessboard_size: Tuple[int, int] = (9, 6),
                 square_size_mm: float = 20.0):
        """
        Args:
            chessboard_size: 棋盘格内角点数 (宽, 高)
            square_size_mm: 每个格子的尺寸 (毫米)
        """
        self.chessboard_size = chessboard_size
        self.square_size_m = square_size_mm / 1000.0  # 转米

        # 标定点对: [(u, v, depth), (X, Y, Z)]
        self.pixel_points: List[Tuple[float, float]] = []
        self.robot_points: List[Tuple[float, float, float]] = []

    def add_calibration_point(self, u: float, v: float,
                              robot_x: float, robot_y: float, robot_z: float = 0.0):
        """添加一组标定点: 像素(u,v) → 机械臂基座(X,Y,Z)"""
        self.pixel_points.append((u, v))
        self.robot_points.append((robot_x, robot_y, robot_z))
        print(f"📌 标定点 {len(self.pixel_points)}: "
              f"像素({u:.1f}, {v:.1f}) → 机械臂({robot_x:.3f}, {robot_y:.3f}, {robot_z:.3f})")

    def clear(self):
        """清除所有标定点"""
        self.pixel_points.clear()
        self.robot_points.clear()
        print("🧹 标定点已清除")

    def calibrate_from_chessboard(self, rgb_image: np.ndarray,
                                   robot_xyz: Tuple[float, float, float],
                                   depth_image: Optional[np.ndarray] = None,
                                   visualize: bool = True) -> bool:
        """
        从单张棋盘格图像自动检测角点并添加标定点
        
        Args:
            rgb_image: RGB图像 (BGR格式)
            robot_xyz: 棋盘格左上角(或中心)在机械臂基座下的坐标
            depth_image: 可选深度图,用于获取Z值
            visualize: 是否显示角点检测结果
        """
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)

        if not ret:
            print("❌ 未检测到棋盘格，请检查图像")
            return False

        # 亚像素精化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        if visualize:
            vis = cv2.drawChessboardCorners(rgb_image.copy(), self.chessboard_size,
                                            corners, ret)
            cv2.imshow('Chessboard Detection', vis)
            cv2.waitKey(500)

        # 生成棋盘格角点的世界坐标 (以棋盘格左上角为原点)
        obj_points = np.zeros((self.chessboard_size[0] * self.chessboard_size[1], 3),
                              np.float32)
        obj_points[:, :2] = np.mgrid[0:self.chessboard_size[0],
                           0:self.chessboard_size[1]].T.reshape(-1, 2)
        obj_points *= self.square_size_m

        # 转换: 棋盘格坐标 → 机械臂基座坐标
        # 假设棋盘格放在工作台上, 已知棋盘格左上角(或中心)的机械臂坐标
        # 这里简化处理: 将棋盘格坐标原点平移到 robot_xyz
        base_x, base_y, base_z = robot_xyz
        for i, (ox, oy, oz) in enumerate(obj_points):
            robot_x = base_x + ox
            robot_y = base_y + oy
            robot_z = base_z  # 假设棋盘格在Z=0平面

            u, v = corners[i][0]
            self.add_calibration_point(u, v, robot_x, robot_y, robot_z)

        print(f"✅ 成功添加 {len(corners)} 个标定点")
        return True

    def solve_pnp(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        使用 PnP 求解相机外参

        需要:
            - 标定点数量 >= 4
            - 相机内参已设置

        返回:
            rvec: 旋转向量 (3,)
            tvec: 平移向量 (3,) —— 相机在机械臂基座下的位置
        """
        if len(self.pixel_points) < 4:
            print("❌ 标定点不足 (最少4个)")
            return None, None

        config = CalibrationConfig.load()
        if not config.is_valid:
            print("❌ 相机内参未标定")
            print("请先运行 'cv2.calibrateCamera()' 或从 SDK 获取相机内参")

            # 使用常见 Orbbec Femto Bolt 默认内参
            print("正在使用默认相机内参 (640x480, 仅供参考)")
            config.fx = 600.0
            config.fy = 600.0
            config.cx = 320.0
            config.cy = 240.0

        # 准备数据
        object_points = np.array(self.robot_points, dtype=np.float32)
        image_points = np.array(self.pixel_points, dtype=np.float32)

        camera_matrix = np.array([
            [config.fx, 0, config.cx],
            [0, config.fy, config.cy],
            [0, 0, 1]
        ], dtype=np.float32)

        dist_coeffs = np.array(config.dist_coeffs[:5], dtype=np.float32)

        # 求解 PnP
        success, rvec, tvec = cv2.solvePnP(
            object_points, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            print("❌ PnP 求解失败")
            return None, None

        # 保存结果
        config.rvec = rvec.flatten().tolist()
        config.tvec = tvec.flatten().tolist()
        config.is_valid = True
        config.save()

        print(f"✅ PnP 求解成功")
        print(f"   旋转向量: {rvec.flatten()}")
        print(f"   平移向量: {tvec.flatten()} (相机在机械臂基座下的位置)")
        return rvec, tvec


# ==================== 坐标转换工具 ====================

class CoordinateTransformer:
    """
    坐标转换器: 像素(u,v) + 深度(d) → 机械臂基座坐标(X,Y,Z)

    使用标定结果 (calibration_config.json) 进行转换
    """

    def __init__(self, config: Optional[CalibrationConfig] = None):
        self.config = config or CalibrationConfig.load()
        if not self.config.is_valid:
            print("⚠️ 标定结果无效，请先运行标定脚本")
            print("   python arm/calibration.py")

    def pixel_to_robot(self, u: float, v: float, depth_m: float) -> Tuple[float, float, float]:
        """
        像素坐标 + 深度 → 机械臂基座坐标

        Args:
            u, v: 像素坐标
            depth_m: 该像素的深度值 (米)

        Returns:
            (X, Y, Z): 机械臂基座坐标系下的坐标 (米)
        """
        if not self.config.is_valid:
            print("⚠️ 标定无效，返回原始像素坐标")
            return u, v, depth_m

        # 1. 像素坐标 → 相机坐标
        fx, fy = self.config.fx, self.config.fy
        cx, cy = self.config.cx, self.config.cy

        x_cam = (u - cx) * depth_m / fx
        y_cam = (v - cy) * depth_m / fy
        z_cam = depth_m

        # 2. 相机坐标 → 机械臂基座坐标 (使用外参 R, t)
        rvec = np.array(self.config.rvec, dtype=np.float32)
        tvec = np.array(self.config.tvec, dtype=np.float32)
        camera_point = np.array([[x_cam, y_cam, z_cam]], dtype=np.float32)

        R, _ = cv2.Rodrigues(rvec)
        robot_point = (R @ camera_point.T + tvec.reshape(3, 1)).flatten()

        return robot_point[0], robot_point[1], robot_point[2]

    def compute_hover_xyz(self, u: float, v: float, depth_m: float,
                          hover_height_m: float = 0.015) -> Tuple[float, float, float]:
        """
        计算机械臂末端悬停位置

        Args:
            u, v: 目标像素坐标
            depth_m: 该像素的深度值 (米)
            hover_height_m: 悬停在物体上方的高度 (米, 默认1.5cm)

        Returns:
            (X, Y, Z): 悬停位置的机械臂基座坐标
        """
        X, Y, Z = self.pixel_to_robot(u, v, depth_m)
        return X, Y, Z + hover_height_m


# ==================== 主程序 (交互式标定) ====================

def interactive_calibration():
    """
    交互式手眼标定向导

    步骤:
        1. 连接 Orbbec 相机
        2. 放置棋盘格在工作台上
        3. 移动机械臂到棋盘格角点
        4. 记录像素坐标和机械臂坐标
        5. 求解 PnP
        6. 保存标定结果
    """
    print("=" * 50)
    print("        手眼标定向导 (Hand-Eye Calibration)")
    print("=" * 50)
    print()
    print("准备工作:")
    print("  1. 打印一张棋盘格 (默认 9x6, 格子 20mm)")
    print("  2. 固定 Orbbec 相机俯拍工作台")
    print("  3. 连接机械臂并上电")
    print()

    calibrator = HandEyeCalibrator()
    input("准备好后按 Enter 继续...")

    # 尝试打开相机
    print("\n正在连接相机...")
    try:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        # 尝试导入真实的 FemtoBoltCamera
        try:
            from camera import FemtoBoltCamera
            cam = FemtoBoltCamera()
            cam.start()
            print("✅ 相机已启动")
            has_camera = True
        except:
            print("⚠️ 无法连接 Orbbec 相机，将使用模拟模式")
            has_camera = False
    except:
        has_camera = False

    # 连接机械臂
    print("\n正在连接机械臂...")
    try:
        from controller import ArmController
        arm = ArmController()
        if arm.connected:
            print("✅ 机械臂已连接")
            has_arm = True
        else:
            has_arm = False
    except:
        has_arm = False

    # 标定循环
    print("\n" + "=" * 50)
    print("标定步骤:")
    print("  1. 移动机械臂末端到棋盘格的一个角点")
    print("  2. 在相机图像上点击该角点对应的像素位置")
    print("  3. 输入该点在机械臂基座下的坐标 X, Y")
    print("  4. 重复至少4个点 (建议6-8个点)")
    print("  5. 输入 'done' 完成标定")
    print("=" * 50)

    while True:
        cmd = input("\n输入命令 [add/done/clear/quit]: ").strip().lower()

        if cmd == 'quit':
            print("退出标定")
            break
        elif cmd == 'clear':
            calibrator.clear()
            continue
        elif cmd == 'done':
            if len(calibrator.pixel_points) >= 4:
                print(f"\n共收集 {len(calibrator.pixel_points)} 个标定点")
                rvec, tvec = calibrator.solve_pnp()
                if rvec is not None:
                    print("\n✅ 标定完成！")
                    print(f"旋转向量: {rvec.flatten()}")
                    print(f"平移向量: {tvec.flatten()}")
            else:
                print(f"❌ 标定点不足 (当前 {len(calibrator.pixel_points)} 个, 需要至少4个)")
            continue
        elif cmd == 'add':
            try:
                u = float(input("  像素坐标 u: "))
                v = float(input("  像素坐标 v: "))
                robot_x = float(input("  机械臂坐标 X (米): "))
                robot_y = float(input("  机械臂坐标 Y (米): "))
                robot_z = float(input("  机械臂坐标 Z (米, 默认0): ") or "0")
                calibrator.add_calibration_point(u, v, robot_x, robot_y, robot_z)
            except ValueError:
                print("❌ 输入无效，请重新输入")
        else:
            print("未知命令")

    # 清理
    if has_camera:
        cam.stop()
    if has_arm:
        arm.close()

    print("\n标定结束")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--check':
        # 检查标定结果
        config = CalibrationConfig.load()
        if config.is_valid:
            print("✅ 标定结果:")
            print(f"  相机内参: fx={config.fx:.2f}, fy={config.fy:.2f}")
            print(f"            cx={config.cx:.2f}, cy={config.cy:.2f}")
            print(f"  相机位置: X={config.tvec[0]:.3f}, Y={config.tvec[1]:.3f}, Z={config.tvec[2]:.3f}")
            print(f"  相机高度: {config.camera_height:.3f} 米")
        else:
            print("❌ 标定无效，请运行 `python arm/calibration.py`")
    else:
        interactive_calibration()
