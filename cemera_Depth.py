from pyorbbecsdk import *
import cv2
import numpy as np

# --- 1. 初始化并连接设备 ---
context = Context()
device_list = context.query_devices()
count = device_list.get_count()

if count == 0:
    print("❌ 没有找到相机，请检查连接")
    exit()

device = device_list.get_device_by_index(0)
print("✅ 成功连接到相机")

# --- 2. 配置并启动 Pipeline（同时启用彩色流和深度流）---
pipeline = Pipeline(device)
config = Config()

# 配置彩色流（MJPG）
color_sensor = device.get_sensor(OBSensorType.COLOR_SENSOR)
color_profile = color_sensor.get_stream_profile_list().get_default_video_stream_profile()
config.enable_stream(color_profile)

# 配置深度流（原始深度数据）
depth_sensor = device.get_sensor(OBSensorType.DEPTH_SENSOR)
depth_profile = depth_sensor.get_stream_profile_list().get_default_video_stream_profile()
config.enable_stream(depth_profile)

pipeline.start(config)

print("开始显示彩色画面和深度热力图，按 ESC 键退出...")

# --- 3. 主循环 ---
while True:
    frames = pipeline.wait_for_frames(100)
    if frames is None:
        continue

    # 显示彩色图
    color_frame = frames.get_color_frame()
    if color_frame is not None:
        color_data = np.asarray(color_frame.get_data())
        color_image = cv2.imdecode(color_data, cv2.IMREAD_COLOR)
        if color_image is not None:
            cv2.imshow('Color Stream', color_image)

    # 显示深度图（热力图效果）
    depth_frame = frames.get_depth_frame()
    if depth_frame is not None:
        height = depth_frame.get_height()
        width = depth_frame.get_width()
        # 修正：使用 frombuffer + uint16
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((height, width))

        # 归一化显示（可选：限制显示范围，比如只显示0~3000mm）
        depth_vis = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = np.uint8(depth_vis)
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        cv2.imshow('Depth Heatmap', depth_color)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

# --- 4. 释放资源 ---
pipeline.stop()
cv2.destroyAllWindows()
print("程序已退出")