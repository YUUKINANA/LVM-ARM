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

# --- 2. 配置并启动 Pipeline ---
pipeline = Pipeline(device)

config = Config()
color_profile = device.get_sensor(OBSensorType.COLOR_SENSOR).get_stream_profile_list().get_default_video_stream_profile()
config.enable_stream(color_profile)

pipeline.start(config)

print("开始显示彩色画面，按 ESC 键退出...")

# --- 3. 主循环 ---
while True:
    frames = pipeline.wait_for_frames(100)
    if frames is None:
        continue

    color_frame = frames.get_color_frame()
    if color_frame is not None:
        # 获取 MJPG 压缩数据
        color_data = np.asarray(color_frame.get_data())
        # 用 OpenCV 解码
        color_image = cv2.imdecode(color_data, cv2.IMREAD_COLOR)
        if color_image is not None:
            cv2.imshow('Femto Bolt Color Stream', color_image)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

# --- 4. 释放资源 ---
pipeline.stop()
cv2.destroyAllWindows()
print("程序已退出")