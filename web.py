#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM+机械臂 Web 控制平台
FastAPI 后端，提供相机管理、VLM对话、机械臂控制、手眼标定等功能。
"""

import asyncio
import base64
import io
import json
import os
import re
import threading
import time
from typing import List, Dict, Any, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel
import dashscope
from dashscope import MultiModalConversation
from PIL import Image, ImageDraw, ImageFont
from opencv_detector import detect_chips_hsv, detect_chips_contour

# ==================== 相机导入 ====================
USE_MOCK_CAMERA = False
RealFemtoBoltCamera = None

try:
    from camera import FemtoBoltCamera as RealFemtoBoltCamera
    print("[OK] 从 camera.py 导入真实 FemtoBoltCamera 成功")
except ImportError:
    try:
        from main import FemtoBoltCamera as RealFemtoBoltCamera
        print("[OK] 从 main.py 导入真实 FemtoBoltCamera 成功")
    except ImportError:
        print("[WARN] 无法导入真实 FemtoBoltCamera，将使用模拟模式")
        USE_MOCK_CAMERA = True

# ==================== 机械臂导入 ====================
RobotArm = None
try:
    from rm import RobotArm
    print("[OK] RobotArm 导入成功")
except ImportError:
    print("[WARN] RobotArm 导入失败")

ArmController = None
try:
    from arm import ArmController
    print("[OK] 从 arm/controller.py 导入 ArmController 成功")
except ImportError:
    print("[ERR] 无法导入 ArmController")
    ArmController = None

# ==================== 检查 API Key ====================
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not DASHSCOPE_API_KEY:
    print("错误: 请设置环境变量 DASHSCOPE_API_KEY")
    print("例如: set DASHSCOPE_API_KEY=sk-your-key-here (Windows)")
    exit(1)

dashscope.api_key = DASHSCOPE_API_KEY

# ==================== 手眼标定 ====================
from arm.handeye_calibrator import HandEyeCalibrator
calibrator = HandEyeCalibrator(chessboard_size=(11, 8), square_size_mm=20.0)
_last_corners = None

# ==================== 全局变量 ====================
app = FastAPI(title="VLM+机械臂控制平台", version="1.0.0")
camera: Optional[Any] = None
arm: Optional[Any] = None
arm_ctl: Optional[Any] = None
frame_lock = threading.Lock()
latest_frame: Optional[np.ndarray] = None
conversation_history: List[Dict[str, Any]] = []

# 初始固定照片
captured_frame: Optional[np.ndarray] = None
captured_arm_pose_4x4: Optional[np.ndarray] = None

# 上一个机械臂位置
previous_arm_xyz: Optional[list] = None

# 上次 VLM 检测到的物体列表（用于"第N个"映射）
last_detected_objects: list = []

# 相机源配置
camera_source = "local_image"
camera_local_image_path = "D:\\VLM\\img_test\\test.jpg"

# 预设位置管理
presets_file = "arm_presets.json"
presets: Dict[str, List[float]] = {}

# ==================== 数据模型 ====================
class ChatMessage(BaseModel):
    message: str

class ArmMoveRequest(BaseModel):
    angles: List[float]
    speed: int = 20
    blend: int = 0
    block: int = 1

class ArmPowerRequest(BaseModel):
    state: int

class ArmGripperRequest(BaseModel):
    action: str
    speed: int = 300
    force: int = 200
    block: bool = True
    timeout: int = 5

# ==================== 预设位置管理 ====================
def load_presets():
    global presets
    try:
        if os.path.exists(presets_file):
            with open(presets_file, 'r', encoding='utf-8') as f:
                presets = json.load(f)
            print(f"[OK] 已加载 {len(presets)} 个预设位置")
        else:
            presets = {}
            print("[OK] 无预设位置文件，使用空列表")
    except Exception as e:
        print(f"[ERR] 加载预设位置失败: {e}")
        presets = {}

def save_presets():
    try:
        with open(presets_file, 'w', encoding='utf-8') as f:
            json.dump(presets, f, indent=2, ensure_ascii=False)
        print(f"[OK] 已保存 {len(presets)} 个预设位置")
        return True
    except Exception as e:
        print(f"[ERR] 保存预设位置失败: {e}")
        return False

# ==================== 相机管理器 ====================
class CameraManager:
    def __init__(self, initial_source='local_image', local_image_path=None):
        self.running = False
        self.active_source = initial_source
        self.local_image_path = local_image_path or "D:\\VLM\\img_test\\test.jpg"
        self.local_image = None
        self.local_image_resolution = (0, 0)
        self.webcam_cap = None
        self.webcam_index = 0
        self.arm_camera = None
        self.arm_camera_enabled = False
        self._ensure_default_image_exists()

    def _ensure_default_image_exists(self):
        if os.path.exists(self.local_image_path):
            return
        os.makedirs(os.path.dirname(self.local_image_path), exist_ok=True)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:, :, 0] = 100
        img[:, :, 2] = 150
        cv2.putText(img, "VLM+机械臂测试图片", (50, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.imwrite(self.local_image_path, img)

    def start(self):
        success = False
        if self.active_source == 'local_image':
            success = self._load_local_image()
        elif self.active_source == 'webcam':
            success = self._start_webcam()
        elif self.active_source == 'arm_camera':
            success = self._start_arm_camera()
        if success:
            self.running = True
        return success

    def _load_local_image(self):
        try:
            img = cv2.imread(self.local_image_path)
            if img is not None:
                self.local_image = img
                self.local_image_resolution = (img.shape[1], img.shape[0])
                return True
        except Exception as e:
            print(f"[ERR] 加载本地图片失败: {e}")
        return False

    def _start_webcam(self):
        try:
            if self.webcam_cap:
                self.webcam_cap.release()
            self.webcam_cap = cv2.VideoCapture(self.webcam_index)
            time.sleep(0.1)
            if self.webcam_cap and self.webcam_cap.isOpened():
                ret, frame = self.webcam_cap.read()
                if ret:
                    return True
                self.webcam_cap.release()
        except Exception as e:
            print(f"[ERR] 启动笔记本相机失败: {e}")
        return False

    def _start_arm_camera(self):
        global RealFemtoBoltCamera, USE_MOCK_CAMERA
        if RealFemtoBoltCamera is not None and not USE_MOCK_CAMERA:
            try:
                self.arm_camera = RealFemtoBoltCamera()
                if hasattr(self.arm_camera, 'start'):
                    if self.arm_camera.start():
                        self.arm_camera_enabled = True
                        return True
                else:
                    self.arm_camera_enabled = True
                    return True
            except Exception as e:
                print(f"[ERR] 真实机械臂相机启动异常: {e}")
                self.arm_camera = None
        print("真实机械臂相机不可用,回退到笔记本相机...")
        self.active_source = 'webcam'
        return self._start_webcam()

    def switch_source(self, new_source, new_local_image_path=None):
        if new_source == self.active_source:
            if new_source == 'local_image' and new_local_image_path:
                self.local_image_path = new_local_image_path
                if self.running:
                    return self._load_local_image()
            return True
        old_source = self.active_source
        self.active_source = new_source
        if new_local_image_path:
            self.local_image_path = new_local_image_path
        if self.webcam_cap:
            self.webcam_cap.release()
            self.webcam_cap = None
        if self.arm_camera:
            if hasattr(self.arm_camera, 'stop'):
                self.arm_camera.stop()
            self.arm_camera = None
            self.arm_camera_enabled = False
        success = False
        if new_source == 'local_image':
            success = self._load_local_image()
        elif new_source == 'webcam':
            success = self._start_webcam()
        elif new_source == 'arm_camera':
            success = self._start_arm_camera()
        if success:
            self.running = True
            return True
        self.active_source = old_source
        if old_source == 'local_image':
            self._load_local_image()
        elif old_source == 'webcam':
            self._start_webcam()
        elif old_source == 'arm_camera':
            self._start_arm_camera()
        self.running = True
        return False

    def get_frame(self):
        if not self.running:
            return None
        try:
            if self.active_source == 'local_image':
                return self.local_image.copy() if self.local_image is not None else None
            elif self.active_source == 'webcam':
                if self.webcam_cap and self.webcam_cap.isOpened():
                    ret, frame = self.webcam_cap.read()
                    return frame if ret else None
                return None
            elif self.active_source == 'arm_camera':
                if self.arm_camera_enabled and self.arm_camera:
                    if hasattr(self.arm_camera, 'get_frame'):
                        return self.arm_camera.get_frame()
                    return self.arm_camera.get_frame() if hasattr(self.arm_camera, 'get_frame') else None
                elif self.webcam_cap and self.webcam_cap.isOpened():
                    ret, frame = self.webcam_cap.read()
                    return frame if ret else None
            return None
        except Exception as e:
            print(f"[ERR] 获取帧时出错: {e}")
            return None

    def stop(self):
        if self.webcam_cap:
            self.webcam_cap.release()
            self.webcam_cap = None
        if self.arm_camera:
            if hasattr(self.arm_camera, 'stop'):
                self.arm_camera.stop()
            self.arm_camera = None
            self.arm_camera_enabled = False
        self.running = False

# ==================== 初始化函数 ====================
def init_camera():
    global camera, camera_source, camera_local_image_path
    try:
        camera = CameraManager(initial_source=camera_source, local_image_path=camera_local_image_path)
        if camera.start():
            threading.Thread(target=update_frame_loop, daemon=True).start()
            return True
        else:
            camera = None
            return False
    except Exception as e:
        print(f"[ERR] 相机初始化异常: {e}")
        camera = None
        return False

def update_frame_loop():
    global latest_frame
    while camera and camera.running:
        try:
            frame = camera.get_frame()
            if frame is not None:
                with frame_lock:
                    latest_frame = frame
            time.sleep(0.03)
        except Exception as e:
            print(f"帧获取错误: {e}")
            time.sleep(1)

def init_arm():
    global arm, arm_ctl
    if ArmController is not None:
        try:
            arm_ctl = ArmController()
            if arm_ctl.connected:
                print("[OK] ArmController 初始化成功")
            else:
                arm_ctl = None
        except Exception as e:
            print(f"[WARN] ArmController 异常: {e}")
            arm_ctl = None
    if RobotArm is not None:
        try:
            arm = RobotArm()
            print("[OK] RobotArm 初始化成功")
        except Exception as e:
            print(f"[ERR] RobotArm 异常: {e}")
            arm = None
    if arm is None and arm_ctl is None:
        print("[ERR] 所有机械臂控制类均无法初始化")

def shutdown_camera():
    global camera
    if camera:
        camera.stop()

def shutdown_arm():
    global arm
    if arm:
        try:
            arm.close()
        except:
            pass

# ==================== MJPEG 视频流 ====================
async def generate_mjpeg():
    while True:
        with frame_lock:
            if latest_frame is None:
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, "等待相机画面...", (50, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                frame = placeholder
            else:
                frame = latest_frame.copy()
        height, width = frame.shape[:2]
        max_width, max_height = 640, 480
        scale = min(max_width / width, max_height / height)
        new_w, new_h = int(width * scale), int(height * scale)
        if new_w != width or new_h != height:
            frame = cv2.resize(frame, (new_w, new_h))
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        _, jpeg_data = cv2.imencode('.jpg', frame, encode_param)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + jpeg_data.tobytes() + b'\r\n')
        await asyncio.sleep(0.03)

# ==================== VLM 功能 ====================
def encode_image_to_base64(frame: np.ndarray) -> str:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"

def encode_image_for_vlm(frame: np.ndarray) -> tuple:
    """
    缩放到 VLM 能处理的尺寸后编码为 base64
    返回: (base64_str, original_w, original_h, vlm_w, vlm_h)
    """
    h, w = frame.shape[:2]
    max_side = max(w, h)
    VLM_MAX_DIM = 1568
    if max_side > VLM_MAX_DIM:
        s = VLM_MAX_DIM / max_side
        nw, nh = int(w * s), int(h * s)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    else:
        s = 1.0
        nw, nh = w, h
        resized = frame.copy()
    print(f'  VLM 输入: {w}x{h} -> {nw}x{nh}')
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return (f"data:image/jpeg;base64,{b64}", w, h, nw, nh)

def call_qwen_vl(user_message: str, image_base64: str) -> str:
    try:
        messages = conversation_history.copy()
        if not any(msg.get("role") == "system" for msg in messages):
            system_prompt = """你是一个视觉分析助手，相机固定垂直俯拍桌面。

图像坐标系：左上角为原点 (0,0)，右下角为图像实际像素尺寸。

你的能力：
- 回答关于画面内容的自由问题（描述物体、位置关系等）
- 当用户要求移动到某个目标时，识别目标并输出其像素坐标

移动指令时严格按此格式输出（仅两行）：
目标: [物体名称/描述]
位置: (像素坐标u, 像素坐标v)

例如用户说"移动到1和100连线的中点"，你应该：
1. 找到1和100两个筹码
2. 计算它们的中点像素坐标
3. 输出：目标: 1和100连线的中点\n位置: (x, y)

找不到目标时只输出：未找到

纯对话时自由回答，不需固定格式。"""
            messages.insert(0, {
                "role": "system",
                "content": [{"text": system_prompt}]
            })
        current_message = {
            "role": "user",
            "content": [
                {"image": image_base64},
                {"text": user_message}
            ]
        }
        messages.append(current_message)
        response = MultiModalConversation.call(
            model='qwen-vl-max',
            messages=messages,
            top_p=0.8,
            temperature=0.7,
            max_tokens=1024,
            timeout=10
        )
        if response.status_code == 200:
            try:
                reply = response.output.choices[0].message.content[0].text
            except AttributeError:
                reply = response['output']['choices'][0]['message']['content'][0]['text']
            except Exception as e:
                print(f"解析响应失败: {e}")
                return f"抱歉,解析VLM响应时出错: {str(e)}"
            conversation_history.append(current_message)
            conversation_history.append({
                "role": "assistant",
                "content": [{"text": reply}]
            })
            if len(conversation_history) > 20:
                del conversation_history[:2]
            return reply
        else:
            try:
                error_code = response.code if hasattr(response, 'code') else response.get('code', 'unknown')
                error_msg = response.message if hasattr(response, 'message') else response.get('message', 'unknown')
            except:
                error_code = 'unknown'
                error_msg = 'unknown'
            return f"抱歉,VLM 处理出错: API 错误 {error_code} - {error_msg}"
    except Exception as e:
        return f"抱歉,调用 VLM 时出错: {str(e)}"

# ==================== VLM 检测结果解析 & 可视化 ====================
def parse_objects_from_vlm(vlm_reply: str) -> list:
    objects = []
    pattern = r'物体\s*[:：]\s*(.+?)\s*[,，]\s*框\s*[:：]\s*[（(]\s*(\d+)\s*[,，]\s*(\d+)\s*[,，]\s*(\d+)\s*[,，]\s*(\d+)\s*[)）]'
    for match in re.finditer(pattern, vlm_reply):
        name = match.group(1).strip()
        x1, x2 = sorted([int(match.group(2)), int(match.group(4))])
        y1, y2 = sorted([int(match.group(3)), int(match.group(5))])
        objects.append({"name": name, "box": (x1, y1, x2, y2)})
    return objects

def draw_detections(frame: np.ndarray, objects: list) -> np.ndarray:
    colors = [
        (255, 0, 0), (0, 200, 0), (0, 0, 255),
        (255, 200, 0), (255, 0, 200), (0, 200, 200),
    ]
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    font_path = 'C:/Windows/Fonts/msyh.ttc'
    font_large = ImageFont.truetype(font_path, 32)
    font_small = ImageFont.truetype(font_path, 26)

    for i, obj in enumerate(objects):
        x1, y1, x2, y2 = obj["box"]
        color_bgr = (colors[i % len(colors)][2], colors[i % len(colors)][1], colors[i % len(colors)][0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, 3)
        cv2.circle(annotated, (cx, cy), 8, color_bgr, -1)
        cv2.circle(annotated, (cx, cy), 14, (255, 255, 255), 2)

    # 图像中心十字
    cx_img, cy_img = w // 2, h // 2
    cv2.line(annotated, (cx_img - 60, cy_img), (cx_img + 60, cy_img), (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(annotated, (cx_img, cy_img - 60), (cx_img, cy_img + 60), (180, 180, 180), 1, cv2.LINE_AA)
    cv2.circle(annotated, (cx_img, cy_img), 5, (180, 180, 180), 1)

    # PIL 绘制中文
    img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)

    for i, obj in enumerate(objects):
        x1, y1, x2, y2 = obj["box"]
        color_rgb = colors[i % len(colors)]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        label = f"#{i+1} {obj['name']}  ({cx},{cy})"
        bbox = draw.textbbox((0, 0), label, font=font_small)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        label_y = max(y1 - th - 10, 10)
        draw.rectangle([(x1, label_y), (x1 + tw + 12, label_y + th + 8)], fill=color_rgb)
        draw.text((x1 + 6, label_y + 4), label, font=font_small, fill=(255, 255, 255))
        draw.text((cx + 18, cy - 14), f"({cx},{cy})", font=font_small, fill=(255, 255, 255))

    info = f"VLM 检测 {len(objects)} 个物体 | 图像 {w}x{h}"
    draw.rectangle([(0, 0), (w, 50)], fill=(0, 0, 0))
    draw.text((16, 10), info, font=font_large, fill=(255, 255, 255))
    draw.text((cx_img + 10, cy_img + 10), f"图像中心 ({cx_img},{cy_img})",
              font=font_small, fill=(180, 180, 180))

    annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return annotated


def draw_detections_on_vlm(frame, objects, vlm_w, vlm_h):
    from PIL import Image, ImageDraw, ImageFont
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    colors = [(255,0,0),(0,200,0),(0,0,255),(255,200,0),(255,0,200),(0,200,200)]
    fp = 'C:/Windows/Fonts/msyh.ttc'
    fs = ImageFont.truetype(fp, 24)
    fm = ImageFont.truetype(fp, 30)
    for i, obj in enumerate(objects):
        x1, y1, x2, y2 = obj["box"]
        cb = (colors[i%6][2], colors[i%6][1], colors[i%6][0])
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), cb, 3)
        cv2.circle(annotated, (cx, cy), 6, cb, -1)
    img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    for i, obj in enumerate(objects):
        x1, y1, x2, y2 = obj["box"]
        cr = colors[i%6]
        cx, cy = (x1+x2)//2, (y1+y2)//2
        draw.text((cx+8, cy-10), f"#{i+1} {obj['name']}", font=fs, fill=cr)
        draw.text((x1, max(y2+5,10)), f"VLM:({cx},{cy})", font=fs, fill=(255,255,0))
    info = f"VLM空间 {vlm_w}x{vlm_h} | 原始图像 {w}x{h} | 缩放比 {w/vlm_w:.3f}x{h/vlm_h:.3f}"
    draw.rectangle([(0,0),(w,50)], fill=(0,0,0))
    draw.text((16,10), info, font=fm, fill=(255,255,255))
    annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return annotated


# ==================== FastAPI 路由 ====================
@app.on_event("startup")
async def startup_event():
    load_presets()
    init_camera()
    init_arm()

@app.on_event("shutdown")
async def shutdown_event():
    shutdown_camera()
    shutdown_arm()

@app.get("/")
@app.get("/")
async def read_root():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        generate_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.post("/chat")
async def chat_endpoint(chat_msg: ChatMessage):
    global latest_frame, previous_arm_xyz, last_detected_objects

    from arm.command_parser import parse_movement_command, extract_coordinates_from_vlm
    cmd = parse_movement_command(chat_msg.message)

    # 预设位置
    if cmd["has_movement"] and cmd["movement_type"] == "preset":
        pid = cmd["preset_id"]
        preset_name = f"预设{pid}"
        if preset_name in presets:
            angles = presets[preset_name]
            print(f'  移动到预设位置 {pid}: {angles}')
            if arm:
                ret = arm.movej(angles, speed=20, blend=0, block=1)
                if ret == 0:
                    return JSONResponse(content={"reply": f"[OK] 已移动到预设位置 {pid}"})
                else:
                    return JSONResponse(content={"reply": f"移动失败，返回码: {ret}"})
            else:
                return JSONResponse(content={"reply": "[ERR] 机械臂未就绪"})
        else:
            return JSONResponse(content={"reply": f"[ERR] 预设位置 {pid} 未找到，请先在预设面板中保存"})

    # 回到上一个位置
    if cmd["has_movement"] and cmd["movement_type"] == "go_back":
        if previous_arm_xyz is not None and arm_ctl is not None:
            x, y, z = previous_arm_xyz
            print(f'  返回上一个位置: ({x:.3f}, {y:.3f}, {z:.3f})')
            ret = arm_ctl.movel(x, y, z, speed_percent=10, block=True)
            if ret == 0:
                return JSONResponse(content={"reply": "[OK] 已返回上一个位置"})
            else:
                return JSONResponse(content={"reply": f"返回失败，返回码: {ret}"})
        else:
            return JSONResponse(content={"reply": "[ERR] 没有上一个位置记录"})

    # 相对移动
    if cmd["has_movement"] and cmd["movement_type"] == "relative":
        if arm_ctl is None and arm is None:
            return JSONResponse(content={"reply": "[ERR] 机械臂未就绪，无法执行移动"})
        try:
            dx, dy, dz = cmd["relative"]["dx"], cmd["relative"]["dy"], cmd["relative"]["dz"]
            cur = arm_ctl.get_current_pose() if arm_ctl else None
            if cur:
                previous_arm_xyz = [cur['x'], cur['y'], cur['z']]
            if arm_ctl:
                ret = arm_ctl.movel_relative(dx, dy, dz)
            else:
                return JSONResponse(content={"reply": "[ERR] 当前模式不支持相对移动"})
            if ret == 0:
                return JSONResponse(content={
                    "reply": f"[OK] 已相对移动 (dx={dx:.3f}, dy={dy:.3f}, dz={dz:.3f})",
                    "movement_result": "success"
                })
            else:
                return JSONResponse(content={"reply": f"移动失败，返回码: {ret}"})
        except Exception as e:
            return JSONResponse(content={"reply": f"移动失败: {str(e)}"})

    # 移动到物体上方
    if cmd["has_movement"] and cmd["movement_type"] == "to_object":
        target = cmd["target_object"]
        print(f"移动到 '{target}' 上方")

        # 尝试映射"第N个"到真实物体名称
        mapped_name = None
        import re as re_mod
        nth_match = re_mod.search(r'第\s*(\d+)\s*个', target)
        number_match = re_mod.search(r'(\d+)\s*号', target)
        if nth_match:
            idx = int(nth_match.group(1)) - 1
            if 0 <= idx < len(last_detected_objects):
                mapped_name = last_detected_objects[idx]["name"]
                print(f'  映射 "第{nth_match.group(1)}个" -> "{mapped_name}"')
        elif number_match:
            idx = int(number_match.group(1)) - 1
            if 0 <= idx < len(last_detected_objects):
                mapped_name = last_detected_objects[idx]["name"]
                print(f'  映射 "{number_match.group(1)}号" -> "{mapped_name}"')

        # 尝试从上次检测结果匹配（名称映射）
        vlm_target = mapped_name if mapped_name else target
        found_in_cache = None
        if last_detected_objects:
            for obj in last_detected_objects:
                name = obj["name"]
                # 精确匹配、包含匹配、或包含数字匹配
                if vlm_target in name or name in vlm_target:
                    found_in_cache = obj
                    break
        if found_in_cache:
            # 从缓存框取几何中心
            box = found_in_cache["box"]
            u = (box[0] + box[2]) // 2
            v = (box[1] + box[3]) // 2
            detected_name = found_in_cache["name"]
            u_vlm, v_vlm = u, v
            print(f'  使用缓存坐标: {detected_name} @ ({u},{v})')
        else:
            # 缓存没有匹配，让 VLM 重新分析
            if captured_frame is not None:
                frame = captured_frame.copy()
            elif camera and camera.running:
                with frame_lock:
                    if latest_frame is None:
                        return JSONResponse(content={"reply": "[ERR] 暂无相机画面"})
                    frame = latest_frame.copy()
            else:
                return JSONResponse(content={"reply": "[ERR] 无可用的画面，请先拍照或启动相机"})

            image_base64, orig_w, orig_h, vlm_w, vlm_h = encode_image_for_vlm(frame)
            original_reply = call_qwen_vl(
                f"""请分析图像。找到"{vlm_target}"并输出边界框。

图像尺寸 {vlm_w}x{vlm_h}，左上角(0,0)。
请框住物体最外侧边缘，输出格式：
目标: [物体名称]
框: (x1,y1,x2,y2)
位置: (框中心像素坐标u, 框中心像素坐标v)""",
                image_base64
            )
            coords_result = extract_coordinates_from_vlm(original_reply)
            if coords_result is None:
                return JSONResponse(content={
                    "reply": f"[ERR] 无法在图像中找到 '{target}'。VLM分析结果:\n{original_reply}"
                })
            u, v, detected_name = coords_result
            u_vlm, v_vlm = u, v
            u = int(round(u * orig_w / vlm_w))
            v = int(round(v * orig_h / vlm_h))
        print(f'  坐标映射: VLM({u_vlm},{v_vlm}) -> 原始({u},{v})  (缩放={orig_w/vlm_w:.4f}x{orig_h/vlm_h:.4f})')

        if arm_ctl is not None:
            try:
                from arm.handeye_calibrator import CalibrationResult
                saved = CalibrationResult.load()
                if not saved.is_valid:
                    return JSONResponse(content={"reply": "[ERR] 未完成手眼标定"})

                if captured_arm_pose_4x4 is not None:
                    arm_pose_4x4 = captured_arm_pose_4x4
                else:
                    pose = arm_ctl.get_current_pose()
                    if pose is None:
                        return JSONResponse(content={"reply": "[ERR] 无法获取机械臂位姿"})
                    rx, ry, rz = pose['rx'], pose['ry'], pose['rz']
                    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
                    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
                    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
                    Rmat = Rz @ Ry @ Rx
                    arm_pose_4x4 = np.eye(4)
                    arm_pose_4x4[:3, :3] = Rmat
                    arm_pose_4x4[:3, 3] = [pose['x'], pose['y'], pose['z']]

                depth = 0.3
                x_cam = (u - saved.cx) * depth / saved.fx
                y_cam = (v - saved.cy) * depth / saved.fy
                z_cam = depth
                cam2gripper = np.array(saved.cam2gripper_matrix, dtype=np.float64)
                pt_cam = np.array([x_cam, y_cam, z_cam, 1.0])
                pt_base = arm_pose_4x4 @ cam2gripper @ pt_cam
                tx, ty, tz = float(pt_base[0]), float(pt_base[1]), float(pt_base[2])
                if tz < 0.2:
                    tz = 0.2

                print(f"VLM: '{detected_name}' @像素({u},{v}) -> 目标({tx:.3f},{ty:.3f},{tz:.3f})")

                cur_pose = arm_ctl.get_current_pose()
                if cur_pose:
                    previous_arm_xyz = [cur_pose['x'], cur_pose['y'], cur_pose['z']]

                ret = arm_ctl.movel(tx, ty, tz, speed_percent=20, block=True)

                if ret == 0:
                    reply_msg = (
                        f"[OK] 检测到'{detected_name}'，已移动到上方\n"
                        f"   像素坐标: ({u}, {v})\n"
                        f"   机械臂坐标: ({tx:.3f}, {ty:.3f}, {tz:.3f})"
                    )
                    return JSONResponse(content={
                        "reply": reply_msg,
                        "movement_result": "success",
                        "target": {"x": tx, "y": ty, "z": tz},
                        "pixel": {"u": u, "v": v},
                    })
                else:
                    return JSONResponse(content={
                        "reply": f"[OK] 已检测到'{detected_name}'在({u},{v})，但移动失败(返回码{ret})"
                    })
            except Exception as e:
                import traceback; traceback.print_exc()
                return JSONResponse(content={
                    "reply": f"[OK] 已检测到'{detected_name}'在像素坐标({u},{v})，但执行移动时出错: {str(e)}"
                })
        else:
            return JSONResponse(content={
                "reply": f"[OK] 检测到'{detected_name}'在像素坐标({u},{v})，但机械臂未就绪。\nVLM分析: {original_reply}"
            })

    # 普通对话
    if captured_frame is not None:
        frame = captured_frame.copy()
    elif camera and camera.running:
        with frame_lock:
            if latest_frame is None:
                raise HTTPException(status_code=503, detail="暂无相机画面")
            frame = latest_frame.copy()
    else:
        raise HTTPException(status_code=503, detail="无可用的画面")

    image_base64 = encode_image_to_base64(frame)
    user_msg = chat_msg.message

    is_scene_query = any(kw in user_msg for kw in ['什么', '有哪些', '有什么', '看见', '物体', '东西'])

    if is_scene_query:
        # 场景查询：检测物体 + 标注框 + 自由描述
        image_base64_vlm, orig_w, orig_h, vlm_w, vlm_h = encode_image_for_vlm(frame)
        det_prompt = f"""请列出图中所有可操作物体及其边界框坐标。

每个物体一行，格式：
物体: [名称], 框: (x1,y1,x2,y2)

坐标范围 0-{vlm_w}, 0-{vlm_h}，边界框要包住整个物体。
先想清楚再输出。"""
        reply = call_qwen_vl(det_prompt, image_base64_vlm)
        print(f'VLM标注原始回复:\n{reply}')

        objects = parse_objects_from_vlm(reply)
        print(f'  [DEBUG] frame={frame.shape[1]}x{frame.shape[0]}, orig=({orig_w},{orig_h}), vlm=({vlm_w},{vlm_h})')
        if objects:
            last_detected_objects[:] = objects
            sx, sy = orig_w / vlm_w, orig_h / vlm_h
            print(f'  [DEBUG] 缩放系数: sx={sx:.4f}, sy={sy:.4f}')
            for obj in objects:
                x1,y1,x2,y2 = obj["box"]
                # 固定偏移补偿：VLM坐标偏左上
                obj["box"] = (int(x1*sx) + 80, int(y1*sy) + 40, int(x2*sx) + 80, int(y2*sy) + 40)
            annotated = draw_detections(frame, objects)
            _, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
            annotated_b64 = base64.b64encode(buf).decode('utf-8')

            obj_list = '\n'.join([f"  #{i+1} {o['name']} @ ({ (o['box'][0]+o['box'][2])//2}, {(o['box'][1]+o['box'][3])//2})" for i, o in enumerate(objects)])
            friendly = f"检测到 {len(objects)} 个物体:\n{obj_list}"
            return JSONResponse(content={
                "reply": friendly,
                "annotated_image": annotated_b64,
                "objects": objects,
                "object_count": len(objects),
            })
        # 解析失败则返回原始回复
        return JSONResponse(content={"reply": reply})
    else:
        reply = call_qwen_vl(user_msg, image_base64)
        return JSONResponse(content={"reply": reply})

@app.get("/health")
async def health_check():
    if camera and camera.running:
        return {"status": "healthy", "camera": "running"}
    else:
        return {"status": "degraded", "camera": "not_running"}

@app.get("/api/conversation")
async def get_conversation():
    return {"history": conversation_history, "count": len(conversation_history)}

# ==================== 机械臂控制 API ====================
@app.get("/arm/status")
async def arm_status():
    # 优先使用 ArmController，其次 RobotArm
    if arm_ctl is not None:
        try:
            pose = arm_ctl.get_current_pose()
            try:
                angles = arm_ctl.get_joint_angles()
            except:
                angles = None
            return {"connected": True, "pose": pose, "angles": angles, "controller": "arm_ctl"}
        except Exception as e:
            pass
    if arm is not None:
        try:
            angles = arm.get_joint_angles()
            return {"connected": True, "angles": angles, "power": "unknown"}
        except Exception as e:
            return {"connected": False, "error": str(e)}
    return {"connected": False, "error": "机械臂未初始化"}


@app.get("/arm/pose")
async def arm_pose():
    """获取当前末端位姿 (XYZ + RPY)"""
    if arm_ctl is None:
        raise HTTPException(status_code=503, detail="ArmController 未初始化")
    try:
        pose = arm_ctl.get_current_pose()
        if pose is None:
            raise HTTPException(status_code=503, detail="无法获取位姿")
        return {"success": True, "pose": pose}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/arm/stop")
async def arm_stop():
    """紧急停止机械臂"""
    if arm is None:
        raise HTTPException(status_code=503, detail="机械臂未初始化")
    try:
        ret = arm.emergency_stop() if hasattr(arm, 'emergency_stop') else None
        return {"success": ret == 0 if ret is not None else True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"急停失败: {str(e)}")


@app.post("/arm/movel")
async def arm_movel(request: Dict[str, Any]):
    """末端直线移动到指定 XYZ 坐标"""
    if arm_ctl is None:
        raise HTTPException(status_code=503, detail="ArmController 未初始化")
    try:
        x = request.get("x", 0)
        y = request.get("y", 0)
        z = request.get("z", 0)
        speed = request.get("speed", 20)
        block = request.get("block", True)
        ret = arm_ctl.movel(x, y, z, speed_percent=speed, block=block)
        return {"success": ret == 0, "return_code": ret}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"移动失败: {str(e)}")


@app.post("/arm/move_relative")
async def arm_move_relative(request: Dict[str, Any]):
    """末端相对移动"""
    if arm_ctl is None:
        raise HTTPException(status_code=503, detail="ArmController 未初始化")
    try:
        dx = request.get("dx", 0)
        dy = request.get("dy", 0)
        dz = request.get("dz", 0)
        speed = request.get("speed", 20)
        block = request.get("block", True)
        ret = arm_ctl.movel_relative(dx, dy, dz, speed, block)
        return {"success": ret == 0, "return_code": ret}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"相对移动失败: {str(e)}")

@app.post("/arm/movej")
async def arm_movej(request: ArmMoveRequest):
    # 优先使用 ArmController，其次使用 RobotArm
    if arm_ctl is not None:
        try:
            ret = arm_ctl.movej(request.angles, request.speed, request.blend, request.block)
            return {"success": ret == 0, "return_code": ret}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"运动控制失败: {str(e)}")
    if arm is not None:
        try:
            ret = arm.movej(request.angles, request.speed, request.blend, request.block)
            return {"success": ret == 0, "return_code": ret}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"运动控制失败: {str(e)}")
    raise HTTPException(status_code=503, detail="机械臂未初始化")

@app.post("/arm/power")
async def arm_power(request: ArmPowerRequest):
    try:
        if arm_ctl is not None and hasattr(arm_ctl, 'set_power'):
            ret = arm_ctl.set_power(request.state)
            return {"success": ret == 0, "return_code": ret}
        if arm is not None:
            ret = arm.set_power(request.state)
            return {"success": ret == 0, "return_code": ret}
        raise HTTPException(status_code=503, detail="机械臂未初始化")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"电源控制失败: {str(e)}")

@app.post("/arm/gripper")
async def arm_gripper(request: ArmGripperRequest):
    try:
        if arm_ctl is not None:
            if request.action == "pick":
                ret = arm_ctl.gripper_pick(request.speed, request.force, request.block, request.timeout)
            elif request.action == "release":
                ret = arm_ctl.gripper_release(request.speed, request.block, request.timeout)
            else:
                raise HTTPException(status_code=400, detail="无效的动作")
            return {"success": ret == 0, "return_code": ret}
        raise HTTPException(status_code=503, detail="机械臂未初始化")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"夹爪控制失败: {str(e)}")

@app.post("/arm/movel_relative")
async def arm_movel_relative(request: Dict[str, Any]):
    if arm_ctl is None:
        raise HTTPException(status_code=503, detail="ArmController 未初始化")
    try:
        dx = request.get("dx", 0)
        dy = request.get("dy", 0)
        dz = request.get("dz", 0)
        speed = request.get("speed", 20)
        block = request.get("block", True)
        cur = arm_ctl.get_current_pose()
        if cur:
            global previous_arm_xyz
            previous_arm_xyz = [cur['x'], cur['y'], cur['z']]
        ret = arm_ctl.movel_relative(dx, dy, dz, speed, block)
        return {"success": ret == 0, "return_code": ret}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"相对移动失败: {str(e)}")

@app.post("/arm/move_to_object")
async def arm_move_to_object(request: Dict[str, Any]):
    if arm_ctl is None:
        raise HTTPException(status_code=503, detail="ArmController 未初始化")
    try:
        u = request.get("u", 0)
        v = request.get("v", 0)
        depth = request.get("depth")
        if depth is None:
            depth = 0.3

        from arm.handeye_calibrator import CalibrationResult
        saved = CalibrationResult.load()
        if not saved.is_valid:
            raise HTTPException(status_code=503, detail="未完成手眼标定")

        if captured_arm_pose_4x4 is not None:
            arm_pose_4x4 = captured_arm_pose_4x4
        else:
            pose = arm_ctl.get_current_pose()
            if pose is None:
                raise HTTPException(status_code=503, detail="无法获取机械臂位姿")
            rx, ry, rz = pose['rx'], pose['ry'], pose['rz']
            Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
            Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
            Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
            Rmat = Rz @ Ry @ Rx
            arm_pose_4x4 = np.eye(4)
            arm_pose_4x4[:3, :3] = Rmat
            arm_pose_4x4[:3, 3] = [pose['x'], pose['y'], pose['z']]

        x_cam = (u - saved.cx) * depth / saved.fx
        y_cam = (v - saved.cy) * depth / saved.fy
        z_cam = depth
        cam2gripper = np.array(saved.cam2gripper_matrix, dtype=np.float64)
        pt_cam = np.array([x_cam, y_cam, z_cam, 1.0])
        pt_base = arm_pose_4x4 @ cam2gripper @ pt_cam
        tx, ty, tz = float(pt_base[0]), float(pt_base[1]), float(pt_base[2])
        if tz < 0.2:
            tz = 0.2

        print(f"MoveToObject: 像素({u},{v}), 深度{depth:.3f}m -> XYZ({tx:.3f},{ty:.3f},{tz:.3f})")
        ret = arm_ctl.movel(tx, ty, tz, speed_percent=10, block=True)
        return {"success": ret == 0, "return_code": ret, "target": {"x": tx, "y": ty, "z": tz}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"移动到物体失败: {str(e)}")

# ==================== 手眼标定 API ====================
@app.post("/arm/calibration/take_sample")
async def calibration_take_sample():
    global latest_frame, calibrator
    try:
        if arm_ctl is None:
            return JSONResponse(content={"success": False, "detail": "机械臂未连接"}, status_code=400)
        pose = arm_ctl.get_current_pose()
        if pose is None:
            return JSONResponse(content={"success": False, "detail": "无法获取位姿"}, status_code=400)
        rx, ry, rz = pose['rx'], pose['ry'], pose['rz']
        Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
        Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
        Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
        Rmat = Rz @ Ry @ Rx
        gripper2base = np.eye(4)
        gripper2base[:3, :3] = Rmat
        gripper2base[:3, 3] = [pose['x'], pose['y'], pose['z']]
        with frame_lock:
            if latest_frame is None:
                return JSONResponse(content={"success": False, "detail": "无相机画面"}, status_code=400)
            frame = latest_frame.copy()
        w, h = calibrator.chessboard_size
        sample = calibrator.add_sample(gripper2base, frame)
        if sample is None:
            return JSONResponse(content={"success": False, "detail": f"未检测到棋盘格 ({w}x{h})"}, status_code=400)
        return {"success": True, "sample_index": calibrator.sample_count - 1, "total": calibrator.sample_count}
    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(content={"success": False, "detail": str(e)}, status_code=500)

@app.post("/arm/calibration/solve_handeye")
async def calibration_solve_handeye():
    try:
        result = calibrator.solve()
        if result is None:
            return JSONResponse(content={"success": False, "detail": f"样本不足: {calibrator.sample_count}/3"}, status_code=400)
        from arm.handeye_calibrator import CalibrationResult
        saved = CalibrationResult.load()
        return {"success": True, "samples_used": calibrator.sample_count, "cam2gripper": saved.cam2gripper_matrix}
    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(content={"success": False, "detail": str(e)}, status_code=500)

@app.get("/arm/calibration/samples")
async def calibration_list_samples():
    samples = []
    for i, s in enumerate(calibrator.samples):
        samples.append({"index": i, "rvec": s.get('rvec', []), "tvec": s.get('tvec', [])})
    return {"samples": samples, "count": len(samples)}

@app.post("/arm/calibration/clear")
async def calibration_clear():
    calibrator.clear()
    return {"success": True, "count": 0}

@app.post("/arm/calibration/test_pixel")
async def calibration_test_pixel(request: Dict[str, Any]):
    try:
        u_disp = request.get("u", 0)
        v_disp = request.get("v", 0)
        disp_w = request.get("display_w", 640)
        disp_h = request.get("display_h", 480)
        depth = request.get("depth", 0.3)

        if arm_ctl is None:
            return JSONResponse(content={"success": False, "detail": "机械臂未连接"}, status_code=400)

        if captured_arm_pose_4x4 is not None:
            arm_pose_4x4 = captured_arm_pose_4x4
        else:
            pose = arm_ctl.get_current_pose()
            if pose is None:
                return JSONResponse(content={"success": False, "detail": "无法获取臂位姿"}, status_code=400)
            rx, ry, rz = pose['rx'], pose['ry'], pose['rz']
            Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
            Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
            Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
            Rmat = Rz @ Ry @ Rx
            arm_pose_4x4 = np.eye(4)
            arm_pose_4x4[:3, :3] = Rmat
            arm_pose_4x4[:3, 3] = [pose['x'], pose['y'], pose['z']]

        from arm.handeye_calibrator import CalibrationResult
        saved = CalibrationResult.load()
        if not saved.is_valid:
            return JSONResponse(content={"success": False, "detail": "未标定"}, status_code=400)

        cam_w, cam_h = 1920, 1080
        u = int(u_disp * cam_w / disp_w)
        v = int(v_disp * cam_h / disp_h)

        x_cam = (u - saved.cx) * depth / saved.fx
        y_cam = (v - saved.cy) * depth / saved.fy
        z_cam = depth
        cam2gripper = np.array(saved.cam2gripper_matrix, dtype=np.float64)
        pt_cam = np.array([x_cam, y_cam, z_cam, 1.0])
        pt_base = arm_pose_4x4 @ cam2gripper @ pt_cam
        tx, ty, tz = float(pt_base[0]), float(pt_base[1]), float(pt_base[2])
        if tz < 0.2:
            tz = 0.2

        print(f"测试: 显示像素({u_disp},{v_disp})->相机({u},{v}) depth={depth}m -> ({tx:.3f},{ty:.3f},{tz:.3f})")
        ret = arm_ctl.movel(tx, ty, tz, speed_percent=20, block=True)
        return {"success": ret == 0, "target": {"x": tx, "y": ty, "z": tz}, "return_code": ret}
    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(content={"success": False, "detail": str(e)}, status_code=500)

@app.get("/arm/calibration/status")
async def calibration_status():
    from arm.handeye_calibrator import CalibrationResult
    saved = CalibrationResult.load()
    return {"is_valid": saved.is_valid, "sample_count": calibrator.sample_count}


@app.post("/arm/calibration/detect_chessboard")
async def calibration_detect_chessboard():
    """检测当前画面中的棋盘格角点 (前端兼容)"""
    global latest_frame, calibrator, _last_corners
    try:
        with frame_lock:
            if latest_frame is None:
                return JSONResponse(content={"success": False, "detail": "无相机画面"}, status_code=400)
            frame = latest_frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, calibrator.chessboard_size, None)
        if not ret:
            return JSONResponse(content={"success": False, "detail": "未检测到棋盘格"}, status_code=400)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        _last_corners = [{"u": int(c[0][0]), "v": int(c[0][1])} for c in corners]
        return {"success": True, "total": len(corners), "corners": _last_corners,
                "grid_w": calibrator.chessboard_size[0], "grid_h": calibrator.chessboard_size[1]}
    except Exception as e:
        return JSONResponse(content={"success": False, "detail": str(e)}, status_code=500)
    from arm.handeye_calibrator import CalibrationResult
    saved = CalibrationResult.load()
    return {"is_valid": saved.is_valid, "sample_count": calibrator.sample_count}

# ==================== 旧版标定 API 兼容（前端面板需要）====================
@app.post("/arm/calibration/add_point")
async def calibration_add_point(request: Dict[str, Any]):
    return {"success": True, "message": "新版标定使用 take_sample，请参考标定面板"}


@app.post("/arm/calibration/solve")
async def calibration_solve():
    return await calibration_solve_handeye()


@app.get("/arm/calibration/points")
async def calibration_points():
    return {"points": calibrator.samples, "count": calibrator.sample_count}


@app.post("/arm/calibration/generate_from_corner")
async def calibration_generate_from_corner(request: Dict[str, Any]):
    return {"success": True, "message": "新版标定使用 take_sample"}


# ==================== 固定照片 API ====================
@app.post("/arm/capture_photo")
async def arm_capture_photo():
    global captured_frame, captured_arm_pose_4x4, latest_frame
    try:
        if arm_ctl is None:
            return JSONResponse(content={"success": False, "detail": "机械臂未连接"}, status_code=400)
        pose = arm_ctl.get_current_pose()
        if pose is None:
            return JSONResponse(content={"success": False, "detail": "无法获取臂位姿"}, status_code=400)

        rx, ry, rz = pose['rx'], pose['ry'], pose['rz']
        Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
        Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
        Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
        Rmat = Rz @ Ry @ Rx
        captured_arm_pose_4x4 = np.eye(4)
        captured_arm_pose_4x4[:3, :3] = Rmat
        captured_arm_pose_4x4[:3, 3] = [pose['x'], pose['y'], pose['z']]

        with frame_lock:
            if latest_frame is None:
                return JSONResponse(content={"success": False, "detail": "暂无相机画面"}, status_code=400)
            captured_frame = latest_frame.copy()

        _, buffer = cv2.imencode('.jpg', captured_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buffer).decode('utf-8')
        h, w = captured_frame.shape[:2]

        print(f"[OK] 捕获固定照片: {w}x{h}, 位姿: ({pose['x']:.3f},{pose['y']:.3f},{pose['z']:.3f})")
        return {
            "success": True,
            "image": b64,
            "width": w,
            "height": h,
            "arm_pose": {"x": pose['x'], "y": pose['y'], "z": pose['z'],
                         "rx": rx, "ry": ry, "rz": rz},
        }
    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(content={"success": False, "detail": str(e)}, status_code=500)

@app.get("/arm/captured_photo")
async def get_captured_photo():
    global captured_frame
    if captured_frame is None:
        return JSONResponse(content={"success": False, "detail": "尚未捕获照片"}, status_code=404)
    try:
        _, buffer = cv2.imencode('.jpg', captured_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buffer).decode('utf-8')
        h, w = captured_frame.shape[:2]
        return {"success": True, "image": b64, "width": w, "height": h}
    except Exception as e:
        return JSONResponse(content={"success": False, "detail": str(e)}, status_code=500)

@app.post("/arm/clear_captured_photo")
async def clear_captured_photo():
    global captured_frame, captured_arm_pose_4x4
    captured_frame = None
    captured_arm_pose_4x4 = None
    return {"success": True}

# ==================== 系统控制 API ====================
@app.post("/arm/safe_shutdown")
async def arm_safe_shutdown():
    if arm is None and arm_ctl is None:
        raise HTTPException(status_code=503, detail="机械臂未初始化")
    try:
        if arm is not None:
            ret = arm.movej([0, 0, 0, 0, 0, 0], speed=20, blend=0, block=1)
            if ret != 0:
                return {"success": False, "error": "回零失败", "return_code": ret}
            ret_power = arm.set_power(0)
            return {"success": ret_power == 0, "return_code": ret_power}
        return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"安全关闭失败: {str(e)}")

@app.post("/arm/emergency_power_off")
async def arm_emergency_power_off():
    if arm is None and arm_ctl is None:
        raise HTTPException(status_code=503, detail="机械臂未初始化")
    try:
        if arm is not None:
            ret = arm.set_power(0)
            return {"success": ret == 0, "return_code": ret}
        return {"success": False}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"紧急断电失败: {str(e)}")

# ==================== 相机源管理 API ====================
@app.get("/camera/source")
async def get_camera_source():
    global camera_source, camera_local_image_path, USE_MOCK_CAMERA
    return {
        "source": camera_source,
        "local_image_path": camera_local_image_path,
        "is_mock": USE_MOCK_CAMERA,
        "available_sources": ["local_image", "webcam", "arm_camera"]
    }

@app.post("/camera/source")
async def set_camera_source(request: Dict[str, Any]):
    global camera_source, camera_local_image_path
    new_source = request.get("source")
    new_local_image_path = request.get("local_image_path")
    if new_source and new_source not in ["local_image", "webcam", "arm_camera"]:
        raise HTTPException(status_code=400, detail=f"无效的相机源: {new_source}")
    if new_source:
        camera_source = new_source
    if new_local_image_path is not None:
        camera_local_image_path = str(new_local_image_path)
    if camera and camera.running:
        try:
            success = camera.switch_source(camera_source, camera_local_image_path)
            if success:
                return {"success": True, "message": f"相机源已切换为 {camera_source}", "source": camera_source,
                        "local_image_path": camera_local_image_path}
            else:
                return {"success": False, "message": "切换失败，需要重启", "source": camera_source,
                        "local_image_path": camera_local_image_path, "needs_restart": True}
        except Exception as e:
            return {"success": False, "message": f"切换异常: {e}", "source": camera_source,
                    "local_image_path": camera_local_image_path, "needs_restart": True}
    else:
        return {"success": True, "message": "配置已更新", "source": camera_source,
                "local_image_path": camera_local_image_path}

@app.post("/camera/restart")
async def restart_camera():
    global camera, camera_source, camera_local_image_path
    if camera and camera.running:
        try:
            success = camera.switch_source(camera_source, camera_local_image_path)
            if success:
                return {"success": True, "message": "相机源重新加载成功"}
            else:
                return {"success": False, "message": "重新加载失败"}
        except Exception as e:
            return {"success": False, "message": str(e)}
    else:
        success = init_camera()
        if success and camera and camera.running:
            return {"success": True, "message": "相机重新初始化成功"}
        return {"success": False, "message": "相机重新初始化失败"}

@app.post("/upload_local_image")
async def upload_local_image(file: UploadFile = File(...)):
    try:
        import tempfile
        import uuid
        upload_dir = os.path.join(tempfile.gettempdir(), "vlm_uploads")
        os.makedirs(upload_dir, exist_ok=True)
        file_ext = os.path.splitext(file.filename)[1] if '.' in file.filename else '.jpg'
        unique_filename = f"{uuid.uuid4().hex}{file_ext}"
        file_path = os.path.join(upload_dir, unique_filename)
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        global camera_local_image_path
        camera_local_image_path = file_path
        return {"success": True, "file_name": file.filename, "file_path": file_path}
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"success": False, "error": str(e)}

# ==================== 预设位置 API ====================
@app.get("/arm/presets")
async def get_presets():
    return {"presets": presets, "count": len(presets)}

@app.post("/arm/presets")
async def save_preset(request: Dict[str, Any]):
    global presets
    name = request.get("name", "")
    angles = request.get("angles", [])
    if not name:
        raise HTTPException(status_code=400, detail="需要预设名称")
    if not angles:
        # 前端没传角度，从机械臂获取当前角度
        if arm_ctl is not None:
            try:
                angles = arm_ctl.get_joint_angles()
                if not angles:
                    raise HTTPException(status_code=500, detail="无法获取机械臂当前角度")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"获取角度失败: {e}")
        else:
            raise HTTPException(status_code=400, detail="机械臂未连接，请手动传入角度值")
    presets[name] = angles
    save_presets()
    return {"success": True, "name": name, "angles": angles}

@app.post("/arm/presets/{preset_name}/move")
async def move_to_preset(preset_name: str):
    """移动到指定的预设位置"""
    if preset_name in presets:
        angles = presets[preset_name]
        if arm is not None:
            ret = arm.movej(angles, speed=20, blend=0, block=1)
            return {"success": ret == 0, "return_code": ret}
        elif arm_ctl is not None and hasattr(arm_ctl, 'movej'):
            ret = arm_ctl.movej(angles, speed=20, blend=0, block=1)
            return {"success": ret == 0, "return_code": ret}
        else:
            raise HTTPException(status_code=503, detail="机械臂未初始化")
    raise HTTPException(status_code=404, detail=f"预设位置 {preset_name} 未找到")


@app.delete("/arm/presets/{preset_name}")
async def delete_preset_path(preset_name: str):
    global presets
    if preset_name in presets:
        del presets[preset_name]
        save_presets()
        return {"success": True}
    raise HTTPException(status_code=404, detail=f"预设位置 {preset_name} 未找到")


@app.delete("/arm/presets")
async def delete_preset_query(name: str):
    global presets
    if name in presets:
        del presets[name]
        save_presets()
        return {"success": True}
    raise HTTPException(status_code=404, detail=f"预设位置 {name} 未找到")

# ==================== 主程序入口 ====================
if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("VLM+机械臂 Web 控制平台")
    print("=" * 60)
    print("访问地址: http://localhost:8000")
    print("视频流: http://localhost:8000/video_feed")
    print("=" * 60)
    uvicorn.run(
        "web:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )





