import ctypes
import threading
import json
import os
import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from pyorbbecsdk import *

# ==================== 机械臂控制类 ====================
class RobotArm:
    def __init__(self, dll_path='./RM_API_C.dll', ip='192.168.1.18', port=8080):
        self.dll = ctypes.CDLL(dll_path)
        self.dll.RM_API(6)
        ip_bytes = bytes(ip, 'gbk')
        ret = self.dll.Arm_Socket_Start(ip_bytes, port, 50)
        if ret == 0:
            print("✅ 机械臂连接成功")
        else:
            print("❌ 机械臂连接失败")
        self.dll.Movej_Cmd.argtypes = [ctypes.POINTER(ctypes.c_float * 6), ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.dll.Movej_Cmd.restype = ctypes.c_int
        self.dll.Get_Joint_Degree.argtypes = [ctypes.POINTER(ctypes.c_float * 6)]
        self.dll.Get_Joint_Degree.restype = ctypes.c_int
        self.dll.Set_Arm_Power.argtypes = [ctypes.c_int]
        self.dll.Set_Arm_Power.restype = ctypes.c_int
        self.dll.Arm_Socket_Close.argtypes = []
        self.dll.Arm_Socket_Close.restype = None

    def movej(self, angles, speed=20, blend=0, block=1):
        arr = (ctypes.c_float * 6)(*angles)
        return self.dll.Movej_Cmd(arr, speed, blend, block)

    def get_joint_angles(self):
        arr = (ctypes.c_float * 6)()
        ret = self.dll.Get_Joint_Degree(arr)
        if ret == 0:
            return [arr[i] for i in range(6)]
        return None

    def set_power(self, state):  # 0断电, 1上电
        return self.dll.Set_Arm_Power(state)

    def stop_move(self):
        if hasattr(self.dll, 'Move_Stop_Cmd'):
            self.dll.Move_Stop_Cmd()

    def close(self):
        self.dll.Arm_Socket_Close()

    def gripper_pick(self, speed=300, force=200, block=True, timeout=5):
        """夹爪抓取"""
        if not hasattr(self.dll, 'Set_Gripper_Pick_On'):
            print("错误: DLL 中没有 Set_Gripper_Pick_On 函数")
            return -1
        self.dll.Set_Gripper_Pick_On.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_int]
        self.dll.Set_Gripper_Pick_On.restype = ctypes.c_int
        return self.dll.Set_Gripper_Pick_On(speed, force, block, timeout)

    def gripper_release(self, speed=300, block=True, timeout=5):
        """夹爪释放"""
        if not hasattr(self.dll, 'Set_Gripper_Release'):
            print("错误: DLL 中没有 Set_Gripper_Release 函数")
            return -1
        self.dll.Set_Gripper_Release.argtypes = [ctypes.c_int, ctypes.c_bool, ctypes.c_int]
        self.dll.Set_Gripper_Release.restype = ctypes.c_int
        return self.dll.Set_Gripper_Release(speed, block, timeout)

# ==================== 相机控制类（仅RGB，低延迟） ====================
class FemtoBoltCamera:
    def __init__(self):
        self.pipeline = None
        self.device = None
        self.running = False
        self.context = None

    def start(self):
        """使用默认配置启动彩色流（无深度）"""
        if self.running:
            return False
        self.context = Context()
        device_list = self.context.query_devices()
        if device_list.get_count() == 0:
            print("❌ 没有找到相机")
            return False
        self.device = device_list.get_device_by_index(0)
        self.pipeline = Pipeline(self.device)

        config = Config()
        color_sensor = self.device.get_sensor(OBSensorType.COLOR_SENSOR)
        # 使用默认 profile（通常是 1920x1080 MJPG）
        color_profile = color_sensor.get_stream_profile_list().get_default_video_stream_profile()
        config.enable_stream(color_profile)

        self.pipeline.start(config)
        self.running = True
        print("✅ 相机已启动")
        return True

    def stop(self):
        if self.pipeline:
            self.pipeline.stop()
        self.running = False
        print("✅ 相机已关闭")

    def get_frame(self):
        """获取彩色图像（BGR格式）"""
        if not self.running:
            return None
        frames = self.pipeline.wait_for_frames(50)  # 超时50ms
        if frames is None:
            return None
        color_frame = frames.get_color_frame()
        if color_frame is None:
            return None
        color_data = np.asarray(color_frame.get_data())
        img = cv2.imdecode(color_data, cv2.IMREAD_COLOR)
        return img

# ==================== GUI应用程序 ====================
class RobotControlGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("机械臂 + Femto Bolt 相机控制")
        self.root.geometry("1400x800")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.arm = RobotArm()
        self.camera = FemtoBoltCamera()

        # 预设文件
        self.presets_file = "arm_presets.json"
        self.presets = self.load_presets()

        # 步长
        self.step = tk.DoubleVar(value=5.0)

        # 关节显示变量
        self.joint_vars = [tk.StringVar(value="0.00°") for _ in range(6)]
        self.entry_vars = [tk.StringVar(value="0") for _ in range(6)]

        self.create_widgets()

        # 定时刷新关节角度
        self.update_joint_display()
        # 定时刷新相机画面
        self.update_camera()

    def load_presets(self):
        if os.path.exists(self.presets_file):
            with open(self.presets_file, 'r') as f:
                return json.load(f)
        return {}

    def save_presets(self):
        with open(self.presets_file, 'w') as f:
            json.dump(self.presets, f, indent=2)

    # ---------- 界面构建 ----------
    def create_widgets(self):
        # 左侧：相机显示
        left_frame = ttk.LabelFrame(self.root, text="相机实时画面 (RGB)", padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.camera_label = ttk.Label(left_frame, text="未启动相机")
        self.camera_label.pack(fill=tk.BOTH, expand=True)

        cam_btn_frame = ttk.Frame(left_frame)
        cam_btn_frame.pack(fill=tk.X, pady=5)
        ttk.Button(cam_btn_frame, text="启动相机", command=self.start_camera).pack(side=tk.LEFT, padx=5)
        ttk.Button(cam_btn_frame, text="关闭相机", command=self.stop_camera).pack(side=tk.LEFT, padx=5)

        # 右侧：Notebook
        notebook = ttk.Notebook(self.root)
        notebook.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)

        # 页1：关节控制
        joint_tab = ttk.Frame(notebook, padding=10)
        notebook.add(joint_tab, text="关节控制")

        # 步长设置
        step_frame = ttk.Frame(joint_tab)
        step_frame.pack(fill=tk.X, pady=5)
        ttk.Label(step_frame, text="步长 (度):").pack(side=tk.LEFT)
        step_spin = ttk.Spinbox(step_frame, from_=0.1, to=30.0, increment=0.5, textvariable=self.step, width=8)
        step_spin.pack(side=tk.LEFT, padx=5)

        # 关节控制行
        for i in range(6):
            frame = ttk.Frame(joint_tab)
            frame.pack(fill=tk.X, pady=3)
            ttk.Label(frame, text=f"关节{i+1}", width=6).pack(side=tk.LEFT)
            ttk.Label(frame, textvariable=self.joint_vars[i], width=10, relief="sunken").pack(side=tk.LEFT, padx=2)
            tk.Button(frame, text="-", width=3, command=lambda idx=i: self.change_joint(idx, -self.step.get())).pack(side=tk.LEFT, padx=1)
            tk.Button(frame, text="+", width=3, command=lambda idx=i: self.change_joint(idx, self.step.get())).pack(side=tk.LEFT, padx=1)
            entry = ttk.Entry(frame, textvariable=self.entry_vars[i], width=8)
            entry.pack(side=tk.LEFT, padx=5)
            tk.Button(frame, text="发送", width=4, command=lambda idx=i: self.send_single_joint(idx)).pack(side=tk.LEFT, padx=1)

        # 一键发送所有
        send_all_frame = ttk.Frame(joint_tab)
        send_all_frame.pack(fill=tk.X, pady=10)
        ttk.Button(send_all_frame, text="一键发送所有关节值", command=self.send_all_joints).pack(side=tk.LEFT, padx=5)

        # 页2：预设位置
        preset_tab = ttk.Frame(notebook, padding=10)
        notebook.add(preset_tab, text="预设位置")

        save_frame = ttk.Frame(preset_tab)
        save_frame.pack(fill=tk.X, pady=5)
        ttk.Button(save_frame, text="保存当前位置", command=self.save_current_position).pack(side=tk.LEFT, padx=5)

        list_frame = ttk.Frame(preset_tab)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        self.preset_listbox = tk.Listbox(list_frame, height=10)
        self.preset_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.preset_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.preset_listbox.config(yscrollcommand=scrollbar.set)
        self.preset_listbox.bind("<Double-Button-1>", self.move_to_preset)
        self.refresh_preset_list()

        # 页3：系统控制
        sys_tab = ttk.Frame(notebook, padding=10)
        notebook.add(sys_tab, text="系统控制")

        ttk.Button(sys_tab, text="安全关闭机械臂 (先回零再断电)", command=self.safe_shutdown, width=30).pack(pady=10)
        ttk.Button(sys_tab, text="仅紧急断电 (不回零)", command=self.emergency_power_off, width=30).pack(pady=5)
        ttk.Button(sys_tab, text="急停 (停止运动)", command=self.emergency_stop, width=30).pack(pady=5)
        # 夹爪控制
        ttk.Separator(sys_tab, orient='horizontal').pack(fill=tk.X, pady=10)
        grip_frame = ttk.Frame(sys_tab)
        grip_frame.pack(fill=tk.X, pady=5)
        ttk.Button(grip_frame, text="夹爪抓取", command=self.gripper_pick, width=14).pack(side=tk.LEFT, padx=5)
        ttk.Button(grip_frame, text="夹爪释放", command=self.gripper_release, width=14).pack(side=tk.LEFT, padx=5)

    # ---------- 机械臂运动 ----------
    def move_arm_async(self, angles, speed=20, block=True):
        def _move():
            ret = self.arm.movej(angles, speed, 0, 1 if block else 0)
            if ret != 0:
                print(f"运动失败，错误码: {ret}")
        threading.Thread(target=_move, daemon=True).start()

    def change_joint(self, idx, delta):
        cur = self.arm.get_joint_angles()
        if cur is None:
            return
        new = cur[:]
        new[idx] += delta
        self.move_arm_async(new)

    def send_single_joint(self, idx):
        cur = self.arm.get_joint_angles()
        if cur is None:
            return
        try:
            target = float(self.entry_vars[idx].get())
        except ValueError:
            return
        new = cur[:]
        new[idx] = target
        self.move_arm_async(new)

    def send_all_joints(self):
        try:
            angles = [float(var.get()) for var in self.entry_vars]
        except ValueError:
            messagebox.showerror("错误", "请输入有效的数字")
            return
        self.move_arm_async(angles)

    # ---------- 预设 ----------
    def save_current_position(self):
        angles = self.arm.get_joint_angles()
        if angles is None:
            messagebox.showerror("错误", "无法获取当前关节角度")
            return
        name = simpledialog.askstring("保存预设", "请输入预设名称:")
        if name and name.strip():
            self.presets[name.strip()] = angles
            self.save_presets()
            self.refresh_preset_list()

    def refresh_preset_list(self):
        self.preset_listbox.delete(0, tk.END)
        for name in self.presets.keys():
            self.preset_listbox.insert(tk.END, name)

    def move_to_preset(self, event):
        sel = self.preset_listbox.curselection()
        if not sel:
            return
        name = self.preset_listbox.get(sel[0])
        angles = self.presets.get(name)
        if angles:
            self.move_arm_async(angles)

    # ---------- 相机 ----------
    def start_camera(self):
        if not self.camera.running:
            self.camera.start()

    def stop_camera(self):
        if self.camera.running:
            self.camera.stop()
            self.camera_label.config(image='', text='相机已关闭')

    def update_camera(self):
        if self.camera.running:
            img = self.camera.get_frame()
            if img is not None:
                # 缩放显示，保持比例
                h, w = img.shape[:2]
                max_w, max_h = 640, 480
                scale = min(max_w/w, max_h/h)
                new_w, new_h = int(w*scale), int(h*scale)
                resized = cv2.resize(img, (new_w, new_h))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                imgtk = ImageTk.PhotoImage(pil_img)
                self.camera_label.config(image=imgtk, text='')
                self.camera_label.image = imgtk
        self.root.after(30, self.update_camera)  # ~33fps

    # ---------- 关节实时刷新 ----------
    def update_joint_display(self):
        angles = self.arm.get_joint_angles()
        if angles is not None:
            for i, var in enumerate(self.joint_vars):
                var.set(f"{angles[i]:.2f}°")
        self.root.after(200, self.update_joint_display)

    # ---------- 安全关闭 ----------
    def safe_shutdown(self):
        def _shutdown():
            print("安全关闭：回零中...")
            ret = self.arm.movej([0,0,0,0,0,0], speed=20, block=True)
            if ret != 0:
                print("回零失败，停止关闭")
                return
            print("回零完成，断电...")
            self.arm.set_power(0)
            print("机械臂已断电")
        threading.Thread(target=_shutdown, daemon=True).start()

    def emergency_power_off(self):
        ret = self.arm.set_power(0)
        if ret == 0:
            print("紧急断电指令已发送")
        else:
            print("断电失败")

    def emergency_stop(self):
        self.arm.stop_move()
        print("急停指令已发送")

    def gripper_pick(self):
        def _pick():
            ret = self.arm.gripper_pick(speed=300, force=200, block=True, timeout=5)
            if ret == 0:
                print("夹爪抓取成功")
            else:
                print(f"夹爪抓取失败，错误码: {ret}")

        threading.Thread(target=_pick, daemon=True).start()

    def gripper_release(self):
        def _release():
            ret = self.arm.gripper_release(speed=300, block=True, timeout=5)
            if ret == 0:
                print("夹爪释放成功")
            else:
                print(f"夹爪释放失败，错误码: {ret}")

        threading.Thread(target=_release, daemon=True).start()

    # ---------- 退出 ----------
    def on_closing(self):
        self.camera.stop()
        self.arm.close()
        self.root.destroy()

# ==================== 主程序 ====================
if __name__ == "__main__":
    root = tk.Tk()
    app = RobotControlGUI(root)
    root.mainloop()