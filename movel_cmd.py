import ctypes
from ctypes import *
import sys
import time

# ----------------------------- 1. 加载 DLL 并连接 -----------------------------
pDll = CDLL('./RM_API_C.dll')
pDll.RM_API(6)

ip = "192.168.1.18"
ip = bytes(ip, 'gbk')
ret = pDll.Arm_Socket_Start(ip, 8080, 50)
if ret != 0:
    print("连接失败")
    sys.exit(1)
print("[OK] 连接成功")

# ----------------------------- 2. 定义 POSE 和函数 -----------------------------
class POSE(Structure):
    _fields_ = [
        ("position", c_float * 3),
        ("orientation", c_float * 3)
    ]

# Get_Current_Arm_State
pDll.Get_Current_Arm_State.argtypes = [POINTER(c_float), POINTER(POSE), POINTER(c_uint16), POINTER(c_uint16)]
pDll.Get_Current_Arm_State.restype = c_int

# Movel_Cmd
pDll.Movel_Cmd.argtypes = [POSE, c_ubyte, c_float, c_bool]
pDll.Movel_Cmd.restype = c_int

def GetCurrentArmState():
    joint = (c_float * 6)()
    pose = POSE()
    arm_err = c_uint16(0)
    sys_err = c_uint16(0)
    ret = pDll.Get_Current_Arm_State(joint, byref(pose), byref(arm_err), byref(sys_err))
    if ret != 0:
        return None, None, None, None
    joint_list = [joint[i] for i in range(6)]
    pose_list = [pose.position[0], pose.position[1], pose.position[2],
                 pose.orientation[0], pose.orientation[1], pose.orientation[2]]
    return joint_list, pose_list, arm_err.value, sys_err.value

def LinearMove(x, y, z, rx, ry, rz, speed_percent=10, block=True):
    pose = POSE()
    pose.position = (c_float * 3)(x, y, z)
    pose.orientation = (c_float * 3)(rx, ry, rz)
    result = pDll.Movel_Cmd(pose, speed_percent, 0.0, block)
    if result == 0:
        print(f"[OK] 移动到 ({x:.3f}, {y:.3f}, {z:.3f}) 成功")
    else:
        print(f"[ERROR] 移动失败，返回码 {result}")
    return result

# ----------------------------- 3. 获取当前位姿 -----------------------------
joint, current_pose, arm_err, sys_err = GetCurrentArmState()
if current_pose is None:
    print("无法获取当前位姿")
    sys.exit(1)

print(f"\n当前末端位置: X={current_pose[0]:.3f}, Y={current_pose[1]:.3f}, Z={current_pose[2]:.3f}")
print(f"当前姿态 (弧度): RX={current_pose[3]:.3f}, RY={current_pose[4]:.3f}, RZ={current_pose[5]:.3f}")

# ----------------------------- 4. 移动到目标点 (0.1, 0.1, 0.5) -----------------------------
target_x = 0.0
target_y = 0.2
target_z = 0.7
# 姿态保持当前不变
target_rx = current_pose[3]
target_ry = current_pose[4]
target_rz = current_pose[5]

print(f"\n目标位置: X={target_x:.3f}, Y={target_y:.3f}, Z={target_z:.3f}")
print("即将开始移动，请确保无障碍物...")
time.sleep(2)

ret = LinearMove(target_x, target_y, target_z, target_rx, target_ry, target_rz, speed_percent=10, block=True)

if ret == 0:
    # 验证是否到达
    time.sleep(0.5)
    _, new_pose, _, _ = GetCurrentArmState()
    if new_pose:
        print(f"\n到达后位置: X={new_pose[0]:.3f}, Y={new_pose[1]:.3f}, Z={new_pose[2]:.3f}")
else:
    print("移动失败，请检查机械臂状态或目标点可达性")