import ctypes
from ctypes import *
import sys

# ----------------------------- 1. 加载 DLL 并连接机械臂 -----------------------------
pDll = CDLL('./RM_API_C.dll')
pDll.RM_API(6)                     # 设置关节版本（6轴）

# 连接参数
ip = "192.168.1.18"
ip = bytes(ip, 'gbk')
port = 8080
timeout = 50

ret = pDll.Arm_Socket_Start(ip, port, timeout)
if ret == 0:
    print("[OK] 机械臂连接成功")
else:
    print("[ERROR] 机械臂连接失败，请检查 IP 和网络")
    sys.exit(1)

# ----------------------------- 2. 定义 POSE 结构体（与官方一致）-----------------------------
class POSE(Structure):
    _fields_ = [
        ("position", c_float * 3),      # [x, y, z] 单位：米
        ("orientation", c_float * 3)    # [rx, ry, rz] 单位：弧度
    ]

# ----------------------------- 3. 设置 Get_Current_Arm_State 函数参数和返回类型 -----------------------------
# 函数原型: int Get_Current_Arm_State(float* joint, POSE* pose, uint16_t* Arm_Err, uint16_t* Sys_Err);
pDll.Get_Current_Arm_State.argtypes = [POINTER(c_float), POINTER(POSE), POINTER(c_uint16), POINTER(c_uint16)]
pDll.Get_Current_Arm_State.restype = c_int

# ----------------------------- 4. 定义获取状态的函数 -----------------------------
def GetCurrentArmState():
    """
    获取机械臂当前状态
    返回: (joint_angles, pose, arm_err, sys_err)  成功时 joint_angles 和 pose 为列表，错误码为整数
          如果函数返回非0，则返回 (None, None, None, None)
    """
    # 准备存储数据的变量
    joint = (c_float * 6)()          # 6个关节角度
    pose = POSE()                    # 位姿结构体
    arm_err = c_uint16(0)            # 机械臂错误代码
    sys_err = c_uint16(0)            # 系统错误代码

    # 调用函数
    ret = pDll.Get_Current_Arm_State(joint, byref(pose), byref(arm_err), byref(sys_err))
    if ret != 0:
        print(f"[ERROR] Get_Current_Arm_State 调用失败，返回码: {ret}")
        return None, None, None, None

    # 将数据转换为 Python 列表
    joint_list = [joint[i] for i in range(6)]
    pose_list = [pose.position[0], pose.position[1], pose.position[2],
                 pose.orientation[0], pose.orientation[1], pose.orientation[2]]
    return joint_list, pose_list, arm_err.value, sys_err.value

# ----------------------------- 5. 调用并打印结果 -----------------------------
joint_angles, pose, arm_err, sys_err = GetCurrentArmState()

if joint_angles is not None:
    print("\n===== 机械臂当前状态 =====")
    print(f"关节角度 (度): {[round(ang, 2) for ang in joint_angles]}")
    print(f"末端位姿:")
    print(f"  位置 (米): X={pose[0]:.3f}, Y={pose[1]:.3f}, Z={pose[2]:.3f}")
    print(f"  姿态 (弧度): RX={pose[3]:.3f}, RY={pose[4]:.3f}, RZ={pose[5]:.3f}")
    print(f"机械臂错误码: {arm_err} (0表示无错误)")
    print(f"系统错误码: {sys_err} (0表示无错误)")
else:
    print("获取状态失败，请检查机械臂连接和使能状态")