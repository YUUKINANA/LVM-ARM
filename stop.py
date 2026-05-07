import ctypes
import time

# 加载 DLL
dll = ctypes.CDLL('./RM_API_C.dll')

# 设置机械臂版本（6 关节）
dll.RM_API(6)

# 连接机械臂（请修改为你的实际 IP）
ip = "192.168.1.18"
ip_bytes = bytes(ip, 'gbk')
ret = dll.Arm_Socket_Start(ip_bytes, 8080, 50)
if ret != 0:
    print(f"❌ 连接机械臂失败，错误码: {ret}")
    exit(1)
print("✅ 机械臂已连接")

# 定义 Set_Arm_Power 函数
dll.Set_Arm_Power.argtypes = [ctypes.c_int]
dll.Set_Arm_Power.restype = ctypes.c_int

# 发送下电命令（0 = 断电，1 = 上电）
print("正在发送电机断电指令...")
ret = dll.Set_Arm_Power(0)
if ret == 0:
    print("✅ 电机已安全断电，机械臂进入自由模式")
else:
    print(f"❌ 断电指令失败，错误码: {ret}")

# 关闭网络连接
dll.Arm_Socket_Close()
print("已断开与机械臂的控制连接")

# 提示用户最后一步
print("\n⚠️ 现在可以安全地关闭控制盒电源开关或拔掉电源插头。")