import ctypes
import time

# 加载 DLL
dll = ctypes.CDLL('./RM_API_C.dll')

# 设置机械臂版本（6 表示关节型）
dll.RM_API(6)

# 连接机械臂（根据你的实际 IP 修改）
ip = "192.168.1.18"
ip_bytes = bytes(ip, 'gbk')
ret = dll.Arm_Socket_Start(ip_bytes, 8080, 50)
if ret != 0:
    print(f"❌ 机械臂连接失败，错误码: {ret}")
    exit(1)
print("✅ 机械臂连接成功")

# ---------- 定义夹爪相关函数 ----------
def set_gripper_route(min_limit: int, max_limit: int) -> int:
    """设置夹爪行程（0-1000）"""
    dll.Set_Gripper_Route.argtypes = [ctypes.c_int, ctypes.c_int]
    dll.Set_Gripper_Route.restype = ctypes.c_int
    return dll.Set_Gripper_Route(min_limit, max_limit)

def set_gripper_pick_on(speed: int, force: int, block: bool = True, timeout: int = 10) -> int:
    """夹爪抓取
    speed: 1-1000
    force: 1-1000
    block: True 阻塞模式，False 非阻塞
    timeout: 阻塞模式超时（秒）
    """
    dll.Set_Gripper_Pick_On.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_int]
    dll.Set_Gripper_Pick_On.restype = ctypes.c_int
    return dll.Set_Gripper_Pick_On(speed, force, block, timeout)

def set_gripper_release(speed: int, block: bool = True, timeout: int = 10) -> int:
    """夹爪释放
    speed: 1-1000
    block: True 阻塞模式，False 非阻塞
    timeout: 阻塞模式超时（秒）
    """
    dll.Set_Gripper_Release.argtypes = [ctypes.c_int, ctypes.c_bool, ctypes.c_int]
    dll.Set_Gripper_Release.restype = ctypes.c_int
    return dll.Set_Gripper_Release(speed, block, timeout)

# ---------- 测试流程 ----------
print("设置夹爪行程（最小值 70，最大值 500）...")
ret = set_gripper_route(70, 500)
print(f"设置行程结果: {ret} (0 表示成功)")

time.sleep(1)

print("\n抓取（速度 300，力度 200，阻塞模式）...")
ret = set_gripper_pick_on(300, 200, block=True, timeout=5)
print(f"抓取结果: {ret} (0 表示成功)")

time.sleep(2)

print("\n释放（速度 300，阻塞模式）...")
ret = set_gripper_release(300, block=True, timeout=5)
print(f"释放结果: {ret} (0 表示成功)")

# 关闭连接（可选）
dll.Arm_Socket_Close()
print("\n测试完成")