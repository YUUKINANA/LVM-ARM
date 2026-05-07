"""
机械臂控制器 - 封装 RM_API_C.dll 的所有核心操作
支持: MoveJ(关节角) / MoveL(末端XYZ直线) / 夹爪 / 状态读取 / 相对移动

安全说明:
  - MoveL 速度参数 v 是百分比(1-100), 占末端最大线速度的百分比
  - 必须先调用 Set_Arm_Line_Speed 设置最大线速度, 然后 v 才生效
  - 默认设置为: 最大线速度 0.2m/s, 最大线加速度 0.5m/s²
  - v=10 时实际速度 ≈ 0.02m/s, 适合精密移动
"""
import ctypes
from ctypes import c_float, c_int, c_ubyte, c_bool, c_uint16, POINTER, Structure, CDLL
from typing import List, Optional, Tuple, Dict


class POSE(Structure):
    """机械臂末端位姿结构体"""
    _fields_ = [
        ("position", c_float * 3),       # X, Y, Z (米)
        ("orientation", c_float * 3),    # RX, RY, RZ (弧度)
    ]


class ArmController:
    """机械臂控制器"""

    # 末端垂直向下姿态（欧拉角弧度）
    DEFAULT_ORIENTATION = (3.14159, 0.0, 0.0)  # rx=π, ry=0, rz=0

    # 安全限制
    MAX_XYZ_RANGE = 1.0     # 单轴最大范围(米), 超出报警
    MIN_XYZ_RANGE = -0.5    # 单轴最小范围(米)
    MAX_SPEED_PERCENT = 30  # 最大速度百分比(1-100), 防止误操作

    def __init__(self, dll_path: str = './RM_API_C.dll',
                 ip: str = '192.168.1.18', port: int = 8080):
        self.connected = False
        self.socket_handle = None

        try:
            self.dll = CDLL(dll_path)
        except Exception as e:
            print(f"❌ 加载DLL失败: {e}")
            self.dll = None
            return

        self._setup_function_signatures()

        # 连接机械臂
        ip_bytes = bytes(ip, 'gbk')
        ret = self.dll.Arm_Socket_Start(ip_bytes, port, 50)
        if ret < 0:
            print(f"❌ 机械臂连接失败，错误码: {ret}")
            return

        self.connected = True
        self.socket_handle = ret  # 保存句柄（部分API可能需要）
        print(f"✅ 机械臂连接成功 ({ip}:{port}), 句柄={ret}")

        # 设置安全参数 - 这是避免突然移动的关键!
        self._configure_safe_motion_params()

    def _setup_function_signatures(self):
        """定义所有 DLL 函数签名"""
        dll = self.dll
        dll.RM_API(6)

        # === 基础运动 ===
        # int Movej_Cmd(float *joint, byte v, float r, bool block)
        dll.Movej_Cmd.argtypes = [POINTER(c_float * 6), c_ubyte, c_float, c_bool]
        dll.Movej_Cmd.restype = c_int

        # int Movel_Cmd(POSE pose, byte v, float r, bool block)
        dll.Movel_Cmd.argtypes = [POSE, c_ubyte, c_float, c_bool]
        dll.Movel_Cmd.restype = c_int

        # === 末端速度/加速度配置（安全关键！）===
        # int Set_Arm_Line_Speed(float speed, bool block)
        dll.Set_Arm_Line_Speed.argtypes = [c_float, c_bool]
        dll.Set_Arm_Line_Speed.restype = c_int

        # int Set_Arm_Line_Acc(float acc, bool block)
        dll.Set_Arm_Line_Acc.argtypes = [c_float, c_bool]
        dll.Set_Arm_Line_Acc.restype = c_int

        # === 状态读取 ===
        # int Get_Joint_Degree(float *joint)
        dll.Get_Joint_Degree.argtypes = [POINTER(c_float * 6)]
        dll.Get_Joint_Degree.restype = c_int

        # int Get_Current_Arm_State(float *joint, POSE *pose, uint16 *arm_err, uint16 *sys_err)
        dll.Get_Current_Arm_State.argtypes = [
            POINTER(c_float), POINTER(POSE), POINTER(c_uint16), POINTER(c_uint16)
        ]
        dll.Get_Current_Arm_State.restype = c_int

        # === 电源 ===
        # int Set_Arm_Power(int state)
        dll.Set_Arm_Power.argtypes = [c_int]
        dll.Set_Arm_Power.restype = c_int

        # === 急停 ===
        if hasattr(dll, 'Move_Stop_Cmd'):
            dll.Move_Stop_Cmd.argtypes = [c_bool]
            dll.Move_Stop_Cmd.restype = c_int

        # === 夹爪 ===
        if hasattr(dll, 'Set_Gripper_Pick_On'):
            dll.Set_Gripper_Pick_On.argtypes = [c_int, c_int, c_bool, c_int]
            dll.Set_Gripper_Pick_On.restype = c_int
        if hasattr(dll, 'Set_Gripper_Release'):
            dll.Set_Gripper_Release.argtypes = [c_int, c_bool, c_int]
            dll.Set_Gripper_Release.restype = c_int
        if hasattr(dll, 'Set_Gripper_Route'):
            dll.Set_Gripper_Route.argtypes = [c_int, c_int]
            dll.Set_Gripper_Route.restype = c_int

        # === 关闭连接 ===
        dll.Arm_Socket_Close.argtypes = []
        dll.Arm_Socket_Close.restype = None

    def _configure_safe_motion_params(self):
        """
        设置安全的速度和加速度参数
        在调用 MoveL/MoveJ 之前必须调用此函数!
        """
        if not self.connected:
            return

        try:
            # 设置末端最大线速度: 0.1 m/s (非常慢, 安全)
            # 后续 MoveL 的 v=10 时, 实际速度 = 0.1 * 10% = 0.01 m/s
            ret_speed = self.dll.Set_Arm_Line_Speed(c_float(0.1), True)
            if ret_speed == 0:
                print(f"✅ 设置末端最大线速度: 0.1 m/s")
            else:
                print(f"⚠️ 设置线速度失败,返回码={ret_speed}")

            # 设置末端最大线加速度: 0.3 m/s² (缓加速, 避免冲撞)
            ret_acc = self.dll.Set_Arm_Line_Acc(c_float(0.3), True)
            if ret_acc == 0:
                print(f"✅ 设置末端最大线加速度: 0.3 m/s²")
            else:
                print(f"⚠️ 设置线加速度失败,返回码={ret_acc}")
        except Exception as e:
            print(f"⚠️ 设置运动参数异常(可能是旧版DLL): {e}")

    def set_speed_profile(self, speed_percent: int = 10,
                          max_line_speed: float = 0.2,
                          max_line_acc: float = 0.5):
        """
        设置运动速度剖面

        Args:
            speed_percent: MoveL/MoveJ 的 v 参数(1-100)
            max_line_speed: 末端最大线速度(m/s)
            max_line_acc: 末端最大线加速度(m/s²)
        """
        if not self.connected:
            return

        speed_percent = max(1, min(speed_percent, self.MAX_SPEED_PERCENT))

        if hasattr(self.dll, 'Set_Arm_Line_Speed'):
            self.dll.Set_Arm_Line_Speed(c_float(max_line_speed), True)

        if hasattr(self.dll, 'Set_Arm_Line_Acc'):
            self.dll.Set_Arm_Line_Acc(c_float(max_line_acc), True)

        print(f"⚙️ 速度剖面: 最大线速度={max_line_speed}m/s, "
              f"线加速度={max_line_acc}m/s², MoveL v={speed_percent}%")

    # ==================== 关节角度控制 ====================

    def movej(self, angles: List[float], speed: int = 20,
              blend: int = 0, block: int = 1) -> int:
        """关节角度运动 (MoveJ)"""
        if not self.connected or self.dll is None:
            return -1
        arr = (c_float * 6)(*angles)
        return self.dll.Movej_Cmd(arr, speed, blend, block)

    def get_joint_angles(self) -> Optional[List[float]]:
        """获取当前关节角度"""
        if not self.connected or self.dll is None:
            return None
        arr = (c_float * 6)()
        ret = self.dll.Get_Joint_Degree(arr)
        if ret == 0:
            return [arr[i] for i in range(6)]
        return None

    # ==================== 末端XYZ控制 (核心) ====================

    def get_current_pose(self) -> Optional[Dict[str, float]]:
        """
        获取当前末端位姿
        返回: {x, y, z, rx, ry, rz, joint_angles: [6]}
        """
        if not self.connected or self.dll is None:
            return None

        joint = (c_float * 6)()
        pose = POSE()
        arm_err = c_uint16(0)
        sys_err = c_uint16(0)

        ret = self.dll.Get_Current_Arm_State(joint, ctypes.byref(pose),
                                              ctypes.byref(arm_err),
                                              ctypes.byref(sys_err))
        if ret != 0:
            return None

        return {
            'x': pose.position[0],
            'y': pose.position[1],
            'z': pose.position[2],
            'rx': pose.orientation[0],
            'ry': pose.orientation[1],
            'rz': pose.orientation[2],
            'joint_angles': [joint[i] for i in range(6)],
            'arm_error': arm_err.value,
            'sys_error': sys_err.value,
        }

    def _validate_xyz(self, x: float, y: float, z: float) -> bool:
        """
        验证 XYZ 坐标是否在安全范围内
        防止误操作导致机械臂撞到工作台或自身
        """
        ok = True
        if not (self.MIN_XYZ_RANGE <= x <= self.MAX_XYZ_RANGE):
            print(f"❌ X坐标超出安全范围({self.MIN_XYZ_RANGE}~{self.MAX_XYZ_RANGE}): {x}")
            ok = False
        if not (self.MIN_XYZ_RANGE <= y <= self.MAX_XYZ_RANGE):
            print(f"❌ Y坐标超出安全范围({self.MIN_XYZ_RANGE}~{self.MAX_XYZ_RANGE}): {y}")
            ok = False
        if not (self.MIN_XYZ_RANGE <= z <= self.MAX_XYZ_RANGE):
            print(f"❌ Z坐标超出安全范围({self.MIN_XYZ_RANGE}~{self.MAX_XYZ_RANGE}): {z}")
            ok = False
        # Z不能为负(不能低于地面/桌面)
        if z < 0:
            print(f"❌ Z坐标为负({z}), 机械臂不能移动到地面以下")
            ok = False
        if ok:
            print(f"✅ _validate_xyz 通过: ({x:.4f}, {y:.4f}, {z:.4f})")
        return ok

    def movel(self, x: float, y: float, z: float,
              rx: Optional[float] = None, ry: Optional[float] = None,
              rz: Optional[float] = None,
              speed_percent: int = 10, block: bool = True) -> int:
        """
        末端直线运动到指定 XYZ 坐标 (MoveL)

        安全特性:
          - 自动验证坐标范围
          - 使用安全的速度百分比(默认10%)
          - 保持当前姿态(如果未指定rx/ry/rz)

        Args:
            x, y, z: 目标位置(米)
            rx, ry, rz: 目标姿态(弧度), 不传则保持当前姿态
            speed_percent: 速度百分比 1-100 (默认10%, 安全低速)
            block: 是否阻塞等待

        Returns: 0=成功, -1=验证失败, 其他=错误码
        """
        if not self.connected or self.dll is None:
            return -1

        # 安全验证
        if not self._validate_xyz(x, y, z):
            return -1

        # 获取当前姿态作为默认值
        if rx is None or ry is None or rz is None:
            current = self.get_current_pose()
            if current is not None:
                rx = current['rx']
                ry = current['ry']
                rz = current['rz']
            else:
                rx, ry, rz = self.DEFAULT_ORIENTATION

        pose = POSE()
        pose.position = (c_float * 3)(x, y, z)
        pose.orientation = (c_float * 3)(rx, ry, rz)

        result = self.dll.Movel_Cmd(pose, speed_percent, 0.0, block)
        if result == 0:
            print(f"✅ MoveL: ({x:.3f}, {y:.3f}, {z:.3f}) @v={speed_percent}%")
        else:
            print(f"❌ MoveL 失败，返回码: {result}")
        return result

    def movel_relative(self, dx: float = 0, dy: float = 0, dz: float = 0,
                       speed_percent: int = 10, block: bool = True) -> int:
        """
        相对移动: 在当前 XYZ 基础上偏移 dx/dy/dz
        坐标系: X+前(北), Y+左(西), Z+上

        安全特性:
          - 检查目标位置是否在安全范围内
        """
        current = self.get_current_pose()
        if current is None:
            print("❌ 无法获取当前位姿")
            return -1

        return self.movel(
            current['x'] + dx,
            current['y'] + dy,
            current['z'] + dz,
            current['rx'], current['ry'], current['rz'],
            speed_percent, block
        )

    # ==================== 夹爪控制 ====================

    def gripper_pick(self, speed: int = 300, force: int = 200,
                     block: bool = True, timeout: int = 5) -> int:
        """夹爪抓取"""
        if not hasattr(self.dll, 'Set_Gripper_Pick_On'):
            return -1
        return self.dll.Set_Gripper_Pick_On(speed, force, block, timeout)

    def gripper_release(self, speed: int = 300,
                        block: bool = True, timeout: int = 5) -> int:
        """夹爪释放"""
        if not hasattr(self.dll, 'Set_Gripper_Release'):
            return -1
        return self.dll.Set_Gripper_Release(speed, block, timeout)

    def gripper_set_route(self, min_val: int, max_val: int) -> int:
        """设置夹爪行程 (0-1000)"""
        if not hasattr(self.dll, 'Set_Gripper_Route'):
            return -1
        return self.dll.Set_Gripper_Route(min_val, max_val)

    # ==================== 系统控制 ====================

    def set_power(self, state: int) -> int:
        """设置电源: 0=断电, 1=上电"""
        return self.dll.Set_Arm_Power(state)

    def stop_move(self):
        """急停"""
        if hasattr(self.dll, 'Move_Stop_Cmd'):
            print("⚠️ 发送急停指令")
            self.dll.Move_Stop_Cmd(True)

    def safe_shutdown(self):
        """安全关闭: 先回零再断电"""
        if not self.connected:
            return
        print("安全关闭: 回零中...")
        ret = self.movej([0, 0, 0, 0, 0, 0], speed=20, block=1)
        if ret == 0:
            print("回零完成，断电...")
            self.set_power(0)
            print("✅ 机械臂已安全关闭")
        else:
            print("⚠️ 回零失败，直接断电")
            self.set_power(0)

    def close(self):
        """关闭连接"""
        if self.dll:
            self.dll.Arm_Socket_Close()
            print("✅ 机械臂连接已关闭")
