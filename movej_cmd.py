import ctypes
from ctypes import *
import math
import threading
import os

pDll=CDLL('./RM_API_C.dll')#使用ctypes库中的cdll函数加载名为RM_API_C.dll的动态链接库
#   设置机械臂关节版本
pDll.RM_API(6)
#   连接机械臂
ip="192.168.1.18"
ip=bytes(ip,'gbk')#将ip转换为gbk编码的字节序列，以确保在与机械臂的接口进行通信时，字符串能被正确识别
pResult = pDll.Arm_Socket_Start(ip,8080,50)  #连接机械臂
if pResult==0:
    print('连接成功')
else:
    print('未连接')

###############################################################################
def SpaceRun(i1,i2,i3,i4,i5,i6):
    INPUT = ctypes.c_float * 6#定义一个INPUT类型，表示包含6个float类型元素的数组
    input = INPUT()
    input[0] = i1 # 整体的机械身扭动角度 正表示---逆时针转动
    input[1] = i2  # RM大关节转动 正表示---朝南
    input[2] = i3  # RM中关节转动
    input[3] = i4 # RM小关节下的区域扭动角度
    input[4] = i5  # RM小关节转动
    input[5] = i6  # 顶部区域扭动角度
    # movej运动
    pResutl = pDll.Movej_Cmd(input,20,0,1) #Movej_cmd(角度数组,速度比例1-100,轨迹交融半径,阻塞 0 or 1)
    print('success')
    return pResutl
SpaceRun(90,0,90,0,90,30)
#SpaceRun(60,30,20,-10,60,0)
#SpaceRun(-100,0,110,0,60,110)
