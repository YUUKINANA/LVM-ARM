# This Python file uses the following encoding: utf-8

# if __name__ == "__main__":
    #     pass
import ctypes
import os

if __name__ == "__main__":
    CUR_PATH=os.path.dirname(__file__)
    dllPath=os.path.join(CUR_PATH,"RM_API_C.dll")
    pDll=ctypes.cdll.LoadLibrary(dllPath)

#   设置机械臂关节版本
    pDll.RM_API(6)
#   连接机械臂
    pResutl = pDll.Arm_Socket_Start("192.168.1.18",8080,200)
    print (pResutl)

    INPUT = ctypes.c_float * 6
    input = INPUT()
    input[0] = 0
    input[2] = 0
    input[3] = 0
    input[4] = 90
    input[5] = 0
    input[1] = 0
#   movej运动  关节二运动九十度
    pResutl = pDll.Movej_Cmd(input,50,50,1)
    print (pResutl)
