with open('D:/VLM/web.py', 'r', encoding='utf-8') as f:
    data = f.read()

# Fix safe_shutdown and emergency_power_off
old_safe = '''@app.post("/arm/safe_shutdown")
async def arm_safe_shutdown():
    if arm is None:
        raise HTTPException(status_code=503, detail="机械臂未初始化")
    try:
        ret = arm.movej([0, 0, 0, 0, 0, 0], speed=20, blend=0, block=1)
        if ret != 0:
            return {"success": False, "error": "回零失败", "return_code": ret}
        ret_power = arm.set_power(0)
        return {"success": ret_power == 0, "return_code": ret_power}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"安全关闭失败: {str(e)}")'''

new_safe = '''@app.post("/arm/safe_shutdown")
async def arm_safe_shutdown():
    if arm is None:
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
        raise HTTPException(status_code=500, detail=f"安全关闭失败: {str(e)}")'''

old_emergency = '''@app.post("/arm/emergency_power_off")
async def arm_emergency_power_off():
    if arm is None:
        raise HTTPException(status_code=503, detail="机械臂未初始化")
    try:
        ret = arm.set_power(0)
        return {"success": ret == 0, "return_code": ret}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"紧急断电失败: {str(e)}")'''

new_emergency = '''@app.post("/arm/emergency_power_off")
async def arm_emergency_power_off():
    if arm is None:
        raise HTTPException(status_code=503, detail="机械臂未初始化")
    try:
        if arm is not None:
            ret = arm.set_power(0)
            return {"success": ret == 0, "return_code": ret}
        return {"success": False}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"紧急断电失败: {str(e)}")'''

data = data.replace(old_safe, new_safe)
data = data.replace(old_emergency, new_emergency)

with open('D:/VLM/web.py', 'w', encoding='utf-8') as f:
    f.write(data)

print('Done')
