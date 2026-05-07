"""
VLM 指令解析与 Prompt 管理
"""
import re
from typing import Optional, Tuple, Dict, Any

VLM_SYSTEM_PROMPT = """你是一个机械臂视觉控制助手，相机固定垂直俯拍桌面。

你的能力：
- 回答关于画面内容的自由问题
- 根据用户指令识别目标物体并返回像素坐标

当用户要求移动到某个物体或位置时，输出格式（仅两行）：
目标: [物体名称/描述]
位置: (像素坐标u, 像素坐标v)

对于复杂指令（如"移动到A和B连线的中点"），请计算后输出坐标。
找不到目标时只输出：未找到

其他情况自由回答。
"""

VLM_MOVE_PROMPT = """请分析图像，找到目标并输出其像素坐标。

图像尺寸 {w}x{h}，左上角(0,0)。

输出格式（仅两行）：
目标: [物体名称]
位置: (像素坐标u, 像素坐标v)

找不到时只输出：未找到
"""


def parse_movement_command(user_message: str) -> Dict[str, Any]:
    """
    解析用户消息中的移动意图
    """
    result = {
        "has_movement": False,
        "movement_type": "none",
        "target_object": "",
        "relative": {"dx": 0, "dy": 0, "dz": 0},
        "preset_id": 0,
        "need_vlm": False,
        "original": user_message,
    }

    direction_map = {
        '左': ('x', -1), '右': ('x', 1),
        '前': ('y', 1), '后': ('y', -1),
        '上': ('z', 1), '下': ('z', -1),
        '东': ('x', 1), '西': ('x', -1),
        '南': ('y', -1), '北': ('y', 1),
    }

    # === 0. 预设 / 撤销 ===
    m = re.search(r'(?:回到|去|到)?\s*预设\s*位置?\s*(\d+)', user_message)
    if m:
        result["has_movement"] = True
        result["movement_type"] = "preset"
        result["preset_id"] = int(m.group(1))
        return result

    if any(kw in user_message for kw in ['上一个位置', '返回上一步', '撤销', '撤回']):
        result["has_movement"] = True
        result["movement_type"] = "go_back"
        return result

    # === 1. 相对移动 ===
    patterns = [
        r'往([左右前后上下])\s*移动\s*(\d+\.?\d*)\s*(厘米|cm)?',
        r'([左右前后上下])\s*移\s*(\d+\.?\d*)\s*(厘米|cm)?',
        r'([上下左右前后])\s*(?:抬|移|降|升)\s*(\d+\.?\d*)\s*(厘米|cm)?',
    ]
    for pat in patterns:
        m = re.search(pat, user_message)
        if m:
            direction = m.group(1)
            distance = float(m.group(2)) / 100.0
            axis, sign = direction_map.get(direction, ('x', 1))
            result["has_movement"] = True
            result["movement_type"] = "relative"
            result["relative"][f"d{axis}"] = sign * distance
            return result

    # === 2. 抓取/移动到某物体 ===
    obj_patterns = [
        r'(?:抓取|拿起|夹取|取|拿)\s*(?:那个|这个)?\s*(.+?)(?:\s*$|，|。|！)',
        r'(?:移动到|移到|去)\s*(?:那个|这个)?\s*(.+?)(?:\s*$|，|。|！)',
        r'到\s*(.+?)\s*(?:的?上方|的?上面|那里)',
        r'(?:移动|走)\s*到\s*(.+?)(?:\s*$|，|。|！)',
    ]
    for pat in obj_patterns:
        m = re.search(pat, user_message)
        if m:
            target = m.group(1).strip()
            if target and target not in ['那里', '这里', '那', '这']:
                result["has_movement"] = True
                result["movement_type"] = "to_object"
                result["target_object"] = target
                result["need_vlm"] = True
                return result

    # === 3. 场景探索 ===
    if any(kw in user_message for kw in ['什么', '有哪些', '有什么', '在哪', '看见']):
        result["need_vlm"] = True

    return result


def extract_coordinates_from_vlm(vlm_reply: str) -> Optional[Tuple[int, int, str]]:
    """从 VLM 回复中提取像素坐标"""
    m = re.search(r'位置\s*[:：]\s*[（(]\s*(\d+)\s*[,，]\s*(\d+)\s*[)）]', vlm_reply)
    if not m:
        return None
    u, v = int(m.group(1)), int(m.group(2))
    target = ""
    tm = re.search(r'目标\s*[:：]\s*(.+)', vlm_reply)
    if tm:
        target = tm.group(1).strip()
    return u, v, target
