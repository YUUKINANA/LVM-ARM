# VLM + 机械臂 控制平台

基于视觉语言模型（VLM）的机械臂智能控制系统。使用通义千问 Qwen-VL-Max 进行视觉识别，结合睿尔曼（RealMan）机械臂实现目标定位与抓取。

## 环境要求

- Python 3.8+
- Orbbec Femto Bolt 深度相机（可选，支持无相机调试模式）
- 睿尔曼 RM 系列机械臂（可选，支持无机械臂调试模式）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

本项目使用阿里云 DashScope（通义千问）API。在启动前需要设置环境变量：

```bash
# Windows (CMD)
set DASHSCOPE_API_KEY=你的API Key

# Windows (PowerShell)
$env:DASHSCOPE_API_KEY="你的API Key"
```

> 如果没有 API Key，请前往 [DashScope 控制台](https://dashscope.aliyun.com) 申请。

### 3. 启动服务

```bash
# 方式一：直接运行脚本
python web.py

# 方式二：使用 uvicorn 启动
python -m uvicorn web:app --reload --host 0.0.0.0 --port 8000

# 方式三：双击 run.bat
```

启动后浏览器打开 http://localhost:8000

## 功能说明

### 主界面

左侧面板提供以下控制功能：

| 功能 | 说明 |
|------|------|
| **相机画面** | 实时显示 Orbbec 相机画面 |
| **VLM 对话** | 输入文字描述，VLM 分析画面内容 |
| **场景查询** | 输入"图里有什么"，自动检测并标注画面中的物体 |
| **目标移动** | 输入"移动到xxx上方"，机械臂自动移动到指定物体 |
| **机械臂控制** | 六轴关节角度控制（+/- 按钮） |
| **末端移动** | 前后左右上下相对移动控制 |
| **预设位置** | 保存/调用机械臂预设位置 |
| **手眼标定** | 像素坐标到机械臂坐标的标定工具 |

### 常用指令

```
"图里有什么"                 → 检测并标注画面中所有物体
"移动到100筹码上方"          → 移动机械臂到指定物体
"向前移动5cm"               → 相对移动
"回到预设1"                 → 移动到预设位置
"保存当前位置为预设1"         → 保存预设
```

## 项目结构

```
D:\VLM\
├── web.py                 # Web 服务主程序（FastAPI）
├── main.py                # 桌面 GUI 程序（Tkinter）
├── run.bat                # 启动脚本
├── requirements.txt       # Python 依赖
│
├── arm/                   # 机械臂控制模块
│   ├── controller.py      # ArmController 核心控制
│   ├── calibration.py     # 手眼标定
│   ├── command_parser.py  # 自然语言指令解析
│   └── handeye_calibrator.py
│
├── templates/
│   └── index.html         # 前端页面
│
├── python/api/            # 睿尔曼机械臂 SDK
│
├── img_test/              # 测试图片
└── Log/                   # 日志
```

## 常见问题

**Q: 连接不上机械臂？**
A: 检查机械臂电源和网线连接。默认 IP 为 `192.168.1.18:8080`，可在 `arm/controller.py` 中修改。

**Q: 相机无法启动？**
A: 服务会自动回退到无相机模式，此时可以使用本地图片进行 VLM 测试。

**Q: VLM 无法识别？**
A: 确认已正确设置 `DASHSCOPE_API_KEY` 环境变量，并且账户有足够的调用额度。

## 技术栈

- **后端**: FastAPI + Python
- **前端**: HTML + Tailwind CSS + JavaScript
- **机械臂**: 睿尔曼 RM 系列（RM_API_C.dll）
- **相机**: Orbbec Femto Bolt（pyorbbecsdk）
- **VLM**: Qwen-VL-Max（阿里云 DashScope）
