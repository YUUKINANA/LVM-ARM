import cv2
import base64
from dashscope import MultiModalConversation

# ================= 配置区域 =================
# 请替换为你的真实 API Key
DASHSCOPE_API_KEY = "请替换为你的API Key"
# 使用的模型名称
MODEL_NAME = "qwen-vl-max"
# 摄像头设备索引（0 通常为内置摄像头）
CAMERA_INDEX = 0
# 捕获图片后是否立即退出（True: 拍一张就退出，False: 连续拍摄直到按q键）
SINGLE_SHOT = True
# ===========================================

def capture_frame(cap):
    """从摄像头捕获一帧图像，并返回 base64 编码的 JPEG 字符串"""
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("无法从摄像头读取图像")
    # 可选：缩小图像尺寸以加快传输（注释掉则保持原始尺寸）
    # frame = cv2.resize(frame, (640, 480))
    _, buffer = cv2.imencode('.jpg', frame)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

def ask_qwen(image_base64, user_question="图里有什么？"):
    """调用 Qwen-VL-Max 模型，传入图像和问题，返回模型回答"""
    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"data:image/jpeg;base64,{image_base64}"},
                {"text": user_question}
            ]
        }
    ]
    try:
        response = MultiModalConversation.call(
            model=MODEL_NAME,
            messages=messages,
            api_key=DASHSCOPE_API_KEY   # 也可以在环境变量中设置
        )
        # 解析返回的文本
        answer = response['output']['choices'][0]['message']['content'][0]['text']
        return answer
    except Exception as e:
        return f"调用模型时出错: {e}"

def main():
    # 打开摄像头
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("错误：无法打开摄像头，请检查设备索引或驱动。")
        return

    print("摄像头已启动。")

    if SINGLE_SHOT:
        # 单次拍摄模式
        print("正在拍摄一张图片...")
        try:
            img_base64 = capture_frame(cap)
            print("正在调用 Qwen 模型...")
            answer = ask_qwen(img_base64)
            print("\n模型回答：")
            print(answer)
        except Exception as e:
            print(f"处理失败: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
    else:
        # 连续拍摄模式（按 q 键退出，并询问是否发送当前画面）
        print("按 'q' 键退出，按 's' 键发送当前画面给模型")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow("Webcam - Press 's' to ask, 'q' to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # 对当前帧编码并提问
                _, buffer = cv2.imencode('.jpg', frame)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                print("\n正在分析图片...")
                answer = ask_qwen(img_base64)
                print("模型回答：")
                print(answer)
                print("\n继续实时显示，可再次按 's' 发送新画面。")
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
