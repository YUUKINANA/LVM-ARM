import dashscope
from dashscope import MultiModalConversation
import os

# 1. 替换为你的 API Key
dashscope.api_key = os.getenv('DASHSCOPE_API_KEY', '请替换为你的API Key')

# 2. 图片的绝对路径（注意：必须使用绝对路径）
image_path = r'D:\VLM\img_test\test1.png'   # 修改成你的图片实际路径

# 3. 构造请求
messages = [
    {
        "role": "user",
        "content": [
            {
                "image": f"file://{os.path.abspath(image_path)}"   # 自动转为绝对路径并加 file://
            },
            {
                "text": "图里有什么？请用中文详细描述。"
            }
        ]
    }
]

# 4. 调用模型
response = MultiModalConversation.call(
    model='qwen-vl-max',
    messages=messages
)

# 5. 打印结果
print(response['output']['choices'][0]['message']['content'][0]['text'])
