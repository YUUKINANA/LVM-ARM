with open('D:/VLM/web.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Add draw_detections_on_vlm function after draw_detections
marker = "annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)\n    return annotated\n\n\n@app.on_event"
if marker in content:
    new_func = """annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return annotated


def draw_detections_on_vlm(frame, objects, vlm_w, vlm_h):
    '''Draw VLM-space boxes on original image for debug'''
    from PIL import Image, ImageDraw, ImageFont
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    colors = [(255,0,0), (0,200,0), (0,0,255), (255,200,0), (255,0,200), (0,200,200)]
    fp = 'C:/Windows/Fonts/msyh.ttc'
    fs = ImageFont.truetype(fp, 24)
    fm = ImageFont.truetype(fp, 30)

    for i, obj in enumerate(objects):
        x1, y1, x2, y2 = obj["box"]
        cb = (colors[i%6][2], colors[i%6][1], colors[i%6][0])
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), cb, 3)
        cv2.circle(annotated, (cx, cy), 6, cb, -1)

    img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)

    for i, obj in enumerate(objects):
        x1, y1, x2, y2 = obj["box"]
        cr = colors[i%6]
        cx, cy = (x1+x2)//2, (y1+y2)//2
        draw.text((cx+8, cy-10), f"#{i+1} {obj['name']}", font=fs, fill=cr)
        draw.text((x1, max(y2+5,10)), f"VLM:({cx},{cy})", font=fs, fill=(255,255,0))

    info = f"VLM空间 {vlm_w}x{vlm_h} | 原始图像 {w}x{h} | 缩放比 {w/vlm_w:.3f}x{h/vlm_h:.3f}"
    draw.rectangle([(0,0),(w,50)], fill=(0,0,0))
    draw.text((16,10), info, font=fm, fill=(255,255,255))

    annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return annotated


@app.on_event"""

    content = content.replace(marker, new_func, 1)

    import ast
    try:
        ast.parse(content)
        print('Syntax OK')
    except SyntaxError as e:
        print(f'Syntax error: {e}')

    with open('D:/VLM/web.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('Written OK')
else:
    print('Marker not found!')
