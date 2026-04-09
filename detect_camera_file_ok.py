# 1. 导入所需库
from ultralytics import YOLO   # YOLOv8 模型
import cv2                      # OpenCV 图像处理
import time                     # 控制检测频率
import os                       # 文件路径处理
from datetime import datetime   # 生成时间戳


# 2. 创建保存目录（如果不存在就自动创建）
save_dir = "runs/video"         # 你想要保存视频的目录
os.makedirs(save_dir, exist_ok=True)

# 3. 生成不重复的文件名（时间戳）
# 格式示例：detect_20260121_143512.mp4
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
save_path = os.path.join(
    save_dir,
    f"detect_{timestamp}.mp4"
)

# 4. 加载 YOLOv8 模型
model = YOLO("yolov8s.pt")  # 可换成 yolov8n.pt 微型 / yolov8m.pt 中型

# 5. 打开摄像头
# 0,1 = 笔记本摄像头，2 = USB 摄像头 ，根据实际情况测试
cap = cv2.VideoCapture(2)

# 设置摄像头分辨率（可选）
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1980)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1020)


# 6. 获取摄像头参数，用于视频保存
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = 5  # 保存视频的帧率


# 7. 创建视频写入器
fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # MP4 编码
out = cv2.VideoWriter(
    save_path,
    fourcc,
    fps,
    (frame_width, frame_height)
)
print(f"视频将保存到：{save_path}")


# 8. 控制检测频率
last_time = 0
detect_interval = 0.5  # 每 0.5 秒检测一次


# 9. 主循环
while True:
    ret, frame = cap.read()
    if not ret:
        print("无法读取摄像头")
        break

    current_time = time.time()

    # 10. 按时间间隔进行检测
    if current_time - last_time > detect_interval:
        results = model(frame,stream=True, conf=0.4)  # 只检测人
        last_time = current_time
    else:
        results = []

    # 11. 绘制检测结果
    for r in results:
        frame = r.plot()
    
    # 12. 写入视频文件
    out.write(frame)

    # 13. 显示画面
    # 点击窗口后再按 q 才能退出
    cv2.imshow("YOLOv8 Camera", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("检测到 q，退出程序")
        break

# 14. 释放资源
cap.release()
out.release()               # 释放视频写入器
cv2.destroyAllWindows()

print(f"视频已成功保存至：{save_path}")