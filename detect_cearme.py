from ultralytics import YOLO
import cv2
import time   # 用于控制检测频率

# 加载模型
model = YOLO("yolov8s.pt")  # 可换成 yolov8n.pt 微 / yolov8m.pt 中

# 打开摄像头
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# 设置视频保存参数
fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # 视频编码
fps = 20                                   # 帧率
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 创建 VideoWriter 对象
out = cv2.VideoWriter(
    "yolov8_output.mp4",
    fourcc,
    fps,
    (frame_width, frame_height)
)

# 5. 控制检测频率
last_time = 0
detect_interval = 0.5  # 每 0.5 秒检测一次（2 帧/秒）

while True:
    ret, frame = cap.read()
    if not ret:
        print("无法读取摄像头")
        break

    # 当前时间
    current_time = time.time()

    # 控制检测频率
    if current_time - last_time > detect_interval:
        results = model(frame, conf=0.4, classes=[0])  # 只检测人
        last_time = current_time
    else:
        results = []  # 跳过检测

    # 7. 绘制检测结果
    for r in results:
        frame = r.plot()  # 在原图上画框

    # 8. 保存视频帧
    out.write(frame)

    # 9. 显示画面,必须先点击窗口，再按 q 才能退出
    cv2.imshow("YOLOv8 Camera", frame)

    # 按 q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("检测到 q，退出程序")
        break

# 10. 释放资源
cap.release()
out.release()          #一定要释放视频写入器
cv2.destroyAllWindows()

print("程序结束，视频已保存为 yolov8_output.mp4")