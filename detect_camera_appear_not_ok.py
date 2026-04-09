from ultralytics import YOLO
import cv2
import time
import os
from datetime import datetime

# 创建保存目录
save_dir = "runs/smart_record"
os.makedirs(save_dir, exist_ok=True)

# 加载模型
model = YOLO("yolov8n.pt")

# 打开摄像头
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1020)

# 获取视频参数
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = 5

# 视频写入器（初始为空）
out = None
recording = False

# 没人时的最大容忍帧数（约 1 秒）
no_person_limit = 50
no_person_count = 0

# 控制检测频率
last_time = 0
detect_interval = 0.2  # 每 0.5 秒检测一次（2 帧/秒）

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # 当前时间
    current_time = time.time()

    # YOLO 推理（只检测人）
    if current_time - last_time > detect_interval:
        results = model(frame, conf=0.4, classes=[0], verbose=False) # 只检测人
        last_time = current_time
    else:
        results = []  # 跳过检测

    person_count = 0
    for r in results:
        person_count = len(r.boxes)
        frame = r.plot()

    # 如果检测到人
    if person_count > 0:
        no_person_count = 0

        # 如果没有在录像，则新建文件
        if not recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(save_dir, f"person_{timestamp}.mp4")
            out = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            recording = True
            print("开始录像:", save_path)

        out.write(frame)

    else:
        no_person_count += 1

        # 超过阈值，停止录像
        if recording and no_person_count > no_person_limit:
            out.release()
            recording = False
            print("停止录像")

    cv2.imshow("Smart Record", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
if recording:
    out.release()
cap.release()
cv2.destroyAllWindows()