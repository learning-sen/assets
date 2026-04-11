from ultralytics import YOLO
import cv2
import time
import os
from datetime import datetime

# 创建保存目录
video_dir = "runs/smart_video"
image_dir = "runs/smart_image"
os.makedirs(video_dir, exist_ok=True)
os.makedirs(image_dir, exist_ok=True)

# 加载模型
model = YOLO("yolov8n.pt")

# 打开摄像头
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1020)

# 视频参数
fps = 5
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 状态变量
out = None
recording = False
last_time = 0
detect_interval = 1 / fps  # 0.2 秒一帧

no_person_limit = 5
no_person_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()

    # 控制检测频率（5fps）
    if current_time - last_time < detect_interval:
        continue

    last_time = current_time

    # YOLO 推理
    results = model(frame, conf=0.4, classes=[0], verbose=False)

    person_count = 0
    for r in results:
        person_count = len(r.boxes)
        frame = r.plot()

    # 检测到人
    if person_count > 0:
        no_person_count = 0

        # 开始录像
        if not recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_path = os.path.join(video_dir, f"person_{timestamp}.mp4")
            out = cv2.VideoWriter(
                video_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )
            recording = True
            print("开始录像:", video_path)

        # 只写入“检测帧”
        out.write(frame)

        # 保存独立照片
        image_name = f"person_{timestamp}_{int(current_time)}.jpg"
        image_path = os.path.join(image_dir, image_name)
        cv2.imwrite(image_path, frame)

    else:
        no_person_count += 1

        if recording:
            # 不写无人帧
            if no_person_count > no_person_limit:
                out.release()
                recording = False
                print("停止录像")

    cv2.imshow("Smart Record", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if recording:
    out.release()
cap.release()
cv2.destroyAllWindows()