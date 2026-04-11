from ultralytics import YOLO
import cv2
import time
import os
from datetime import datetime

# 创建保存目录
video_dir = "runs/smart_video"       # 带框视频保存目录
dataset_dir = "runs/smart_dataset"   # 无框原图保存目录
os.makedirs(video_dir, exist_ok=True)
os.makedirs(dataset_dir, exist_ok=True)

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
out = None                  # 视频写入器
recording = False           # 是否正在录像
last_time = 0               # 上次检测时间
detect_interval = 1 / fps   # 检测间隔（0.2秒）
no_person_limit = 5         # 无人帧计数上限
no_person_count = 0         # 无人帧计数器

while True:
    # 读取摄像头帧
    ret, frame = cap.read()
    if not ret:
        break
    
    # 获取当前时间
    current_time = time.time()
    
    # 初始化带框图像（默认为原始帧）
    annotated_frame = frame.copy()
    
    # 控制检测频率（每0.2秒检测一次）
    if current_time - last_time >= detect_interval:
        # 执行YOLO检测（只检测人）
        results = model(frame, conf=0.4, classes=[0], verbose=False)
        
        # 更新最后检测时间
        last_time = current_time
        
        # 计算检测到的人数
        person_count = sum(len(r.boxes) for r in results)
        
        # 生成带框图像（用于显示和录像）
        annotated_frame = frame.copy()
        for r in results:
            annotated_frame = r.plot()  # 在副本上绘制检测框
        
        # 检测到人
        if person_count > 0:
            no_person_count = 0  # 重置无人计数器
            
            # 如果未在录像，则创建新视频文件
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
            
            # 写入带框帧到视频
            out.write(annotated_frame)
            
            #保存无框原图（数据集用）
            # 使用时间戳+毫秒确保文件名唯一
            img_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            img_path = os.path.join(dataset_dir, f"person_{img_timestamp}.jpg")
            cv2.imwrite(img_path, frame)  # 保存原始无框图像
            print(f"保存数据集图片: {img_path}")
        
        # 未检测到人
        else:
            no_person_count += 1
            
            # 如果正在录像且超过无人帧上限，则停止录像
            if recording and no_person_count > no_person_limit:
                out.release()
                recording = False
                print("停止录像")
    
    #实时显示带框画面（使用最新检测结果）
    cv2.imshow("YOLOv8 Detection", annotated_frame)
    
    # 按q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
if recording:
    out.release()
cap.release()
cv2.destroyAllWindows()