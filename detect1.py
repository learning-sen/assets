from ultralytics import YOLO
import cv2
model = YOLO('yolov8n.pt')
results = model('bus.jpg',conf=0.40)
annotated_img = results[0].plot()
cv2.imwrite('result.jpg', annotated_img)
print('检测完成！结果已保存为 result.jpg')