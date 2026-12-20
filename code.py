import cv2 as cv
from roboflow import Roboflow
from rfdetr import RFDETRMedium
import supervision as sv

model = RFDETRMedium(pretrain_weights= r'C:\Users\siwel\OneDrive\Documents\MEGA\code\odd\roboflow\inference_sdk\weights.pt')
predict = model.inference()

CUSTOM_CLASSES =  {
                    1: "boots",
                    2: "construction_vest",
                    3: "3",
                    4: "gloves",
                    5: "googles",
                    6: "helmet",
                    7: "no_boots",
                    8: "no_gloves",
                    9: "no_googles",
                    10: "no_helmet",
                    11: "no_construction_vest",
                    12: 'Person'
                    }

file = r''

cap = cv.VideoCapture(0)

if not cap.isOpened():
    print('Error: 0.1')
    exit()
    
    
frame_count = 0

while True:
    
    success, frame = cap.read()
    
    if not success:
        print('Error: 0.2') 
        break
    
    frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

    detections = predict.predict(frame_rgb, threshold=0.5)

    labels = [
                f'{CUSTOM_CLASSES.get(int(class_id), f"class_{class_id}")} {conf:.2f}'
                for class_id, conf in zip(detections.class_id, detections.confidence)
    ]

    annotation_frame = sv.BoxAnnotator().annotate(frame_rgb.copy(), detections)
    annotation_frame = sv.LabelAnnotator().annotate(annotation_frame, detections, labels)

    cv.imshow('', annotation_frame)
    
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
    
    
cap.release()
cv.destroyAllWindows()
