# Code Explanation: Real-Time PPE Detection with RF-DETR

## Purpose
This script reads frames from a webcam, runs a fine-tuned RF-DETR Medium model on each frame, and shows the frames with boxes and labels for safety gear (boots, vest, gloves, goggles, helmet) and their "no_" counterparts.

## Imports
- `cv2` (OpenCV): webcam capture, color conversion, display window.
- `rfdetr.RFDETRMedium`: the object-detection model.
- `supervision` (`sv`): draws boxes and labels on detections.
- `roboflow.Roboflow`: imported but not used in the loop.

## Model Loading
```python
model = RFDETRMedium(pretrain_weights=r'...\weights.pt')
predict = model.inference()
```
- Loads your fine-tuned weights from a local file.
- `model.inference()` creates a predictor object, stored in `predict`, that is used for every frame.

## Class Map
`CUSTOM_CLASSES` maps class IDs (1-12) to names such as `helmet` or `no_helmet`. It turns numeric IDs into readable labels.

## Webcam Setup
```python
cap = cv.VideoCapture(0)
```
- Opens camera 0 (default webcam).
- If it fails to open, the script prints `Error: 0.1` and exits.

## Main Loop
Each iteration:
1. `cap.read()` grabs a frame. On failure it prints `Error: 0.2` and stops.
2. `cv.cvtColor(..., COLOR_BGR2RGB)` converts the frame from BGR to RGB for the model.
3. `predict.predict(frame_rgb, threshold=0.5)` returns an `sv.Detections` object containing only detections with confidence of at least 0.5.
4. A list comprehension builds labels like `helmet 0.87` from each class ID and confidence.
5. `BoxAnnotator` draws the boxes, and `LabelAnnotator` draws the text labels.
6. `cv.imshow` shows the annotated frame.
7. Pressing `q` exits the loop.

## Cleanup
`cap.release()` frees the camera, and `cv.destroyAllWindows()` closes the window.
