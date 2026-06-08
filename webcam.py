import cv2
from ultralytics import YOLO
import torch
from model import DecisionNet

model_ml = DecisionNet()
model_ml.load_state_dict(torch.load("models/decision_model.pth", map_location=torch.device('cpu')))
model_ml.eval()

# ---- WEBCAM ----
# Load pretrained YOLO model (small + fast)
model = YOLO("yolov8n.pt")
# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Run YOLO on frame
    results = model(frame)
    # Draw detections on frame
    annotated_frame = results[0].plot()
    
    # ---- PyTorch ML Model ----
    num_objects = len(results[0].boxes)
    x = torch.tensor([[float(num_objects)]], dtype=torch.float32)
    with torch.no_grad(): # No gradients needed for inference because model is already trained
        output = model_ml(x)
    decision = torch.argmax(output).item()
    # Overlay decision on frame
    label = ["SAFE", "CAUTIOUS", "STOP"][decision]
    
    cv2.putText(annotated_frame, f"Decision: {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show output
    cv2.imshow("YOLO Webcam + PyTorch Robot Vision", annotated_frame)
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
