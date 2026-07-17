import cv2
import torch
import numpy as np

model_type = "MiDaS_small"
midas = torch.hub.load("intel-isl/MiDaS", model_type)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Using device: {device}")
midas = midas.to(device)  # type: ignore
midas.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform if model_type == "MiDaS_small" else midas_transforms.dpt_transform

cap = cv2.VideoCapture(0)

# --- SETTINGS FOR SAFETY ZONE ---
# Threshold: 0-255. Higher means the object must be closer to trigger the warning.
DANGER_THRESHOLD = 200 
ZONE_SIZE = 0.5 # Central 30% of the screen

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()
    depth_map = cv2.normalize(depth_map, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # --- SAFETY ZONE LOGIC ---
    h, w = depth_map.shape
    # Define box coordinates (Center of screen)
    start_x, start_y = int(w * (0.5 - ZONE_SIZE/2)), int(h * (0.5 - ZONE_SIZE/2))
    end_x, end_y = int(w * (0.5 + ZONE_SIZE/2)), int(h * (0.5 + ZONE_SIZE/2))
    
    # Crop the depth map to just the safety zone and calculate average "closeness"
    safety_zone = depth_map[start_y:end_y, start_x:end_x]
    avg_closeness = np.mean(safety_zone)

    # Determine Safety Level
    if avg_closeness > DANGER_THRESHOLD:
        status_text = "!!! DANGER: OBJECT NEAR !!!"
        box_color = (0, 0, 255) # Red in BGR
    elif avg_closeness > (DANGER_THRESHOLD * 0.7):
        status_text = "WARNING: APPROACHING"
        box_color = (0, 165, 255) # Orange
    else:
        status_text = "PATH CLEAR"
        box_color = (0, 255, 0) # Green

    # --- VISUALIZATION ---
    depth_map_color = cv2.applyColorMap(depth_map, cv2.COLORMAP_MAGMA)
    
    # Draw the Safety Zone box on the original frame
    cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), box_color, 3)
    cv2.putText(frame, status_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, box_color, 3)
    
    combined = np.hstack((frame, depth_map_color))
    cv2.imshow('Monocular Depth Estimation ', combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()