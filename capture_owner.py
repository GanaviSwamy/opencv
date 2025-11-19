import cv2
import os

"""
Simple helper to capture and save an owner photo from your webcam.
Usage:
  & C:/opencvApp/myenv/Scripts/python.exe C:/opencvApp/capture_owner.py

Press 's' to save the current frame to 'owner/owner.jpg'. Press 'q' to quit.
"""

base_dir = os.path.dirname(os.path.abspath(__file__))
owner_dir = os.path.join(base_dir, "owner")
os.makedirs(owner_dir, exist_ok=True)
owner_path = os.path.join(owner_dir, "owner.jpg")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: cannot open camera. Ensure your camera is connected and not in use by another app.")
    raise SystemExit(1)

print("Camera opened. Press 's' to save current frame as owner image, 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: failed to read from camera")
        break

    cv2.imshow('Capture Owner (press s to save)', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        success = cv2.imwrite(owner_path, frame)
        if success:
            print(f"Saved owner image to: {owner_path}")
        else:
            print(f"Failed to write image to: {owner_path}")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
