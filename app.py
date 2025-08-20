# app.py - Backend WebSocket Server for Object Detection
import asyncio
import websockets
import json
import cv2
import numpy as np
import base64
import traceback
import os
import time
import hashlib
from ultralytics import YOLO
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Arabic translations
labels_ar = {
    "person": "شخص",
    "cell phone": "موبايل",
    "bottle": "إزازة",
    "laptop": "لابتوب",
    "tv": "تليفزيون",
    "car": "عربية",
    "chair": "كرسي",
    "cup": "كوب",
    "book": "كتاب",
    "keyboard": "كيبورد",
}

# Load YOLO model
MODEL_NAME = "yolov8n.pt"
CONF = 0.50
MIN_AREA = 1400
DISTANCE_CONSTANT = 8000.0
MAX_MODEL_DIM = 640

print("Loading YOLO model...")
model = YOLO(MODEL_NAME)
print("Model loaded successfully!")

# Object detection function
def detect_objects(frame):
    try:
        h0, w0 = frame.shape[:2]
        scale = 1.0
        if max(w0, h0) > MAX_MODEL_DIM:
            scale = MAX_MODEL_DIM / float(max(w0, h0))
            frame_small = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)))
        else:
            frame_small = frame

        results = model(frame_small, conf=CONF)[0]
        
        detections = []
        for box in results.boxes:
            conf_val = float(box.conf[0])
            if conf_val < CONF:
                continue

            x1s, y1s, x2s, y2s = [int(v) for v in box.xyxy[0]]
            
            if scale != 1.0:
                x1 = int(x1s / scale)
                y1 = int(y1s / scale)
                x2 = int(x2s / scale)
                y2 = int(y2s / scale)
            else:
                x1, y1, x2, y2 = x1s, y1s, x2s, y2s

            area = (x2 - x1) * (y2 - y1)
            if area < MIN_AREA:
                continue

            cls_idx = int(box.cls[0])
            label_en = model.names[cls_idx]
            arabic = labels_ar.get(label_en, label_en)
            
            bbox_h = (y2 - y1)
            
            detections.append({
                "class": label_en,
                "class_ar": arabic,
                "confidence": conf_val,
                "bbox": [x1, y1, x2, y2],
                "area": area
            })
            
        return detections
    except Exception as e:
        print("Detection error:", e)
        traceback.print_exc()
        return []

# Estimate distance function
def estimate_distance_m(bbox_height_px):
    if bbox_height_px <= 0:
        return None
    return DISTANCE_CONSTANT / float(bbox_height_px)

# WebSocket server
connected_clients = set()

async def handle_client(websocket, path):
    # Allow connections from any origin (for mobile app)
    connected_clients.add(websocket)
    print("Client connected")
    
    try:
        async for message in websocket:
            try:
                # Parse the incoming message
                data = json.loads(message)
                frame_id = data.get("frame_id", 0)
                image_data = data.get("image", "")
                
                # Decode base64 image
                img_bytes = base64.b64decode(image_data)
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    await websocket.send(json.dumps({
                        "error": "Failed to decode image",
                        "frame_id": frame_id
                    }))
                    continue
                
                # Run object detection
                detections = detect_objects(frame)
                
                # Add distance estimation
                for detection in detections:
                    bbox_height = detection["bbox"][3] - detection["bbox"][1]
                    distance = estimate_distance_m(bbox_height)
                    detection["distance"] = distance
                
                # Prepare response
                response = {
                    "frame_id": frame_id,
                    "detections": detections,
                    "timestamp": time.time()
                }
                
                # Send response back to client
                await websocket.send(json.dumps(response))
                
            except Exception as e:
                print("Error processing frame:", e)
                error_response = {
                    "error": str(e),
                    "frame_id": data.get("frame_id", 0) if 'data' in locals() else 0
                }
                await websocket.send(json.dumps(error_response))
                
    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected")
    finally:
        connected_clients.remove(websocket)

async def main():
    port = int(os.getenv("PORT", 8765))
    # Allow connections from any origin for mobile app compatibility
    server = await websockets.serve(
        handle_client, 
        "0.0.0.0", 
        port,
        ping_interval=20,  # Keep connection alive
        ping_timeout=20,
        max_size=10*1024*1024  # 10MB max message size for images
    )
    print(f"WebSocket server started on ws://0.0.0.0:{port}")
    await server.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())