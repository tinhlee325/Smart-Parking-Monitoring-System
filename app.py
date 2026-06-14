from flask import Flask, render_template, jsonify, request, send_file
from flask_cors import CORS
import cv2
import torch
from ultralytics import YOLO
import numpy as np
import json
import threading
import time
from datetime import datetime
from pathlib import Path
import io
from PIL import Image
import base64
import os
from werkzeug.utils import secure_filename

# ===== INITIALIZE FLASK APP =====
app = Flask(__name__)
CORS(app)

# ===== CONFIGURATION =====
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max

# ===== GLOBAL VARIABLES =====
model = None
parking_detector = None
parking_data = {
    'total_spots': 0,
    'occupied': 0,
    'empty': 0,
    'last_update': '',
    'detections': []
}

# ===== LOAD MODEL =====
def load_model():
    global model
    try:
        model = YOLO("runs/detect/train17/weights/best.pt")
        print("Model loaded successfully")
        print("Classes:", model.names)
        return True
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False

# ===== PARKING DETECTOR CLASS =====
class ParkingDetector:
    def __init__(self, parking_config_path='parking_config.json'):
        self.parking_spots = self.load_parking_config(parking_config_path)
        self.occupied_spots = set()

    def load_parking_config(self, config_path):
        try:
            with open(config_path, 'r') as f:
                content = f.read().strip()
                if not content:
                    print(f"Config file is empty: {config_path}")
                    print("Please configure parking spots using the configuration tool")
                    return []
                config = json.loads(content)
                if not isinstance(config, list):
                    print(f"Config file should contain a list of parking spots")
                    return []
                print(f"Loaded {len(config)} parking spots")
                if len(config) == 0:
                    print("Warning: No parking spots configured!")
                return config
        except FileNotFoundError:
            print(f"Config file not found: {config_path}")
            print("Please create parking_config.json with parking spots configuration")
            return []
        except json.JSONDecodeError as e:
            print(f"Invalid JSON in config file: {config_path} - {e}")
            return []
        except Exception as e:
            print(f"Error loading config file: {config_path} - {e}")
            return []
    
    def is_car_in_spot(self, car_box, spot_box, iou_threshold=0.2):
        """Check if car overlaps with parking spot using IoU"""
        x1_car, y1_car, x2_car, y2_car = car_box
        x1_spot, y1_spot, x2_spot, y2_spot = spot_box
        
        # Calculate intersection
        xi1 = max(x1_car, x1_spot)
        yi1 = max(y1_car, y1_spot)
        xi2 = min(x2_car, x2_spot)
        yi2 = min(y2_car, y2_spot)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        # Calculate union
        car_area = (x2_car - x1_car) * (y2_car - y1_car)
        spot_area = (x2_spot - x1_spot) * (y2_spot - y1_spot)
        union_area = car_area + spot_area - inter_area
        
        # Calculate IoU
        iou = inter_area / union_area if union_area > 0 else 0
        
        return iou > iou_threshold
    
    def process_frame(self, frame, model, conf_threshold=0.5):
        if model is None:
            return frame, [], self._empty_parking_data(), [], []
        
        # Run YOLO detection
        results = model(frame, conf=conf_threshold, verbose=False)
        
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        
        # Separate car and free detections
        car_detections = []
        free_detections = []
        
        for box, cls, conf in zip(boxes, classes, confs):
            cls_id = int(cls)
            det = {
                'box': box.tolist(),
                'conf': float(conf),
                'class': 'car' if cls_id == 0 else 'free'
            }
            if cls_id == 0:
                car_detections.append(det)
            elif cls_id == 1:
                free_detections.append(det)
        
        # Process parking spots
        detections = []
        self.occupied_spots.clear()
        
        for spot_id, spot in enumerate(self.parking_spots):
            spot_box = spot['box']
            status = 'empty'
            confidence = 0.0
            
            # Priority 1: Check for free detection
            for free_det in free_detections:
                if self.is_car_in_spot(free_det['box'], spot_box, iou_threshold=0.25):
                    status = 'empty'
                    confidence = free_det['conf']
                    break
            
            # Priority 2: Check for car detection
            if status == 'empty':
                for car_det in car_detections:
                    if self.is_car_in_spot(car_det['box'], spot_box, iou_threshold=0.25):
                        status = 'occupied'
                        confidence = car_det['conf']
                        break
            
            if status == 'occupied':
                self.occupied_spots.add(spot_id)
            
            detections.append({
                'id': spot_id,
                'name': spot.get('name', f'Spot {spot_id}'),
                'status': status,
                'box': spot_box,
                'confidence': confidence
            })
        
        # Create parking data
        parking_dict = {
            'total_spots': len(self.parking_spots),
            'occupied': len(self.occupied_spots),
            'empty': len(self.parking_spots) - len(self.occupied_spots),
            'occupied_percentage': (len(self.occupied_spots) / len(self.parking_spots) * 100) if self.parking_spots else 0,
            'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'detections': detections,
            'car_detections_count': len(car_detections),
            'free_detections_count': len(free_detections)
        }
        
        # Draw annotations
        frame = self._draw_annotations(frame, detections, car_detections, free_detections, parking_dict)
        
        return frame, detections, parking_dict, car_detections, free_detections
    
    def _draw_annotations(self, frame, detections, car_detections, free_detections, parking_data):
        """Draw annotations on frame"""

        # Draw parking spots
        for detection in detections:
            x1, y1, x2, y2 = map(int, detection['box'])

            color = (0, 0, 255) if detection['status'] == 'occupied' else (0, 255, 0)

            # Draw box only (no label)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        # Draw statistics
        h, w = frame.shape[:2]

        stats_text = (f"Occupied: {parking_data['occupied']}/{parking_data['total_spots']} "
                     f"({parking_data['occupied_percentage']:.1f}%) | Empty: {parking_data['empty']}")
        cv2.putText(frame, stats_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, parking_data['last_update'], (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        legend = "GREEN=Empty | RED=Occupied"
        cv2.putText(frame, legend, (10, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return frame

    # def _draw_annotations(self, frame, detections, car_detections, free_detections, parking_data):
    #     """Draw annotations on frame"""
    #
    #     # Draw car detections with confidence
    #     for car_det in car_detections:
    #         x1, y1, x2, y2 = map(int, car_det['box'])
    #         conf = car_det['conf']
    #
    #         # Draw red box for car
    #         cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    #
    #         # Draw confidence label in 0.xx format
    #         label = f"CAR {conf:.2f}"
    #         cv2.putText(frame, label, (x1, y1 - 5),
    #                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    #
    #     # Draw free detections with confidence
    #     for free_det in free_detections:
    #         x1, y1, x2, y2 = map(int, free_det['box'])
    #         conf = free_det['conf']
    #
    #         # Draw green box for free space
    #         cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    #
    #         # Draw confidence label in 0.xx format
    #         label = f"FREE {conf:.2f}"
    #         cv2.putText(frame, label, (x1, y1 - 5),
    #                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    #
    #     # Draw parking spot status (outline boxes)
    #     for detection in detections:
    #         x1, y1, x2, y2 = map(int, detection['box'])
    #         color = (0, 0, 255) if detection['status'] == 'occupied' else (0, 255, 0)
    #         cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    #
    #     # Draw statistics
    #     h, w = frame.shape[:2]
    #     stats_text = (f"Occupied: {parking_data['occupied']}/{parking_data['total_spots']} "
    #                   f"({parking_data['occupied_percentage']:.1f}%) | Empty: {parking_data['empty']}")
    #     cv2.putText(frame, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    #     cv2.putText(frame, parking_data['last_update'], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    #
    #     legend = "RED=Car Detected | GREEN=Free Space | Box=Parking Spot"
    #     cv2.putText(frame, legend, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    #
    #     return frame

    def _empty_parking_data(self):
        """Return empty parking data structure"""
        return {
            'total_spots': 0,
            'occupied': 0,
            'empty': 0,
            'occupied_percentage': 0,
            'last_update': '',
            'detections': [],
            'car_detections_count': 0,
            'free_detections_count': 0
        }

# ===== HELPER FUNCTIONS =====
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def is_video(filename):
    return filename.rsplit('.', 1)[1].lower() in {'mp4', 'avi', 'mov'}

# ===== FLASK ROUTES =====

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/api/upload-image', methods=['POST'])
def upload_image():
    """Upload and process single image"""
    global parking_detector, model
    
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'status': 'error', 'message': 'Invalid file type'}), 400
        
        # Initialize detector if needed
        if parking_detector is None:
            parking_detector = ParkingDetector()
        
        # Read image file
        file_bytes = file.read()
        if not file_bytes:
            return jsonify({'status': 'error', 'message': 'File is empty'}), 400
        
        img_array = np.frombuffer(file_bytes, np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'status': 'error', 'message': 'Failed to decode image. Please check if the file is a valid image.'}), 400
        
        # Check if parking spots are configured
        if not parking_detector.parking_spots:
            return jsonify({
                'status': 'warning',
                'message': 'Chưa có parking spots được cấu hình. Vui lòng cấu hình parking spots trước.',
                'frame': None,
                'parking_data': {
                    'total_spots': 0,
                    'occupied': 0,
                    'empty': 0,
                    'occupied_percentage': 0,
                    'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'detections': [],
                    'car_detections_count': 0,
                    'free_detections_count': 0
                },
                'detections': []
            }), 200
        
        # Process frame
        annotated_frame, detections, parking_info, _, _ = parking_detector.process_frame(
            frame, model, conf_threshold=0.45
        )
        
        # Encode to base64
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_b64 = base64.b64encode(buffer).decode()
        
        return jsonify({
            'status': 'success',
            'frame': frame_b64,
            'parking_data': parking_info,
            'detections': detections
        })
        
    except Exception as e:
        import traceback
        error_msg = str(e)
        print(f"Error in upload_image: {error_msg}")
        print(traceback.format_exc())
        return jsonify({'status': 'error', 'message': f'Server error: {error_msg}'}), 500

@app.route('/api/upload-video', methods=['POST'])
def upload_video():
    """Upload and process video"""
    global parking_detector, model
    
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': 'No file uploaded'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No file selected'})
    
    if not is_video(file.filename):
        return jsonify({'status': 'error', 'message': 'Not a video file'})
    
    try:
        # Initialize detector if needed
        if parking_detector is None:
            parking_detector = ParkingDetector()
        
        # Save video temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Process video
        cap = cv2.VideoCapture(filepath)
        
        if not cap.isOpened():
            return jsonify({'status': 'error', 'message': 'Failed to open video'})
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Output video path
        output_filename = f"processed_{filename}"
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        
        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        parking_history = []
        last_detections = []
        last_car_detections = []
        last_free_detections = []
        last_parking_info = None
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every 5th frame for speed (detection)
            if frame_count % 5 == 0:
                annotated_frame, detections, parking_info, car_detections, free_detections = parking_detector.process_frame(
                    frame, model, conf_threshold=0.45
                )
                
                # Save for use in non-detection frames
                last_detections = detections
                last_car_detections = car_detections
                last_free_detections = free_detections
                last_parking_info = parking_info
                
                parking_history.append({
                    'frame': frame_count,
                    'time': frame_count / fps,
                    'occupied': parking_info['occupied'],
                    'empty': parking_info['empty']
                })
                
                out.write(annotated_frame)
            else:
                # Use last detection results but draw on current frame
                if last_parking_info is not None:
                    # Draw annotations on current frame using last detection
                    annotated_frame = parking_detector._draw_annotations(
                        frame.copy(), 
                        last_detections, 
                        last_car_detections,
                        last_free_detections,
                        last_parking_info
                    )
                    out.write(annotated_frame)
                else:
                    # First few frames before first detection
                    out.write(frame)
            
            frame_count += 1
        
        cap.release()
        out.release()
        
        # Clean up input file
        os.remove(filepath)
        
        # Get final statistics
        avg_occupied = sum(h['occupied'] for h in parking_history) / len(parking_history) if parking_history else 0
        max_occupied = max(h['occupied'] for h in parking_history) if parking_history else 0
        
        return jsonify({
            'status': 'success',
            'message': 'Video processed successfully',
            'output_file': output_filename,
            'statistics': {
                'total_frames': total_frames,
                'processed_frames': frame_count,
                'duration': total_frames / fps,
                'avg_occupied': round(avg_occupied, 1),
                'max_occupied': max_occupied,
                'total_spots': parking_detector.parking_spots.__len__()
            },
            'history': parking_history[-20:]  # Last 20 data points
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/download-video/<filename>')
def download_video(filename):
    """Download processed video"""
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        return send_file(filepath, as_attachment=True)
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/parking-status')
def parking_status():
    """Get current parking status"""
    return jsonify(parking_data)

@app.route('/api/upload-config', methods=['POST'])
def upload_config():
    """Upload parking configuration"""
    try:
        config = request.json
        
        with open('parking_config.json', 'w') as f:
            json.dump(config, f, indent=4)
        
        # Reload detector
        global parking_detector
        parking_detector = ParkingDetector()
        
        return jsonify({'status': 'success', 'message': 'Config saved and loaded'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/load-config')
def load_config():
    """Load parking configuration"""
    try:
        with open('parking_config.json', 'r') as f:
            content = f.read().strip()
            if not content:
                return jsonify({'status': 'success', 'config': []})
            config = json.loads(content)
            if not isinstance(config, list):
                return jsonify({'status': 'success', 'config': []})
            return jsonify({'status': 'success', 'config': config})
    except FileNotFoundError:
        return jsonify({'status': 'success', 'config': []})
    except json.JSONDecodeError:
        return jsonify({'status': 'success', 'config': []})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/extract-frame', methods=['POST'])
def extract_frame():
    """Extract a frame from video for configuration"""
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'}), 400
        
        if not is_video(file.filename):
            return jsonify({'status': 'error', 'message': 'Not a video file'}), 400
        
        # Get frame number (default to 0 - first frame)
        frame_number = int(request.form.get('frame_number', 0))
        
        # Save video temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{filename}")
        file.save(filepath)
        
        # Open video
        cap = cv2.VideoCapture(filepath)
        
        if not cap.isOpened():
            return jsonify({'status': 'error', 'message': 'Failed to open video'}), 400
        
        # Get total frames
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Clamp frame number
        frame_number = min(max(0, frame_number), total_frames - 1)
        
        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        # Read frame
        ret, frame = cap.read()
        cap.release()
        
        # Clean up
        os.remove(filepath)
        
        if not ret:
            return jsonify({'status': 'error', 'message': 'Failed to read frame'}), 400
        
        # Encode to base64
        _, buffer = cv2.imencode('.jpg', frame)
        frame_b64 = base64.b64encode(buffer).decode()
        frame_data_url = f"data:image/jpeg;base64,{frame_b64}"
        
        return jsonify({
            'status': 'success',
            'frame': frame_data_url,
            'frame_b64': frame_b64,  # Also return raw base64 for compatibility
            'frame_number': frame_number,
            'total_frames': total_frames
        })
        
    except Exception as e:
        import traceback
        error_msg = str(e)
        print(f"Error in extract_frame: {error_msg}")
        print(traceback.format_exc())
        return jsonify({'status': 'error', 'message': f'Server error: {error_msg}'}), 500

@app.route('/api/auto-detect-spots', methods=['POST'])
def auto_detect_spots():
    """Use AI to automatically detect parking spots"""
    global model, parking_detector
    
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'}), 400
        
        if model is None:
            return jsonify({'status': 'error', 'message': 'AI model not loaded'}), 500
        
        # Read image
        file_bytes = file.read()
        if not file_bytes:
            return jsonify({'status': 'error', 'message': 'File is empty'}), 400
        
        img_array = np.frombuffer(file_bytes, np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'status': 'error', 'message': 'Failed to decode image'}), 400
        
        # Run YOLO detection với model train17 để lấy bounding boxes đã được đánh dấu
        # Sử dụng confidence threshold rất thấp để lấy được nhiều detections hơn
        # Tăng imgsz để phát hiện tốt hơn các spots nhỏ
        h_img, w_img = frame.shape[:2]
        imgsz = max(640, min(1280, max(h_img, w_img)))  # Tự động điều chỉnh kích thước
        
        results = model(frame, conf=0.1, imgsz=imgsz, verbose=False)
        
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        
        # Get image dimensions
        h, w = frame.shape[:2]
        
        # Lấy TẤT CẢ các bounding boxes từ model train17 để làm parking spots
        # Model đã được train để detect parking spots
        detected_spots = []
        
        for box, cls, conf in zip(boxes, classes, confs):
            cls_id = int(cls)
            # Giữ nguyên giá trị float từ model, không điều chỉnh
            x1, y1, x2, y2 = box.tolist()
            
            # Lấy tên class từ model nếu có
            if hasattr(model, 'names') and model.names:
                if isinstance(model.names, dict):
                    class_name = model.names.get(cls_id, f'class_{cls_id}')
                elif isinstance(model.names, list) and cls_id < len(model.names):
                    class_name = model.names[cls_id]
                else:
                    class_name = f'class_{cls_id}'
            else:
                class_name = f'class_{cls_id}'
            
            # Tính diện tích của box (giữ nguyên giá trị float)
            area = (x2 - x1) * (y2 - y1)
            
            # Sử dụng TRỰC TIẾP bounding box từ model
            detected_spots.append({
                'name': f'Spot {len(detected_spots) + 1}',
                'box': [int(x1), int(y1), int(x2), int(y2)],  # Convert sang int cho format
                'box_float': [float(x1), float(y1), float(x2), float(y2)],  # Giữ nguyên giá trị float gốc
                'confidence': float(conf),
                'class_id': cls_id,
                'class_name': class_name,
                'area': float(area),
                'source': 'train17_model_detection'
            })
        
        # Lọc bỏ các spots trùng lặp (giữ spot có confidence cao hơn)
        # Sử dụng IoU threshold cao hơn (0.6) để chỉ loại bỏ các boxes thực sự trùng nhau
        filtered_spots = []
        for spot in detected_spots:
            is_overlapping = False
            # Sử dụng box_float nếu có để so sánh chính xác
            spot_box = spot.get('box_float', spot['box'])
            
            for existing_spot in filtered_spots:
                existing_box = existing_spot.get('box_float', existing_spot['box'])
                # Tăng threshold lên 0.6 để chỉ loại bỏ khi overlap rất lớn (>60%)
                if _boxes_overlap(spot_box, existing_box, threshold=0.6):
                    is_overlapping = True
                    # Thay thế nếu spot hiện tại có confidence cao hơn
                    if spot['confidence'] > existing_spot['confidence']:
                        filtered_spots.remove(existing_spot)
                        filtered_spots.append(spot)
                    break
            
            if not is_overlapping:
                filtered_spots.append(spot)
        
        # Sắp xếp theo confidence (cao nhất trước)
        filtered_spots.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Tăng giới hạn số lượng spots để phát hiện đầy đủ hơn
        max_spots = 500
        filtered_spots = filtered_spots[:max_spots]
        
        # Giữ nguyên bounding box gốc từ model
        preview_frame = frame.copy()
        for i, spot in enumerate(filtered_spots):
            # Sử dụng box_float nếu có, nếu không thì dùng box
            if 'box_float' in spot:
                x1, y1, x2, y2 = spot['box_float']
            else:
                x1, y1, x2, y2 = spot['box']
            
            x1_draw = max(0, min(int(x1), w))
            y1_draw = max(0, min(int(y1), h))
            x2_draw = max(0, min(int(x2), w))
            y2_draw = max(0, min(int(y2), h))
            
            # Vẽ box 
            if x2_draw > x1_draw and y2_draw > y1_draw:
                cv2.rectangle(preview_frame, (x1_draw, y1_draw), (x2_draw, y2_draw), (0, 255, 0), 2)
                # Vẽ label với số thứ tự và confidence
                label = f"Spot {i+1} ({spot['confidence']:.0%})"
                label_y = max(15, y1_draw - 10)  # Đảm bảo label không bị cắt
                cv2.putText(preview_frame, label, (x1_draw, label_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Thêm thông tin tổng quan
        info_text = f"Detected {len(filtered_spots)} parking spots from train17 model"
        cv2.putText(preview_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        _, buffer = cv2.imencode('.jpg', preview_frame)
        preview_b64 = base64.b64encode(buffer).decode()
        preview_data_url = f"data:image/jpeg;base64,{preview_b64}"
        
        # Thống kê theo class nếu có
        class_stats = {}
        for spot in filtered_spots:
            class_name = spot.get('class_name', 'unknown')
            if class_name not in class_stats:
                class_stats[class_name] = 0
            class_stats[class_name] += 1
        
        return jsonify({
            'status': 'success',
            'spots': filtered_spots,
            'preview': preview_data_url,
            'preview_b64': preview_b64,
            'detection_stats': {
                'total_detections': len(detected_spots),
                'filtered_spots': len(filtered_spots),
                'class_distribution': class_stats
            }
        })
        
    except Exception as e:
        import traceback
        error_msg = str(e)
        print(f"Error in auto_detect_spots: {error_msg}")
        print(traceback.format_exc())
        return jsonify({'status': 'error', 'message': f'Server error: {error_msg}'}), 500

def _boxes_overlap(box1, box2, threshold=0.3):
    """Check if two boxes overlap significantly"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Calculate union
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area
    
    # Calculate IoU
    iou = inter_area / union_area if union_area > 0 else 0
    
    return iou > threshold

if __name__ == '__main__':
    # Load model
    if load_model():
        print("Application ready")
        print("Upload endpoints: /api/upload-image, /api/upload-video")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model")