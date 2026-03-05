# # 1. Cài ultralytics, mediapipe VÀ SHAPELY cùng lúc
# !pip install ultralytics mediapipe==0.10.20 opencv-python-headless shapely

# # 2. QUAN TRỌNG: Dùng lệnh mạnh --force-reinstall để "đè" Numpy về bản cũ 1.26.4

# !pip install "numpy==1.26.4" --force-reinstall

# # 3. Kiểm tra ngay tại chỗ
# import numpy
# print(f"Phiên bản Numpy hiện tại: {numpy.__version__}")

# try:
#     import torch
#     from ultralytics import YOLO
#     import shapely # Test import shapely luôn
#     print("Cài đặt thành công: YOLO, Torch, Shapely")
# except Exception as e:
#     print(f"Vẫn lỗi: {e}")
#     print("RESTART SESSION")
from ultralytics import YOLO
import cv2
import math
import os
import numpy as np

# PATH input-output video
VIDEO_PATH = '/kaggle/input/multiperson-multiaction/mutliperson_inVideo(1).mp4' 
OUTPUT_PATH = '/kaggle/working/DEBUG_WATERING_FIXED.avi'

class ActionRecognizer:
    def __init__(self, path_input, path_output):
        # PATH
        self.path_input = path_input
        self.path_out = path_output
        
        # MODEL
        print("Loading YOLOv8 Pose model...")
        self.model = YOLO('yolov8l-pose.pt')
        
        # TRACKING HISTORY (Lưu trữ trạng thái riêng cho từng ID)
        # Key: ID, Value: distance cổ tay cũ
        self.track_history = {} 
        
        # THRESHOLD ngưỡng so sánh nếu chuyển động 2 tay nhỏ hơn vai thì đang cắt
        self.SHOULDER_RATIO_LIMIT = 0.8

    # ---------------------------------------------------------
    # HÀM TÍNH TOÁN (STATIC)
    # ---------------------------------------------------------
    @staticmethod
    def calculate_dis(p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    @staticmethod
    def calculate_corner(p1, p2, p3): 
        # Vector p2->p1 và p2->p3
        vec21 = [p1[0]-p2[0], p1[1]-p2[1]] 
        vec23 = [p3[0]-p2[0], p3[1]-p2[1]]
        
        tich_vo_huong = vec21[0]*vec23[0] + vec21[1]*vec23[1]
        mod_vec21 = math.sqrt(vec21[0]**2 + vec21[1]**2)
        mod_vec23 = math.sqrt(vec23[0]**2 + vec23[1]**2)
        
        if mod_vec21 == 0 or mod_vec23 == 0: return 0

        cos_val = tich_vo_huong / (mod_vec21 * mod_vec23)
        cos_val = max(-1, min(1, cos_val)) # Kẹp giá trị trong [-1, 1]
        
        return math.degrees(math.acos(cos_val)) # Trả về ĐỘ (acos nó trả về radian)

    # ---------------------------------------------------------
    # CORE LOGIC: PHÂN LOẠI HÀNH ĐỘNG
    # ---------------------------------------------------------
    def classify_action(self, kpts, track_id, frame):
        if track_id not in self.track_history:
            self.track_history[track_id] = {
                "prev_distance_wrists": 0,
                "working_time": 0,
                "idle_time": 0
            }
        #mặc định trả về Unknown nếu không đủ dữ liệu
        default_result = ("Unknown", (128, 128, 128))

        #kiểm tra đủ điểm xương (Vai, Khuỷu, Cổ tay)
        if len(kpts) <= 10: return default_result
        
        # tọa độ (5,6: Vai | 7,8: Khuỷu | 9,10: Cổ tay)
        shoulder_L, shoulder_R = kpts[5], kpts[6]
        elbow_L, elbow_R = kpts[7], kpts[8]
        wrist_L, wrist_R = kpts[9], kpts[10]

        # check toạ độ tin cậy (tọa độ > 0) 
        if not (wrist_L[0]>0 and wrist_R[0]>0 and shoulder_L[0]>0 and shoulder_R[0]>0):
            return default_result

        # --- TÍNH TOÁN ---
        dist_wrists = self.calculate_dis(wrist_L, wrist_R)
        dist_shoulders = self.calculate_dis(shoulder_L, shoulder_R)
        
        # Tính góc khuỷu tay ĐỂ CHECK HÀNH ĐÔNG TƯỚI TIÊU
        angle_L = self.calculate_corner(wrist_L, elbow_L, shoulder_L)
        angle_R = self.calculate_corner(wrist_R, elbow_R, shoulder_R)

        # DEBUG: Vẽ khung xương lên frame để dễ DEBUG
        cv2.line(frame, (int(shoulder_L[0]), int(shoulder_L[1])), (int(shoulder_R[0]), int(shoulder_R[1])), (255, 0, 255), 2)
        cv2.line(frame, (int(wrist_L[0]), int(wrist_L[1])), (int(wrist_R[0]), int(wrist_R[1])), (0, 255, 255), 2)

        # --- LOGIC QUYẾT ĐỊNH ---
        
        # Ngưỡng động LINH HOẠT THEO NGƯỜI và FRAME
        DYNAMIC_THRESHOLD = self.SHOULDER_RATIO_LIMIT * dist_shoulders
        
        status = "Undefined"
        color = (0, 165, 255) # Cam

        # TRƯỜNG HỢP 1: Hai tay gần nhau -> Check chuyển động (CUTTING)
        if dist_wrists < DYNAMIC_THRESHOLD:
            # Lấy khoảng cách cũ của ID này
            prev_dist = self.track_history[track_id].get("prev_distance_wrists", dist_wrists) # lấy giá trị của key nếu key tồn tại, nếu k trả về default ở đây là dist_wrists
            
            # Tính độ lệch (Delta)
            delta = abs(dist_wrists - prev_dist)
            # Cập nhật lịch sử
            self.track_history[track_id]["prev_distance_wrists"] = dist_wrists

            if delta > 2.0: # Nếu tay rung động nhiều
                status = "CUTTING"
                color = (0, 0, 255) # Đỏ
                if "working_time" not in self.track_history[track_id]: 
                    self.track_history[track_id]["working_time"] = 0
                self.track_history[track_id]["working_time"] +=1
            else:
                status = "Still"
                color = (255, 0, 0) # Xanh dương
                if "idle" not in self.track_history[track_id]: 
                    self.track_history[track_id]["idle_time"] = 0
                self.track_history[track_id]["idle_time"] +=1

        # TRƯỜNG HỢP 2: Tay dang rộng hoặc góc tay nhỏ -> Check tưới (WATERING)
        elif (angle_L < 130) or (angle_R < 130):
            status = "WATERING"
            color = (0, 255, 0) # Xanh lá
            if "working_time" not in self.track_history[track_id]: 
                    self.track_history[track_id]["working_time"] = 0
            self.track_history[track_id]["working_time"] +=1
        
        return status, color

    # ---------------------------------------------------------
    # MAIN RUN
    # ---------------------------------------------------------
    def run(self):
        if not os.path.exists(self.path_input):
            print(f"Error: Path {self.path_input} not found.")
            return

        cap = cv2.VideoCapture(self.path_input)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        out = cv2.VideoWriter(self.path_out, cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))
        
        print(f"Start processing: ({w}x{h} | {fps}fps)")
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1

            # DÙNG YOLO VỚI MODEL.TRACK THAY VÌ CHỈ CHẠY MỖI MODEL 
            results = self.model.track(frame, persist=True, verbose=False, conf=0.15)
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().tolist()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                keypoints = results[0].keypoints.xy.cpu().numpy()

                # Loop qua từng người
                for box, track_id, kpts in zip(boxes, track_ids, keypoints):
                    x1, y1, x2, y2 = map(int, box)

                    # GET DỮ LIỆU PHÂN LOẠI
                    status_text, status_color = self.classify_action(kpts, track_id, frame)

                    # VẼ Bounding Box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)

                    # VẼ Blind Box (Nền chữ)
                    time_idle = self.track_history[track_id]["idle_time"] 
                    time_working= self.track_history[track_id]["working_time"]
                    label = f"ID:{track_id} | {status_text}| WORK: {time_working}| IDLE: {time_idle}"
                    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    
                    # VẼ hộp nền
                    cv2.rectangle(frame, (x1, y1 - 25), (x1 + text_w, y1), status_color, -1)
                    
                    # Viết chữ LÊN TRÊN BOUNDING BOX
                    cv2.putText(frame, label, (x1, y1 - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            out.write(frame)
            if frame_count % 30 == 0: print(f"Processed {frame_count} frames...")

        cap.release()
        out.release()
        print(f"Done! Output saved to: {self.path_out}")

# --- CHẠY CHƯƠNG TRÌNH ---
if __name__ == "__main__":
    processor = ActionRecognizer(VIDEO_PATH, OUTPUT_PATH)
    processor.run()