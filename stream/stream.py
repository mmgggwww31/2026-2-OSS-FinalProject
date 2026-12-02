import statistics
from collections import deque
import cv2
from ultralytics import YOLO


class RealtimeStreamer:
    def __init__(
        self,
        cam_id=0,
        model_a_path="models/helmet_safety.pt",      # helmet, no_helmet 담당
        model_b_path="models/helmet_yolo26_pt.pt",    # person 담당
        width=1280,
        height=720,
        window_size=3,
        alert_threshold=2,
    ):
        self.cam_id = cam_id
        self.model_a_path = model_a_path
        self.model_b_path = model_b_path
        self.width = width
        self.height = height
        self.cap = None
        self.is_running = False

        self.model_a = None
        self.model_b = None

        # 프레임 안정화용 버퍼
        self.window_size = window_size
        self.alert_threshold = alert_threshold
        self.wearing_history = deque(maxlen=window_size)
        self.not_wearing_history = deque(maxlen=window_size)

    def load_model(self):
        """두 개의 YOLO 모델 로드"""
        self.model_a = YOLO(self.model_a_path)
        self.model_b = YOLO(self.model_b_path)

    def start(self):
        """카메라 스트림 시작"""
        self.cap = cv2.VideoCapture(self.cam_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not self.cap.isOpened():
            return False

        self.wearing_history.clear()
        self.not_wearing_history.clear()
        self.is_running = True
        return True

    def get_frame(self):
        """실시간 프레임 읽기"""
        if not self.is_running or self.cap is None:
            return False, None
        return self.cap.read()

    @staticmethod
    def is_same_head(nh_box, h_box):
        """no_helmet 박스와 helmet 박스가 같은 머리 영역인지 판별"""
        xA = max(nh_box[0], h_box[0])
        yA = max(nh_box[1], h_box[1])
        xB = min(nh_box[2], h_box[2])
        yB = min(nh_box[3], h_box[3])
        inter = max(0, xB - xA) * max(0, yB - yA)
        if inter == 0:
            return False

        nh_area = (nh_box[2] - nh_box[0]) * (nh_box[3] - nh_box[1])
        h_area = (h_box[2] - h_box[0]) * (h_box[3] - h_box[1])
        min_area = min(nh_area, h_area)

        return (inter / float(min_area)) > 0.4

    def detect(self, frame, conf_a=0.35, conf_b=0.40):
        """
        듀얼 모델 추론(A: helmet/no_helmet, B: person) + 오탐 제거 + 프레임 안정화 버퍼 적용
        반환값: (시각화된 프레임, 착용 인원, 미착용 인원, 미착용자 바운딩박스 리스트)
        """
        if self.model_a is None or self.model_b is None:
            self.load_model()

        # 1. 원본 프레임으로 두 모델 추론 실행
        results_a = self.model_a(frame, conf=conf_a, verbose=False)
        results_b = self.model_b(frame, conf=conf_b, verbose=False)

        annotated_frame = frame.copy()

        no_helmet_boxes = []
        helmet_boxes = []
        other_boxes = []

        # --- [모델 A: helmet_safety.pt (0 = no_helmet, 1 = helmet)] ---
        for box in results_a[0].boxes:
            cls_id = int(box.cls[0])
            box_conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls_id == 0:
                no_helmet_boxes.append((x1, y1, x2, y2, box_conf, "no_helmet"))
            elif cls_id == 1:
                helmet_boxes.append((x1, y1, x2, y2))
                other_boxes.append((x1, y1, x2, y2, box_conf, "helmet"))

        # --- [모델 B: helmet_yolo26_pt.pt (person 담당)] ---
        for box in results_b[0].boxes:
            cls_id = int(box.cls[0])
            class_name = self.model_b.names[cls_id]
            if class_name.lower() == "person":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_conf = float(box.conf[0])
                other_boxes.append((x1, y1, x2, y2, box_conf, "person"))

        # 2. helmet과 겹치는 no_helmet 오탐 제거
        filtered_no_helmet = [
            nh for nh in no_helmet_boxes
            if not any(self.is_same_head(nh[:4], hb) for hb in helmet_boxes)
        ]

        # 3. 바운딩 박스 및 라벨 그리기
        for x1, y1, x2, y2, box_conf, class_name in (filtered_no_helmet + other_boxes):
            if class_name == "no_helmet":
                color = (0, 0, 255)
                label = f"WARNING: no_helmet ({box_conf:.2f})"
            else:
                color = (0, 255, 0)
                label = f"{class_name} ({box_conf:.2f})"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated_frame, label, (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        # 4. 현재 프레임 집계 및 안정화 버퍼 업데이트
        raw_wearing = len(helmet_boxes)
        raw_not_wearing = len(filtered_no_helmet)
        raw_violator_boxes = [(x1, y1, x2, y2) for x1, y1, x2, y2, _, _ in filtered_no_helmet]

        self.wearing_history.append(raw_wearing)
        self.not_wearing_history.append(raw_not_wearing)

        stable_wearing = int(statistics.median_low(self.wearing_history))

        violation_frames = sum(1 for count in self.not_wearing_history if count > 0)
        if violation_frames >= self.alert_threshold:
            positive_counts = [c for c in self.not_wearing_history if c > 0]
            stable_not_wearing = int(statistics.median_low(positive_counts))
            stable_violator_boxes = raw_violator_boxes
        else:
            stable_not_wearing = 0
            stable_violator_boxes = []

        return annotated_frame, stable_wearing, stable_not_wearing, stable_violator_boxes

    def stop(self):
        """카메라 자원 해제"""
        self.is_running = False
        self.wearing_history.clear()
        self.not_wearing_history.clear()
        if self.cap and self.cap.isOpened():
            self.cap.release()