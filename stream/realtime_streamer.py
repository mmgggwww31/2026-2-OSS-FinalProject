import cv2
from ultralytics import YOLO
from stream import RealtimeStreamer

# 1. 두 모델 모두 로드
MODEL_A_PATH = "models/helmet_safety.pt"      # helmet, no_helmet 담당 (0: no_helmet, 1: helmet)
MODEL_B_PATH = "models/helmet_yolo26_pt.pt"    # person 담당
model_a = YOLO(MODEL_A_PATH)
model_b = YOLO(MODEL_B_PATH)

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

# 2. 스트리머 객체 생성 및 카메라 시작
streamer = RealtimeStreamer(cam_id=0)

if streamer.start():
    print("=== 듀얼 모델 안전모 탐지 모니터링 시작 ('q' 누르면 종료) ===")
   
    while True:
        ret, frame = streamer.get_frame()
        if not ret:
            break

        # 3. 두 모델 각각 추론 실행
        results_a = model_a(frame, stream=True, conf=0.35, verbose=False)
        results_b = model_b(frame, stream=True, conf=0.40, verbose=False)

        no_helmet_boxes = []
        helmet_boxes = []
        other_boxes = []

        # 모델 A: 실제 학습된 라벨 번호 기준 (0 = no_helmet, 1 = helmet)
        for r in results_a:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if cls_id == 0:  # 실제 no_helmet (원래 head)
                    no_helmet_boxes.append((x1, y1, x2, y2, conf, "no_helmet"))
                elif cls_id == 1:  # 실제 helmet
                    helmet_boxes.append((x1, y1, x2, y2))
                    other_boxes.append((x1, y1, x2, y2, conf, "helmet"))

        # 모델 B: person 추출
        for r in results_b:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                class_name = model_b.names[cls_id]
                if class_name.lower() == "person":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    other_boxes.append((x1, y1, x2, y2, conf, "person"))

        # 4. helmet과 겹치는 no_helmet 오탐 제거
        filtered_no_helmet = []
        for nh in no_helmet_boxes:
            if not any(is_same_head(nh[:4], hb) for hb in helmet_boxes):
                filtered_no_helmet.append(nh)

        detections = filtered_no_helmet + other_boxes
        has_warning = False

        # 5. 바운딩 박스 및 라벨 그리기
        for x1, y1, x2, y2, conf, class_name in detections:
            if class_name == "no_helmet":
                has_warning = True
                color = (0, 0, 255)  # 미착용: 빨간색
                label = f"WARNING: no_helmet ({conf:.2f})"
            else:
                color = (0, 255, 0)  # 착용 및 사람: 초록색
                label = f"{class_name} ({conf:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 6. 미착용 감지 시 상단 경고 배너 출력
        if has_warning:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
            cv2.putText(frame, "PPE CHECK WARNING! NO HELMET DETECTED", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Realtime PPE Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    streamer.stop()