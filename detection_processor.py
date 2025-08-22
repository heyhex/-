from config import CONFIDENCE_THRESHOLD

def check_high_confidence_people(results):
    """
    检查是否有置信度超过阈值的人物检测
    """
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return False, 0
    
    high_conf_count = 0
    max_conf = 0
    
    for box in results[0].boxes:
        conf = float(box.conf[0])
        max_conf = max(max_conf, conf)
        if conf >= CONFIDENCE_THRESHOLD:
            high_conf_count += 1
    
    return high_conf_count > 0, max_conf

def process_detections(results, selection_complete, teacher_id, student_id):
    """
    处理检测结果，并且根据选择状态决定过滤条件
    """
    person_boxes = {}
    current_poses = {}
    
    if results[0].boxes is not None and results[0].keypoints is not None:
        for i, box in enumerate(results[0].boxes):
            track_id = int(box.id) if box.id is not None else i
            
            if not selection_complete:
                # 只处理高置信度的检测
                if float(box.conf[0]) < CONFIDENCE_THRESHOLD:
                    continue
            else:
                # 选择完成后：只处理老师和学生，不限制置信度
                if track_id != teacher_id and track_id != student_id:
                    continue
            
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            person_boxes[track_id] = (x1, y1, x2, y2)
            keypoints = results[0].keypoints.data[i].cpu().numpy()
            current_poses[track_id] = keypoints
    
    return person_boxes, current_poses