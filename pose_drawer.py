import cv2
from config import (COLORS, FONT_SCALE, FONT_THICKNESS, BOX_THICKNESS, 
                   CONFIDENCE_THRESHOLD, KEYPOINT_CONFIDENCE_THRESHOLD, 
                   SKELETON_CONNECTIONS)


def draw_person_labels(image, person_boxes, teacher_id, student_id, selection_complete):
    """
    为每个人绘制ID标签和选择框
    """
    for track_id, box in person_boxes.items():
        x1, y1, x2, y2 = box
        
        # 如果已经完成选择的话，只显示老师和学生
        if selection_complete:
            if track_id != teacher_id and track_id != student_id:
                continue
        
        if track_id == teacher_id:
            color = COLORS['teacher']
            label = f"Teacher (ID: {track_id})"
        elif track_id == student_id:
            color = COLORS['student']
            label = f"Student (ID: {track_id})"
        else:
            color = COLORS['unselected']
            label = f"Person {track_id}"
        
        # 绘制边界框和标签
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, BOX_THICKNESS)
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
                                                     0.6, FONT_THICKNESS)
        cv2.rectangle(image, (int(x1), int(y1) - text_height - 10), 
                     (int(x1) + text_width, int(y1)), color, -1)
        cv2.putText(image, label, (int(x1), int(y1) - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['white'], FONT_THICKNESS)


def draw_custom_pose(image, results, teacher_id, student_id, selection_complete):
    """
    自定义绘制姿态
    """
    if results[0].boxes is None or results[0].keypoints is None:
        return image
    
    for i, box in enumerate(results[0].boxes):
        track_id = int(box.id) if box.id is not None else i
        
        if not selection_complete:
            # 选择阶段：只处理高置信度的检测
            if float(box.conf[0]) < CONFIDENCE_THRESHOLD:
                continue
        else:
            # 选择完成后：只绘制老师和学生的姿态
            if track_id != teacher_id and track_id != student_id:
                continue
        
        # 获取关键点
        keypoints = results[0].keypoints.data[i].cpu().numpy()
        
        if track_id == teacher_id:
            color = COLORS['teacher']
        elif track_id == student_id:
            color = COLORS['student']
        else:
            color = COLORS['unselected']
        
        draw_keypoints_and_skeleton(image, keypoints, color)
    
    return image


def draw_keypoints_and_skeleton(image, keypoints, color):
    """绘制关键点和骨架"""
    for j, (x, y, conf) in enumerate(keypoints):
        if conf > KEYPOINT_CONFIDENCE_THRESHOLD:
            cv2.circle(image, (int(x), int(y)), 3, color, -1)
    
    # 绘制骨架连接
    for connection in SKELETON_CONNECTIONS:
        # 这里要转换成从0开始的索引
        pt1_idx, pt2_idx = connection[0] - 1, connection[1] - 1
        if (pt1_idx < len(keypoints) and pt2_idx < len(keypoints) and
            keypoints[pt1_idx][2] > KEYPOINT_CONFIDENCE_THRESHOLD and 
            keypoints[pt2_idx][2] > KEYPOINT_CONFIDENCE_THRESHOLD):
            pt1 = (int(keypoints[pt1_idx][0]), int(keypoints[pt1_idx][1]))
            pt2 = (int(keypoints[pt2_idx][0]), int(keypoints[pt2_idx][1]))
            cv2.line(image, pt1, pt2, color, 2)


def draw_similarity_info(image, similarity, w, h):
    """绘制相似度信息"""
    cv2.putText(image, f"Teacher-Student Similarity: {similarity:.2f}", 
               (10, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['white'], 2)
    
    # 显示颜色条
    bar_width = 300
    bar_height = 25
    bar_x = 10
    bar_y = h - 50
    
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                 (100, 100, 100), -1)
    
    similarity_width = int(bar_width * similarity)
    color = (0, int(255 * similarity), int(255 * (1 - similarity)))  # 绿到红
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + similarity_width, bar_y + bar_height), 
                 color, -1)
    
    cv2.putText(image, f"{similarity:.3f}", 
               (bar_x + bar_width + 10, bar_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 
               0.7, COLORS['white'], 2)