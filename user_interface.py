import cv2
from config import COLORS, FONT_SCALE, CONFIDENCE_THRESHOLD


def setup_mouse_callback(window_name, callback_function, callback_data):
    """设置鼠标回调"""
    cv2.setMouseCallback(window_name, callback_function, callback_data)


def draw_status_text(image, people_detected, max_confidence, paused, selection_complete, 
                    teacher_id, student_id, w, h):
    """绘制状态文本"""
    if not people_detected:
        cv2.putText(image, f"Scanning... (Max conf: {max_confidence:.2f}, Need: {CONFIDENCE_THRESHOLD})", 
                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, COLORS['yellow'], 2)
    elif not selection_complete:
        if teacher_id is None:
            cv2.putText(image, "PAUSED - Click to select TEACHER", 
                       (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['yellow'], 2)
        elif student_id is None:
            cv2.putText(image, "PAUSED - Click to select STUDENT", 
                       (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['yellow'], 2)
    elif paused:
        cv2.putText(image, "PAUSED - Press SPACE to continue", 
                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['yellow'], 2)


def draw_progress(image, frame_count, start_frame, end_frame, w):
    """绘制进度信息"""
    segment_progress = (frame_count - start_frame) / (end_frame - start_frame)
    cv2.putText(image, f"Segment Progress: {segment_progress*100:.1f}%", 
               (w - 300, 30), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, 
               COLORS['progress'], 2)