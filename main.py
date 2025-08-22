import argparse
from collections import defaultdict
import numpy as np
import cv2
import os
from datetime import datetime
from ultralytics import YOLO

from config import CONFIDENCE_THRESHOLD, MAX_POSE_HISTORY, OUTPUT_CODEC
from video_selector import select_video_segment
from similarity import calculate_pose_similarity
from pose_drawer import draw_person_labels, draw_custom_pose, draw_similarity_info
from detection_processor import check_high_confidence_people, process_detections
from user_interface import draw_status_text, draw_progress
from statistics import generate_analysis_outputs

def run_dance_analyzer(video_path, model_path="yolo11n-pose.pt"):
    """运行舞蹈分析器"""
    model = YOLO(model_path)
    pose_history = defaultdict(lambda: [])
    
    # 用户选择状态
    selection_state = {
        'teacher_id': None,
        'student_id': None,
        'selection_mode': "teacher",
        'selection_complete': False
    }
    
    # 系统状态
    paused = False
    people_detected = False
    first_detection_frame = None
    
    cap = cv2.VideoCapture(video_path)
    segment_result = select_video_segment(cap)
    if segment_result is None:
        print("用户取消选择，程序退出")
        cap.release()
        return
    
    start_frame, end_frame = segment_result
    
    # 设置视频到起始位置
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, 
                                           cv2.CAP_PROP_FRAME_HEIGHT, 
                                           cv2.CAP_PROP_FPS))
    
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"analysis_results_{base_name}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, f"{base_name}_comparison.mp4")
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*OUTPUT_CODEC), fps, (w, h))
    
    cv2.namedWindow("pose-tracking")
    
    frame_count = start_frame
    similarity_scores = []
    frame_data = []
    
    print("\n=== 舞蹈动作相似度分析 ===")
    print(f"分析片段: Frame {start_frame} 到 {end_frame}")
    print(f"正在扫描视频片段，等待检测到置信度>{CONFIDENCE_THRESHOLD}的人物...")
    
    while frame_count <= end_frame:
        ret, im0 = cap.read()
        if not ret:
            print("Video frame is empty or video processing has been successfully completed.")
            break
        
        results = model.track(im0, persist=True)
        
        im0_annotated = im0.copy()
        im0_annotated = draw_custom_pose(im0_annotated, results, 
                                       selection_state['teacher_id'], 
                                       selection_state['student_id'], 
                                       selection_state['selection_complete'])
        
        # 检查高置信度人物
        has_high_conf_people, max_confidence = check_high_confidence_people(results)
        
        if has_high_conf_people and not people_detected and not selection_state['selection_complete']:
            people_detected = True
            paused = True
            first_detection_frame = im0.copy()
            print(f"在第 {frame_count} 帧检测到高置信度人物 (最高置信度: {max_confidence:.3f})，视频已暂停")
            print("请点击视频中的一个人选择为老师...")
        
        if paused and not selection_state['selection_complete'] and first_detection_frame is not None:
            # 使用保存的第一次检测帧
            detection_results = model.track(first_detection_frame, persist=True)
            im0_annotated = first_detection_frame.copy()
            im0_annotated = draw_custom_pose(im0_annotated, detection_results, 
                                           selection_state['teacher_id'], 
                                           selection_state['student_id'], 
                                           selection_state['selection_complete'])
            person_boxes, current_poses = process_detections(detection_results, 
                                                           selection_state['selection_complete'], 
                                                           selection_state['teacher_id'], 
                                                           selection_state['student_id'])
        else:
            person_boxes, current_poses = process_detections(results, 
                                                           selection_state['selection_complete'], 
                                                           selection_state['teacher_id'], 
                                                           selection_state['student_id'])
            
            # 只在播放时且选择完成后才存储姿态历史
            if not paused and selection_state['selection_complete']:
                for track_id, keypoints in current_poses.items():
                    pose_history[track_id].append(keypoints)
                    if len(pose_history[track_id]) > MAX_POSE_HISTORY:
                        pose_history[track_id].pop(0)
        
        if person_boxes:
            mouse_data = {
                'person_boxes': person_boxes,
                'selection_state': selection_state
            }
            cv2.setMouseCallback("pose-tracking", mouse_callback, mouse_data)
        
        if person_boxes:
            draw_person_labels(im0_annotated, person_boxes, 
                             selection_state['teacher_id'], 
                             selection_state['student_id'], 
                             selection_state['selection_complete'])
        
        similarity = None
        if (selection_state['selection_complete'] and 
            selection_state['teacher_id'] is not None and 
            selection_state['student_id'] is not None):
            if (selection_state['teacher_id'] in current_poses and 
                selection_state['student_id'] in current_poses):
                similarity = calculate_pose_similarity(
                    current_poses[selection_state['teacher_id']], 
                    current_poses[selection_state['student_id']])
                
                if not paused:
                    similarity_scores.append(similarity)
                    frame_data.append({
                        'frame_number': frame_count,
                        'timestamp': (frame_count - start_frame) / fps,
                        'similarity': similarity,
                        'teacher_id': selection_state['teacher_id'],
                        'student_id': selection_state['student_id']
                    })
                    print(f"Frame {frame_count}: Teacher {selection_state['teacher_id']} vs "
                          f"Student {selection_state['student_id']} - Similarity: {similarity:.3f}")
        
        if similarity is not None:
            draw_similarity_info(im0_annotated, similarity, w, h)
        
        draw_status_text(im0_annotated, people_detected, max_confidence, paused, 
                        selection_state['selection_complete'], 
                        selection_state['teacher_id'], 
                        selection_state['student_id'], w, h)
        draw_progress(im0_annotated, frame_count, start_frame, end_frame, w)
        
        if not paused and selection_state['selection_complete']:
            out.write(im0_annotated)
        
        cv2.imshow("pose-tracking", im0_annotated)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" ") and selection_state['selection_complete']:
            paused = not paused
            print("暂停" if paused else "继续播放")
        
        if selection_state['selection_complete'] and paused:
            paused = False
        
        if not paused:
            frame_count += 1
    
    generate_analysis_outputs(cap, video_path, output_dir, base_name, frame_data, 
                            start_frame, end_frame, fps, 
                            selection_state['teacher_id'], selection_state['student_id'])

    show_results(similarity_scores, start_frame, end_frame, fps, 
                selection_state['teacher_id'], selection_state['student_id'])

    out.release()
    cap.release()
    cv2.destroyAllWindows()


def mouse_callback(event, x, y, flags, param):
    """鼠标回调函数"""
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_data = param
        selection_state = mouse_data['selection_state']
        person_boxes = mouse_data['person_boxes']
        
        # 只有在未完成选择时才处理点击
        if selection_state['selection_complete']:
            return
        
        print(f"鼠标点击位置: ({x}, {y})")
        print(f"当前检测到的人员: {list(person_boxes.keys())}")
        
        # 检查点击位置是否在某个人的边界框内
        for track_id, box in person_boxes.items():
            x1, y1, x2, y2 = box
            print(f"Person {track_id} 边界框: ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")  # 调试信息
            
            if x1 <= x <= x2 and y1 <= y <= y2:
                print(f"点击命中 Person {track_id}")
                
                if selection_state['selection_mode'] == "teacher":
                    selection_state['teacher_id'] = track_id
                    selection_state['selection_mode'] = "student"
                    print(f"选择老师: Person {track_id}")
                    print("请点击选择学生...")
                    
                elif (selection_state['selection_mode'] == "student" and 
                      track_id != selection_state['teacher_id']):
                    selection_state['student_id'] = track_id
                    selection_state['selection_complete'] = True
                    print(f"选择学生: Person {track_id}")
                    print("选择完成! 开始分析动作相似度...")
                    print("按空格键暂停/继续播放，按'q'键退出")
                elif track_id == selection_state['teacher_id']:
                    print("不能选择同一个人作为学生!")
                break
        else:
            print("点击位置不在任何人员边界框内")  # 调试信息


def show_results(similarity_scores, start_frame, end_frame, fps, teacher_id, student_id):
    """显示分析结果"""
    if similarity_scores:
        avg_similarity = np.mean(similarity_scores)
        max_similarity = np.max(similarity_scores)
        min_similarity = np.min(similarity_scores)
        
        print(f"\n=== 老师-学生动作一致性分析结果 ===")
        print(f"分析片段: Frame {start_frame} 到 {end_frame}")
        print(f"片段时长: {(end_frame-start_frame)/fps:.1f}秒")
        print(f"老师ID: {teacher_id}")
        print(f"学生ID: {student_id}")
        print(f"平均相似度: {avg_similarity:.3f}")
        print(f"最高相似度: {max_similarity:.3f}")
        print(f"最低相似度: {min_similarity:.3f}")
        print(f"分析帧数: {len(similarity_scores)}")
        
        # 评价阈值：0.8，0.6和0.4
        if avg_similarity >= 0.8:
            print("评价: 学生动作与老师非常一致! ")
        elif avg_similarity >= 0.6:
            print("评价: 学生动作与老师比较一致! ")
        elif avg_similarity >= 0.4:
            print("评价: 学生动作需要改进")
        else:
            print("评价: 学生动作与老师差异较大，需要多练习")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dance Move Similarity Analyzer")
    parser.add_argument("--video_path", type=str, default="video/dance1.mp4", help="Path to the input video file")
    args = parser.parse_args()
    run_dance_analyzer(args.video_path)