import cv2
from config import COLORS, FONT_SCALE, FONT_THICKNESS

# 全局变量
start_frame = None
end_frame = None
total_frames = 0
current_pos = 0
selection_mode = True

def trackbar_callback(val):
    """进度条回调函数"""
    global current_pos
    current_pos = val

def select_video_segment(cap):
    """
    让用户选择视频片段
    """
    global start_frame, end_frame, total_frames, current_pos, selection_mode
    
    # 重置状态
    start_frame = None
    end_frame = None
    selection_mode = True
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print("\n=== 视频片段选择 ===")
    print(f"视频总帧数: {total_frames}")
    print(f"视频时长: {total_frames/fps:.1f}秒")
    print("使用进度条选择起始和结束位置:")
    print("1. 拖动进度条到起始位置，按's'键设置起始点")
    print("2. 拖动进度条到结束位置，按'e'键设置结束点")
    print("3. 按'c'键确认选择，开始分析")
    print("4. 按'r'键重置选择")
    
    cv2.namedWindow("Video Segment Selection")
    cv2.createTrackbar("Position", "Video Segment Selection", 0, total_frames-1, trackbar_callback)
    
    while selection_mode:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
        ret, frame = cap.read()
        
        if not ret:
            break
            
        info_frame = draw_info_frame(frame, fps)
        cv2.imshow("Video Segment Selection", info_frame)
        
        if not handle_keys(fps):
            cv2.destroyWindow("Video Segment Selection")
            return None
            
        # 更新进度条位置
        current_pos = cv2.getTrackbarPos("Position", "Video Segment Selection")
    
    cv2.destroyWindow("Video Segment Selection")
    return start_frame, end_frame

def draw_info_frame(frame, fps):
    """绘制信息界面"""
    info_frame = frame.copy()
    current_time = current_pos / fps
    
    cv2.putText(info_frame, f"Frame: {current_pos}/{total_frames}", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['white'], 2)
    cv2.putText(info_frame, f"Time: {current_time:.1f}s", 
               (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['white'], 2)
    
    # 显示起始和结束点
    if start_frame is not None:
        start_time = start_frame / fps
        cv2.putText(info_frame, f"Start: Frame {start_frame} ({start_time:.1f}s)", 
                   (10, 110), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, COLORS['teacher'], 2)
    
    if end_frame is not None:
        end_time = end_frame / fps
        cv2.putText(info_frame, f"End: Frame {end_frame} ({end_time:.1f}s)", 
                   (10, 150), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, COLORS['student'], 2)
    
    draw_instructions(info_frame)
    
    return info_frame

def draw_instructions(frame):
    """绘制操作提示"""
    if start_frame is None:
        cv2.putText(frame, "Press 'S' to set START point", 
                   (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 
                   FONT_SCALE, COLORS['yellow'], 2)
    elif end_frame is None:
        cv2.putText(frame, "Press 'E' to set END point", 
                   (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 
                   FONT_SCALE, COLORS['yellow'], 2)
    else:
        cv2.putText(frame, "Press 'C' to CONFIRM selection", 
                   (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 
                   FONT_SCALE, COLORS['teacher'], 2)
    
    cv2.putText(frame, "Press 'R' to RESET, 'Q' to quit", 
               (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 
               FONT_SCALE, COLORS['white'], 2)

def handle_keys(fps):
    """处理按键事件"""
    global start_frame, end_frame, selection_mode
    
    key = cv2.waitKey(30) & 0xFF
    
    if key == ord('s'):
        start_frame = current_pos
        print(f"设置起始点: Frame {start_frame} ({current_pos/fps:.1f}s)")
    elif key == ord('e'):
        if start_frame is not None:
            if current_pos > start_frame:
                end_frame = current_pos
                print(f"设置结束点: Frame {end_frame} ({current_pos/fps:.1f}s)")
                print(f"选择片段长度: {(end_frame-start_frame)/fps:.1f}秒")
            else:
                print("结束点必须在起始点之后!")
        else:
            print("请先设置起始点!")
    elif key == ord('r'):
        start_frame = None
        end_frame = None
        print("重置选择")
    elif key == ord('c'):
        if start_frame is not None and end_frame is not None:
            selection_mode = False
            print(f"确认选择片段: Frame {start_frame} 到 {end_frame}")
            return True
        else:
            print("请先设置起始点和结束点!")
    elif key == ord('q'):
        return False
    
    return True