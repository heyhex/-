import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from datetime import datetime
from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

from config import CONFIDENCE_THRESHOLD, MAX_POSE_HISTORY, OUTPUT_CODEC
from similarity import calculate_pose_similarity
from pose_drawer import draw_person_labels, draw_custom_pose, draw_similarity_info
from detection_processor import check_high_confidence_people, process_detections
from user_interface import draw_status_text, draw_progress
from statistics import generate_analysis_outputs

st.set_page_config(
    page_title="舞蹈动作相似度分析工具",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* 全局背景 */
    .main {
        background-color: #FAFBFC;
        padding: 1rem;
    }
    
    /* 标题样式 */
    .main-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 500;
        color: #1E3A8A;
        margin-bottom: 2rem;
        padding: 1.5rem;
        background: white;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(30, 58, 138, 0.1);
    }
    
    /* 卡片容器 */
    .card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
        border: 1px solid #E5E7EB;
    }
    
    /* 按钮样式 */
    .stButton > button {
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.5rem;
        font-weight: 500;
        width: 100%;
        transition: all 0.2s ease;
    }
    
    .stButton > button[kind="primary"] {
        background-color: #2563EB;
        color: white;
    }
    
    .stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
    }
    
    .stButton > button:not([kind="primary"]) {
        background-color: white;
        color: #374151;
        border: 1px solid #D1D5DB;
    }
    
    .stButton > button:not([kind="primary"]):hover {
        background-color: #F9FAFB;
        border-color: #2563EB;
    }
    
    /* 指标卡片 */
    .metric-card {
        background: white;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #E5E7EB;
        margin: 0.5rem 0;
    }
    
    .metric-card h3 {
        color: #1E3A8A;
        margin: 0;
        font-size: 1.5rem;
        font-weight: 600;
    }
    
    .metric-card p {
        color: #6B7280;
        margin: 0.5rem 0 0 0;
        font-size: 0.9rem;
    }
    
    /* 状态指示器 */
    .status-success {
        background-color: #10B981;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        margin: 0.25rem 0;
        font-size: 0.9rem;
        display: inline-block;
        width: 100%;
        text-align: center;
    }
    
    .status-waiting {
        background-color: #6B7280;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        margin: 0.25rem 0;
        font-size: 0.9rem;
        display: inline-block;
        width: 100%;
        text-align: center;
    }
    
    /* 侧边栏样式 */
    .css-1d391kg {
        background-color: #F8FAFC;
    }
    
    /* 选项卡样式 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #F1F5F9;
        border-radius: 8px;
        padding: 0.25rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 6px;
        color: #64748B;
        border: none;
        padding: 0.75rem 1rem;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: white;
        color: #1E3A8A;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    
    /* 文件上传区域 */
    .stFileUploader {
        border-radius: 8px;
    }
    
    /* 进度条 */
    .stProgress .st-bo {
        background-color: #E5E7EB;
        border-radius: 4px;
    }
    
    .stProgress .st-bp {
        background-color: #2563EB;
        border-radius: 4px;
    }
    
    /* 输入框 */
    .stNumberInput > div > div > input {
        border-radius: 6px;
        border: 1px solid #D1D5DB;
    }
    
    .stSelectbox > div > div > div {
        border-radius: 6px;
        border: 1px solid #D1D5DB;
    }
    
    /* 滑块 */
    .stSlider > div > div > div {
        background-color: #2563EB;
    }
    
    /* 警告和信息框 */
    .stAlert {
        border-radius: 8px;
        border: none;
    }
    
    /* 隐藏streamlit标记 */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* 数据框样式 */
    .dataframe {
        border-radius: 8px;
        border: 1px solid #E5E7EB;
    }
</style>
""", unsafe_allow_html=True)

def init_session_state():
    """初始化session state"""
    defaults = {
        'video_uploaded': False,
        'segment_selected': False,
        'teacher_selected': False,
        'student_selected': False,
        'analysis_complete': False,
        'results_data': None,
        'teacher_id': None,
        'student_id': None
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def main():
    init_session_state()
    
    st.markdown('<h1 class="main-title">舞蹈动作相似度分析系统</h1>', unsafe_allow_html=True)
    
    render_sidebar()
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "上传视频", 
        "选择片段", 
        "选择人员", 
        "分析结果"
    ])
    
    with tab1:
        upload_video_tab()
    
    with tab2:
        if st.session_state.video_uploaded:
            select_segment_tab()
        else:
            st.warning("请先上传视频文件")
    
    with tab3:
        if st.session_state.segment_selected:
            select_people_tab()
        else:
            st.warning("请先选择视频片段")
    
    with tab4:
        if st.session_state.analysis_complete:
            show_results_tab()
        else:
            st.warning("请完成前面的步骤后开始分析")

def render_sidebar():
    """渲染侧边栏"""
    with st.sidebar:
        st.markdown("### 配置参数")
        
        st.session_state.confidence_threshold = st.slider(
            "置信度阈值", 
            min_value=0.1, 
            max_value=1.0, 
            value=CONFIDENCE_THRESHOLD, 
            step=0.1,
            help="用于人物检测的置信度阈值"
        )
        
        st.session_state.model_choice = st.selectbox(
            "YOLO模型选择",
            ["yolo11n-pose.pt", "yolo11s-pose.pt", "yolo11m-pose.pt", "yolo11l-pose.pt"],
            help="较大的模型准确度更高但速度更慢"
        )
        
        st.markdown("---")
        st.markdown("### 分析进度")
        
        # 状态显示
        status_items = [
            ("video_uploaded", "视频上传", "视频已上传", "等待上传视频"),
            ("segment_selected", "片段选择", "片段已选择", "等待选择片段"),
            ("teacher_selected", "老师选择", "老师已选择", "等待选择老师"),
            ("student_selected", "学生选择", "学生已选择", "等待选择学生"),
            ("analysis_complete", "分析完成", "分析完成", "等待开始分析")
        ]
        
        for key, title, success_msg, wait_msg in status_items:
            if st.session_state[key]:
                st.markdown(f'<div class="status-success">{success_msg}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="status-waiting">{wait_msg}</div>', unsafe_allow_html=True)

def upload_video_tab():
    """视频上传标签页"""
    st.markdown("### 视频文件上传")
    
    uploaded_file = st.file_uploader(
        "选择视频文件",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="支持 MP4、AVI、MOV、MKV 格式"
    )
    
    if uploaded_file is not None:
        # 保存上传的文件到临时目录
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            st.session_state.video_path = tmp_file.name
            st.session_state.video_name = uploaded_file.name
            st.session_state.video_uploaded = True
        
        st.success(f"视频上传成功: {uploaded_file.name}")
        
        display_video_info()

def display_video_info():
    """显示视频信息"""
    cap = cv2.VideoCapture(st.session_state.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    st.markdown("### 视频信息")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{duration:.1f}</h3>
            <p>时长(秒)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{fps:.0f}</h3>
            <p>帧率(FPS)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{width}×{height}</h3>
            <p>分辨率</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{frame_count:,}</h3>
            <p>总帧数</p>
        </div>
        """, unsafe_allow_html=True)

def select_segment_tab():
    """选择片段标签页"""
    st.markdown("### 视频片段选择")
    
    cap = cv2.VideoCapture(st.session_state.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    
    st.info(f"视频总时长: {duration:.1f}秒 ({frame_count:,} 帧)")
    
    # 时间选择器
    col1, col2 = st.columns(2)
    with col1:
        start_time = st.number_input(
            "起始时间 (秒)",
            min_value=0.0,
            max_value=duration-1,
            value=0.0,
            step=0.1,
            format="%.1f"
        )
    
    with col2:
        end_time = st.number_input(
            "结束时间 (秒)",
            min_value=start_time+1,
            max_value=duration,
            value=min(start_time+10, duration),
            step=0.1,
            format="%.1f"
        )
    
    # 转换为帧数
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    
    st.markdown(f"**选择片段**: {start_time:.1f}s - {end_time:.1f}s (第 {start_frame:,} - {end_frame:,} 帧)")
    
    st.markdown("### 片段预览")
    preview_frame = st.slider(
        "拖动预览不同时间点",
        min_value=start_frame,
        max_value=end_frame,
        value=start_frame
    )
    
    # 显示预览帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, preview_frame)
    ret, frame = cap.read()
    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, caption=f"第 {preview_frame:,} 帧 ({preview_frame/fps:.1f}s)", use_container_width=True)
    
    cap.release()
    
    if st.button("确认选择片段", type="primary"):
        st.session_state.start_frame = start_frame
        st.session_state.end_frame = end_frame
        st.session_state.segment_selected = True
        st.success("视频片段选择完成")
        st.rerun()

def select_people_tab():
    """选择人员标签页"""
    st.markdown("### 人员角色选择")
    
    # 显示当前模型状态
    col1, col2 = st.columns([3, 1])
    
    with col1:
        current_model = st.session_state.get('model_choice', 'yolo11n-pose.pt')
        loaded_model = st.session_state.get('loaded_model_name', '未加载')
        
        if loaded_model != current_model:
            st.warning(f"模型选择已更改: {loaded_model} → {current_model}")
        else:
            st.info(f"当前模型: {loaded_model}")
    
    with col2:
        if st.button("重新加载模型"):
            reload_model()
    
    if 'model' not in st.session_state:
        load_initial_model()

    if st.button("开始扫描人物", type="primary"):
        scan_for_people_streamlit()
    
    if hasattr(st.session_state, 'detection_frame'):
        display_people_selection_streamlit()

def load_initial_model():
    """加载初始模型"""
    current_model = st.session_state.get('model_choice', 'yolo11n-pose.pt')
    
    with st.spinner(f"正在加载YOLO模型 {current_model}..."):
        try:
            st.session_state.model = YOLO(current_model)
            st.session_state.loaded_model_name = current_model
            st.success(f"模型 {current_model} 加载成功")
        except Exception as e:
            st.error(f"模型加载失败: {str(e)}")

def reload_model():
    """重新加载模型"""
    current_model = st.session_state.get('model_choice', 'yolo11n-pose.pt')
    
    with st.spinner(f"正在重新加载模型 {current_model}..."):
        try:
            if 'model' in st.session_state:
                del st.session_state.model
            
            st.session_state.model = YOLO(current_model)
            st.session_state.loaded_model_name = current_model
            st.success(f"模型 {current_model} 重新加载成功")
            
            # 清除之前的检测结果，因为模型已更改
            if hasattr(st.session_state, 'detection_frame'):
                del st.session_state.detection_frame
                del st.session_state.detection_results
                del st.session_state.detection_frame_num
                
        except Exception as e:
            st.error(f"模型重新加载失败: {str(e)}")

def scan_for_people_streamlit():
    """扫描人物"""
    cap = cv2.VideoCapture(st.session_state.video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.start_frame)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    frame_count = st.session_state.start_frame
    max_frames_to_scan = min(100, st.session_state.end_frame - st.session_state.start_frame)
    
    for i in range(max_frames_to_scan):
        ret, frame = cap.read()
        if not ret:
            break
        
        progress_bar.progress((i + 1) / max_frames_to_scan)
        status_text.text(f"正在扫描第 {frame_count:,} 帧...")
        
        results = st.session_state.model.track(frame, persist=True)
        has_people, max_conf = check_high_confidence_people(results)
        
        if has_people:
            st.session_state.detection_frame = frame
            st.session_state.detection_results = results
            st.session_state.detection_frame_num = frame_count
            status_text.success(f"在第 {frame_count:,} 帧检测到人物 (置信度: {max_conf:.3f})")
            break
        
        frame_count += 1
    else:
        status_text.error("未检测到置信度足够高的人物，请尝试降低置信度阈值")
    
    cap.release()

def display_people_selection_streamlit():
    """显示人物选择"""
    st.markdown("### 检测结果")
    
    results = st.session_state.detection_results
    person_boxes, _ = process_detections(results, False, None, None)
    
    if not person_boxes:
        st.warning("当前帧没有检测到人物")
        return
    
    annotated_frame = st.session_state.detection_frame.copy()
    annotated_frame = draw_custom_pose(
        annotated_frame, results, 
        st.session_state.teacher_id,
        st.session_state.student_id,
        False
    )
    
    draw_person_labels(
        annotated_frame, person_boxes,
        st.session_state.teacher_id,
        st.session_state.student_id,
        False
    )
    
    frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    st.image(frame_rgb, caption=f"第 {st.session_state.detection_frame_num:,} 帧", use_container_width=True)
    
    st.markdown("### 角色分配")
    col1, col2 = st.columns(2)
    
    person_ids = list(person_boxes.keys())
    
    with col1:
        st.markdown("**选择老师**")
        teacher_id = st.selectbox(
            "老师",
            options=[None] + person_ids,
            format_func=lambda x: "请选择..." if x is None else f"人物 {x}",
            key="teacher_select",
            label_visibility="collapsed"
        )
        if teacher_id is not None:
            st.session_state.teacher_id = teacher_id
            st.session_state.teacher_selected = True
    
    with col2:
        st.markdown("**选择学生**")
        available_students = [pid for pid in person_ids if pid != teacher_id]
        student_id = st.selectbox(
            "学生",
            options=[None] + available_students,
            format_func=lambda x: "请选择..." if x is None else f"人物 {x}",
            key="student_select",
            label_visibility="collapsed"
        )
        if student_id is not None:
            st.session_state.student_id = student_id
            st.session_state.student_selected = True
    
    if (st.session_state.teacher_selected and st.session_state.student_selected):
        st.markdown("---")
        if st.button("开始相似度分析", type="primary"):
            run_analysis_streamlit()

def run_analysis_streamlit():
    """运行分析"""
    st.markdown("### 正在分析中...")
    
    similarity_scores, frame_data = analyze_video_segment()
    
    if similarity_scores:
        base_name = os.path.splitext(st.session_state.video_name)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"analysis_results_{base_name}_{timestamp}"
        
        st.session_state.results_data = {
            'similarity_scores': similarity_scores,
            'frame_data': frame_data,
            'output_dir': output_dir,
            'base_name': base_name
        }
        
        st.session_state.analysis_complete = True
        st.success("分析完成！请查看结果标签页。")
        
        st.rerun()
    else:
        st.error("分析失败，没有收集到数据")

def analyze_video_segment():
    """分析视频片段"""
    cap = cv2.VideoCapture(st.session_state.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # 设置到起始位置
    cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.start_frame)
    
    frame_count = st.session_state.start_frame
    total_frames = st.session_state.end_frame - st.session_state.start_frame
    similarity_scores = []
    frame_data = []
    
    # 进度条
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # 分析循环
    while frame_count <= st.session_state.end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 更新进度
        progress = (frame_count - st.session_state.start_frame) / total_frames
        progress_bar.progress(progress)
        status_text.text(f"正在分析第 {frame_count:,} 帧... ({progress*100:.1f}%)")
        
        results = st.session_state.model.track(frame, persist=True)
        _, current_poses = process_detections(
            results, True, st.session_state.teacher_id, st.session_state.student_id
        )
        
        if (st.session_state.teacher_id in current_poses and 
            st.session_state.student_id in current_poses):
            similarity = calculate_pose_similarity(
                current_poses[st.session_state.teacher_id],
                current_poses[st.session_state.student_id]
            )
            
            similarity_scores.append(similarity)
            frame_data.append({
                'frame_number': frame_count,
                'timestamp': (frame_count - st.session_state.start_frame) / fps,
                'similarity': similarity,
                'teacher_id': st.session_state.teacher_id,
                'student_id': st.session_state.student_id
            })
        
        frame_count += 1
    
    cap.release()
    status_text.success("分析完成！")
    
    return similarity_scores, frame_data

def show_results_tab():
    """显示结果标签页"""
    st.markdown("### 分析结果报告")
    
    if not st.session_state.results_data:
        st.error("没有分析结果数据")
        return
    
    similarity_scores = st.session_state.results_data['similarity_scores']
    frame_data = st.session_state.results_data['frame_data']
    
    if not similarity_scores:
        st.warning("没有收集到相似度数据")
        return
    
    avg_similarity = np.mean(similarity_scores)
    max_similarity = np.max(similarity_scores)
    min_similarity = np.min(similarity_scores)
    std_similarity = np.std(similarity_scores)
    
    st.markdown("#### 统计指标")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{avg_similarity:.3f}</h3>
            <p>平均相似度</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{max_similarity:.3f}</h3>
            <p>最高相似度</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{min_similarity:.3f}</h3>
            <p>最低相似度</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{std_similarity:.3f}</h3>
            <p>标准差</p>
        </div>
        """, unsafe_allow_html=True)
    
    show_evaluation(avg_similarity)
    
    show_similarity_trend(frame_data, avg_similarity)
    
    st.markdown("#### 详细数据")
    df = pd.DataFrame(frame_data)
    st.dataframe(df, use_container_width=True)
    
    # 下载功能
    st.markdown("#### 数据导出")
    csv_data = df.to_csv(index=False)
    st.download_button(
        label="下载 CSV 数据",
        data=csv_data,
        file_name=f"{st.session_state.results_data['base_name']}_results.csv",
        mime="text/csv",
        type="primary"
    )

def show_evaluation(avg_similarity):
    """显示评价"""
    st.markdown("#### 评价结果")
    
    if avg_similarity >= 0.8:
        st.success("学生动作与老师非常一致，表现优秀！")
    elif avg_similarity >= 0.6:
        st.success("学生动作与老师比较一致，表现良好！")
    elif avg_similarity >= 0.4:
        st.warning("学生动作表现一般，需要继续改进")
    else:
        st.error("学生动作与老师差异较大，需要加强练习")

def show_similarity_trend(frame_data, avg_similarity):
    """显示相似度趋势图"""
    st.markdown("#### 相似度变化趋势")
    df = pd.DataFrame(frame_data)
    
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor('white')
    
    ax.plot(df['timestamp'], df['similarity'], color='#2563EB', linewidth=2, alpha=0.9)
    ax.axhline(y=avg_similarity, color='#64748B', linestyle='--', linewidth=1.5, 
               label=f'average: {avg_similarity:.3f}')
    
    ax.fill_between(df['timestamp'], 0.8, 1.0, alpha=0.15, color='#10B981', label='perfect (≥0.8)')
    ax.fill_between(df['timestamp'], 0.6, 0.8, alpha=0.15, color='#3B82F6', label='good (0.6-0.8)')
    ax.fill_between(df['timestamp'], 0.4, 0.6, alpha=0.15, color='#F59E0B', label='normal (0.4-0.6)')
    ax.fill_between(df['timestamp'], 0.0, 0.4, alpha=0.15, color='#EF4444', label='bad (<0.4)')
    
    ax.set_xlabel('time (s)', fontsize=11, color='#374151')
    ax.set_ylabel('similarity', fontsize=11, color='#374151')
    ax.set_title('action change', fontsize=13, color='#1F2937', pad=20)
    ax.grid(True, alpha=0.2, color='#E5E7EB')
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#E5E7EB')
    ax.set_ylim(0, 1)
    
    for spine in ax.spines.values():
        spine.set_color('#E5E7EB')
        spine.set_linewidth(0.8)
    
    ax.tick_params(colors='#6B7280', labelsize=10)
    
    plt.tight_layout()
    st.pyplot(fig)

if __name__ == "__main__":
    main()