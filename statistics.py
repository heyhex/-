import os
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from config import OUTPUT_CODEC


def generate_analysis_outputs(cap, video_path, output_dir, base_name, frame_data, 
                            start_frame, end_frame, fps, teacher_id, student_id):
    """
    生成所有分析输出文件
    """
    if not frame_data:
        print("没有相似度数据，跳过输出文件生成")
        return
    
    print(f"\n开始生成分析报告...")
    
    generate_csv_report(output_dir, base_name, frame_data, start_frame, end_frame, 
                       fps, teacher_id, student_id)
    
    generate_similarity_plot(output_dir, base_name, frame_data)
    
    extract_worst_segment(cap, video_path, output_dir, base_name, frame_data, fps)
    
    print(f"所有分析报告生成完成！输出目录: {output_dir}")


def generate_csv_report(output_dir, base_name, frame_data, start_frame, end_frame, 
                       fps, teacher_id, student_id):
    """
    生成CSV统计报告
    """
    try:
        df = pd.DataFrame(frame_data)
        
        similarity_scores = [d['similarity'] for d in frame_data]
        avg_similarity = np.mean(similarity_scores)
        max_similarity = np.max(similarity_scores)
        min_similarity = np.min(similarity_scores)
        std_similarity = np.std(similarity_scores)
        
        # 找到最高和最低相似度的帧信息
        max_idx = np.argmax(similarity_scores)
        min_idx = np.argmin(similarity_scores)
        best_frame_info = frame_data[max_idx]
        worst_frame_info = frame_data[min_idx]
        
        summary_data = {
            'metric': [
                'average_similarity', 'max_similarity', 'min_similarity', 
                'std_similarity', 'total_frames', 'segment_duration_seconds',
                'teacher_id', 'student_id', 'start_frame', 'end_frame',
                'best_frame_number', 'best_frame_timestamp', 'worst_frame_number', 
                'worst_frame_timestamp'
            ],
            'value': [
                avg_similarity, max_similarity, min_similarity, std_similarity,
                len(frame_data), (end_frame - start_frame) / fps,
                teacher_id, student_id, start_frame, end_frame,
                best_frame_info['frame_number'], best_frame_info['timestamp'],
                worst_frame_info['frame_number'], worst_frame_info['timestamp']
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        
        csv_path = os.path.join(output_dir, f"{base_name}_detailed_results.csv")
        df.to_csv(csv_path, index=False)
        
        summary_path = os.path.join(output_dir, f"{base_name}_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        
        print(f"CSV报告已保存:")
        print(f"--详细数据: {csv_path}")
        print(f"--统计摘要: {summary_path}")
        
        print(f"--平均相似度: {avg_similarity:.3f}")
        print(f"--最高相似度: {max_similarity:.3f} (帧 {best_frame_info['frame_number']})")
        print(f"--最低相似度: {min_similarity:.3f} (帧 {worst_frame_info['frame_number']})")
        
    except Exception as e:
        print(f"生成CSV报告时出错: {e}")


def generate_similarity_plot(output_dir, base_name, frame_data):
    """
    生成相似度趋势图
    """
    try:
        timestamps = [d['timestamp'] for d in frame_data]
        similarities = [d['similarity'] for d in frame_data]
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        ax.plot(timestamps, similarities, 'b-', linewidth=2, label='similarity', alpha=0.8)
        
        # 添加平均线
        avg_similarity = np.mean(similarities)
        ax.axhline(y=avg_similarity, color='orange', linestyle='--', linewidth=2,
                   label=f'average: {avg_similarity:.3f}')
        
        max_idx = np.argmax(similarities)
        min_idx = np.argmin(similarities)
        
        ax.plot(timestamps[max_idx], similarities[max_idx], 'go', markersize=10, 
                label=f'max: {similarities[max_idx]:.3f}')
        ax.plot(timestamps[min_idx], similarities[min_idx], 'ro', markersize=10, 
                label=f'min: {similarities[min_idx]:.3f}')
        
        ax.fill_between(timestamps, 0.8, 1.0, alpha=0.2, color='green', label='perfect (≥0.8)')
        ax.fill_between(timestamps, 0.6, 0.8, alpha=0.2, color='yellow', label='good (0.6-0.8)')
        ax.fill_between(timestamps, 0.4, 0.6, alpha=0.2, color='orange', label='normal (0.4-0.6)')
        ax.fill_between(timestamps, 0.0, 0.4, alpha=0.2, color='red', label='bad (<0.4)')
        
        ax.set_xlabel('time (s)', fontsize=12)
        ax.set_ylabel('similarity', fontsize=12)
        ax.set_title(f'similarity plot - {base_name}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=10)
        ax.set_ylim(0, 1)
        
        stats_text = f"""INFO:
        average: {avg_similarity:.3f}
        std: {np.std(similarities):.3f}
        total number: {len(similarities)}"""
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, f"{base_name}_similarity_trend.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"相似度趋势图已保存: {plot_path}")
        
    except Exception as e:
        print(f"生成趋势图时出错: {e}")


def extract_worst_segment(cap, video_path, output_dir, base_name, frame_data, fps):
    """
    提取最差帧附近3秒的视频片段
    """
    try:
        # 找到相似度最低的帧
        similarities = [d['similarity'] for d in frame_data]
        min_idx = np.argmin(similarities)
        worst_frame = frame_data[min_idx]['frame_number']
        worst_similarity = similarities[min_idx]
        worst_timestamp = frame_data[min_idx]['timestamp']
        
        print(f"最差帧: {worst_frame}, 相似度: {worst_similarity:.3f}, 时间: {worst_timestamp:.1f}s")
        
        segment_frames = int(3 * fps)
        segment_start = max(0, worst_frame - segment_frames // 2)
        segment_end = worst_frame + segment_frames // 2
        
        # 这里需要确保不超出视频范围
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        segment_end = min(segment_end, total_frames - 1)
        
        # 重新打开视频用于提取片段
        extract_cap = cv2.VideoCapture(video_path)
        w = int(extract_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(extract_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        segment_path = os.path.join(output_dir, f"{base_name}_worst_segment.mp4")
        segment_out = cv2.VideoWriter(segment_path, cv2.VideoWriter_fourcc(*OUTPUT_CODEC), 
                                    fps, (w, h))
        
        extract_cap.set(cv2.CAP_PROP_POS_FRAMES, segment_start)
        
        current_frame = segment_start
        frames_written = 0
        
        while current_frame <= segment_end:
            ret, frame = extract_cap.read()
            if not ret:
                break
            
            time_text = f"Time: {((current_frame - segment_start) / fps):.1f}s"
            cv2.putText(frame, time_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, (255, 255, 255), 2)
            
            # 在最差帧添加特殊标记
            if current_frame == worst_frame:
                # 添加红色边框
                cv2.rectangle(frame, (5, 5), (w-5, h-5), (0, 0, 255), 8)
                
                cv2.putText(frame, "WORST FRAME", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.putText(frame, f"Similarity: {worst_similarity:.3f}", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f"Frame: {current_frame}", (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            segment_out.write(frame)
            frames_written += 1
            current_frame += 1
        
        segment_out.release()
        extract_cap.release()
        
        segment_duration = frames_written / fps
        print(f"最差片段已提取: {segment_path}")
        print(f"--片段范围: Frame {segment_start} 到 {segment_end}")
        print(f"--片段时长: {segment_duration:.1f}秒")
        print(f"--写入帧数: {frames_written}")
        
    except Exception as e:
        print(f"提取最差片段时出错: {e}")