import numpy as np
from config import JOINT_CONNECTIONS, KEYPOINT_CONFIDENCE_THRESHOLD, SIMILARITY_ANGLE_THRESHOLD


def calculate_joint_angles(keypoints):
    """
    计算关键关节的角度
    """
    angles = []
    
    for p1_idx, p2_idx, p3_idx in JOINT_CONNECTIONS:
        if (p1_idx < len(keypoints) and p2_idx < len(keypoints) and p3_idx < len(keypoints) and
            keypoints[p1_idx][2] > KEYPOINT_CONFIDENCE_THRESHOLD and 
            keypoints[p2_idx][2] > KEYPOINT_CONFIDENCE_THRESHOLD and 
            keypoints[p3_idx][2] > KEYPOINT_CONFIDENCE_THRESHOLD):
            
            p1 = keypoints[p1_idx][:2]
            p2 = keypoints[p2_idx][:2]
            p3 = keypoints[p3_idx][:2]
            
            v1 = p1 - p2
            v2 = p3 - p2
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.degrees(np.arccos(cos_angle))
            angles.append(angle)
        else:
            angles.append(None)
    
    return angles


def calculate_pose_similarity(keypoints1, keypoints2):
    """
    计算两个人姿态的相似度
    """
    if keypoints1 is None or keypoints2 is None:
        return 0.0
    
    # 只使用置信度高的关键点
    valid_points1 = keypoints1[keypoints1[:, 2] > KEYPOINT_CONFIDENCE_THRESHOLD]
    valid_points2 = keypoints2[keypoints2[:, 2] > KEYPOINT_CONFIDENCE_THRESHOLD]
    
    if len(valid_points1) < 3 or len(valid_points2) < 3:
        return 0.0
    
    # 计算关键点之间的角度相似度
    angles1 = calculate_joint_angles(keypoints1)
    angles2 = calculate_joint_angles(keypoints2)
    
    if len(angles1) == 0 or len(angles2) == 0:
        return 0.0
    
    # 计算角度差异的平均值
    angle_diffs = []
    for a1, a2 in zip(angles1, angles2):
        if a1 is not None and a2 is not None:
            diff = abs(a1 - a2)
            # 这里需要处理角度的周期性
            diff = min(diff, 360 - diff)
            angle_diffs.append(diff)
    
    if len(angle_diffs) == 0:
        return 0.0
    
    # 归一化到0-1
    avg_diff = np.mean(angle_diffs)
    similarity = max(0, 1 - avg_diff / SIMILARITY_ANGLE_THRESHOLD)
    
    return similarity