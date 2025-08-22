# 置信度阈值
CONFIDENCE_THRESHOLD = 0.8

# 姿态关键点置信度阈值
KEYPOINT_CONFIDENCE_THRESHOLD = 0.5

# 姿态历史记录最大帧数
MAX_POSE_HISTORY = 30

# 相似度计算相关参数：90度差异对应0相似度
SIMILARITY_ANGLE_THRESHOLD = 90

OUTPUT_CODEC = "mp4v"

FONT_SCALE = 0.8
FONT_THICKNESS = 2
BOX_THICKNESS = 2

COLORS = {
    'teacher': (0, 255, 0),
    'student': (255, 0, 0),
    'unselected': (128, 128, 128),
    'white': (255, 255, 255),
    'yellow': (0, 255, 255),
    'progress': (255, 255, 0),
}

# COCO姿态关键点连接定义
JOINT_CONNECTIONS = [
    (5, 7, 9),   # 左臂角度 (肩-肘-腕)
    (6, 8, 10),  # 右臂角度 (肩-肘-腕)
    (11, 13, 15), # 左腿角度 (髋-膝-踝)
    (12, 14, 16), # 右腿角度 (髋-膝-踝)
    (5, 11, 13),  # 左侧躯干角度 (肩-髋-膝)
    (6, 12, 14),  # 右侧躯干角度 (肩-髋-膝)
]

# 骨架连接定义
SKELETON_CONNECTIONS = [
    [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
    [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
    [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
    [2, 4], [3, 5], [4, 6], [5, 7]
]