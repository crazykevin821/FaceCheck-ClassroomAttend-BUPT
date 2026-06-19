# 系统架构文档

## 总体架构

FaceCheck-ClassroomAttend-BUPT 采用**单文件全栈架构**，将数据库、业务逻辑、UI 全部封装在 `app.py` 中，降低部署和分发门槛。

```mermaid
graph TB
    subgraph "表现层 (Tkinter GUI)"
        LOGIN["登录界面<br/>LoginUI"]
        TEACHER["教师控制台<br/>TeacherDashboard"]
        STUDENT["学生端<br/>StudentDashboard"]
    end

    subgraph "业务逻辑层"
        AUTH["认证与权限<br/>SHA256加密"]
        FACE["人脸识别引擎<br/>YuNet + SFace"]
        ATTEND["考勤管理<br/>签到/签退/状态"]
        LEAVE["请假系统<br/>申请/审批/凭证"]
        INTERACT["课堂互动<br/>选择题/判断题/词云"]
        NOTIFY["消息通知<br/>系统通知中心"]
        EXPORT["数据导出<br/>Excel/CSV"]
    end

    subgraph "数据层 (SQLite + WAL)"
        DB[("attendance.db")]
        SNAP["抓拍存储<br/>unknown_snapshots/"]
        PROOF["请假凭证<br/>leave_proofs/"]
    end

    subgraph "外部依赖"
        CAM["摄像头<br/>OpenCV"]
        MODEL["人脸模型<br/>ONNX"]
        FEAT["特征库<br/>sface_features.npz"]
    end

    LOGIN --> AUTH
    AUTH -->|教师| TEACHER
    AUTH -->|学生| STUDENT

    TEACHER --> ATTEND
    TEACHER --> LEAVE
    TEACHER --> INTERACT
    TEACHER --> EXPORT

    STUDENT --> FACE
    STUDENT --> LEAVE
    STUDENT --> INTERACT
    STUDENT --> NOTIFY

    FACE --> CAM
    FACE --> MODEL
    FACE --> FEAT

    ATTEND --> DB
    LEAVE --> DB
    LEAVE --> PROOF
    INTERACT --> DB
    NOTIFY --> DB
    FACE --> SNAP
    FACE --> DB
```

## 模块说明

### 1. 认证模块

- **密码安全**：所有密码采用 SHA256 单向哈希存储，不存明文
- **角色隔离**：教师端和学生端完全隔离，接口级别的权限控制
- **密码找回**：通过预设找回码重置密码，支持 6 位最低密码长度校验

### 2. 人脸识别模块

```mermaid
sequenceDiagram
    participant S as 学生
    participant UI as 界面
    participant CAM as 摄像头
    participant YN as YuNet检测器
    participant SF as SFace识别器
    participant DB as 数据库

    S->>UI: 点击"刷脸签到"
    UI->>CAM: 开启摄像头
    loop 每帧处理
        CAM->>YN: 送入视频帧
        YN->>YN: 人脸检测
        alt 检测到人脸
            YN->>SF: 裁剪人脸区域
            SF->>SF: 提取128维特征向量
            SF->>SF: 与特征库余弦相似度匹配
            alt 匹配成功 (>阈值)
                SF->>DB: 写入签到记录
                DB->>UI: 签到成功
                UI->>S: 显示成功 + 3秒倒计时
            else 未匹配 (陌生人)
                SF->>UI: 触发警告
                UI->>UI: 3秒警告→3秒锁定→抓拍存证
            end
        end
    end
```

- **检测模型**：YuNet (ONNX) — 轻量级人脸检测
- **识别模型**：SFace (ONNX) — 128 维人脸特征提取
- **匹配方式**：余弦相似度 + 阈值判定
- **防作弊**：双阶段防误锁机制（3秒警告 → 3秒锁定并抓拍）

### 3. 考勤管理模块

| 状态码 | 含义 | 触发条件 |
|--------|------|----------|
| 正常 | 按时签到签退 | 在有效时间窗口内完成 |
| 迟到 | 迟到签到 | 超过课程开始时间后签到 |
| 早退 | 提前签退 | 在课程结束时间前签退 |
| 缺签退 | 已签到未签退 | 签退窗口关闭时仍未签退 |
| 旷课 | 全程缺席 | 签退窗口关闭时仍未签到 |
| 请假 | 已批准请假 | 教师审批通过 |

### 4. 请假系统

```mermaid
stateDiagram-v2
    [*] --> 待审批: 学生提交申请
    待审批 --> 已批准: 教师批准
    待审批 --> 已拒绝: 教师拒绝
    已批准 --> [*]: 考勤记录标记为"请假"
    已拒绝 --> [*]: 通知学生
```

- 支持上传证明文件（图片/PDF）
- 文件白名单过滤，防止上传可执行文件
- 审批时自动检测是否已有签到记录，防误覆盖

### 5. 课堂互动模块

- **题目类型**：单选题、多选题、判断题、词云
- **自动规整**：选项自动加前缀（A/B/C/D），多选答案自动排序去重
- **实时统计**：教师端实时查看答题进度和正确率
- **词云可视化**：Canvas 绘制词云，自动防溢出

### 6. 数据导出模块

- **考勤明细与汇总**：Excel 多工作表导出
- **二维考勤点名册**：矩阵式视图
- **课堂花名册**：按课程导出
- **学生隔离**：学生端导出仅包含本人数据

## 数据库设计

```mermaid
erDiagram
    users {
        INTEGER id PK
        TEXT username UK
        TEXT password
        TEXT role
        TEXT recovery_code
    }

    students {
        INTEGER id PK
        TEXT student_id UK
        TEXT name
        TEXT gender
        TEXT class_name
        TEXT phone
    }

    courses {
        INTEGER id PK
        TEXT course_name
        TEXT class_name
        TEXT teacher_name
        TEXT classroom
        TEXT weekday
        TEXT start_time
        TEXT end_time
    }

    attendance {
        INTEGER id PK
        TEXT student_id FK
        INTEGER course_id FK
        TEXT sign_date
        TEXT sign_time
        TEXT sign_out_time
        TEXT status
    }

    leave_requests {
        INTEGER id PK
        TEXT student_id FK
        INTEGER course_id FK
        TEXT leave_date
        TEXT reason
        TEXT proof_path
        TEXT status
        TEXT teacher_reply
    }

    classroom_interactions {
        INTEGER id PK
        INTEGER course_id FK
        TEXT question
        TEXT type
        TEXT options
        TEXT correct_answer
        TEXT status
    }

    interaction_responses {
        INTEGER id PK
        INTEGER interaction_id FK
        TEXT student_id FK
        TEXT selected_option
        INTEGER is_correct
    }

    notifications {
        INTEGER id PK
        TEXT recipient
        TEXT title
        TEXT content
        TEXT category
        INTEGER is_read
    }

    unknown_events {
        INTEGER id PK
        TEXT student_id
        TEXT event_type
        TEXT snapshot_path
        TEXT created_at
    }

    students ||--o{ attendance : "签到记录"
    courses ||--o{ attendance : "课程考勤"
    students ||--o{ leave_requests : "请假申请"
    courses ||--o{ leave_requests : "课程请假"
    courses ||--o{ classroom_interactions : "课堂互动"
    classroom_interactions ||--o{ interaction_responses : "学生作答"
    students ||--o{ interaction_responses : "答题记录"
```

## 技术选型

| 技术 | 用途 | 选择理由 |
|------|------|----------|
| Python 3.10+ | 运行时 | 生态丰富，易于部署 |
| Tkinter | GUI 框架 | Python 内置，零依赖安装 |
| SQLite (WAL) | 数据库 | 单文件嵌入式，免运维 |
| OpenCV | 图像处理 | 工业级计算机视觉库 |
| YuNet + SFace | 人脸识别 | OpenCV 官方模型，轻量高效 |
| Pandas | 数据处理 | Excel 导入导出 |
| Pillow | 图像处理 | Logo 和头像渲染 |

## 安全设计

1. **密码 SHA256 加密存储** — 不存明文
2. **文件上传白名单** — 仅允许图片和文档格式
3. **SQLite WAL 模式** — 防数据库损坏
4. **陌生人抓拍锁定** — 防代签作弊
5. **学生数据隔离** — 学生端仅可见自己的数据
6. **Excel 文件名清洗** — 防止路径注入
