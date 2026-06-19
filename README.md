<div align="center">

# 🎓 FaceCheck-ClassroomAttend-BUPT

### 基于人脸识别的智能课堂考勤与互动系统

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org)
[![SQLite](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)](https://sqlite.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**实时人脸签到 · 防代签作弊 · 请假审批 · 课堂互动 · 数据导出**

</div>

---

## ✨ 功能亮点

<table>
<tr>
<td width="50%">

### 🔐 安全认证
- SHA256 加密存储密码
- 教师/学生角色隔离
- 密码找回（预设找回码）

### 📷 人脸识别
- YuNet + SFace 深度学习模型
- 实时摄像头签到 / 签退
- **陌生人双阶段防作弊锁定**
- 异常人脸自动抓拍存证

### 📋 智能考勤
- 签到/签退时间有效性校验
- 迟到、早退、旷课自动判定
- 签退窗口关闭自动补写缺勤状态

</td>
<td width="50%">

### 📝 请假系统
- 学生在线提交请假申请
- 支持上传证明文件（含安全白名单）
- 教师端一键审批
- 审批冲突检测（已签到覆盖确认）

### 🎯 课堂互动
- 单选 / 多选 / 判断 / 词云
- 选项自动规整（前缀、排序、去重）
- 实时答题统计与词云可视化

### 📊 数据导出
- 考勤明细与汇总（Excel 多工作表）
- 二维考勤点名册（矩阵视图）
- 学生端隐私隔离导出
- 数据库一键备份

</td>
</tr>
</table>

## 🖥️ 界面预览

系统采用 **iOS 风格扁平化设计**，配色使用 Apple 标准色板：

| 界面 | 说明 |
|------|------|
| 登录页 | 精致 LOGO + 中英文标题 + 实时时钟 + 角色切换 |
| 教师控制台 | 今日课堂 · 排班控制 · 审批中心 · 互动管理 |
| 学生端 | 个人考勤 · 请假申请 · 课堂互动 · 消息中心 |
| 人脸识别 | 实时摄像头画面 + 识别框 + 3秒倒计时 |

## 🚀 快速开始

### 环境要求

- Python 3.10 ~ 3.12
- 摄像头（用于人脸识别签到）

### 安装

```bash
# 克隆仓库
git clone https://github.com/你的用户名/FaceCheck-ClassroomAttend-BUPT.git
cd FaceCheck-ClassroomAttend-BUPT

# 创建虚拟环境（推荐）
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 配置人脸识别模型

系统依赖以下 OpenCV 官方模型文件，请下载后放到指定位置：

| 文件 | 大小 | 下载地址 | 放置路径 |
|------|------|----------|----------|
| `face_detection_yunet_2023mar.onnx` | 230 KB | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 项目同级的 `0528/Algorithm/onnx_models/` |
| `face_recognition_sface_2021dec.onnx` | 37 MB | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | 项目同级的 `0528/Algorithm/onnx_models/` |

> **注意**：人脸特征库 `sface_features.npz` 需要根据实际学生照片自行生成，不包含在仓库中。

### 启动

```bash
python app.py
```

### 默认账号

| 角色 | 账号 | 密码 | 找回码 |
|------|------|------|--------|
| 教师 | `teacher` | `123456` | `teacher` |
| 学生 | 学号 | 学号后 6 位 | 学号 |

> 学生账号在教师端导入花名册后自动创建。

## 📁 项目结构

```
FaceCheck-ClassroomAttend-BUPT/
├── app.py                  # 主程序（单文件全栈架构）
├── requirements.txt        # Python 依赖
├── README.md               # 项目说明
├── LICENSE                 # MIT 开源协议
├── CONTRIBUTING.md         # 贡献指南
├── data/                   # 运行时数据目录
│   ├── attendance.db       # SQLite 数据库（运行时生成）
│   ├── leave_proofs/       # 请假证明文件
│   └── unknown_snapshots/  # 陌生人抓拍照片
├── exports/                # 导出的 Excel 文件
├── docs/                   # 文档
│   └── ARCHITECTURE.md     # 架构设计文档
└── .github/                # GitHub 配置
    └── ISSUE_TEMPLATE/     # Issue 模板
```

## 🗃️ 数据库表

| 表名 | 用途 |
|------|------|
| `users` | 用户账号（教师/学生） |
| `students` | 学生信息 |
| `courses` | 课程信息 |
| `face_recognition_record` | 签到/签退考勤记录 |
| `leave_requests` | 请假申请与审批 |
| `classroom_interactions` | 课堂互动题目 |
| `interaction_responses` | 学生互动答题记录 |
| `notifications` | 消息通知 |
| `audit_logs` | 操作审计日志 |
| `attendance_sessions` | 签到/签退会话窗口 |
| `unknown_events` | 陌生人/异常人脸事件 |
| `course_reschedules` | 课程调课记录 |
| `course_enrollments` | 单独选课名单 |
| `teacher_feedbacks` | 学生留言反馈 |

## 🔧 技术栈

| 技术 | 用途 |
|------|------|
| **Python 3.10+** | 运行时 |
| **Tkinter** | GUI 界面（iOS 风格） |
| **SQLite (WAL)** | 嵌入式数据库 |
| **OpenCV** | 摄像头 + 图像处理 |
| **YuNet** | 人脸检测（ONNX） |
| **SFace** | 人脸特征识别（ONNX） |
| **Pandas** | Excel 数据导入导出 |
| **Pillow** | 图片处理与 Logo 渲染 |

## 🔒 安全特性

- ✅ 密码 SHA256 加密存储
- ✅ 文件上传白名单过滤（防可执行文件注入）
- ✅ SQLite WAL 模式（防数据库损坏）
- ✅ 陌生人脸双阶段锁定 + 抓拍存证
- ✅ 学生端数据隔离（仅可见本人记录）
- ✅ 文件名特殊字符清洗（防路径注入）
- ✅ 教师审批覆盖二次确认（防误操作）

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！详见 [贡献指南](CONTRIBUTING.md)。

## 📄 许可证

本项目基于 [MIT License](LICENSE) 开源。

## 💡 常见问题

### 1. 运行时提示找不到 OpenCV 模块

请确认安装的是 `opencv-python`（非 `opencv-python-headless`）：

```bash
pip install opencv-python>=4.8.0
```

### 2. 摄像头无法打开

- 确认摄像头未被其他程序占用
- 尝试使用不同的摄像头索引（代码中默认使用 `0`）

### 3. 人脸识别不准确

常见原因：
- 光照不均匀或角度过大
- 学生不在特征库中
- 特征库 `sface_features.npz` 未更新

### 4. 数据库被锁定

SQLite 使用 WAL 模式，如遇到锁定：
- 关闭所有正在访问数据库的程序
- 删除 `.db-wal` 和 `.db-shm` 文件后重启
