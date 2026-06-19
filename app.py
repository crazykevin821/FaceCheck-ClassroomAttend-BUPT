from __future__ import annotations

import csv
import hashlib
import os
import shutil
import sqlite3
import sys
import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps, ImageTk, ImageChops


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
EXPORT_DIR = APP_DIR / "exports"
SNAPSHOT_DIR = DATA_DIR / "unknown_snapshots"
PROOFS_DIR = DATA_DIR / "leave_proofs"
DB_PATH = DATA_DIR / "attendance.db"
FACES_DIR = ROOT / "0528" / "TestData" / "Faces"
ALGORITHM_DIR = ROOT / "0528" / "Algorithm"
YUNET_PATH = ALGORITHM_DIR / "onnx_models" / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = ALGORITHM_DIR / "onnx_models" / "face_recognition_sface_2021dec.onnx"
FEATURES_PATH = ALGORITHM_DIR / "sface_features.npz"
LOGO_WIDE = ROOT / "微信图片_20250407092911.png"
LOGO_ICON = ROOT / "微信图片_20250407093221.png"

BG = "#F2F2F7"        # iOS Grouped Table View Background
CARD = "#FFFFFF"      # Card background
TEXT = "#1D1D1F"      # Primary Apple dark text
MUTED = "#86868B"     # Muted Apple gray text
BLUE = "#007AFF"      # Vibrant iOS system blue (accent)
BLUE_DARK = "#004080" # Deep blue
GREEN = "#34C759"     # iOS green
RED = "#FF3B30"       # iOS red
ORANGE = "#FF9500"    # iOS orange
BORDER = "#E5E5EA"    # Thin gray border color
GRAY = "#E5E5EA"      # Secondary gray button color

HOVER_COLORS = {
    "#007AFF": "#0062CC",
    "#004080": "#003060",
    "#34C759": "#24B04B",
    "#FF3B30": "#E02E24",
    "#FF9500": "#E08200",
    "#E5E5EA": "#D1D1D6",
    "#FFFFFF": "#F2F2F7",
}


def now_dt() -> datetime:
    return datetime.now().replace(microsecond=0)


def now_text() -> str:
    return now_dt().strftime("%Y-%m-%d %H:%M:%S")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_excel_val(val) -> str:
    if pd.isna(val):
        return ""
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return str(val)
    if isinstance(val, int):
        return str(val)
    s = str(val).strip()
    if s.endswith(".0"):
        try:
            f = float(s)
            if f.is_integer():
                return str(int(f))
        except ValueError:
            pass
    if s.lower() == "nan":
        return ""
    return s


def sanitize_filename(name: str) -> str:
    for char in r'\/:*?"<>|':
        name = name.replace(char, "_")
    return name


def sanitize_sheet_name(name: str) -> str:
    for char in r"\/?*[]:":
        name = name.replace(char, " ")
    return name[:30].strip()



def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    EXPORT_DIR.mkdir(exist_ok=True)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    PROOFS_DIR.mkdir(parents=True, exist_ok=True)


WEEKDAYS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


class Database:
    def __init__(self, path: Path):
        ensure_dirs()
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.init_schema()

    def init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('teacher','student')),
                display_name TEXT NOT NULL,
                student_id TEXT,
                recovery_code TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS students (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                class_name TEXT NOT NULL,
                gender TEXT,
                phone TEXT,
                face_registered INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                class_name TEXT NOT NULL,
                room TEXT NOT NULL,
                weekday INTEGER DEFAULT 0,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                late_minutes INTEGER DEFAULT 10,
                early_leave_minutes INTEGER DEFAULT 10,
                is_active INTEGER DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS attendance_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_id INTEGER NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('sign_in','sign_out')),
                status TEXT NOT NULL CHECK(status IN ('open','closed')),
                start_at TEXT NOT NULL,
                end_at TEXT,
                created_by TEXT NOT NULL,
                FOREIGN KEY(course_id) REFERENCES courses(id)
            );
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                course_id INTEGER NOT NULL,
                record_date TEXT NOT NULL,
                sign_in_time TEXT,
                sign_out_time TEXT,
                status TEXT NOT NULL,
                confidence REAL,
                source TEXT DEFAULT 'face',
                note TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(student_id) REFERENCES students(id),
                FOREIGN KEY(course_id) REFERENCES courses(id),
                UNIQUE(student_id, course_id, record_date)
            );
            CREATE TABLE IF NOT EXISTS unknown_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_time TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL,
                snapshot_path TEXT,
                note TEXT
            );
            CREATE TABLE IF NOT EXISTS leave_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                course_id INTEGER NOT NULL,
                leave_date TEXT NOT NULL,
                reason TEXT NOT NULL,
                proof_path TEXT,
                status TEXT NOT NULL DEFAULT '待审批',
                teacher_reply TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(student_id) REFERENCES students(id),
                FOREIGN KEY(course_id) REFERENCES courses(id)
            );
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                detail TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS course_enrollments (
                course_id INTEGER NOT NULL,
                student_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(course_id, student_id),
                FOREIGN KEY(course_id) REFERENCES courses(id) ON DELETE CASCADE,
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recipient TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                category TEXT NOT NULL,
                is_read INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS course_reschedules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_id INTEGER NOT NULL,
                original_date TEXT NOT NULL,
                rescheduled_date TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(course_id) REFERENCES courses(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS classroom_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                type TEXT NOT NULL CHECK(type IN ('vote','single_choice','multi_choice','true_false','word_cloud')),
                options TEXT,
                correct_answer TEXT,
                status TEXT NOT NULL CHECK(status IN ('active','closed')),
                created_at TEXT NOT NULL,
                FOREIGN KEY(course_id) REFERENCES courses(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS interaction_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                interaction_id INTEGER NOT NULL,
                student_id TEXT NOT NULL,
                selected_option TEXT NOT NULL,
                is_correct INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY(interaction_id) REFERENCES classroom_interactions(id) ON DELETE CASCADE,
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE,
                UNIQUE(interaction_id, student_id)
            );
            CREATE TABLE IF NOT EXISTS teacher_feedbacks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                course_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                reply TEXT,
                status TEXT NOT NULL DEFAULT 'unread' CHECK(status IN ('unread','replied')),
                created_at TEXT NOT NULL,
                replied_at TEXT,
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY(course_id) REFERENCES courses(id) ON DELETE CASCADE
            );
            """
        )
        self.migrate_schema()
        if not self.one("SELECT username FROM users WHERE username='teacher'"):
            self.execute(
                "INSERT INTO users VALUES (?,?,?,?,?,?,?)",
                ("teacher", sha256("123456"), "teacher", "教师管理员", None, "teacher", now_text()),
            )
        if not self.one("SELECT id FROM courses WHERE is_active=1"):
            self.execute(
                """INSERT INTO courses
                (name,class_name,room,start_time,end_time,late_minutes,early_leave_minutes,is_active)
                VALUES (?,?,?,?,?,?,?,1)""",
                ("中级项目课", "2024211212", "实验室", "08:00", "10:00", 10, 10),
            )
        self.conn.commit()

    def migrate_schema(self) -> None:
        course_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(courses)").fetchall()}
        if "weekday" not in course_cols:
            self.conn.execute("ALTER TABLE courses ADD COLUMN weekday INTEGER DEFAULT 0")
        self.conn.commit()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur

    def all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return list(self.conn.execute(sql, params))

    def one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, params).fetchone()

    def log(self, actor: str, action: str, detail: str = "") -> None:
        self.execute(
            "INSERT INTO audit_logs(actor,action,detail,created_at) VALUES (?,?,?,?)",
            (actor, action, detail, now_text()),
        )

    def get_course_students(self, course_id: int) -> list[sqlite3.Row]:
        course = self.one("SELECT class_name FROM courses WHERE id=?", (course_id,))
        if not course:
            return []
        allowed_classes = [c.strip() for c in course["class_name"].replace("，", ",").split(",") if c.strip()]
        if allowed_classes:
            placeholders = ",".join("?" for _ in allowed_classes)
            sql = f"""
                SELECT * FROM students WHERE class_name IN ({placeholders})
                UNION
                SELECT s.* FROM students s
                JOIN course_enrollments ce ON s.id = ce.student_id
                WHERE ce.course_id = ?
                ORDER BY class_name, id
            """
            params = tuple(allowed_classes) + (course_id,)
        else:
            sql = """
                SELECT s.* FROM students s
                JOIN course_enrollments ce ON s.id = ce.student_id
                WHERE ce.course_id = ?
                ORDER BY class_name, id
            """
            params = (course_id,)
        return self.all(sql, params)

    def is_student_enrolled(self, student_id: str, course_id: int) -> bool:
        course = self.one("SELECT class_name FROM courses WHERE id=?", (course_id,))
        if not course:
            return False
        stu = self.one("SELECT class_name FROM students WHERE id=?", (student_id,))
        if stu:
            allowed_classes = [c.strip() for c in course["class_name"].replace("，", ",").split(",") if c.strip()]
            if stu["class_name"] in allowed_classes:
                return True
        enrollment = self.one("SELECT 1 FROM course_enrollments WHERE course_id=? AND student_id=?", (course_id, student_id))
        return enrollment is not None

    def send_notification(self, recipient: str, title: str, content: str, category: str) -> None:
        self.execute(
            """INSERT INTO notifications(recipient, title, content, category, is_read, created_at)
               VALUES (?, ?, ?, ?, 0, ?)""",
            (recipient, title, content, category, now_text())
        )

    def get_unread_count(self, recipient: str) -> int:
        row = self.one("SELECT COUNT(*) c FROM notifications WHERE recipient=? AND is_read=0", (recipient,))
        return row["c"] if row else 0

    def get_notifications(self, recipient: str) -> list[sqlite3.Row]:
        return self.all(
            "SELECT * FROM notifications WHERE recipient=? ORDER BY created_at DESC LIMIT 100",
            (recipient,)
        )

    def mark_as_read(self, notification_id: int) -> None:
        self.execute("UPDATE notifications SET is_read=1 WHERE id=?", (notification_id,))

    def mark_all_read(self, recipient: str) -> None:
        self.execute("UPDATE notifications SET is_read=1 WHERE recipient=?", (recipient,))

    def clear_notifications(self, recipient: str) -> None:
        self.execute("DELETE FROM notifications WHERE recipient=?", (recipient,))





@dataclass
class RecognitionResult:
    student_id: str
    confidence: float
    face_box: tuple[int, int, int, int] | None


class FaceEngine:
    def __init__(self):
        self.ready = False
        self.error = ""
        self.db_features = np.empty((0, 128), dtype=np.float32)
        self.db_names = np.array([])
        self.detector = None
        self.sface = None
        self.haar = None
        self.threshold = 0.45
        self.load()

    def load(self) -> None:
        try:
            if not YUNET_PATH.exists() or not SFACE_PATH.exists() or not FEATURES_PATH.exists():
                raise FileNotFoundError("缺少人脸模型或特征库")
            self.detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), score_threshold=0.9)
            self.sface = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")
            db = np.load(str(FEATURES_PATH))
            self.db_features = db["features"]
            self.db_names = db["names"]
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self.ready = True
        except Exception as exc:
            self.ready = False
            self.error = str(exc)

    def recognize(self, bgr: np.ndarray) -> RecognitionResult:
        if not self.ready:
            return RecognitionResult("unknown", 0.0, None)
        face_row, target = self._detect_face(bgr)
        if face_row is None:
            return RecognitionResult("unknown", 0.0, None)
        aligned = self.sface.alignCrop(target, face_row)
        feat = self.sface.feature(aligned).flatten()
        norm = np.linalg.norm(feat)
        if norm == 0:
            return RecognitionResult("unknown", 0.0, self._box(face_row))
        feat_norm = feat / norm
        sims = self.db_features @ feat_norm
        best_idx = int(np.argmax(sims))
        confidence = float(sims[best_idx])
        student_id = str(self.db_names[best_idx]) if confidence >= self.threshold else "unknown"
        return RecognitionResult(student_id, confidence, self._box(face_row))

    def face_count(self, bgr: np.ndarray) -> int:
        if not self.ready:
            return 0
        h, w = bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(bgr)
        if faces is not None:
            return len(faces)
        self.detector.setScoreThreshold(0.5)
        _, faces = self.detector.detect(bgr)
        self.detector.setScoreThreshold(0.9)
        return 0 if faces is None else len(faces)

    def _detect_face(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(bgr)
        if faces is not None and len(faces):
            largest_face = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
            return largest_face, bgr
        self.detector.setScoreThreshold(0.5)
        _, faces = self.detector.detect(bgr)
        self.detector.setScoreThreshold(0.9)
        if faces is not None and len(faces):
            largest_face = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
            return largest_face, bgr
        yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
        enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        self.detector.setScoreThreshold(0.5)
        _, faces = self.detector.detect(enhanced)
        self.detector.setScoreThreshold(0.9)
        if faces is not None and len(faces):
            largest_face = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
            return largest_face, enhanced
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        haar_faces = self.haar.detectMultiScale(gray, 1.1, 3)
        if len(haar_faces):
            return self._haar_to_yunet(sorted(haar_faces, key=lambda f: f[2] * f[3], reverse=True)[0]), enhanced
        return None, bgr

    def _haar_to_yunet(self, box):
        x, y, w, h = box
        cx = x + w / 2
        row = np.zeros(15, dtype=np.float32)
        row[0:4] = [x, y, w, h]
        row[4:14] = [cx - w * .2, y + h * .38, cx + w * .2, y + h * .38, cx, y + h * .55,
                     cx - w * .15, y + h * .75, cx + w * .15, y + h * .75]
        row[14] = .95
        return row

    def _box(self, row):
        x, y, w, h = row[:4]
        return int(x), int(y), int(w), int(h)


def rounded_image(path: Path, size: tuple[int, int], radius: int = 28) -> ImageTk.PhotoImage | None:
    if not path.exists():
        return None
    img = Image.open(path).convert("RGBA")
    
    # Process black background transparency (R, G, B < 45)
    datas = img.getdata()
    newData = []
    for item in datas:
        if item[0] < 45 and item[1] < 45 and item[2] < 45:
            newData.append((0, 0, 0, 0))
        else:
            newData.append(item)
    img.putdata(newData)
    
    img.thumbnail(size, Image.LANCZOS)
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    x = (size[0] - img.width) // 2
    y = (size[1] - img.height) // 2
    canvas.alpha_composite(img, (x, y))
    
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0], size[1]), radius=radius, fill=255)
    
    # Merge rounded mask with original transparent channel
    r, g, b, a = canvas.split()
    a = ImageChops.darker(a, mask)
    canvas.putalpha(a)
    
    return ImageTk.PhotoImage(canvas)


class SegmentedControl(tk.Frame):
    def __init__(self, parent, options: list[tuple[str, str]], variable: tk.StringVar, app_instance, command=None, width=320, height=36, **kwargs):
        super().__init__(parent, bg="#E5E5EA", highlightthickness=0, bd=0, **kwargs)
        self.variable = variable
        self.options = options
        self.command = command
        self.app = app_instance
        self.buttons = {}
        self.width = width
        self.height = height
        
        num_opts = len(options)
        self.btn_w = (width - 4) // num_opts
        self.btn_h = height - 4
        
        inner = tk.Frame(self, bg="#E5E5EA", padx=2, pady=2)
        inner.pack(fill="both", expand=True)
        
        for val, txt in options:
            btn = tk.Button(
                inner,
                text=txt,
                relief="flat",
                bd=0,
                highlightthickness=0,
                cursor="hand2",
                font=("Segoe UI", 10, "bold"),
                width=self.btn_w,
                height=self.btn_h,
                bg="#E5E5EA"
            )
            btn.pack(side="left", fill="both", expand=True, padx=1)
            btn.config(command=lambda v=val: self.select(v))
            self.buttons[val] = btn
            
        self.update_style()
        
    def select(self, val):
        self.variable.set(val)
        self.update_style()
        if self.command:
            self.command()
            
    def update_style(self):
        current_val = self.variable.get()
        img_sel = self.app.get_btn_img(self.btn_w, self.btn_h, 8, "#FFFFFF")
        img_unsel = self.app.get_btn_img(self.btn_w, self.btn_h, 8, "#E5E5EA")
        
        for val, btn in self.buttons.items():
            if val == current_val:
                btn.config(
                    image=img_sel,
                    compound="center",
                    fg="#1D1D1F",
                    activeforeground="#1D1D1F",
                    bg="#E5E5EA",
                    activebackground="#E5E5EA"
                )
            else:
                btn.config(
                    image=img_unsel,
                    compound="center",
                    fg="#86868B",
                    activeforeground="#86868B",
                    bg="#E5E5EA",
                    activebackground="#E5E5EA"
                )


class CalendarDialog(tk.Toplevel):
    def __init__(self, parent, db, course_id, callback, mode="any", title="选择日期"):
        super().__init__(parent)
        self.title(title)
        self.geometry("350x380")
        self.configure(bg=BG)
        self.transient(parent)
        self.grab_set()
        
        self.db = db
        self.course_id = course_id
        self.callback = callback
        self.mode = mode
        
        # Get course weekday
        self.course = self.db.one("SELECT * FROM courses WHERE id=?", (self.course_id,))
        self.course_weekday = int(self.course["weekday"]) if self.course else None
        
        # Get rescheduled dates for this course
        self.reschedules = self.db.all("SELECT * FROM course_reschedules WHERE course_id=?", (self.course_id,))
        self.rescheduled_away = {r["original_date"] for r in self.reschedules}
        self.rescheduled_to = {r["rescheduled_date"] for r in self.reschedules}
        
        self.now = datetime.now()
        self.current_year = self.now.year
        self.current_month = self.now.month
        
        # Header for navigation
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", pady=10, padx=10)
        
        tk.Button(hdr, text="◀", command=self.prev_month, bg=BG, fg=BLUE, relief="flat", bd=0, font=("Segoe UI", 12, "bold"), cursor="hand2").pack(side="left")
        self.title_lbl = tk.Label(hdr, text="", bg=BG, fg=TEXT, font=("Segoe UI", 12, "bold"))
        self.title_lbl.pack(side="left", expand=True)
        tk.Button(hdr, text="▶", command=self.next_month, bg=BG, fg=BLUE, relief="flat", bd=0, font=("Segoe UI", 12, "bold"), cursor="hand2").pack(side="right")
        
        # Weekday headers in Chinese
        week_frame = tk.Frame(self, bg=BG)
        week_frame.pack(fill="x", padx=10)
        for w in ["一", "二", "三", "四", "五", "六", "日"]:
            tk.Label(week_frame, text=w, bg=BG, fg=MUTED, font=("Segoe UI", 10, "bold"), width=4).pack(side="left", expand=True)
            
        # Grid frame for calendar days
        self.grid_frame = tk.Frame(self, bg=CARD, highlightthickness=1, highlightbackground=BORDER, padx=5, pady=5)
        self.grid_frame.pack(fill="both", expand=True, padx=10, pady=(5, 10))
        
        self.update_calendar()
        
    def prev_month(self):
        self.current_month -= 1
        if self.current_month == 0:
            self.current_month = 12
            self.current_year -= 1
        self.update_calendar()
        
    def next_month(self):
        self.current_month += 1
        if self.current_month == 13:
            self.current_month = 1
            self.current_year += 1
        self.update_calendar()
        
    def update_calendar(self):
        # Clear grid
        for child in self.grid_frame.winfo_children():
            child.destroy()
            
        self.title_lbl.config(text=f"{self.current_year}年 {self.current_month}月")
        
        cal = calendar.monthcalendar(self.current_year, self.current_month)
        
        # Configure grid row/column weights
        for r in range(6):
            self.grid_frame.rowconfigure(r, weight=1)
        for c in range(7):
            self.grid_frame.columnconfigure(c, weight=1)
            
        for r_idx, week in enumerate(cal):
            for c_idx, day in enumerate(week):
                if day == 0:
                    lbl = tk.Label(self.grid_frame, text="", bg=CARD)
                    lbl.grid(row=r_idx, column=c_idx, sticky="nsew")
                else:
                    date_str = f"{self.current_year:04d}-{self.current_month:02d}-{day:02d}"
                    try:
                        date_obj = datetime(self.current_year, self.current_month, day)
                        weekday = date_obj.weekday()
                    except ValueError:
                        continue
                    
                    is_eligible = False
                    if self.mode == "any":
                        is_eligible = True
                    elif self.mode == "teacher_original":
                        is_eligible = (weekday == self.course_weekday)
                    elif self.mode == "student_leave":
                        if weekday == self.course_weekday and date_str not in self.rescheduled_away:
                            is_eligible = True
                        elif date_str in self.rescheduled_to:
                            is_eligible = True
                            
                    if is_eligible:
                        bg_color = BLUE
                        fg_color = "#FFFFFF"
                        if self.mode == "student_leave" and date_str in self.rescheduled_to:
                            bg_color = GREEN
                        
                        btn = tk.Button(
                            self.grid_frame,
                            text=str(day),
                            bg=bg_color,
                            fg=fg_color,
                            activebackground=HOVER_COLORS.get(bg_color, bg_color),
                            activeforeground=fg_color,
                            relief="flat",
                            bd=0,
                            font=("Segoe UI", 10, "bold"),
                            cursor="hand2",
                            command=lambda d=date_str: self.select_date(d)
                        )
                        btn.grid(row=r_idx, column=c_idx, sticky="nsew", padx=2, pady=2)
                    else:
                        lbl = tk.Label(
                            self.grid_frame,
                            text=str(day),
                            bg=CARD,
                            fg=MUTED,
                            font=("Segoe UI", 10)
                        )
                        lbl.grid(row=r_idx, column=c_idx, sticky="nsew", padx=2, pady=2)
                        
    def select_date(self, date_str):
        self.callback(date_str)
        self.destroy()


def get_pinyin_initial(char):
    if '\u4e00' <= char <= '\u9fff':
        try:
            gbk_val = char.encode('gbk')
            if len(gbk_val) == 2:
                code = (gbk_val[0] << 8) + gbk_val[1]
                if 45217 <= code <= 45252: return 'a'
                if 45253 <= code <= 45760: return 'b'
                if 45761 <= code <= 46317: return 'c'
                if 46318 <= code <= 46825: return 'd'
                if 46826 <= code <= 47009: return 'e'
                if 47010 <= code <= 47296: return 'f'
                if 47297 <= code <= 47613: return 'g'
                if 47614 <= code <= 48118: return 'h'
                if 48119 <= code <= 49061: return 'j'
                if 49062 <= code <= 49323: return 'k'
                if 49324 <= code <= 49895: return 'l'
                if 49896 <= code <= 50370: return 'm'
                if 50371 <= code <= 50613: return 'n'
                if 50614 <= code <= 50621: return 'o'
                if 50622 <= code <= 50905: return 'p'
                if 50906 <= code <= 51386: return 'q'
                if 51387 <= code <= 51445: return 'r'
                if 51446 <= code <= 52217: return 's'
                if 52218 <= code <= 52697: return 't'
                if 52698 <= code <= 52979: return 'w'
                if 52980 <= code <= 53688: return 'x'
                if 53689 <= code <= 54480: return 'y'
                if 54481 <= code <= 55289: return 'z'
        except Exception:
            pass
    return char.lower()


def get_name_pinyin_initials(name):
    return "".join(get_pinyin_initial(c) for c in name)


class MultiSelectDialog(tk.Toplevel):
    def __init__(self, parent, title, items, selected_ids, callback):
        super().__init__(parent)
        self.title(title)
        self.callback = callback
        self.items = items
        self.selected_ids = set(selected_ids)
        self.vars = {}

        self.geometry("400x500")
        self.config(bg=BG)
        self.transient(parent)
        self.grab_set()

        lbl = tk.Label(self, text=title, font=("Segoe UI", 14, "bold"), bg=BG, fg=TEXT)
        lbl.pack(anchor="w", padx=16, pady=16)

        btn_frame = tk.Frame(self, bg=BG)
        btn_frame.pack(fill="x", side="bottom", padx=16, pady=16)

        def select_all():
            for v in self.vars.values():
                v.set(True)

        def select_none():
            for v in self.vars.values():
                v.set(False)

        def select_invert():
            for v in self.vars.values():
                v.set(not v.get())

        tk.Button(btn_frame, text="全选", command=select_all, bg=CARD, fg=BLUE, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=4)
        tk.Button(btn_frame, text="清空", command=select_none, bg=CARD, fg=RED, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=4)
        tk.Button(btn_frame, text="反选", command=select_invert, bg=CARD, fg=TEXT, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=4)

        def on_confirm():
            sel = [iid for iid, v in self.vars.items() if v.get()]
            self.callback(sel)
            self.destroy()

        confirm_btn = tk.Button(btn_frame, text="确定", command=on_confirm, bg=BLUE, fg="#FFFFFF", relief="flat", font=("Segoe UI", 10, "bold"), width=8)
        confirm_btn.pack(side="right", padx=4)

        canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=BG)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)

        canvas.pack(side="left", fill="both", expand=True, padx=(16, 0))
        scroll.pack(side="right", fill="y", padx=(0, 16))

        for item in self.items:
            iid = item["id"]
            name = item["name"]
            var = tk.BooleanVar(value=(iid in self.selected_ids))
            self.vars[iid] = var
            chk = tk.Checkbutton(scroll_frame, text=name, variable=var, bg=BG, fg=TEXT, activebackground=BG, font=("Segoe UI", 11))
            chk.pack(anchor="w", pady=4)

        self.center_window()

    def center_window(self):
        self.update_idletasks()
        w = self.winfo_width()
        h = self.winfo_height()
        extra_w = self.winfo_screenwidth() - w
        extra_h = self.winfo_screenheight() - h
        self.geometry(f"+{int(extra_w/2)}+{int(extra_h/2)}")


class StudentSelectDialog(tk.Toplevel):
    def __init__(self, parent, title, students, selected_ids, callback):
        super().__init__(parent)
        self.title(title)
        self.callback = callback
        self.students = students
        self.selected_ids = set(selected_ids)
        self.vars = {}

        self.geometry("450x550")
        self.config(bg=BG)
        self.transient(parent)
        self.grab_set()

        lbl = tk.Label(self, text=title, font=("Segoe UI", 14, "bold"), bg=BG, fg=TEXT)
        lbl.pack(anchor="w", padx=16, pady=(16, 8))

        search_frame = tk.Frame(self, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        search_frame.pack(fill="x", padx=16, pady=8)
        
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *args: self.filter_students())
        search_entry = tk.Entry(search_frame, textvariable=self.search_var, relief="flat", bg=CARD, fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        search_entry.pack(fill="x", padx=12, pady=8)
        search_entry.focus_set()

        btn_frame = tk.Frame(self, bg=BG)
        btn_frame.pack(fill="x", side="bottom", padx=16, pady=16)

        def select_all():
            for sid, (chk, stu) in self.chk_buttons.items():
                if chk.winfo_manager() == "pack":
                    self.vars[sid].set(True)

        def select_none():
            for sid, (chk, stu) in self.chk_buttons.items():
                if chk.winfo_manager() == "pack":
                    self.vars[sid].set(False)

        def select_invert():
            for sid, (chk, stu) in self.chk_buttons.items():
                if chk.winfo_manager() == "pack":
                    self.vars[sid].set(not self.vars[sid].get())

        tk.Button(btn_frame, text="全选", command=select_all, bg=CARD, fg=BLUE, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=4)
        tk.Button(btn_frame, text="清空", command=select_none, bg=CARD, fg=RED, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=4)
        tk.Button(btn_frame, text="反选", command=select_invert, bg=CARD, fg=TEXT, relief="flat", font=("Segoe UI", 10)).pack(side="left", padx=4)

        def on_confirm():
            sel = [sid for sid, v in self.vars.items() if v.get()]
            self.callback(sel)
            self.destroy()

        confirm_btn = tk.Button(btn_frame, text="确定", command=on_confirm, bg=BLUE, fg="#FFFFFF", relief="flat", font=("Segoe UI", 10, "bold"), width=8)
        confirm_btn.pack(side="right", padx=4)

        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scroll_frame = tk.Frame(self.canvas, bg=BG)

        self.scroll_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas_window = self.canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scroll.set)

        self.canvas.pack(side="left", fill="both", expand=True, padx=(16, 0))
        scroll.pack(side="right", fill="y", padx=(0, 16))

        self.chk_buttons = {}
        for stu in self.students:
            sid = stu["id"]
            name = stu["name"]
            cls = stu["class_name"]
            display_text = f"{sid} · {name} ({cls})"
            
            var = tk.BooleanVar(value=(sid in self.selected_ids))
            self.vars[sid] = var
            
            chk = tk.Checkbutton(self.scroll_frame, text=display_text, variable=var, bg=BG, fg=TEXT, activebackground=BG, font=("Segoe UI", 11))
            self.chk_buttons[sid] = (chk, stu)
            chk.pack(anchor="w", pady=2)

        self.center_window()

    def filter_students(self):
        q = self.search_var.get().strip().lower()
        for sid, (chk, stu) in self.chk_buttons.items():
            chk.pack_forget()
            
        for sid, (chk, stu) in self.chk_buttons.items():
            if not q:
                chk.pack(anchor="w", pady=2)
                continue
            
            initials = get_name_pinyin_initials(stu["name"])
            
            if (q in sid.lower() or 
                q in stu["name"].lower() or 
                q in initials or 
                q in stu["class_name"].lower()):
                chk.pack(anchor="w", pady=2)

    def center_window(self):
        self.update_idletasks()
        w = self.winfo_width()
        h = self.winfo_height()
        extra_w = self.winfo_screenwidth() - w
        extra_h = self.winfo_screenheight() - h
        self.geometry(f"+{int(extra_w/2)}+{int(extra_h/2)}")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("数字签到系统")
        self.geometry("430x760")
        self.minsize(390, 680)
        self.configure(bg=BG)
        self.db = Database(DB_PATH)
        self.face = FaceEngine()
        self.user = None
        self._btn_images = {}
        
        # Configure ttk styles for modern look under clam theme
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background="#FFFFFF",
            foreground=TEXT,
            rowheight=30,
            fieldbackground="#FFFFFF",
            font=("Segoe UI", 10),
            borderwidth=0
        )
        style.map(
            "Treeview",
            background=[("selected", "#007AFF")],
            foreground=[("selected", "#FFFFFF")]
        )
        style.configure(
            "Treeview.Heading",
            background="#F2F2F7",
            foreground=TEXT,
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
            relief="flat"
        )
        style.map(
            "Treeview.Heading",
            background=[("active", "#E5E5EA")]
        )
        style.configure(
            "TCombobox",
            fieldbackground="#FFFFFF",
            background="#F2F2F7",
            bordercolor=BORDER,
            arrowcolor=TEXT,
            font=("Segoe UI", 10)
        )
        style.configure(
            "Vertical.TScrollbar",
            background="#E5E5EA",
            troughcolor="#F2F2F7",
            bordercolor="#F2F2F7",
            arrowcolor="#86868B",
            width=10
        )
        
        self.logo_icon = rounded_image(LOGO_ICON, (82, 82), 24)
        self.logo_wide = rounded_image(LOGO_WIDE, (260, 84), 22)
        self.clock_var = tk.StringVar(value=now_text())
        self.active_cap = None
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(500, self.tick)
        self.bind_all("<MouseWheel>", self.on_global_mousewheel)
        self.show_login()

    def on_global_mousewheel(self, event):
        w = event.widget
        try:
            while w:
                if isinstance(w, tk.Canvas):
                    w.yview_scroll(int(-1 * (event.delta / 120)), "units")
                    break
                parent_name = w.winfo_parent()
                if not parent_name:
                    break
                w = self.nametowidget(parent_name)
        except Exception:
            pass

    def on_close(self):
        if hasattr(self, "active_cap") and self.active_cap is not None:
            try:
                if self.active_cap.isOpened():
                    self.active_cap.release()
            except Exception:
                pass
        if hasattr(self, "db") and self.db is not None:
            try:
                self.db.conn.close()
            except Exception:
                pass
        self.destroy()

    def tick(self):
        self.clock_var.set(now_text())
        self.after(500, self.tick)

    def clear(self):
        if hasattr(self, "interaction_timer") and self.interaction_timer:
            try:
                self.after_cancel(self.interaction_timer)
            except Exception:
                pass
            self.interaction_timer = None
        for child in self.winfo_children():
            child.destroy()

    def screen(self) -> tk.Frame:
        self.clear()
        outer = tk.Frame(self, bg=BG)
        outer.pack(fill="both", expand=True)
        phone = tk.Frame(outer, bg=BG, padx=18, pady=18)
        phone.pack(fill="both", expand=True)
        return phone

    def scroll_screen(self, min_width=850) -> tk.Frame:
        self.clear()
        outer = tk.Frame(self, bg=BG)
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
        ybar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        
        if min_width > 0:
            xbar = ttk.Scrollbar(outer, orient="horizontal", command=canvas.xview)
            canvas.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
            xbar.pack(side="bottom", fill="x")
        else:
            canvas.configure(yscrollcommand=ybar.set)
            
        ybar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        
        phone = tk.Frame(canvas, bg=BG, padx=18, pady=18)
        window = canvas.create_window((0, 0), window=phone, anchor="nw")
        
        phone.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        
        def on_canvas_configure(e):
            w = max(min_width, e.width)
            canvas.itemconfigure(window, width=w)
            
        canvas.bind("<Configure>", on_canvas_configure)
        return phone

    def label(self, parent, text="", size=11, color=TEXT, weight="normal", **kwargs):
        if isinstance(text, tk.StringVar):
            return tk.Label(parent, textvariable=text, bg=parent["bg"], fg=color, font=("Segoe UI", size, weight), **kwargs)
        return tk.Label(parent, text=text, bg=parent["bg"], fg=color, font=("Segoe UI", size, weight), **kwargs)

    def card(self, parent, padx=18, pady=16):
        frame = tk.Frame(parent, bg=CARD, padx=padx, pady=pady, highlightthickness=1, highlightbackground=BORDER)
        frame.pack(fill="x", pady=8)
        return frame

    def get_btn_img(self, w: int, h: int, r: int, color: str) -> ImageTk.PhotoImage:
        key = (w, h, r, color)
        if key not in self._btn_images:
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            draw.rounded_rectangle((0, 0, w, h), radius=r, fill=color)
            self._btn_images[key] = ImageTk.PhotoImage(img)
        return self._btn_images[key]

    def button(self, parent, text, command, color=BLUE, fg="white", width=356, height=44, radius=12, pack=True):
        if color == GRAY and fg == "white":
            fg = TEXT
        hover_color = HOVER_COLORS.get(color, color)
        img_norm = self.get_btn_img(width, height, radius, color)
        img_hover = self.get_btn_img(width, height, radius, hover_color)
        
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            image=img_norm,
            compound="center",
            fg=fg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            highlightthickness=0,
            bg=parent["bg"],
            activebackground=parent["bg"],
            cursor="hand2",
            font=("Segoe UI", 11, "bold"),
            width=width,
            height=height
        )
        if pack:
            btn.pack(pady=6)
        btn.bind("<Enter>", lambda e: btn.config(image=img_hover))
        btn.bind("<Leave>", lambda e: btn.config(image=img_norm))
        return btn

    def small_button(self, parent, text, command, color=BLUE, fg="white", width=90, height=30, radius=8):
        if color == GRAY and fg == "white":
            fg = TEXT
        hover_color = HOVER_COLORS.get(color, color)
        img_norm = self.get_btn_img(width, height, radius, color)
        img_hover = self.get_btn_img(width, height, radius, hover_color)
        
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            image=img_norm,
            compound="center",
            fg=fg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            highlightthickness=0,
            bg=parent["bg"],
            activebackground=parent["bg"],
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
            width=width,
            height=height
        )
        btn.bind("<Enter>", lambda e: btn.config(image=img_hover))
        btn.bind("<Leave>", lambda e: btn.config(image=img_norm))
        return btn

    def menu_row(self, parent, text, command):
        row = tk.Frame(parent, bg=CARD, cursor="hand2")
        row.pack(fill="x", ipady=8)
        
        def on_click(e):
            command()
            
        row.bind("<Button-1>", on_click)
        
        lbl = self.label(row, text, 11, TEXT)
        lbl.pack(side="left", padx=14)
        lbl.bind("<Button-1>", on_click)
        
        arr = self.label(row, "›", 14, MUTED)
        arr.pack(side="right", padx=14)
        arr.bind("<Button-1>", on_click)
        
        def on_enter(e):
            row.config(bg="#F2F2F7")
            lbl.config(bg="#F2F2F7")
            arr.config(bg="#F2F2F7")
        def on_leave(e):
            row.config(bg=CARD)
            lbl.config(bg=CARD)
            arr.config(bg=CARD)
            
        row.bind("<Enter>", on_enter)
        row.bind("<Leave>", on_leave)
        lbl.bind("<Enter>", on_enter)
        lbl.bind("<Leave>", on_leave)
        arr.bind("<Enter>", on_enter)
        arr.bind("<Leave>", on_leave)
        
        sep = tk.Frame(parent, height=1, bg=BORDER)
        sep.pack(fill="x")
        return row

    def entry(self, parent, show=None):
        border_frame = tk.Frame(parent, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E5EA")
        border_frame.pack(fill="x", pady=6)
        
        e = tk.Entry(border_frame, show=show, relief="flat", bg="#FFFFFF", fg=TEXT,
                     font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        e.pack(fill="x", padx=12, pady=8)
        
        def on_focus_in(event):
            border_frame.config(highlightbackground=BLUE, highlightcolor=BLUE)
        def on_focus_out(event):
            border_frame.config(highlightbackground="#E5E5EA", highlightcolor="#E5E5EA")
            
        e.bind("<FocusIn>", on_focus_in)
        e.bind("<FocusOut>", on_focus_out)
        return e

    def show_login(self):
        p = self.screen()
        top = tk.Frame(p, bg=BG)
        top.pack(fill="x", pady=(18, 4))
        if self.logo_icon:
            tk.Label(top, image=self.logo_icon, bg=BG).pack()
        self.label(top, "人脸识别数字签到", 24, TEXT, "bold").pack(pady=(14, 4))
        self.label(top, "Face Attendance", 11, MUTED).pack()
        self.label(top, textvariable=self.clock_var, size=11, color=BLUE, weight="bold").pack(pady=(10, 0))

        c = self.card(p)
        self.label(c, "账号").pack(anchor="w")
        username = self.entry(c)
        self.label(c, "密码").pack(anchor="w", pady=(8, 0))
        password = self.entry(c, show="*")
        
        role = tk.StringVar(value="teacher")
        seg = SegmentedControl(c, [("teacher", "教师端"), ("student", "学生端")], role, self, width=320, height=36)
        seg.pack(fill="x", pady=12)

        def do_login():
            row = self.db.one("SELECT * FROM users WHERE username=? AND role=?", (username.get().strip(), role.get()))
            if not row or row["password_hash"] != sha256(password.get()):
                messagebox.showerror("登录失败", "账号、密码或选择的角色不正确")
                return
            self.user = dict(row)
            self.db.log(self.user["username"], "login", self.user["role"])
            self.show_teacher() if row["role"] == "teacher" else self.show_student()

        self.button(c, "登录", do_login, width=320)
        tk.Button(c, text="忘记密码", command=self.show_reset, bg=CARD, fg=BLUE, relief="flat",
                  cursor="hand2", font=("Segoe UI", 10, "bold"), activebackground=CARD, activeforeground=BLUE).pack(pady=4)

    def show_reset(self):
        p = self.screen()
        self.nav_header(p, "密码找回", self.show_login)
        c = self.card(p)
        self.label(c, "账号").pack(anchor="w")
        username = self.entry(c)
        self.label(c, "找回码").pack(anchor="w", pady=(8, 0))
        code = self.entry(c)
        self.label(c, "新密码").pack(anchor="w", pady=(8, 0))
        new_pwd = self.entry(c, show="*")

        def reset():
            uname = username.get().strip()
            rec_code = code.get().strip()
            new_p = new_pwd.get().strip()
            
            if not uname or not rec_code or not new_p:
                messagebox.showerror("失败", "账号、找回码和新密码均为必填项")
                return
                
            if len(new_p) < 6:
                messagebox.showerror("格式错误", "新密码长度不能少于 6 位")
                return
                
            row = self.db.one("SELECT * FROM users WHERE username=?", (uname,))
            if not row or row["recovery_code"] != rec_code:
                messagebox.showerror("失败", "账号或找回码输入错误，请重新确认")
                return
                
            self.db.execute("UPDATE users SET password_hash=? WHERE username=?", (sha256(new_p), row["username"]))
            self.db.log(row["username"], "reset_password", "password recovered")
            messagebox.showinfo("成功", "密码已成功重置！")
            self.show_login()

        self.button(c, "确认重置", reset, width=320)

    def nav_header(self, parent, title, back=None):
        h = tk.Frame(parent, bg=BG)
        h.pack(fill="x", pady=(0, 15))
        
        if back:
            btn_back = tk.Button(
                h, text="‹", command=back, bg=BG, fg=TEXT, activebackground=BG,
                activeforeground=TEXT, relief="flat", bd=0,
                font=("Segoe UI", 20, "bold"), cursor="hand2"
            )
            btn_back.pack(side="left")
            
        self.label(h, title, 18, TEXT, "bold").pack(side="left", padx=8)
        
        # Right aligned frame for clock and message bell
        r_frame = tk.Frame(h, bg=BG)
        r_frame.pack(side="right", fill="y")
        
        # Clock
        self.label(r_frame, textvariable=self.clock_var, size=10, color=MUTED).pack(side="right", padx=(5, 0))
        
        # Message Bell (only if logged in)
        if self.user:
            recipient = "teacher" if self.user["role"] == "teacher" else self.user["student_id"]
            unread = self.db.get_unread_count(recipient)
            
            bell_text = "🔔"
            bell_fg = MUTED
            if unread > 0:
                bell_text = f"🔔 ({unread})"
                bell_fg = RED
                
            bell_btn = tk.Button(
                r_frame, text=bell_text, command=self.show_notifications,
                bg=BG, fg=bell_fg, activebackground=BG, activeforeground=bell_fg,
                relief="flat", bd=0, cursor="hand2", font=("Segoe UI", 12)
            )
            bell_btn.pack(side="right", padx=8)

    def show_teacher(self):
        p = self.scroll_screen(min_width=0)
        self.nav_header(p, "教师端")
        if self.logo_wide:
            tk.Label(p, image=self.logo_wide, bg=BG).pack(anchor="center", pady=(5, 10))
        
        stats = self.teacher_stats()
        c = self.card(p)
        self.label(c, "今日课堂", 13, TEXT, "bold").pack(anchor="w")
        course = self.active_course()
        all_courses = self.db.all("SELECT id, name || ' (' || class_name || ')' as dname FROM courses")
        if all_courses:
            course_map = {r["dname"]: r["id"] for r in all_courses}
            current_course_name = f"{course['name']} ({course['class_name']})" if course else "未设置当前活动课程"
            
            switch_var = tk.StringVar(value=current_course_name)
            
            def on_switch_change(e):
                sel_name = switch_var.get()
                if sel_name in course_map:
                    cid = course_map[sel_name]
                    self.db.execute("UPDATE courses SET is_active=0")
                    self.db.execute("UPDATE courses SET is_active=1 WHERE id=?", (cid,))
                    self.db.log(self.user["username"], "set_active_course", str(cid))
                    self.show_teacher()
                    
            cb_frame = tk.Frame(c, bg=CARD)
            cb_frame.pack(anchor="w", fill="x", pady=4)
            self.label(cb_frame, "切换活动课程：", 10, MUTED).pack(side="left")
            cb = ttk.Combobox(cb_frame, textvariable=switch_var, values=list(course_map.keys()), state="readonly", width=30)
            cb.pack(side="left", padx=4)
            cb.bind("<<ComboboxSelected>>", on_switch_change)

        if course:
            self.label(c, f"📖 {course['name']} · {course['class_name']}", 12, TEXT, "bold").pack(anchor="w", pady=(4, 0))
            self.label(c, f"📍 教室：{course['room']}", 10, MUTED).pack(anchor="w", pady=(2, 0))
            sessions = self.session_summary()
            self.label(c, f"🕒 签到：{sessions['sign_in']}   签退：{sessions['sign_out']}", 10, BLUE, "bold").pack(anchor="w", pady=(4, 0))
        else:
            self.label(c, "今日无活动课程", 11, MUTED).pack(anchor="w", pady=3)
            
        # Stats blocks with modern rounded look and colors
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x", pady=12)
        for k, v, col, bg_col in [
            ("已签到", stats["signed"], GREEN, "#EAFBEF"),
            ("未到", stats["absent"], RED, "#FFEBEA")
        ]:
            box = tk.Frame(row, bg=bg_col, padx=10, pady=10)
            box.pack(side="left", expand=True, fill="both", padx=4)
            self.label(box, str(v), 20, col, "bold").pack()
            self.label(box, k, 10, col, "bold").pack()

        # Attendance Control Center Card
        cc_card = self.card(p)
        self.label(cc_card, "考勤控制中心", 13, TEXT, "bold").pack(anchor="w", pady=(0, 10))
        
        # Row 1: Sign-in
        row_in = tk.Frame(cc_card, bg=CARD)
        row_in.pack(fill="x", pady=6)
        self.label(row_in, "签到窗口", 11, TEXT).pack(side="left")
        sign_in_active = self.active_session("sign_in")
        status_in = "进行中 🟢" if sign_in_active else "已关闭 🔴"
        self.label(row_in, status_in, 10, GREEN if sign_in_active else MUTED, "bold").pack(side="left", padx=12)
        
        if sign_in_active:
            btn_in = self.small_button(row_in, "结束签到", lambda: self.close_session("sign_in"), ORANGE, width=90, height=30)
        else:
            btn_in = self.small_button(row_in, "开启签到", lambda: self.open_session("sign_in"), GREEN, width=90, height=30)
        btn_in.pack(side="right")
        
        # Separator
        tk.Frame(cc_card, height=1, bg=BORDER).pack(fill="x", pady=6)
        
        # Row 2: Sign-out
        row_out = tk.Frame(cc_card, bg=CARD)
        row_out.pack(fill="x", pady=6)
        self.label(row_out, "签退窗口", 11, TEXT).pack(side="left")
        sign_out_active = self.active_session("sign_out")
        status_out = "进行中 🟢" if sign_out_active else "已关闭 🔴"
        self.label(row_out, status_out, 10, BLUE if sign_out_active else MUTED, "bold").pack(side="left", padx=12)
        
        if sign_out_active:
            btn_out = self.small_button(row_out, "结束签退", lambda: self.close_session("sign_out"), ORANGE, width=90, height=30)
        else:
            btn_out = self.small_button(row_out, "开启签退", lambda: self.open_session("sign_out"), BLUE, width=90, height=30)
        btn_out.pack(side="right")

        # Count unread feedbacks
        unread_feedback = self.db.one("SELECT COUNT(*) c FROM teacher_feedbacks WHERE status='unread'")
        feedback_badge = f" ({unread_feedback['c']}条新! 🔴)" if unread_feedback and unread_feedback['c'] > 0 else ""
        
        # Check active interaction
        active_interaction = self.db.one(
            "SELECT 1 FROM classroom_interactions WHERE status='active'"
        )
        interaction_badge = " (进行中! 🟢)" if active_interaction else ""

        # Secondary Management Menu Card
        menu_card = self.card(p, padx=0, pady=0)
        self.menu_row(menu_card, "👥 学生与课程管理", self.show_manage)
        self.menu_row(menu_card, "🗓 课程调课管理", self.show_reschedule_manage)
        self.menu_row(menu_card, "📝 请假审批", self.show_leave_reviews)
        self.menu_row(menu_card, "📊 签到记录与导出", self.show_records)
        self.menu_row(menu_card, "📢 课堂互动管理" + interaction_badge, self.show_interactions)
        self.menu_row(menu_card, "💬 学生留言反馈" + feedback_badge, self.show_teacher_feedback)
        self.menu_row(menu_card, "🚨 陌生人/异常记录", self.show_unknowns)
        self.menu_row(menu_card, "🔒 账户安全设置", self.show_account_settings)
        self.menu_row(menu_card, "💾 数据备份", self.backup_db)

        # iOS-style Logout Card
        logout_card = self.card(p, padx=0, pady=0)
        row = tk.Frame(logout_card, bg=CARD, cursor="hand2")
        row.pack(fill="x", ipady=8)
        lbl = self.label(row, "退出登录", 11, RED, "bold")
        lbl.pack(anchor="center")
        
        def on_click(e):
            self.user = None  # Clear session
            self.show_login()
            
        row.bind("<Button-1>", on_click)
        lbl.bind("<Button-1>", on_click)
        row.bind("<Enter>", lambda e: (row.config(bg="#FFF0F0"), lbl.config(bg="#FFF0F0")))
        row.bind("<Leave>", lambda e: (row.config(bg=CARD), lbl.config(bg=CARD)))
        lbl.bind("<Enter>", lambda e: (row.config(bg="#FFF0F0"), lbl.config(bg="#FFF0F0")))
        lbl.bind("<Leave>", lambda e: (row.config(bg=CARD), lbl.config(bg=CARD)))

    def check_today_class_reminder(self, sid: str):
        today_str = now_dt().strftime("%Y-%m-%d")
        reminder_sent = self.db.one(
            "SELECT 1 FROM notifications WHERE recipient=? AND title='今日上课提醒' AND created_at LIKE ?",
            (sid, f"{today_str}%")
        )
        if not reminder_sent:
            today_weekday = now_dt().weekday()
            all_courses = self.db.all("SELECT * FROM courses ORDER BY weekday, start_time")
            my_courses = [c_item for c_item in all_courses if self.db.is_student_enrolled(sid, c_item["id"])]
            today_courses = [c_item for c_item in my_courses if int(c_item["weekday"]) == today_weekday]
            
            if today_courses:
                content_lines = [
                    f"您好，今天是 {today_str}（{WEEKDAYS[today_weekday]}），您今日共有 {len(today_courses)} 门课程需出勤：\n"
                ]
                for idx, c_item in enumerate(today_courses, 1):
                    content_lines.append(
                        f"{idx}. 【{c_item['name']}】\n"
                        f"   教室：{c_item['room']}\n"
                        f"   时间：{c_item['start_time']} - {c_item['end_time']}\n"
                    )
                content_lines.append("请按时出勤并完成扫脸签到/签退！")
                content = "\n".join(content_lines)
            else:
                content = f"您好，今天是 {today_str}（{WEEKDAYS[today_weekday]}）。您今天没有任何需要出勤的课程，祝您度过愉快的一天！"
                
            self.db.send_notification(
                sid,
                "今日上课提醒",
                content,
                "session"
            )

    def show_student(self):
        p = self.scroll_screen(min_width=0)
        self.nav_header(p, "学生端")
        if self.logo_wide:
            tk.Label(p, image=self.logo_wide, bg=BG).pack(anchor="center", pady=(5, 10))
        sid = self.user["student_id"]
        self.check_today_class_reminder(sid)
        stu = self.db.one("SELECT * FROM students WHERE id=?", (sid,))
        
        # Student Profile Card
        c = self.card(p)
        info_frame = tk.Frame(c, bg=CARD)
        info_frame.pack(fill="x")
        
        text_frame = tk.Frame(info_frame, bg=CARD)
        text_frame.pack(side="left")
        
        self.label(text_frame, stu["name"] if stu else sid, 22, TEXT, "bold").pack(anchor="w")
        self.label(text_frame, f"学号 {sid} · {stu['class_name'] if stu else ''}", 11, MUTED).pack(anchor="w", pady=(2, 0))
        
        # Determine status and color
        course = self.active_course()
        is_enrolled = self.db.is_student_enrolled(sid, course["id"]) if course else False
        
        status_text = "今日无活动课程"
        status_color = MUTED
        status_bg = "#F2F2F7"
        
        if course and is_enrolled:
            today = self.today_record(sid)
            if today:
                status_text = today["status"]
                if "正常" in status_text or status_text in ("已签到", "已签退"):
                    status_color = GREEN
                    status_bg = "#EAFBEF"
                elif "请假" in status_text:
                    status_color = BLUE
                    status_bg = "#E6F0FF"
                elif "缺签退" in status_text or "旷课" in status_text or "异常" in status_text or "无效" in status_text:
                    status_color = RED
                    status_bg = "#FFEBEA"
                elif "迟到" in status_text or "早退" in status_text:
                    status_color = ORANGE
                    status_bg = "#FFF5E6"
                else:
                    status_color = RED
                    status_bg = "#FFEBEA"
            else:
                status_text = "今日未签到"
                status_color = ORANGE
                status_bg = "#FFF5E6"
                
        # Status Badge on the right
        badge_frame = tk.Frame(info_frame, bg=status_bg, padx=10, pady=5)
        badge_frame.pack(side="right")
        self.label(badge_frame, status_text, 10, status_color, "bold").pack()
        
        if course and is_enrolled:
            sessions = self.session_summary(sid)
            sub_frame = tk.Frame(c, bg=CARD)
            sub_frame.pack(fill="x", pady=(12, 0))
            self.label(sub_frame, f"📖 当前活动课程：{course['name']}", 11, TEXT, "bold").pack(anchor="w")
            self.label(sub_frame, f"🕒 签到窗口：{sessions['sign_in']}    签退窗口：{sessions['sign_out']}", 10, MUTED).pack(anchor="w", pady=(2, 0))
        
        if (self.active_session("sign_in") or self.active_session("sign_out")) and is_enrolled:
            notice = self.card(p)
            self.label(notice, "课堂提醒", 13, BLUE, "bold").pack(anchor="w")
            sessions = self.session_summary(sid)
            if self.active_session("sign_in"):
                self.label(notice, f"🟢 {sessions['sign_in']}", 11, TEXT, "bold").pack(anchor="w", pady=2)
            if self.active_session("sign_out"):
                self.label(notice, f"🔵 {sessions['sign_out']}", 11, TEXT, "bold").pack(anchor="w", pady=2)

        # My Schedule Card
        tbl = self.card(p, padx=12, pady=12)
        self.label(tbl, "我的专属课表", 13, BLUE, "bold").pack(anchor="w", pady=(0, 6))
        all_courses = self.db.all("SELECT * FROM courses ORDER BY weekday, start_time")
        my_courses = [c_item for c_item in all_courses if self.db.is_student_enrolled(sid, c_item["id"])]
        
        if my_courses:
            for c_item in my_courses:
                row_c = tk.Frame(tbl, bg=CARD)
                row_c.pack(fill="x", pady=4)
                
                weekday_str = WEEKDAYS[int(c_item['weekday'])]
                time_str = f"{weekday_str} {c_item['start_time']}-{c_item['end_time']}"
                loc_str = f"📍 {c_item['room']}"
                
                self.label(row_c, time_str, 10, TEXT, "bold").pack(side="left")
                self.label(row_c, f" |  {c_item['name']}", 10, BLUE, "bold").pack(side="left")
                self.label(row_c, f" ({loc_str})", 10, MUTED).pack(side="right")
        else:
            self.label(tbl, "暂无专属课表记录", 10, MUTED).pack(anchor="w")

        # Side-by-Side Face Recognition Actions
        btn_frame = tk.Frame(p, bg=BG)
        btn_frame.pack(fill="x", pady=8)
        self.button(btn_frame, "刷脸签到", lambda: self.show_camera("sign_in"), GREEN, width=172, height=44, radius=12, pack=False).pack(side="left")
        self.button(btn_frame, "刷脸签退", lambda: self.show_camera("sign_out"), BLUE, width=172, height=44, radius=12, pack=False).pack(side="right")

        # Check active interactions that this student has NOT responded to
        active_interactions = self.db.all(
            """SELECT i.id FROM classroom_interactions i
               JOIN courses c ON c.id = i.course_id
               WHERE i.status = 'active'
               AND (
                   instr(',' || replace(replace(c.class_name, '，', ','), ' ', '') || ',', ',' || (SELECT class_name FROM students WHERE id = ?) || ',') > 0
                   OR
                   EXISTS (SELECT 1 FROM course_enrollments ce WHERE ce.course_id = i.course_id AND ce.student_id = ?)
               )
               AND NOT EXISTS (
                   SELECT 1 FROM interaction_responses r 
                   WHERE r.interaction_id = i.id AND r.student_id = ?
               )""",
            (sid, sid, sid)
        )
        interaction_badge = f" ({len(active_interactions)}个待答! 🔴)" if active_interactions else ""

        # Check student unread notifications for replies
        unread_notifs = self.db.one(
            "SELECT COUNT(*) c FROM notifications WHERE recipient=? AND is_read=0 AND category='feedback'",
            (sid,)
        )
        feedback_badge = f" ({unread_notifs['c']}条回复! 🔴)" if unread_notifs and unread_notifs['c'] > 0 else ""

        # Settings Actions List Card
        menu_card = self.card(p, padx=0, pady=0)
        self.menu_row(menu_card, "👤  人脸数据录入与更新", self.show_face_register)
        self.menu_row(menu_card, "📢  课堂互动答题" + interaction_badge, self.show_student_interaction)
        self.menu_row(menu_card, "💬  给老师留言反馈" + feedback_badge, self.show_student_feedback)
        self.menu_row(menu_card, "📅  提交请假申请", self.show_leave_apply)
        self.menu_row(menu_card, "🔍  查看我的识别记录", self.show_my_records)
        self.menu_row(menu_card, "🔒  账号安全设置", self.show_account_settings)
        self.menu_row(menu_card, "📤  导出我的记录", lambda: self.export_records(student_id=sid))

        # Logout Card
        logout_card = self.card(p, padx=0, pady=0)
        row = tk.Frame(logout_card, bg=CARD, cursor="hand2")
        row.pack(fill="x", ipady=8)
        lbl = self.label(row, "退出登录", 11, RED, "bold")
        lbl.pack(anchor="center")
        
        def on_click(e):
            self.user = None
            self.show_login()
            
        row.bind("<Button-1>", on_click)
        lbl.bind("<Button-1>", on_click)
        row.bind("<Enter>", lambda e: (row.config(bg="#FFF0F0"), lbl.config(bg="#FFF0F0")))
        row.bind("<Leave>", lambda e: (row.config(bg=CARD), lbl.config(bg=CARD)))
        lbl.bind("<Enter>", lambda e: (row.config(bg="#FFF0F0"), lbl.config(bg="#FFF0F0")))
        lbl.bind("<Leave>", lambda e: (row.config(bg=CARD), lbl.config(bg=CARD)))

    def show_face_register(self):
        p = self.screen()
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.active_cap = cap
        
        def stop_and_back():
            if cap.isOpened():
                cap.release()
            self.show_student()
            
        self.nav_header(p, "人脸数据录入与更新", stop_and_back)
        c = self.card(p, padx=10, pady=10)
        video = tk.Label(c, bg="#0B1220", width=390, height=280)
        video.pack(fill="both")
        status = self.label(p, "请将人脸对准摄像头并保持不动", 13, BLUE, "bold")
        status.pack(pady=6)
        
        if not cap.isOpened():
            status.config(text="摄像头打开失败，请检查设备", fg=RED)

        captured_frame = {"frame": None, "face_row": None}

        def confirm_register():
            if not self.face.ready:
                messagebox.showerror("错误", "人脸引擎未就绪，无法录入！")
                return
            if captured_frame["frame"] is None or captured_frame["face_row"] is None:
                messagebox.showwarning("提示", "未检测到有效人脸，请先对准摄像头")
                return
            
            sid = self.user["student_id"]
            frame = captured_frame["frame"]
            face_row = captured_frame["face_row"]
            
            try:
                # 1. 裁剪和对齐人脸，提取特征
                aligned = self.face.sface.alignCrop(frame, face_row)
                feat = self.face.sface.feature(aligned).flatten()
                norm = np.linalg.norm(feat)
                if norm == 0:
                    messagebox.showerror("错误", "提取人脸特征失败，请重试")
                    return
                feat_norm = feat / norm
                
                # 2. 保存原始照片至 faces 文件夹
                person_dir = FACES_DIR / sid
                person_dir.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                img_path = person_dir / f"reg_{timestamp}.jpg"
                cv2.imwrite(str(img_path), frame)
                
                # 3. 更新 sface_features.npz
                db = np.load(str(FEATURES_PATH))
                features = list(db["features"])
                names = list(db["names"])
                
                updated = False
                for idx, name in enumerate(names):
                    if str(name) == sid:
                        features[idx] = feat_norm
                        updated = True
                        break
                if not updated:
                    features.append(feat_norm)
                    names.append(sid)
                
                np.savez(str(FEATURES_PATH), features=np.array(features, dtype=np.float32), names=np.array(names))
                
                # 4. 重新加载特征库
                self.face.load()
                
                # 5. 更新数据库标志
                self.db.execute("UPDATE students SET face_registered=1 WHERE id=?", (sid,))
                self.db.log(self.user["username"], "register_face", f"updated face for {sid}")
                
                # 发送人脸录入/更新通知
                self.db.send_notification(
                    sid,
                    "人脸特征录入与更新成功",
                    f"您好，您的人脸特征信息已于 {now_text()} 成功录入/更新。即时生效，现在您可以使用该人脸进行课堂签到或签退。",
                    "system"
                )
                
                messagebox.showinfo("成功", "人脸特征录入/更新成功！已即时生效。")
                if cap.isOpened():
                    cap.release()
                self.show_student()
            except Exception as exc:
                messagebox.showerror("录入失败", f"人脸特征保存失败: {exc}")

        register_btn = self.button(p, "开始提取并录入人脸", confirm_register, GREEN)
        if not self.face.ready:
            status.config(text=f"人脸引擎就绪失败: {self.face.error}，请检查配置", fg=RED)
            register_btn.config(state="disabled", cursor="arrow")
        
        self.button(p, "返回", stop_and_back, RED)

        def loop():
            if not video.winfo_exists():
                if cap.isOpened():
                    cap.release()
                return
            if not self.face.ready:
                ok, frame = cap.read() if cap.isOpened() else (False, None)
                if ok:
                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    img.thumbnail((390, 290), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    video.configure(image=photo)
                    video.image = photo
                    video.after(80, loop)
                return
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok:
                frame = cv2.flip(frame, 1)
                face_row, target = self.face._detect_face(frame)
                draw = frame.copy()
                if face_row is not None:
                    x, y, w, h = self.face._box(face_row)
                    cv2.rectangle(draw, (x, y), (x + w, y + h), (22, 163, 74), 2)
                    captured_frame["frame"] = target
                    captured_frame["face_row"] = face_row
                    status.config(text="已检测到人脸，可以点击下方按钮进行录入", fg=GREEN)
                else:
                    captured_frame["frame"] = None
                    captured_frame["face_row"] = None
                    status.config(text="未检测到人脸，请调整位置或光线", fg=ORANGE)
                
                rgb = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img.thumbnail((390, 290), Image.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                video.configure(image=photo)
                video.image = photo
            video.after(80, loop)

        loop()

    def show_account_settings(self):
        p = self.screen()
        back_func = self.show_teacher if self.user["role"] == "teacher" else self.show_student
        self.nav_header(p, "账户安全设置", back_func)
        c = self.card(p)
        self.label(c, "修改登录密码与找回码", 13, TEXT, "bold").pack(anchor="w", pady=(0, 10))
        
        username = self.user["username"]
        row = self.db.one("SELECT recovery_code FROM users WHERE username=?", (username,))
        current_rec = row["recovery_code"] if row else ""
        
        self.label(c, "当前密码", 10, MUTED).pack(anchor="w")
        old_pwd = self.entry(c, show="*")
        
        self.label(c, "新密码 (不少于6位)", 10, MUTED).pack(anchor="w", pady=(8, 0))
        new_pwd = self.entry(c, show="*")
        
        if current_rec:
            self.label(c, f"当前找回码: {current_rec}", 10, "#007AFF", "bold").pack(anchor="w", pady=(8, 0))
            self.label(c, "新找回码 (建议保密，如手机号或密保问题，不少于4位)", 10, MUTED).pack(anchor="w", pady=(2, 0))
        else:
            self.label(c, "新找回码 (建议保密，如手机号或密保问题，不少于4位)", 10, MUTED).pack(anchor="w", pady=(8, 0))
        new_recovery = self.entry(c)
        
        def save_settings():
            old = old_pwd.get()
            new = new_pwd.get().strip()
            rec = new_recovery.get().strip()
            
            row = self.db.one("SELECT * FROM users WHERE username=?", (username,))
            if not row or row["password_hash"] != sha256(old):
                messagebox.showerror("验证失败", "当前密码输入错误，请重试")
                return
            
            if not new and not rec:
                messagebox.showerror("没有变更", "请填写要修改的新密码或新找回码")
                return
                
            updates = []
            params = []
            log_parts = []
            
            if new:
                if len(new) < 6:
                    messagebox.showerror("格式错误", "新密码长度不能少于 6 位")
                    return
                updates.append("password_hash=?")
                params.append(sha256(new))
                log_parts.append("password")
                
            if rec:
                if len(rec) < 4:
                    messagebox.showerror("格式错误", "找回码不能少于 4 位")
                    return
                updates.append("recovery_code=?")
                params.append(rec)
                log_parts.append("recovery code")
                
            params.append(username)
            sql = f"UPDATE users SET {', '.join(updates)} WHERE username=?"
            self.db.execute(sql, tuple(params))
            self.db.log(username, "update_security", f"{' and '.join(log_parts)} updated")
            messagebox.showinfo("成功", "账户安全信息已成功更新！")
            back_func()
            
        self.button(c, "保存修改", save_settings, GREEN, width=320)
        self.button(p, "返回", back_func, RED, width=356)

    def active_course(self):
        return self.db.one("SELECT * FROM courses WHERE is_active=1 ORDER BY id DESC LIMIT 1")

    def today_record(self, sid):
        course = self.active_course()
        if not course:
            return None
        return self.db.one(
            "SELECT * FROM attendance WHERE student_id=? AND course_id=? AND record_date=?",
            (sid, course["id"], now_dt().strftime("%Y-%m-%d")),
        )


    def teacher_stats(self):
        course = self.active_course()
        if not course:
            return {"signed": 0, "late": 0, "absent": 0}
        date = now_dt().strftime("%Y-%m-%d")
        
        # 统计本门课程应到学生总数 (包含行政班级和手动添加的跨班选课生)
        students = self.db.get_course_students(course["id"])
        total = len(students)

        signed = self.db.one("SELECT COUNT(*) c FROM attendance WHERE course_id=? AND record_date=? AND sign_in_time IS NOT NULL",
                             (course["id"], date))["c"]
        late = self.db.one("SELECT COUNT(*) c FROM attendance WHERE course_id=? AND record_date=? AND status LIKE '%迟到%'",
                           (course["id"], date))["c"]
        return {"signed": signed, "late": late, "absent": max(total - signed, 0)}

    def active_session(self, action: str):
        course = self.active_course()
        if not course:
            return None
        return self.db.one(
            "SELECT * FROM attendance_sessions WHERE course_id=? AND action=? AND status='open' ORDER BY id DESC LIMIT 1",
            (course["id"], action),
        )


    def session_summary(self, student_id: str | None = None):
        course = self.active_course()
        if not course:
            return {"sign_in": "未开放", "sign_out": "未开放"}
        if student_id:
            if not self.db.is_student_enrolled(student_id, course["id"]):
                return {"sign_in": "未开放", "sign_out": "未开放"}
        sign_in = self.active_session("sign_in")
        sign_out = self.active_session("sign_out")
        return {
            "sign_in": f"{course['name']} 正在签到" if sign_in else "未开放",
            "sign_out": f"{course['name']} 正在签退" if sign_out else "未开放",
        }

    def open_session(self, action: str):
        if self.active_session(action):
            messagebox.showinfo("已开放", "当前窗口已经开放")
            return
        course = self.active_course()
        if not course:
            messagebox.showerror("错误", "当前无活动课程")
            return
            
        today_str = now_dt().strftime("%Y-%m-%d")
        
        # 1. 窗口开启互斥：禁止签到与签退同时开启
        other_action = "sign_out" if action == "sign_in" else "sign_in"
        if self.active_session(other_action):
            act_name = "签到" if action == "sign_in" else "签退"
            other_name = "签退" if action == "sign_in" else "签到"
            messagebox.showerror("冲突", f"当前已开启{other_name}窗口，不能同时开启{act_name}窗口！\n请先结束{other_name}。")
            return
            
        # 2. 窗口每日仅限开启一次：无论已关闭还是进行中，今日已发起的窗口限开一次
        exist = self.db.one(
            "SELECT 1 FROM attendance_sessions WHERE course_id=? AND action=? AND start_at LIKE ?",
            (course["id"], action, f"{today_str}%")
        )
        if exist:
            act_name = "签到" if action == "sign_in" else "签退"
            messagebox.showerror("冲突", f"今日该课程已发起过{act_name}窗口，每节课的{act_name}仅限发起一次！")
            return
            
        # 3. 教师端先签到后签退顺序限制：今日必须先发起过签到才能发起签退
        if action == "sign_out":
            has_signin = self.db.one(
                "SELECT 1 FROM attendance_sessions WHERE course_id=? AND action='sign_in' AND start_at LIKE ?",
                (course["id"], f"{today_str}%")
            )
            if not has_signin:
                messagebox.showerror("顺序错误", "今日该课程尚未发起过签到窗口，无法开启签退窗口！")
                return
                
        today_weekday = now_dt().weekday()
        
        # 调课记录检测
        reschedules = self.db.all("SELECT * FROM course_reschedules WHERE course_id=?", (course["id"],))
        rescheduled_away = {r["original_date"] for r in reschedules}
        rescheduled_to = {r["rescheduled_date"] for r in reschedules}
        
        is_today_class_day = False
        if today_weekday == int(course["weekday"]) and today_str not in rescheduled_away:
            is_today_class_day = True
        elif today_str in rescheduled_to:
            is_today_class_day = True
            
        if not is_today_class_day:
            if today_str in rescheduled_away:
                msg = f"该日期 {today_str} 的课程已被您调课移走。\n是否作为临时课堂继续开启？"
            else:
                msg = f"当前课程常态排课星期是{WEEKDAYS[int(course['weekday'])]}，今天是{WEEKDAYS[today_weekday]}。\n是否作为临时课堂继续开启？"
            if not messagebox.askyesno("非上课日期/已调课", msg):
                return
        self.db.execute(
            "INSERT INTO attendance_sessions(course_id,action,status,start_at,created_by) VALUES (?,?,?,?,?)",
            (course["id"], action, "open", now_text(), self.user["username"]),
        )
        self.db.log(self.user["username"], "open_session", action)
        
        # 群发签到/签退开启通知给所有选修学生
        students = self.db.get_course_students(course["id"])
        act_name = "签到" if action == "sign_in" else "签退"
        for student in students:
            self.db.send_notification(
                student["id"],
                f"课程【{course['name']}】{act_name}窗口已开放",
                f"您好，教师已开放课程【{course['name']}】的【{act_name}】窗口，请尽快登录并进入学生端完成人脸{act_name}！",
                "session"
            )
            
        messagebox.showinfo("成功", "签到窗口已开放" if action == "sign_in" else "签退窗口已开放")
        self.show_teacher()

    def close_session(self, action: str):
        session = self.active_session(action)
        if not session:
            messagebox.showinfo("未开放", "当前没有开放中的窗口")
            return
            
        today_str = now_dt().strftime("%Y-%m-%d")
        t = now_text()
        
        if action == "sign_out":
            course_id = session["course_id"]
            students = self.db.get_course_students(course_id)
            for stu in students:
                sid = stu["id"]
                rec = self.db.one(
                    "SELECT * FROM attendance WHERE student_id=? AND course_id=? AND record_date=?",
                    (sid, course_id, today_str)
                )
                if not rec:
                    self.db.execute(
                        """INSERT INTO attendance(student_id,course_id,record_date,sign_in_time,sign_out_time,status,confidence,source,note,created_at,updated_at)
                           VALUES (?,?,?,NULL,NULL,'旷课',NULL,'system','未到/旷课',?,?)""",
                        (sid, course_id, today_str, t, t)
                    )
                elif rec["sign_in_time"] is not None and rec["sign_out_time"] is None:
                    prev_status = rec["status"]
                    new_status = "迟到/缺签退" if "迟到" in prev_status else "缺签退"
                    self.db.execute(
                        "UPDATE attendance SET status=?, updated_at=? WHERE id=?",
                        (new_status, t, rec["id"])
                    )

        self.db.execute("UPDATE attendance_sessions SET status='closed', end_at=? WHERE id=?", (t, session["id"]))
        self.db.log(self.user["username"], "close_session", action)
        messagebox.showinfo("成功", "窗口已结束")
        self.show_teacher()
    def show_camera(self, action: str):
        if self.user["role"] != "student":
            messagebox.showinfo("提示", "教师端只负责发起或结束签到/签退，刷脸操作请在学生端完成")
            self.show_teacher()
            return
        if not self.active_session(action):
            messagebox.showwarning("窗口未开放", "教师还没有发起签到" if action == "sign_in" else "教师还没有发起签退")
            self.show_student()
            return

        # 签到与请假前置业务逻辑规则校验
        sid = self.user["student_id"]
        stu = self.db.one("SELECT * FROM students WHERE id=?", (sid,))
        if not stu or not stu["face_registered"]:
            messagebox.showwarning("人脸未录入", "您尚未录入人脸数据，请先在主页完成【人脸数据录入与更新】后再进行扫脸出勤。")
            self.show_student()
            return
        course = self.active_course()
        rec = self.today_record(sid)
        act_name = "签到" if action == "sign_in" else "签退"

        # 校验今日是否被锁定 (代签/代课违规)
        today_str = now_dt().strftime("%Y-%m-%d")
        locked = self.db.one(
            "SELECT 1 FROM unknown_events WHERE event_time LIKE ? AND note LIKE ?",
            (f"{today_str}%", f"%登录人[{sid}]%")
        )
        if locked:
            messagebox.showerror(
                "账号已被锁定",
                "由于您今天在签到时触发了连续代签/代课违规报警，该账号已被锁定今日刷脸权限！\n\n请立即前往办公室向老师说明情况。"
            )
            self.show_student()
            return

        # 校验学生是否选修了当前课程 (支持行政班和手动选课)
        if not self.db.is_student_enrolled(sid, course["id"]):
            messagebox.showwarning("权限不足", f"您不在此课程的选课名单（行政班或个别选课）内，无法参与签到")
            self.show_student()
            return

        if rec:
            if rec["status"] == "请假":
                messagebox.showinfo("已请假", f"您今日课程已请假并获批准，无需再进行{act_name}")
                self.show_student()
                return
            if action == "sign_in" and rec["sign_in_time"]:
                messagebox.showinfo("已签到", f"您今天已于 {self.hm(rec['sign_in_time'])} 完成签到，无需重复签到")
                self.show_student()
                return
            if action == "sign_out" and rec["sign_out_time"]:
                messagebox.showinfo("已签退", f"您今天已于 {self.hm(rec['sign_out_time'])} 完成签退，无需重复签退")
                self.show_student()
                return
        if action == "sign_out" and (not rec or not rec["sign_in_time"]):
            messagebox.showwarning("提示", "您今天尚未签到，无法进行签退")
            self.show_student()
            return

        # 签退后不能进行签到校验
        if action == "sign_in" and rec and rec["sign_out_time"]:
            messagebox.showerror("签到失败", "您今日已完成签退，无法再次进行签到！")
            self.show_student()
            return

        p = self.screen()
        title = "实时人脸签到" if action == "sign_in" else "实时人脸签退"
        back = self.show_student
        
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.active_cap = cap
        
        def stop_and_back():
            if cap.isOpened():
                cap.release()
            back()

        self.nav_header(p, title, stop_and_back)
        c = self.card(p, padx=10, pady=10)
        video = tk.Label(c, bg="#0B1220", width=390, height=280)
        video.pack(fill="both")
        status = self.label(p, "请将人脸对准摄像头", 13, BLUE, "bold")
        status.pack(pady=6)

        import time
        mismatch_start_time = [None]
        mismatch_stage = [0]  # 0=未警告, 1=已发第一次警告
        stranger_start_time = [None]
        stranger_stage = [0]  # 0=未警告, 1=已发第一次警告
        success_start_time = [None]
        success_msg = [""]
        last_result = {"sid": None, "ts": datetime.min}
        stranger_count = {"count": 0}

        if not cap.isOpened():
            status.config(text="摄像头打开失败，请检查权限或设备", fg=RED)

        self.button(p, "返回", stop_and_back, RED)

        def loop():
            if not video.winfo_exists():
                if cap.isOpened():
                    cap.release()
                return
            if not self.face.ready:
                status.config(text=f"人脸引擎就绪失败: {self.face.error}，无法考勤！", fg=RED)
                ok, frame = cap.read() if cap.isOpened() else (False, None)
                if ok:
                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    img.thumbnail((390, 290), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    video.configure(image=photo)
                    video.image = photo
                    video.after(80, loop)
                return

            # 成功签到/签退后保持3秒倒计时
            if success_start_time[0] is not None:
                elapsed = time.time() - success_start_time[0]
                if elapsed >= 3.0:
                    if cap.isOpened():
                        cap.release()
                    back()
                    return
                else:
                    countdown = 3 - int(elapsed)
                    status.config(text=f"{success_msg[0]}，将在 {countdown} 秒后自动关闭...", fg=GREEN)

            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok:
                frame = cv2.flip(frame, 1)

                # 已在成功保持状态，仅刷新画面等待超时
                if success_start_time[0] is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    img.thumbnail((390, 290), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    video.configure(image=photo)
                    video.image = photo
                    video.after(80, loop)
                    return

                face_count = self.face.face_count(frame)
                if face_count > 1:
                    status.config(text="检测到多张人脸，已聚焦最近人脸", fg=ORANGE)
                elif success_start_time[0] is None:
                    status.config(text="请将人脸对准摄像头", fg=BLUE)

                result = self.face.recognize(frame)
                draw = frame.copy()

                if result.face_box:
                    x, y, w, h = result.face_box

                    if result.student_id and result.student_id != "unknown":
                        # 识别到已知学生人脸
                        if self.user["role"] == "student" and result.student_id != self.user["student_id"]:
                            # 代签：检测到其他同学的人脸
                            cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 0, 255), 2)
                            other_stu = self.db.one("SELECT name FROM students WHERE id=?", (result.student_id,))
                            other_name = other_stu["name"] if other_stu else result.student_id

                            if mismatch_start_time[0] is None:
                                mismatch_start_time[0] = time.time()

                            mismatch_elapsed = time.time() - mismatch_start_time[0]

                            if mismatch_stage[0] == 0:
                                remaining = max(0, 3.0 - mismatch_elapsed)
                                status.config(
                                    text=f"警告：检测到非本人人脸（{other_name}），{int(remaining)+1}秒后将发出警告...",
                                    fg=RED
                                )
                                if mismatch_elapsed >= 3.0:
                                    # 第一次警告（3秒到达）
                                    mismatch_stage[0] = 1
                                    mismatch_start_time[0] = time.time()
                                    messagebox.showwarning(
                                        "代签警告",
                                        f"系统检测到当前刷脸人非本人！\n\n"
                                        f"当前登录账号：{self.user['display_name']} ({self.user['student_id']})\n"
                                        f"检测到人脸：{other_name} ({result.student_id})\n\n"
                                        f"如果您继续使用他人代签，系统将在3秒后强制锁定并关闭签到界面！"
                                    )
                            elif mismatch_stage[0] == 1:
                                remaining = max(0, 3.0 - mismatch_elapsed)
                                status.config(
                                    text=f"严重警告：仍然检测到非本人（{other_name}），{int(remaining)+1}秒后强制关闭...",
                                    fg=RED
                                )
                                if mismatch_elapsed >= 3.0:
                                    # 第二次到达（再3秒）：锁定+强制关闭
                                    logged_name = self.user["display_name"]
                                    note = f"代签拦截: 登录人[{self.user['student_id']}]({logged_name})，实际刷脸人[{result.student_id}]({other_name})"
                                    self.save_anomaly(draw, action, result.confidence, note)
                                    # 写考勤表异常状态
                                    date_str = now_dt().strftime("%Y-%m-%d")
                                    t_str = now_text()
                                    if rec:
                                        self.db.execute(
                                            "UPDATE attendance SET status='异常-已拦截', updated_at=?, note=? WHERE id=?",
                                            (t_str, note, rec["id"])
                                        )
                                    else:
                                        self.db.execute(
                                            '''INSERT INTO attendance(student_id, course_id, record_date, status, confidence, created_at, updated_at, note)
                                               VALUES (?, ?, ?, '异常-已拦截', ?, ?, ?, ?)''',
                                            (sid, course["id"], date_str, result.confidence, t_str, t_str, note)
                                        )
                                    self.db.send_notification(
                                        self.user['student_id'],
                                        "代签违规严重警告",
                                        f"【代签作弊通知】系统连续检测到您的账号由他人代签，您的今日签到权限已被强制锁定！请立即前往办公室向老师说明情况！",
                                        "anomaly"
                                    )
                                    self.db.send_notification(
                                        result.student_id,
                                        "涉嫌为他人代签警告",
                                        f"【代签通知】系统检测到您在为 {logged_name}({self.user['student_id']}) 的账号进行代签操作。该行为涉嫌严重违规！",
                                        "anomaly"
                                    )
                                    self.db.send_notification(
                                        "teacher",
                                        "代签作弊报警提示",
                                        f"【作弊报警】学生 {logged_name} ({self.user['student_id']}) 的签到检测到由 {other_name} ({result.student_id}) 代签。系统已锁定号主今日刷脸权限。",
                                        "anomaly"
                                    )
                                    if cap.isOpened():
                                        cap.release()
                                    messagebox.showerror(
                                        "严重警告 - 代签违规",
                                        f"检测到严重的代签行为！\n\n"
                                        f"当前登录账号：{logged_name} ({self.user['student_id']})\n"
                                        f"实际刷脸人：{other_name} ({result.student_id})\n\n"
                                        f"扫脸窗口已被强制锁定关闭！\n"
                                        f"请两位同学立即前往办公室向任课教师说明情况，否则本次考勤将记为缺勤并通报！"
                                    )
                                    self.show_student()
                                    return
                        else:
                            # 本人人脸匹配：重置代签/代课计时器，尝试签到/签退
                            mismatch_start_time[0] = None
                            mismatch_stage[0] = 0
                            stranger_start_time[0] = None
                            stranger_stage[0] = 0
                            cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 255, 0), 2)

                            msg, ok_color = self.mark_attendance(result.student_id, action, result.confidence)
                            if ok_color:
                                # 签到/签退成功：立即写库，进入3秒成功保持
                                success_start_time[0] = time.time()
                                success_msg[0] = msg
                                status.config(text=f"{msg}，将在 3 秒后自动关闭...", fg=GREEN)
                            else:
                                cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 165, 255), 2)
                                status.config(text=msg, fg=ORANGE)

                        last_result.update({"sid": result.student_id, "ts": now_dt()})

                    elif result.student_id == "unknown":
                        # 未知陌生人脸（外部代课嫌疑）
                        cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 0, 255), 2)

                        if stranger_start_time[0] is None:
                            stranger_start_time[0] = time.time()

                        stranger_elapsed = time.time() - stranger_start_time[0]

                        if stranger_stage[0] == 0:
                            remaining = max(0, 3.0 - stranger_elapsed)
                            status.config(
                                text=f"警告：检测到未知人脸，{int(remaining)+1}秒后将发出警告...",
                                fg=RED
                            )
                            if stranger_elapsed >= 3.0:
                                # 第一次警告（3秒到达）
                                stranger_stage[0] = 1
                                stranger_start_time[0] = time.time()
                                messagebox.showwarning(
                                    "代课警告",
                                    f"系统检测到当前刷脸人为未知陌生人，非号主本人！\n\n"
                                    f"当前登录账号：{self.user['display_name']} ({self.user['student_id']})\n\n"
                                    f"如果您继续让非本校注册学生代课或代签，系统将在3秒后强制锁定并关闭签到界面！"
                                )
                        elif stranger_stage[0] == 1:
                            remaining = max(0, 3.0 - stranger_elapsed)
                            status.config(
                                text=f"严重警告：仍检测到未知人脸，{int(remaining)+1}秒后强制锁定今日刷脸...",
                                fg=RED
                            )
                            if stranger_elapsed >= 3.0:
                                # 第二次到达（再3秒）：锁定并强制关闭
                                logged_name = self.user["display_name"]
                                note = f"外部代课拦截: 登录人[{self.user['student_id']}]({logged_name})，实际刷脸人为未知陌生人"
                                self.save_anomaly(draw, action, result.confidence, note)
                                # 写考勤表异常状态
                                date_str = now_dt().strftime("%Y-%m-%d")
                                t_str = now_text()
                                if rec:
                                    self.db.execute(
                                        "UPDATE attendance SET status='异常-已拦截', updated_at=?, note=? WHERE id=?",
                                        (t_str, note, rec["id"])
                                    )
                                else:
                                    self.db.execute(
                                        """INSERT INTO attendance(student_id, course_id, record_date, status, confidence, created_at, updated_at, note)
                                           VALUES (?, ?, ?, '异常-已拦截', ?, ?, ?, ?)""",
                                        (sid, course["id"], date_str, result.confidence, t_str, t_str, note)
                                    )
                                self.db.send_notification(
                                    self.user['student_id'],
                                    "涉嫌雇佣外部代课严重警告",
                                    f"【严重作弊通知】系统连续检测到外部陌生人脸在为您签到，涉嫌违规寻找外部代课人员。您的今日签到权限已被强制锁定，且已报警给任课老师！请立即前往办公室向老师解释！",
                                    "anomaly"
                                )
                                self.db.send_notification(
                                    "teacher",
                                    "雇佣代课作弊报警提示",
                                    f"【作弊报警】学生 {logged_name} ({self.user['student_id']}) 的账号签到时检测到未知外部陌生人脸（涉嫌雇佣代课）。系统已锁定号主今日刷脸权限，并抓拍记录照片（可在陌生人/异常记录中双击查看）。",
                                    "anomaly"
                                )
                                if cap.isOpened():
                                    cap.release()
                                messagebox.showerror(
                                    "严重警告 - 账号已锁定",
                                    f"检测到严重的代签到行为（外部代课）！\n\n"
                                    f"当前登录账号：{logged_name} ({self.user['student_id']})\n"
                                    f"实际刷脸：未知陌生人脸\n\n"
                                    f"由于连续检测到外部人脸代签，扫脸窗口已被强制锁定关闭！\n"
                                    f"请号主立即前往办公室向任课教师说明情况，否则本次考勤将记为缺勤并通报！"
                                )
                                self.show_student()
                                return
                    else:
                        # 检测到人脸但无法匹配
                        cv2.rectangle(draw, (x, y), (x + w, y + h), (128, 128, 128), 2)
                else:
                    # 未检测到人脸：重置所有计时器
                    mismatch_start_time[0] = None
                    mismatch_stage[0] = 0
                    stranger_start_time[0] = None
                    stranger_stage[0] = 0
                    draw = frame

                rgb = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img.thumbnail((390, 290), Image.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                video.configure(image=photo)
                video.image = photo
            video.after(80, loop)

        loop()


    def get_today_class_times(self, course):
        today_str = now_dt().strftime("%Y-%m-%d")
        resched = self.db.one(
            "SELECT start_time, end_time FROM course_reschedules WHERE course_id=? AND rescheduled_date=?",
            (course["id"], today_str)
        )
        if resched:
            return resched["start_time"], resched["end_time"]
        return course["start_time"], course["end_time"]

    def classify_sign_in(self, course) -> str:
        return "已签到"

    def classify_sign_out(self, course, sign_in_time: str | None, prev_status: str = "") -> str:
        if not sign_in_time:
            return "签退无效-未签到"
        return "已签退"

    def mark_attendance(self, sid: str, action: str, confidence: float):
        if not self.active_session(action):
            return "当前签到/签退窗口已关闭", False
        if self.user["role"] == "student" and sid != self.user["student_id"]:
            return "当前账号与识别人脸不一致，已拦截", False
        stu = self.db.one("SELECT * FROM students WHERE id=?", (sid,))
        if not stu:
            return f"识别到 {sid}，但学生库未导入", False
        course = self.active_course()

        # 校验学生是否选修了该课程 (支持行政班和手动选课)
        if not self.db.is_student_enrolled(sid, course["id"]):
            return f"{stu['name']} 未选修当前课程", False

        date = now_dt().strftime("%Y-%m-%d")
        rec = self.today_record(sid)
        t = now_text()

        act_name = "签到" if action == "sign_in" else "签退"
        if rec and rec["status"] == "请假":
            return f"{stu['name']} 今日已请假，无需{act_name}", False

        if action == "sign_in":
            if rec and rec["sign_out_time"]:
                return f"{stu['name']} 今日已签退，无法再次进行签到", False
            if rec and rec["sign_in_time"]:
                return f"{stu['name']} 今日已签到：{rec['sign_in_time']}", False
            status = self.classify_sign_in(course)
            if rec:
                self.db.execute("UPDATE attendance SET sign_in_time=?, status=?, confidence=?, updated_at=? WHERE id=?",
                                (t, status, confidence, t, rec["id"]))
            else:
                self.db.execute(
                    """INSERT INTO attendance(student_id,course_id,record_date,sign_in_time,status,confidence,created_at,updated_at)
                    VALUES (?,?,?,?,?,?,?,?)""",
                    (sid, course["id"], date, t, status, confidence, t, t),
                )
            self.db.execute("UPDATE students SET face_registered=1 WHERE id=?", (sid,))
            self.db.log(self.user["username"], "sign_in", sid)
            return f"{stu['name']} 签到成功：{status}", True
        if not rec or not rec["sign_in_time"]:
            status = "签退无效-未签到"
            if not rec:
                self.db.execute(
                    """INSERT OR IGNORE INTO attendance(student_id,course_id,record_date,status,confidence,created_at,updated_at,note)
                    VALUES (?,?,?,?,?,?,?,?)""",
                    (sid, course["id"], date, status, confidence, t, t, "未签到直接签退"),
                )
            return f"{stu['name']} 签退无效：未签到", False
        if rec["sign_out_time"]:
            return f"{stu['name']} 今日已签退：{rec['sign_out_time']}", False
        status = self.classify_sign_out(course, rec["sign_in_time"], rec["status"])
        self.db.execute("UPDATE attendance SET sign_out_time=?, status=?, confidence=?, updated_at=? WHERE id=?",
                        (t, status, confidence, t, rec["id"]))
        self.db.log(self.user["username"], "sign_out", sid)
        return f"{stu['name']} 签退成功：{status}", True

    def save_unknown(self, frame, action, confidence: float) -> Path:
        import time
        ts = f"{now_dt().strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}"
        filename = f"unknown_{ts}.jpg"
        path = SNAPSHOT_DIR / filename
        cv2.imwrite(str(path), frame)
        self.db.execute(
            "INSERT INTO unknown_events(event_time,action,confidence,snapshot_path,note) VALUES (?,?,?,?,?)",
            (now_text(), action, confidence, str(path), "陌生人脸拦截"),
        )
        return path

    def save_anomaly(self, frame, action, confidence: float, note: str) -> Path:
        import time
        ts = f"{now_dt().strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}"
        filename = f"anomaly_{ts}.jpg"
        path = SNAPSHOT_DIR / filename
        cv2.imwrite(str(path), frame)
        self.db.execute(
            "INSERT INTO unknown_events(event_time,action,confidence,snapshot_path,note) VALUES (?,?,?,?,?)",
            (now_text(), action, confidence, str(path), note),
        )
        return path

    def show_manage(self):
        p = self.scroll_screen()
        self.nav_header(p, "学生与课程管理", self.show_teacher)
        c = self.card(p)
        self.label(c, "花名册导入", 13, TEXT, "bold").pack(anchor="w")
        self.button(c, "从 Excel 导入学生名单", self.import_roster, width=320)
        self.label(c, f"当前学生数：{self.db.one('SELECT COUNT(*) c FROM students')['c']}", 11, MUTED).pack(anchor="w", pady=4)
        course = self.active_course()
        cc = self.card(p)
        self.label(cc, "新增/编辑当前课程", 13, TEXT, "bold").pack(anchor="w")
        fields = {}
        for key, label in [("name", "课程名"), ("room", "教室"), ("start_time", "上课时间 HH:MM"), ("end_time", "下课时间 HH:MM")]:
            self.label(cc, label, 10, MUTED).pack(anchor="w")
            e = self.entry(cc)
            e.insert(0, course[key] if course else "")
            fields[key] = e

        self.label(cc, "班级 (合班用逗号隔开，如：2024211210, 2024211212)", 10, MUTED).pack(anchor="w")
        class_options = [r["class_name"] for r in self.db.all("SELECT DISTINCT class_name FROM students WHERE class_name IS NOT NULL AND class_name != '' ORDER BY class_name")]
        class_cb = ttk.Combobox(cc, values=class_options)
        if course:
            class_cb.insert(0, course["class_name"])
        class_cb.pack(fill="x", ipady=6, pady=6)
        fields["class_name"] = class_cb

        self.label(cc, "上课星期").pack(anchor="w")
        weekday_val = int(course["weekday"]) if course else 0
        weekday_var = tk.StringVar(value=WEEKDAYS[weekday_val])
        ttk.Combobox(cc, textvariable=weekday_var, values=WEEKDAYS, state="readonly").pack(fill="x", ipady=6, pady=6)

        def save_course(new_course=False):
            vals = {k: e.get().strip() for k, e in fields.items()}
            if not vals.get("name") or not vals.get("class_name") or not vals.get("room"):
                messagebox.showerror("验证失败", "课程名称、班级与上课教室均不能为空！")
                return
            try:
                datetime.strptime(vals["start_time"], "%H:%M")
                datetime.strptime(vals["end_time"], "%H:%M")
            except ValueError:
                messagebox.showerror("格式错误", "时间请使用 HH:MM 格式")
                return
            if vals["start_time"] >= vals["end_time"]:
                messagebox.showerror("时间错误", "上课时间必须早于下课时间")
                return
            weekday = WEEKDAYS.index(weekday_var.get())

            # 冲突检测：检查同星期、同教室 或 班级有重合冲突的课程时间段重叠
            conflict_sql = "SELECT * FROM courses WHERE weekday = ? AND start_time < ? AND end_time > ?"
            conflict_params = [weekday, vals["end_time"], vals["start_time"]]
            if not new_course and course:
                conflict_sql += " AND id != ?"
                conflict_params.append(course["id"])
            
            overlapping_courses = self.db.all(conflict_sql, tuple(conflict_params))
            new_classes = set(c.strip() for c in vals["class_name"].replace("，", ",").split(",") if c.strip())
            
            for exist_course in overlapping_courses:
                # 1. 检查教室冲突
                if exist_course["room"] == vals["room"]:
                    conflict_desc = f"该时间段与已有课程教室冲突：\n课程: {exist_course['name']}\n教室: {exist_course['room']}\n时间: {WEEKDAYS[weekday]} {exist_course['start_time']}-{exist_course['end_time']}"
                    messagebox.showerror("时间冲突", conflict_desc)
                    return
                # 2. 检查班级冲突（支持合班班级集合重叠判断）
                exist_classes = set(c.strip() for c in exist_course["class_name"].replace("，", ",").split(",") if c.strip())
                shared_classes = new_classes.intersection(exist_classes)
                if shared_classes:
                    conflict_desc = f"该时间段与已有课程班级冲突：\n班级 {', '.join(shared_classes)} 已在此时间段安排了其他课程：\n课程: {exist_course['name']}\n时间: {WEEKDAYS[weekday]} {exist_course['start_time']}-{exist_course['end_time']}"
                    messagebox.showerror("时间冲突", conflict_desc)
                    return

            if new_course:
                self.db.execute("UPDATE courses SET is_active=0")
                self.db.execute(
                    """INSERT INTO courses(name,class_name,room,weekday,start_time,end_time,late_minutes,early_leave_minutes,is_active)
                    VALUES (?,?,?,?,?,?,10,10,1)""",
                    (vals["name"], vals["class_name"], vals["room"], weekday, vals["start_time"], vals["end_time"]),
                )
            else:
                self.db.execute(
                    "UPDATE courses SET name=?,class_name=?,room=?,weekday=?,start_time=?,end_time=? WHERE id=?",
                    (vals["name"], vals["class_name"], vals["room"], weekday, vals["start_time"], vals["end_time"], course["id"]),
                )
            self.db.log(self.user["username"], "update_course", vals["name"])
            messagebox.showinfo("成功", "课程信息已保存")
            self.show_manage()

        self.button(cc, "保存当前课程", lambda: save_course(False), width=320)
        self.button(cc, "新增为当前课程", lambda: save_course(True), GREEN, width=320)

        list_card = self.card(p, padx=6, pady=6)
        self.label(list_card, "课程列表", 13, TEXT, "bold").pack(anchor="w")
        
        table_frame = tk.Frame(list_card, bg=CARD)
        table_frame.pack(fill="both", expand=True, pady=6)
        
        courses = self.db.all("SELECT * FROM courses ORDER BY is_active DESC, id DESC")
        tree = ttk.Treeview(table_frame, columns=("id", "name", "class", "weekday", "time", "active"), show="headings", height=6)
        for col, text, width in [("id", "ID", 42), ("name", "课程", 100), ("class", "班级", 86), ("weekday", "星期", 54), ("time", "时间", 110), ("active", "当前", 48)]:
            tree.heading(col, text=text)
            tree.column(col, width=width, minwidth=width, anchor="center", stretch=True)
        for r in courses:
            tree.insert("", "end", iid=str(r["id"]), values=(r["id"], r["name"], r["class_name"], WEEKDAYS[int(r["weekday"])], f"{r['start_time']}-{r['end_time']}", "是" if r["is_active"] else "否"))
            
        ybar = ttk.Scrollbar(table_frame, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(table_frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        
        row = tk.Frame(list_card, bg=CARD)
        row.pack(fill="x")
        self.small_button(row, "设为当前", lambda: self.set_active_course(tree), GREEN).pack(side="left", padx=3)
        self.small_button(row, "管理选课", lambda: self.manage_enrollments(tree), BLUE).pack(side="left", padx=3)
        self.small_button(row, "删除课程", lambda: self.delete_course(tree), RED).pack(side="left", padx=3)
        tree.bind("<Double-1>", lambda event: self.set_active_course(tree))

    def set_active_course(self, tree):
        item = tree.focus()
        if not item:
            return
        self.db.execute("UPDATE courses SET is_active=0")
        self.db.execute("UPDATE courses SET is_active=1 WHERE id=?", (item,))
        self.db.log(self.user["username"], "set_active_course", item)
        self.show_manage()

    def manage_enrollments(self, tree):
        item = tree.focus()
        if not item:
            messagebox.showwarning("提示", "请先在课程列表中选择一门课程")
            return
        course_id = int(item)
        course = self.db.one("SELECT * FROM courses WHERE id=?", (course_id,))
        if not course:
            return

        win = tk.Toplevel(self)
        win.title(f"管理选课：{course['name']}")
        win.geometry("500x480")
        win.configure(bg=BG)
        win.transient(self)
        win.grab_set()

        self.label(win, f"【{course['name']}】的个别选课学生", 14, TEXT, "bold").pack(anchor="w", padx=18, pady=(15, 5))
        self.label(win, f"上课班级: {course['class_name']} (这些班级的同学无需手动添加)", 10, MUTED).pack(anchor="w", padx=18)

        add_frame = tk.Frame(win, bg=CARD, highlightthickness=1, highlightbackground=BORDER, padx=14, pady=10)
        add_frame.pack(fill="x", padx=18, pady=10)

        self.label(add_frame, "手动添加学生学号", 11, TEXT, "bold").pack(anchor="w")
        
        row_in = tk.Frame(add_frame, bg=CARD)
        row_in.pack(fill="x", pady=5)
        
        row_in_border = tk.Frame(row_in, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E5EA")
        row_in_border.pack(side="left", fill="x", expand=True, padx=(0, 10))
        sid_entry = tk.Entry(row_in_border, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        sid_entry.pack(fill="x", padx=10, pady=6)
        
        def on_focus_in_sid(event):
            row_in_border.config(highlightbackground=BLUE, highlightcolor=BLUE)
        def on_focus_out_sid(event):
            row_in_border.config(highlightbackground="#E5E5EA", highlightcolor="#E5E5EA")
        sid_entry.bind("<FocusIn>", on_focus_in_sid)
        sid_entry.bind("<FocusOut>", on_focus_out_sid)

        def add_student():
            sid = sid_entry.get().strip()
            if not sid:
                messagebox.showerror("错误", "学号不能为空")
                return
            stu = self.db.one("SELECT * FROM students WHERE id=?", (sid,))
            if not stu:
                messagebox.showerror("错误", f"找不到学号为 {sid} 的学生，请先导入学生名单")
                return
            
            allowed_classes = [c.strip() for c in course["class_name"].replace("，", ",").split(",") if c.strip()]
            if stu["class_name"] in allowed_classes:
                messagebox.showinfo("提示", f"学生 {stu['name']} 属于行政班级【{stu['class_name']}】，已天然拥有该课资格，无需手动添加")
                return

            exist = self.db.one("SELECT 1 FROM course_enrollments WHERE course_id=? AND student_id=?", (course_id, sid))
            if exist:
                messagebox.showwarning("提示", "该学生已在选课名单中，请勿重复添加")
                return

            t = now_text()
            self.db.execute("INSERT INTO course_enrollments(course_id, student_id, created_at) VALUES (?, ?, ?)", (course_id, sid, t))
            self.db.log(self.user["username"], "add_course_enrollment", f"Added {sid} to course {course_id}")
            
            sid_entry.delete(0, tk.END)
            refresh_list()
            messagebox.showinfo("成功", f"已成功添加学生 {stu['name']} ({sid}) 到该课程")

        self.small_button(row_in, "添加", add_student, GREEN).pack(side="right")

        list_frame = tk.Frame(win, bg=CARD, highlightthickness=1, highlightbackground=BORDER, padx=10, pady=10)
        list_frame.pack(fill="both", expand=True, padx=18, pady=(0, 15))

        self.label(list_frame, "已手动添加的跨班学生列表", 11, TEXT, "bold").pack(anchor="w", pady=(0, 5))

        table_frame = tk.Frame(list_frame, bg=CARD)
        table_frame.pack(fill="both", expand=True)

        tree_cols = ("sid", "name", "class_name", "time")
        list_tree = ttk.Treeview(table_frame, columns=tree_cols, show="headings", height=8)
        
        for col, text, width in [("sid", "学号", 100), ("name", "姓名", 80), ("class_name", "行政班级", 100), ("time", "添加时间", 140)]:
            list_tree.heading(col, text=text)
            list_tree.column(col, width=width, minwidth=width, anchor="center", stretch=True)
        
        y_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=list_tree.yview)
        x_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=list_tree.xview)
        list_tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        list_tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")

        def refresh_list():
            for item in list_tree.get_children():
                list_tree.delete(item)
            rows = self.db.all(
                """SELECT ce.student_id, s.name, s.class_name, ce.created_at 
                   FROM course_enrollments ce 
                   JOIN students s ON ce.student_id = s.id 
                   WHERE ce.course_id = ? 
                   ORDER BY ce.created_at DESC""",
                (course_id,)
            )
            for r in rows:
                list_tree.insert("", "end", iid=r["student_id"], values=(r["student_id"], r["name"], r["class_name"], r["created_at"]))

        def remove_student():
            selected = list_tree.focus()
            if not selected:
                messagebox.showwarning("提示", "请先选择列表中想要移除的学生")
                return
            if messagebox.askyesno("确认移除", f"确定移除学生 {selected} 的选课资格吗？"):
                self.db.execute("DELETE FROM course_enrollments WHERE course_id=? AND student_id=?", (course_id, selected))
                self.db.log(self.user["username"], "remove_course_enrollment", f"Removed {selected} from course {course_id}")
                refresh_list()
                messagebox.showinfo("成功", "已成功移除该学生的选课资格")

        btn_row = tk.Frame(win, bg=BG)
        btn_row.pack(fill="x", padx=18, pady=(0, 15))
        self.small_button(btn_row, "移除选定学生", remove_student, RED).pack(side="left")
        self.small_button(btn_row, "关闭", win.destroy, MUTED).pack(side="right")

        refresh_list()


    def show_reschedule_manage(self):
        p = self.scroll_screen()
        self.nav_header(p, "课程调课管理", self.show_teacher)
        
        c = self.card(p)
        self.label(c, "新增调课计划", 13, TEXT, "bold").pack(anchor="w")
        
        courses = self.db.all("SELECT * FROM courses ORDER BY is_active DESC, id DESC")
        course_map = {f"{r['id']} · {r['name']} · {r['class_name']}": r["id"] for r in courses}
        self.label(c, "选择课程").pack(anchor="w", pady=(8, 0))
        if course_map:
            course_var = tk.StringVar(value=next(iter(course_map.keys()), ""))
        else:
            course_var = tk.StringVar(value="无课程")
        course_cb = ttk.Combobox(c, textvariable=course_var, values=list(course_map.keys()), state="readonly")
        course_cb.pack(fill="x", ipady=6, pady=6)
        
        self.label(c, "原上课日期").pack(anchor="w", pady=(4, 0))
        orig_frame = tk.Frame(c, bg=CARD)
        orig_frame.pack(fill="x", pady=6)
        
        orig_border = tk.Frame(orig_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E5EA")
        orig_border.pack(side="left", fill="x", expand=True)
        orig_entry = tk.Entry(orig_border, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        orig_entry.pack(fill="x", padx=12, pady=8)
        orig_entry.insert(0, now_dt().strftime("%Y-%m-%d"))
        orig_entry.config(state="readonly")
        
        def open_orig_cal():
            if not course_var.get() or course_var.get() not in course_map:
                messagebox.showerror("提示", "请先选择课程")
                return
            cid = course_map[course_var.get()]
            def set_orig(date_str):
                orig_entry.config(state="normal")
                orig_entry.delete(0, tk.END)
                orig_entry.insert(0, date_str)
                orig_entry.config(state="readonly")
            CalendarDialog(self, self.db, cid, set_orig, mode="teacher_original", title="选择原上课日期")
            
        orig_btn = self.small_button(orig_frame, "📅 选择日期", open_orig_cal, BLUE, width=100, height=36)
        orig_btn.pack(side="right", padx=(8, 0))
        
        self.label(c, "调整后上课日期").pack(anchor="w", pady=(4, 0))
        resch_frame = tk.Frame(c, bg=CARD)
        resch_frame.pack(fill="x", pady=6)
        
        resch_border = tk.Frame(resch_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E5EA")
        resch_border.pack(side="left", fill="x", expand=True)
        resch_entry = tk.Entry(resch_border, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        resch_entry.pack(fill="x", padx=12, pady=8)
        resch_entry.insert(0, (now_dt() + timedelta(days=1)).strftime("%Y-%m-%d"))
        resch_entry.config(state="readonly")
        
        def open_resch_cal():
            if not course_var.get() or course_var.get() not in course_map:
                messagebox.showerror("提示", "请先选择课程")
                return
            cid = course_map[course_var.get()]
            def set_resch(date_str):
                resch_entry.config(state="normal")
                resch_entry.delete(0, tk.END)
                resch_entry.insert(0, date_str)
                resch_entry.config(state="readonly")
            CalendarDialog(self, self.db, cid, set_resch, mode="any", title="选择新上课日期")
            
        resch_btn = self.small_button(resch_frame, "📅 选择日期", open_resch_cal, BLUE, width=100, height=36)
        resch_btn.pack(side="right", padx=(8, 0))
        
        time_row = tk.Frame(c, bg=CARD)
        time_row.pack(fill="x", pady=6)
        
        left_t = tk.Frame(time_row, bg=CARD)
        left_t.pack(side="left", expand=True, fill="x", padx=(0, 6))
        self.label(left_t, "新开始时间 HH:MM", 10, MUTED).pack(anchor="w")
        start_entry = self.entry(left_t)
        start_entry.insert(0, "08:00")
        
        right_t = tk.Frame(time_row, bg=CARD)
        right_t.pack(side="right", expand=True, fill="x", padx=(6, 0))
        self.label(right_t, "新结束时间 HH:MM", 10, MUTED).pack(anchor="w")
        end_entry = self.entry(right_t)
        end_entry.insert(0, "10:00")
        
        def save_reschedule():
            if not course_var.get() or course_var.get() not in course_map:
                messagebox.showerror("错误", "请选择有效课程")
                return
            cid = course_map[course_var.get()]
            orig_d = orig_entry.get().strip()
            resch_d = resch_entry.get().strip()
            start_t = start_entry.get().strip()
            end_t = end_entry.get().strip()
            
            try:
                datetime.strptime(orig_d, "%Y-%m-%d")
                datetime.strptime(resch_d, "%Y-%m-%d")
            except ValueError:
                messagebox.showerror("格式错误", "日期格式不正确，应为 YYYY-MM-DD")
                return
                
            try:
                datetime.strptime(start_t, "%H:%M")
                datetime.strptime(end_t, "%H:%M")
            except ValueError:
                messagebox.showerror("格式错误", "时间格式不正确，应为 HH:MM")
                return
                
            if start_t >= end_t:
                messagebox.showerror("时间错误", "上课时间必须早于下课时间")
                return
                
            course_info = self.db.one("SELECT * FROM courses WHERE id=?", (cid,))
            if not course_info:
                return
                
            # 禁止调到过去的日期
            today_date = now_dt().strftime("%Y-%m-%d")
            if orig_d < today_date or resch_d < today_date:
                messagebox.showerror("时间冲突", "调课的日期（原日期或调整后新日期）不能是过去的日期")
                return
                
            orig_dt = datetime.strptime(orig_d, "%Y-%m-%d")
            if orig_dt.weekday() != int(course_info["weekday"]):
                messagebox.showerror(
                    "日期不匹配",
                    f"所选原日期 {orig_d} 是【{WEEKDAYS[orig_dt.weekday()]}】，而课程【{course_info['name']}】的排课星期是【{WEEKDAYS[int(course_info['weekday'])]}】。\n\n请假/调课原日期必须符合课程的排课星期！"
                )
                return
                
            exist = self.db.one(
                "SELECT 1 FROM course_reschedules WHERE course_id=? AND original_date=?",
                (cid, orig_d)
            )
            if exist:
                messagebox.showerror("冲突", f"课程在该日期 {orig_d} 已经有调课计划了")
                return
                
            # 冲突检测：检查调整后的新日期及时间段，是否在教室或班级上与其他课程冲突
            resch_weekday = datetime.strptime(resch_d, "%Y-%m-%d").weekday()
            room = course_info["room"]
            new_classes = set(c.strip() for c in course_info["class_name"].replace("，", ",").split(",") if c.strip())
            
            # 1. 检测是否与其它课程的常规排期冲突（除非对方在该日期已经调课调走）
            regular_courses = self.db.all(
                "SELECT * FROM courses WHERE weekday=? AND start_time < ? AND end_time > ? AND id != ?",
                (resch_weekday, end_t, start_t, cid)
            )
            for reg_c in regular_courses:
                is_away = self.db.one(
                    "SELECT 1 FROM course_reschedules WHERE course_id=? AND original_date=?",
                    (reg_c["id"], resch_d)
                )
                if not is_away:
                    if reg_c["room"] == room:
                        messagebox.showerror(
                            "时间冲突",
                            f"调课的目标时间段与已有课程的教室常规排课冲突：\n课程: {reg_c['name']}\n教室: {reg_c['room']}\n时间: {WEEKDAYS[resch_weekday]} {reg_c['start_time']}-{reg_c['end_time']}"
                        )
                        return
                    exist_classes = set(c.strip() for c in reg_c["class_name"].replace("，", ",").split(",") if c.strip())
                    shared = new_classes.intersection(exist_classes)
                    if shared:
                        messagebox.showerror(
                            "时间冲突",
                            f"调课的目标时间段与已有课程的班级常规排期冲突：\n班级 {', '.join(shared)} 此时已安排了其他常规常规课程：\n课程: {reg_c['name']}\n时间: {WEEKDAYS[resch_weekday]} {reg_c['start_time']}-{reg_c['end_time']}"
                        )
                        return
                        
            # 2. 检测是否与其它已被调入该日期的课程冲突
            other_reschedules = self.db.all(
                """SELECT r.*, c.name, c.room, c.class_name FROM course_reschedules r
                   JOIN courses c ON c.id = r.course_id
                   WHERE r.rescheduled_date = ? AND r.start_time < ? AND r.end_time > ? AND r.course_id != ?""",
                (resch_d, end_t, start_t, cid)
            )
            for other_r in other_reschedules:
                if other_r["room"] == room:
                    messagebox.showerror(
                        "时间冲突",
                        f"调课的目标时间段与其它已调入该日期的课程教室冲突：\n课程: {other_r['name']}\n教室: {other_r['room']}\n时间: {other_r['rescheduled_date']} {other_r['start_time']}-{other_r['end_time']}"
                    )
                    return
                exist_classes = set(c.strip() for c in other_r["class_name"].replace("，", ",").split(",") if c.strip())
                shared = new_classes.intersection(exist_classes)
                if shared:
                    messagebox.showerror(
                        "时间冲突",
                        f"调课的目标时间段与其它已调入该日期的课程班级冲突：\n班级 {', '.join(shared)} 此时已被调入其他课程：\n课程: {other_r['name']}\n时间: {other_r['rescheduled_date']} {other_r['start_time']}-{other_r['end_time']}"
                    )
                    return
                
            t = now_text()
            self.db.execute(
                "INSERT INTO course_reschedules(course_id, original_date, rescheduled_date, start_time, end_time, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (cid, orig_d, resch_d, start_t, end_t, t)
            )
            self.db.log(self.user["username"], "add_reschedule", f"Course {cid}: {orig_d} -> {resch_d}")
            
            students = self.db.get_course_students(cid)
            for stu in students:
                self.db.send_notification(
                    stu["id"],
                    "课程调课通知",
                    f"【调课通知】您选修的课程【{course_info['name']}】原定于 {orig_d} 的课，现已调整至 {resch_d} {start_t}-{end_t} 进行。请准时到课签到出勤！",
                    "system"
                )
                
            messagebox.showinfo("成功", f"调课发布成功，已自动通知选课的 {len(students)} 名同学。")
            self.show_reschedule_manage()
            
        self.button(c, "发布调课通知", save_reschedule, GREEN, width=320)
        
        list_card = self.card(p, padx=6, pady=6)
        self.label(list_card, "已有调课记录", 13, TEXT, "bold").pack(anchor="w")
        
        table_frame = tk.Frame(list_card, bg=CARD)
        table_frame.pack(fill="both", expand=True, pady=6)
        
        resch_list = self.db.all(
            """SELECT r.*, c.name course_name, c.class_name 
               FROM course_reschedules r 
               JOIN courses c ON c.id=r.course_id 
               ORDER BY r.created_at DESC"""
        )
        
        tree = ttk.Treeview(
            table_frame, 
            columns=("id", "course", "orig", "new", "time"), 
            show="headings", 
            height=6
        )
        for col, text, width in [
            ("id", "ID", 36), 
            ("course", "课程", 100), 
            ("orig", "原日期", 100), 
            ("new", "新日期", 100), 
            ("time", "新时间", 80)
        ]:
            tree.heading(col, text=text)
            tree.column(col, width=width, minwidth=width, anchor="center", stretch=True)
            
        for r in resch_list:
            tree.insert(
                "", 
                "end", 
                iid=str(r["id"]), 
                values=(r["id"], r["course_name"], r["original_date"], r["rescheduled_date"], f"{r['start_time']}-{r['end_time']}")
            )
            
        ybar = ttk.Scrollbar(table_frame, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(table_frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        
        def delete_reschedule():
            item = tree.focus()
            if not item:
                messagebox.showwarning("提示", "请先在列表中选择一条调课记录")
                return
            r_info = self.db.one(
                """SELECT r.*, c.name course_name 
                   FROM course_reschedules r 
                   JOIN courses c ON c.id=r.course_id 
                   WHERE r.id=?""",
                (item,)
            )
            if not r_info:
                return
                
            if messagebox.askyesno("确认取消", f"确定取消课程【{r_info['course_name']}】的调课计划吗？\n(即：{r_info['original_date']} -> {r_info['rescheduled_date']})"):
                self.db.execute("DELETE FROM course_reschedules WHERE id=?", (item,))
                self.db.log(self.user["username"], "cancel_reschedule", f"Reschedule ID {item} canceled")
                
                students = self.db.get_course_students(r_info["course_id"])
                for stu in students:
                    self.db.send_notification(
                        stu["id"],
                        "调课取消通知",
                        f"【调课取消】您选修的课程【{r_info['course_name']}】原定于从 {r_info['original_date']} 调整至 {r_info['rescheduled_date']} 的调课计划现已取消，恢复原上课时间。请知悉！",
                        "system"
                    )
                messagebox.showinfo("成功", f"调课计划已取消，并已通知选课的 {len(students)} 名同学。")
                self.show_reschedule_manage()
                
        btn_row = tk.Frame(list_card, bg=CARD)
        btn_row.pack(fill="x", pady=6)
        self.small_button(btn_row, "取消选定调课", delete_reschedule, RED).pack(side="left")
        tree.bind("<Double-1>", lambda event: delete_reschedule())

    def delete_course(self, tree):
        item = tree.focus()
        if not item:
            return
        
        # 检查是否有关联的记录
        att_cnt = self.db.one("SELECT COUNT(*) c FROM attendance WHERE course_id=?", (item,))["c"]
        leave_cnt = self.db.one("SELECT COUNT(*) c FROM leave_requests WHERE course_id=?", (item,))["c"]
        session_cnt = self.db.one("SELECT COUNT(*) c FROM attendance_sessions WHERE course_id=?", (item,))["c"]
        
        has_relations = (att_cnt > 0 or leave_cnt > 0 or session_cnt > 0)
        
        if has_relations:
            if messagebox.askyesno(
                "确认强行删除", 
                f"该课程已有签到记录({att_cnt}条)、请假记录({leave_cnt}条)或签到窗口场次({session_cnt}条)。\n"
                "删除该课程将一并永久删除所有这些关联的考勤数据！\n\n确定要强行删除吗？"
            ):
                try:
                    self.db.execute("DELETE FROM attendance WHERE course_id=?", (item,))
                    self.db.execute("DELETE FROM leave_requests WHERE course_id=?", (item,))
                    self.db.execute("DELETE FROM attendance_sessions WHERE course_id=?", (item,))
                    self.db.execute("DELETE FROM courses WHERE id=?", (item,))
                    if not self.active_course():
                        self.db.execute("UPDATE courses SET is_active=1 WHERE id=(SELECT id FROM courses ORDER BY id DESC LIMIT 1)")
                    self.db.log(self.user["username"], "force_delete_course", item)
                    messagebox.showinfo("删除成功", "课程及其所有关联数据已成功删除")
                    self.show_manage()
                except Exception as exc:
                    messagebox.showerror("删除失败", f"强行删除课程失败: {exc}")
            return
            
        if messagebox.askyesno("确认删除", "确定删除该课程吗？"):
            try:
                self.db.execute("DELETE FROM courses WHERE id=?", (item,))
                if not self.active_course():
                    self.db.execute("UPDATE courses SET is_active=1 WHERE id=(SELECT id FROM courses ORDER BY id DESC LIMIT 1)")
                self.db.log(self.user["username"], "delete_course", item)
                messagebox.showinfo("删除成功", "课程已成功删除")
                self.show_manage()
            except Exception as exc:
                messagebox.showerror("删除失败", f"删除课程失败: {exc}")

    def import_roster(self):
        files = filedialog.askopenfilenames(title="选择花名册", filetypes=[("Excel", "*.xls *.xlsx")], initialdir=str(ROOT))
        if not files:
            return
        count = 0
        for file in files:
            df = self.read_roster(file)
            if not {"学号", "姓名", "班级"}.issubset(set(df.columns)):
                messagebox.showerror("导入错误", f"文件【{Path(file).name}】没有匹配到必需的列标题（学号、姓名、班级）！\n请检查文件是否为有效的课堂花名册。")
                continue
            for _, row in df.iterrows():
                sid = clean_excel_val(row.get("学号", ""))
                name = clean_excel_val(row.get("姓名", ""))
                class_name = clean_excel_val(row.get("班级", ""))
                if not sid or not name:
                    continue
                gender = clean_excel_val(row.get("性别", ""))
                phone = clean_excel_val(row.get("联系电话", ""))
                self.db.execute(
                    """INSERT OR REPLACE INTO students(id,name,class_name,gender,phone,face_registered,created_at)
                    VALUES (?,?,?,?,?,COALESCE((SELECT face_registered FROM students WHERE id=?),0),COALESCE((SELECT created_at FROM students WHERE id=?),?))""",
                    (sid, name, class_name, gender, phone, sid, sid, now_text()),
                )
                if not self.db.one("SELECT username FROM users WHERE username=?", (sid,)):
                    import random
                    default_rec = "".join(random.choices("0123456789", k=6))
                    self.db.execute(
                        "INSERT INTO users VALUES (?,?,?,?,?,?,?)",
                        (sid, sha256(sid[-6:]), "student", name, sid, default_rec, now_text()),
                    )
                    self.db.send_notification(
                        sid,
                        "账号安全提示",
                        f"您好，您的考勤系统账号已成功初始化。\n\n"
                        f"默认密码：学号后6位（即 {sid[-6:]}）\n"
                        f"默认找回码：{default_rec}\n\n"
                        f"建议您尽快前往【账户安全设置】修改默认密码与找回码，并记录好您的找回码，以便后续找回密码时使用。",
                        "system"
                    )
                count += 1
        self.db.log(self.user["username"], "import_roster", f"{count} students")
        messagebox.showinfo("导入完成", f"已导入/更新 {count} 条学生信息")
        self.show_manage()

    def read_roster(self, file):
        raw = pd.read_excel(file)
        if {"学号", "姓名", "班级"}.issubset(set(raw.columns)):
            return raw
        header_idx = None
        for idx, row in raw.iterrows():
            values = {str(v).strip() for v in row.tolist()}
            if {"学号", "姓名", "班级"}.issubset(values):
                header_idx = idx
                break
        if header_idx is None:
            return raw
        df = raw.iloc[header_idx + 1:].copy()
        df.columns = [str(v).strip() for v in raw.iloc[header_idx].tolist()]
        return df

    def show_leave_apply(self):
        p = self.scroll_screen()
        self.nav_header(p, "请假申请", self.show_student)
        c = self.card(p)
        # 查询学生有选修资格的课程 (支持行政班和手动选课)
        courses = self.db.all("SELECT * FROM courses ORDER BY is_active DESC, id DESC")
        filtered_courses = []
        for r in courses:
            if self.db.is_student_enrolled(self.user["student_id"], r["id"]):
                filtered_courses.append(r)
                
        course_map = {f"{r['id']} · {r['name']} · {r['class_name']}": r["id"] for r in filtered_courses}
        self.label(c, "课程").pack(anchor="w")
        if course_map:
            course_var = tk.StringVar(value=next(iter(course_map.keys()), ""))
        else:
            course_var = tk.StringVar(value="无可请假课程")
        ttk.Combobox(c, textvariable=course_var, values=list(course_map.keys()), state="readonly").pack(fill="x", ipady=6, pady=6)
        self.label(c, "请假日期").pack(anchor="w")
        date_frame = tk.Frame(c, bg=CARD)
        date_frame.pack(fill="x", pady=6)
        
        border_frame = tk.Frame(date_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E5EA")
        border_frame.pack(side="left", fill="x", expand=True)
        
        date_entry = tk.Entry(border_frame, relief="flat", bg="#FFFFFF", fg=TEXT,
                              font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        date_entry.pack(fill="x", padx=12, pady=8)
        date_entry.insert(0, now_dt().strftime("%Y-%m-%d"))
        date_entry.config(state="readonly")
        
        def on_focus_in_date(event):
            border_frame.config(highlightbackground=BLUE, highlightcolor=BLUE)
        def on_focus_out_date(event):
            border_frame.config(highlightbackground="#E5E5EA", highlightcolor="#E5E5EA")
        date_entry.bind("<FocusIn>", on_focus_in_date)
        date_entry.bind("<FocusOut>", on_focus_out_date)
        
        def open_cal():
            if not course_var.get() or course_var.get() not in course_map:
                messagebox.showerror("提示", "请先选择需要请假的课程")
                return
            cid = course_map[course_var.get()]
            
            def set_date(date_str):
                date_entry.config(state="normal")
                date_entry.delete(0, tk.END)
                date_entry.insert(0, date_str)
                date_entry.config(state="readonly")
                
            CalendarDialog(self, self.db, cid, set_date, mode="student_leave", title="选择上课日期")
            
        cal_btn = self.small_button(date_frame, "📅 选择日期", open_cal, BLUE, width=100, height=36)
        cal_btn.pack(side="right", padx=(8, 0))

        self.label(c, "请假理由").pack(anchor="w")
        reason_border = tk.Frame(c, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E5EA")
        reason_border.pack(fill="x", pady=6)
        reason = tk.Text(reason_border, height=5, bg="#FFFFFF", relief="flat", font=("Segoe UI", 11), fg=TEXT, insertbackground=TEXT, bd=0)
        reason.pack(fill="x", padx=12, pady=8)
        
        def on_focus_in_text(event):
            reason_border.config(highlightbackground=BLUE, highlightcolor=BLUE)
        def on_focus_out_text(event):
            reason_border.config(highlightbackground="#E5E5EA", highlightcolor="#E5E5EA")
        reason.bind("<FocusIn>", on_focus_in_text)
        reason.bind("<FocusOut>", on_focus_out_text)
        proof = {"path": ""}
        proof_label = self.label(c, "证明文件：未选择 (非必填)", 10, MUTED)
        proof_label.pack(anchor="w")

        def choose_proof():
            path = filedialog.askopenfilename(
                title="选择请假证明",
                filetypes=[("图片或文档", "*.png *.jpg *.jpeg *.gif *.bmp *.pdf *.doc *.docx *.xls *.xlsx *.txt *.ppt *.pptx")]
            )
            if path:
                proof["path"] = path
                proof_label.config(text=f"证明文件：{Path(path).name} (已选择)")

        def submit():
            if not course_var.get() or course_var.get() not in course_map:
                messagebox.showerror("缺少课程", "请选择课程")
                return
            
            selected_course_id = course_map[course_var.get()]
            selected_date = date_entry.get().strip()
            
            try:
                selected_dt = datetime.strptime(selected_date, "%Y-%m-%d")
            except ValueError:
                messagebox.showerror("日期错误", "日期请使用 YYYY-MM-DD 格式")
                return

            # 0. 业务校验：请假日期必须是有效的上课日期（排课星期且未被调走，或被调入的日期）
            course_row = self.db.one("SELECT * FROM courses WHERE id=?", (selected_course_id,))
            if course_row:
                course_weekday = int(course_row["weekday"])
                selected_weekday = selected_dt.weekday()
                
                reschedules = self.db.all("SELECT * FROM course_reschedules WHERE course_id=?", (selected_course_id,))
                rescheduled_away = {r["original_date"] for r in reschedules}
                rescheduled_to = {r["rescheduled_date"] for r in reschedules}
                
                is_valid_date = False
                if selected_weekday == course_weekday and selected_date not in rescheduled_away:
                    is_valid_date = True
                elif selected_date in rescheduled_to:
                    is_valid_date = True
                    
                if not is_valid_date:
                    messagebox.showerror(
                        "日期不匹配",
                        f"课程【{course_row['name']}】在该日期【{selected_date}】没有安排上课。\n\n请假日期必须与该课程的上课时间相匹配！"
                    )
                    return

            # 1. 业务校验：学生在该日期已签到，不能提交请假申请
            att_rec = self.db.one(
                "SELECT * FROM attendance WHERE student_id=? AND course_id=? AND record_date=? AND sign_in_time IS NOT NULL",
                (self.user["student_id"], selected_course_id, selected_date)
            )
            if att_rec:
                messagebox.showerror("提交失败", f"您在该日期（{selected_date}）已存在签到记录，不能重复请假")
                return

            # 2. 业务校验：学生已提交过该课程该日期的请假申请（待审批或已批准），不能重复提交
            exist_leave = self.db.one(
                "SELECT * FROM leave_requests WHERE student_id=? AND course_id=? AND leave_date=? AND status IN ('待审批', '已批准')",
                (self.user["student_id"], selected_course_id, selected_date)
            )
            if exist_leave:
                messagebox.showerror("提交失败", f"您已提交过该日期（{selected_date}）的请假申请（当前状态：{exist_leave['status']}），请勿重复提交")
                return

            text = reason.get("1.0", "end").strip()
            if len(text) < 2:
                messagebox.showerror("缺少理由", "请填写请假理由")
                return
            t = now_text()
            saved_proof_path = ""
            if proof["path"]:
                try:
                    src_path = Path(proof["path"])
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    new_filename = f"{self.user['student_id']}_{timestamp}_{src_path.name}"
                    dest_path = PROOFS_DIR / new_filename
                    shutil.copy2(src_path, dest_path)
                    saved_proof_path = str(dest_path.resolve())
                except Exception as exc:
                    messagebox.showerror("文件错误", f"保存证明文件失败: {exc}")
                    return
            self.db.execute(
                """INSERT INTO leave_requests(student_id,course_id,leave_date,reason,proof_path,status,created_at,updated_at)
                VALUES (?,?,?,?,?,'待审批',?,?)""",
                (self.user["student_id"], selected_course_id, selected_date, text, saved_proof_path, t, t),
            )
            self.db.log(self.user["username"], "submit_leave", selected_date)
            
            # 发送请假申请通知给教师
            course_name = ""
            course_row = self.db.one("SELECT name FROM courses WHERE id=?", (selected_course_id,))
            if course_row:
                course_name = course_row["name"]
            self.db.send_notification(
                "teacher",
                "收到新的请假申请",
                f"学生 {self.user['display_name']} ({self.user['student_id']}) 提交了课程【{course_name}】在 {selected_date} 的请假申请。\n请假理由：{text}",
                "leave"
            )
            
            messagebox.showinfo("已提交", "请假申请已提交，等待教师审批")
            self.show_student()

        self.button(c, "选择证明文件", choose_proof, GRAY, width=320)
        self.button(c, "提交申请", submit, GREEN, width=320)
        self.leave_table(p, self.db.all(
            """SELECT l.*, c.name course_name FROM leave_requests l JOIN courses c ON c.id=l.course_id
            WHERE l.student_id=? ORDER BY l.created_at DESC""",
            (self.user["student_id"],),
        ))

    def show_leave_reviews(self):
        p = self.scroll_screen()
        self.nav_header(p, "请假审批", self.show_teacher)
        rows = self.db.all(
            """SELECT l.*, s.name student_name, c.name course_name FROM leave_requests l
            JOIN students s ON s.id=l.student_id JOIN courses c ON c.id=l.course_id
            ORDER BY CASE l.status WHEN '待审批' THEN 0 ELSE 1 END, l.created_at DESC"""
        )
        tree = self.leave_table(p, rows, teacher=True)
        bar = self.card(p)
        self.button(bar, "查看证明文件", lambda: self.view_proof(tree), GRAY, width=320)
        self.button(bar, "批准所选申请", lambda: self.review_leave(tree, "已批准"), GREEN, width=320)
        self.button(bar, "拒绝所选申请", lambda: self.review_leave(tree, "已拒绝"), RED, width=320)

    def leave_table(self, parent, rows, teacher=False):
        wrap = self.card(parent, padx=6, pady=6)
        cols = ("date", "student", "course", "status", "reason", "proof")
        tree = ttk.Treeview(wrap, columns=cols, show="headings", height=8)
        headers = [("date", "日期", 140), ("student", "学生", 72), ("course", "课程", 112), ("status", "状态", 72), ("reason", "理由", 150), ("proof", "证明", 120)]
        for col, text, width in headers:
            tree.heading(col, text=text)
            tree.column(col, width=width, minwidth=width, anchor="center", stretch=True)
        for r in rows:
            student = r["student_name"] if "student_name" in r.keys() else self.user["display_name"]
            tree.insert("", "end", iid=str(r["id"]), values=(r["leave_date"], student, r["course_name"], r["status"], r["reason"], Path(r["proof_path"]).name if r["proof_path"] else "-"))
        
        ybar = ttk.Scrollbar(wrap, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(wrap, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        
        # 双击记录时自动打开证明文件
        tree.bind("<Double-1>", lambda event: self.view_proof(tree))
        return tree

    def view_proof(self, tree):
        item = tree.focus()
        if not item:
            messagebox.showwarning("提示", "请先在列表中选择一条请假申请")
            return
        req = self.db.one("SELECT proof_path FROM leave_requests WHERE id=?", (item,))
        if not req or not req["proof_path"]:
            messagebox.showinfo("提示", "该申请没有提交证明文件")
            return
        path = Path(req["proof_path"])
        if not path.exists():
            messagebox.showerror("错误", f"找不到证明文件，文件可能已被移动或删除:\n{path}")
            return
        safe_exts = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.txt', '.ppt', '.pptx'}
        if path.suffix.lower() not in safe_exts:
            messagebox.showerror("安全拦截", f"系统拒绝打开不受信任的文件格式：{path.suffix}\n请联系学生提交图片、PDF 或 Word 格式的假条。")
            return
        try:
            os.startfile(str(path))
        except Exception as exc:
            messagebox.showerror("错误", f"无法打开证明文件: {exc}")

    def review_leave(self, tree, status):
        item = tree.focus()
        if not item:
            return
        req = self.db.one("SELECT * FROM leave_requests WHERE id=?", (item,))
        if not req:
            return
            
        t = now_text()
        if status == "已批准":
            att = self.db.one(
                "SELECT * FROM attendance WHERE student_id=? AND course_id=? AND record_date=? AND sign_in_time IS NOT NULL",
                (req["student_id"], req["course_id"], req["leave_date"])
            )
            if att:
                s_name = self.db.one("SELECT name FROM students WHERE id=?", (req["student_id"],))
                student_display = s_name["name"] if s_name else req["student_id"]
                confirm = messagebox.askyesno(
                    "确认覆盖", 
                    f"学生 {student_display} ({req['student_id']}) 在 {req['leave_date']} 已经有实际签到打卡时间（{self.hm(att['sign_in_time'])}）。\n\n是否仍然要将其强制修改为“请假”并清除签到记录？"
                )
                if not confirm:
                    return
                    
        self.db.execute("UPDATE leave_requests SET status=?, teacher_reply=?, updated_at=? WHERE id=?",
                        (status, f"教师{status}", t, item))
        if status == "已批准":
            self.db.execute(
                """INSERT OR REPLACE INTO attendance
                (student_id,course_id,record_date,sign_in_time,sign_out_time,status,confidence,source,note,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (req["student_id"], req["course_id"], req["leave_date"], None, None, "请假", None, "leave", req["reason"], t, t),
            )
        elif status == "已拒绝":
            self.db.execute(
                "DELETE FROM attendance WHERE student_id=? AND course_id=? AND record_date=? AND source='leave'",
                (req["student_id"], req["course_id"], req["leave_date"])
            )
        self.db.log(self.user["username"], "review_leave", f"{item} {status}")
        
        # 发送请假审批通知给学生
        course_name = ""
        course_row = self.db.one("SELECT name FROM courses WHERE id=?", (req["course_id"],))
        if course_row:
            course_name = course_row["name"]
        self.db.send_notification(
            req["student_id"],
            f"请假申请被{status}",
            f"您好，您于 {req['leave_date']} 课程【{course_name}】的请假申请已被教师审批，审核结果为：【{status}】。",
            "leave"
        )
        
        self.show_leave_reviews()

    def records_query(self, student_id: str | None = None, course_id: str | None = None, record_date: str | None = None, class_name: str | None = None,
                      student_ids: list[str] | None = None, course_ids: list[int] | None = None, start_date: str | None = None, end_date: str | None = None):
        # Normalize inputs
        s_ids = []
        if student_ids:
            s_ids = [str(x).strip() for x in student_ids if str(x).strip()]
        elif student_id:
            s_ids = [sid.strip() for sid in student_id.replace("，", ",").split(",") if sid.strip()]

        c_ids = []
        if course_ids:
            c_ids = [int(x) for x in course_ids]
        elif course_id:
            c_ids = [int(course_id)]

        s_date = start_date or ""
        e_date = end_date or ""
        if record_date:
            s_date = record_date
            e_date = record_date

        # Single Course Mode: Roster Mode (shows all enrolled students, with '旷课' for those missing records)
        if len(c_ids) == 1:
            cid = c_ids[0]
            
            # Find all relevant dates for this course.
            # If start_date/end_date (s_date/e_date) are specified, filter dates accordingly.
            date_where = ["course_id = ?"]
            date_params = [cid]
            if s_date:
                date_where.append("record_date >= ?")
                date_params.append(s_date)
            if e_date:
                date_where.append("record_date <= ?")
                date_params.append(e_date)
                
            session_where = ["course_id = ?"]
            session_params = [cid]
            if s_date:
                session_where.append("SUBSTR(start_at, 1, 10) >= ?")
                session_params.append(s_date)
            if e_date:
                session_where.append("SUBSTR(start_at, 1, 10) <= ?")
                session_params.append(e_date)
                
            sql_dates = f"""
                SELECT record_date as d FROM attendance WHERE {" AND ".join(date_where)}
                UNION
                SELECT SUBSTR(start_at, 1, 10) as d FROM attendance_sessions WHERE {" AND ".join(session_where)}
            """
            params = tuple(date_params) + tuple(session_params)
            
            rows_dates = self.db.all(sql_dates, params)
            dates = sorted(list({r["d"] for r in rows_dates}), reverse=True)
            
            # If no dates found, and it's today's class day or the course is active, we can include today's date
            # to let the teacher see today's empty roster list before any check-in occurs.
            if not dates:
                dates = [now_dt().strftime("%Y-%m-%d")]
                
            course_row = self.db.one("SELECT name FROM courses WHERE id=?", (cid,))
            course_name = course_row["name"] if course_row else ""
            
            # Get all enrolled students for the course
            all_students = self.db.get_course_students(cid)
            
            # Apply class_name filtering if provided
            if class_name:
                all_students = [s for s in all_students if s["class_name"] == class_name]
                
            # Apply student_id filtering if provided
            if s_ids:
                all_students = [s for s in all_students if s["id"] in s_ids]
                
            results = []
            for r_date in dates:
                for stu in all_students:
                    rec = self.db.one(
                        "SELECT * FROM attendance WHERE student_id=? AND course_id=? AND record_date=?",
                        (stu["id"], cid, r_date)
                    )
                    if rec:
                        row_dict = dict(rec)
                        row_dict["name"] = stu["name"]
                        row_dict["class_name"] = stu["class_name"]
                        row_dict["course_name"] = course_name
                        results.append(row_dict)
                    else:
                        results.append({
                            "id": f"mock_{stu['id']}_{cid}_{r_date}",
                            "student_id": stu["id"],
                            "course_id": cid,
                            "record_date": r_date,
                            "sign_in_time": None,
                            "sign_out_time": None,
                            "status": "旷课",
                            "confidence": None,
                            "source": "roster",
                            "note": "未到/旷课",
                            "name": stu["name"],
                            "class_name": stu["class_name"],
                            "course_name": course_name,
                            "created_at": "",
                            "updated_at": ""
                        })
            # Stable sort: first sort by class_name & student_id ascending, then by record_date descending
            results.sort(key=lambda x: (x["class_name"] or "", x["student_id"] or ""))
            results.sort(key=lambda x: x["record_date"], reverse=True)
            return results

        # General Query
        sql = """SELECT a.*, s.name, s.class_name, c.name course_name
                 FROM attendance a
                 JOIN students s ON s.id=a.student_id
                 JOIN courses c ON c.id=a.course_id"""
        params = []
        where = []
        
        if s_ids:
            placeholders = ",".join("?" for _ in s_ids)
            where.append(f"a.student_id IN ({placeholders})")
            params.extend(s_ids)
            
        if c_ids:
            placeholders = ",".join("?" for _ in c_ids)
            where.append(f"a.course_id IN ({placeholders})")
            params.extend(c_ids)
            
        if s_date:
            where.append("a.record_date >= ?")
            params.append(s_date)
            
        if e_date:
            where.append("a.record_date <= ?")
            params.append(e_date)
            
        if class_name:
            where.append("s.class_name = ?")
            params.append(class_name)
            
        if where:
            sql += " WHERE " + " AND ".join(where)
            
        sql += " ORDER BY a.record_date DESC, a.updated_at DESC"
        return self.db.all(sql, tuple(params))

    def show_records(self):
        p = self.scroll_screen()
        self.nav_header(p, "签到记录", self.show_teacher)

        if not hasattr(self, "filter_course_ids"): self.filter_course_ids = []
        if not hasattr(self, "filter_student_ids"): self.filter_student_ids = []
        if not hasattr(self, "filter_class_name"): self.filter_class_name = "全部班级"
        if not hasattr(self, "filter_start_date"): self.filter_start_date = ""
        if not hasattr(self, "filter_end_date"): self.filter_end_date = ""

        self.records_filter_card(p)

        btn_frame = tk.Frame(p, bg=BG)
        btn_frame.pack(fill="x", pady=8)

        self.button(btn_frame, "🔍 查看筛选结果", self.show_records, BLUE, width=500, height=44, pack=False).pack(anchor="center", pady=2)
        self.button(btn_frame, "📤 导出筛选明细与汇总 (Excel)", lambda: self.export_records(
            student_ids=self.filter_student_ids,
            course_ids=self.filter_course_ids,
            start_date=self.filter_start_date,
            end_date=self.filter_end_date,
            class_name=self.filter_class_name if self.filter_class_name != "全部班级" else None
        ), GREEN, width=500, height=44, pack=False).pack(anchor="center", pady=2)
        self.button(btn_frame, "📊 导出二维考勤矩阵 (Matrix)", self.export_matrix_attendance, ORANGE, width=500, height=44, pack=False).pack(anchor="center", pady=2)
        self.button(btn_frame, "📅 导出单日点名册 (Roster)", self.export_roster_attendance, BLUE_DARK, width=500, height=44, pack=False).pack(anchor="center", pady=2)

        rows = self.records_query(
            student_ids=self.filter_student_ids,
            course_ids=self.filter_course_ids,
            start_date=self.filter_start_date,
            end_date=self.filter_end_date,
            class_name=self.filter_class_name if self.filter_class_name != "全部班级" else None
        )
        self.records_table(p, rows, editable=True, refresh_callback=self.show_records)

    def show_records_filtered(self, course_id=None, student_id=None, record_date=None):
        if course_id: self.filter_course_ids = [int(course_id)]
        if student_id: self.filter_student_ids = [student_id]
        if record_date:
            self.filter_start_date = record_date
            self.filter_end_date = record_date
        self.show_records()

    def show_my_records(self):
        p = self.scroll_screen()
        self.nav_header(p, "我的识别记录", self.show_student)

        if not hasattr(self, "filter_course_ids"): self.filter_course_ids = []
        if not hasattr(self, "filter_start_date"): self.filter_start_date = ""
        if not hasattr(self, "filter_end_date"): self.filter_end_date = ""

        # 学生端专属筛选卡片
        c = self.card(p)
        self.label(c, "筛选条件 (自由组合)", 13, TEXT, "bold").pack(anchor="w", pady=(0, 8))

        row1 = tk.Frame(c, bg=CARD)
        row1.pack(fill="x", pady=4)

        col2 = tk.Frame(row1, bg=CARD)
        col2.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.label(col2, "开始日期", 10, MUTED).pack(anchor="w")
        start_date_frame = tk.Frame(col2, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
        start_date_frame.pack(fill="x", pady=4)
        start_date_entry = tk.Entry(start_date_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        start_date_entry.pack(side="left", fill="x", expand=True, padx=8, pady=6)
        if self.filter_start_date:
            start_date_entry.insert(0, self.filter_start_date)
        start_date_entry.config(state="readonly")
        
        def select_start_date():
            def cb(d):
                start_date_entry.config(state="normal")
                start_date_entry.delete(0, tk.END)
                start_date_entry.insert(0, d)
                start_date_entry.config(state="readonly")
                self.filter_start_date = d
            CalendarDialog(self, self.db, 0, cb, mode="any", title="选择开始日期")
        self.small_button(start_date_frame, "📅", select_start_date, BLUE, width=28, height=28).pack(side="right", padx=2)

        col3 = tk.Frame(row1, bg=CARD)
        col3.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.label(col3, "结束日期", 10, MUTED).pack(anchor="w")
        end_date_frame = tk.Frame(col3, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
        end_date_frame.pack(fill="x", pady=4)
        end_date_entry = tk.Entry(end_date_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        end_date_entry.pack(side="left", fill="x", expand=True, padx=8, pady=6)
        if self.filter_end_date:
            end_date_entry.insert(0, self.filter_end_date)
        end_date_entry.config(state="readonly")
        
        def select_end_date():
            def cb(d):
                end_date_entry.config(state="normal")
                end_date_entry.delete(0, tk.END)
                end_date_entry.insert(0, d)
                end_date_entry.config(state="readonly")
                self.filter_end_date = d
            CalendarDialog(self, self.db, 0, cb, mode="any", title="选择结束日期")
        self.small_button(end_date_frame, "📅", select_end_date, BLUE, width=28, height=28).pack(side="right", padx=2)

        row2 = tk.Frame(c, bg=CARD)
        row2.pack(fill="x", pady=(12, 4))

        course_col = tk.Frame(row2, bg=CARD)
        course_col.pack(side="left", fill="x", expand=True)
        self.label(course_col, "课程筛选", 10, MUTED).pack(anchor="w")
        
        course_lbl_var = tk.StringVar()
        def update_course_lbl():
            if not self.filter_course_ids:
                course_lbl_var.set("已选课程: 全部课程")
            else:
                names = []
                for cid in self.filter_course_ids:
                    row = self.db.one("SELECT name FROM courses WHERE id=?", (cid,))
                    if row:
                        names.append(row["name"])
                names_str = ", ".join(names)
                if len(names_str) > 25:
                    names_str = names_str[:22] + "..."
                course_lbl_var.set(f"已选: {names_str} ({len(self.filter_course_ids)}门)")
        update_course_lbl()
        
        def open_course_select():
            sid = self.user["student_id"]
            student_row = self.db.one("SELECT class_name FROM students WHERE id=?", (sid,))
            class_name = student_row["class_name"] if student_row else ""
            
            all_courses = self.db.all(
                """SELECT DISTINCT c.id, c.name FROM courses c
                   LEFT JOIN course_enrollments ce ON ce.course_id = c.id
                   WHERE instr(',' || replace(replace(c.class_name, '，', ','), ' ', '') || ',', ',' || ? || ',') > 0
                      OR ce.student_id = ?
                   ORDER BY c.id DESC""",
                (class_name, sid)
            )
            items = [{"id": r["id"], "name": r["name"]} for r in all_courses]
            def cb(sel):
                self.filter_course_ids = sel
                update_course_lbl()
            MultiSelectDialog(self, "选择课程", items, self.filter_course_ids, cb)

        btn_c_select = self.small_button(course_col, "🔍 选择课程...", open_course_select, BLUE, width=120, height=32)
        btn_c_select.pack(anchor="w", pady=4, side="left")
        self.label(course_col, course_lbl_var, 10, TEXT).pack(side="left", padx=8, pady=4)

        row3 = tk.Frame(c, bg=CARD)
        row3.pack(fill="x", pady=(12, 0))
        
        def clear_filters():
            self.filter_course_ids = []
            self.filter_start_date = ""
            self.filter_end_date = ""
            start_date_entry.config(state="normal")
            start_date_entry.delete(0, tk.END)
            start_date_entry.config(state="readonly")
            end_date_entry.config(state="normal")
            end_date_entry.delete(0, tk.END)
            end_date_entry.config(state="readonly")
            update_course_lbl()
            self.show_my_records()

        self.small_button(row3, "🗑 重置筛选条件", clear_filters, ORANGE, width=140, height=28).pack(side="left")

        btn_frame = tk.Frame(p, bg=BG)
        btn_frame.pack(fill="x", pady=8)
        self.button(btn_frame, "🔍 查看我的筛选结果", self.show_my_records, BLUE, width=500, height=44, pack=False).pack(anchor="center", pady=2)
        self.button(btn_frame, "📤 导出我的筛选记录 (Excel)", lambda: self.export_records(
            student_id=self.user["student_id"],
            course_ids=self.filter_course_ids,
            start_date=self.filter_start_date,
            end_date=self.filter_end_date
        ), GREEN, width=500, height=44, pack=False).pack(anchor="center", pady=2)

        rows = self.records_query(
            student_id=self.user["student_id"],
            course_ids=self.filter_course_ids,
            start_date=self.filter_start_date,
            end_date=self.filter_end_date
        )
        self.records_table(p, rows, editable=False)

    def records_filter_card(self, parent):
        c = self.card(parent)
        self.label(c, "筛选条件 (自由组合)", 13, TEXT, "bold").pack(anchor="w", pady=(0, 8))

        row1 = tk.Frame(c, bg=CARD)
        row1.pack(fill="x", pady=4)

        col1 = tk.Frame(row1, bg=CARD)
        col1.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.label(col1, "班级筛选", 10, MUTED).pack(anchor="w")
        classes = [r["class_name"] for r in self.db.all("SELECT DISTINCT class_name FROM students WHERE class_name IS NOT NULL AND class_name != ''")]
        classes = sorted(classes)
        class_options = ["全部班级"] + classes
        class_var = tk.StringVar(value=self.filter_class_name)
        class_cb = ttk.Combobox(col1, textvariable=class_var, values=class_options, state="readonly")
        class_cb.pack(fill="x", ipady=4, pady=4)
        
        def on_class_change(e):
            self.filter_class_name = class_var.get()
        class_cb.bind("<<ComboboxSelected>>", on_class_change)

        col2 = tk.Frame(row1, bg=CARD)
        col2.pack(side="left", fill="x", expand=True, padx=8)
        self.label(col2, "开始日期", 10, MUTED).pack(anchor="w")
        start_date_frame = tk.Frame(col2, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
        start_date_frame.pack(fill="x", pady=4)
        start_date_entry = tk.Entry(start_date_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        start_date_entry.pack(side="left", fill="x", expand=True, padx=8, pady=6)
        if self.filter_start_date:
            start_date_entry.insert(0, self.filter_start_date)
        start_date_entry.config(state="readonly")
        
        def select_start_date():
            def cb(d):
                start_date_entry.config(state="normal")
                start_date_entry.delete(0, tk.END)
                start_date_entry.insert(0, d)
                start_date_entry.config(state="readonly")
                self.filter_start_date = d
            CalendarDialog(self, self.db, 0, cb, mode="any", title="选择开始日期")
        self.small_button(start_date_frame, "📅", select_start_date, BLUE, width=28, height=28).pack(side="right", padx=2)

        col3 = tk.Frame(row1, bg=CARD)
        col3.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.label(col3, "结束日期", 10, MUTED).pack(anchor="w")
        end_date_frame = tk.Frame(col3, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
        end_date_frame.pack(fill="x", pady=4)
        end_date_entry = tk.Entry(end_date_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        end_date_entry.pack(side="left", fill="x", expand=True, padx=8, pady=6)
        if self.filter_end_date:
            end_date_entry.insert(0, self.filter_end_date)
        end_date_entry.config(state="readonly")
        
        def select_end_date():
            def cb(d):
                end_date_entry.config(state="normal")
                end_date_entry.delete(0, tk.END)
                end_date_entry.insert(0, d)
                end_date_entry.config(state="readonly")
                self.filter_end_date = d
            CalendarDialog(self, self.db, 0, cb, mode="any", title="选择结束日期")
        self.small_button(end_date_frame, "📅", select_end_date, BLUE, width=28, height=28).pack(side="right", padx=2)

        row2 = tk.Frame(c, bg=CARD)
        row2.pack(fill="x", pady=(12, 4))

        course_col = tk.Frame(row2, bg=CARD)
        course_col.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.label(course_col, "课程筛选", 10, MUTED).pack(anchor="w")
        
        course_lbl_var = tk.StringVar()
        def update_course_lbl():
            if not self.filter_course_ids:
                course_lbl_var.set("已选课程: 全部课程")
            else:
                names = []
                for cid in self.filter_course_ids:
                    row = self.db.one("SELECT name FROM courses WHERE id=?", (cid,))
                    if row:
                        names.append(row["name"])
                names_str = ", ".join(names)
                if len(names_str) > 15:
                    names_str = names_str[:12] + "..."
                course_lbl_var.set(f"已选: {names_str} ({len(self.filter_course_ids)}门)")
        update_course_lbl()
        
        def open_course_select():
            all_courses = self.db.all("SELECT id, name || ' (' || class_name || ')' as dname FROM courses ORDER BY is_active DESC, id DESC")
            items = [{"id": r["id"], "name": r["dname"]} for r in all_courses]
            def cb(sel):
                self.filter_course_ids = sel
                update_course_lbl()
            MultiSelectDialog(self, "选择课程", items, self.filter_course_ids, cb)

        btn_c_select = self.small_button(course_col, "🔍 选择课程...", open_course_select, BLUE, width=120, height=32)
        btn_c_select.pack(anchor="w", pady=4, side="left")
        self.label(course_col, course_lbl_var, 10, TEXT).pack(side="left", padx=8, pady=4)

        student_col = tk.Frame(row2, bg=CARD)
        student_col.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.label(student_col, "学生筛选", 10, MUTED).pack(anchor="w")

        student_lbl_var = tk.StringVar()
        def update_student_lbl():
            if not self.filter_student_ids:
                student_lbl_var.set("已选学生: 全部学生")
            else:
                names = []
                for sid in self.filter_student_ids[:3]:
                    row = self.db.one("SELECT name FROM students WHERE id=?", (sid,))
                    if row:
                        names.append(row["name"])
                names_str = ", ".join(names)
                if len(self.filter_student_ids) > 3:
                    names_str += "..."
                student_lbl_var.set(f"已选: {names_str} ({len(self.filter_student_ids)}人)")
        update_student_lbl()

        def open_student_select():
            sql = "SELECT id, name, class_name FROM students"
            params = []
            if self.filter_class_name != "全部班级":
                sql += " WHERE class_name=?"
                params.append(self.filter_class_name)
            sql += " ORDER BY id ASC"
            all_students = self.db.all(sql, tuple(params))
            def cb(sel):
                self.filter_student_ids = sel
                update_student_lbl()
            StudentSelectDialog(self, "选择学生", all_students, self.filter_student_ids, cb)

        btn_s_select = self.small_button(student_col, "🔍 选择学生...", open_student_select, BLUE, width=120, height=32)
        btn_s_select.pack(anchor="w", pady=4, side="left")
        self.label(student_col, student_lbl_var, 10, TEXT).pack(side="left", padx=8, pady=4)

        row3 = tk.Frame(c, bg=CARD)
        row3.pack(fill="x", pady=(8, 0))
        
        def clear_filters():
            self.filter_course_ids = []
            self.filter_student_ids = []
            self.filter_class_name = "全部班级"
            self.filter_start_date = ""
            self.filter_end_date = ""
            class_var.set("全部班级")
            start_date_entry.config(state="normal")
            start_date_entry.delete(0, tk.END)
            start_date_entry.config(state="readonly")
            end_date_entry.config(state="normal")
            end_date_entry.delete(0, tk.END)
            end_date_entry.config(state="readonly")
            update_course_lbl()
            update_student_lbl()
            self.show_records()

        self.small_button(row3, "🗑 重置所有筛选条件", clear_filters, ORANGE, width=160, height=28).pack(anchor="w")

    def records_table(self, parent, rows, editable=False, refresh_callback=None):
        wrap = self.card(parent, padx=6, pady=6)
        cols = ("date", "course", "name", "in", "out", "status")
        tree = ttk.Treeview(wrap, columns=cols, show="headings", height=14)
        for c, t, w in [("date", "日期", 120), ("course", "课程", 105), ("name", "姓名", 70), ("in", "签到", 80), ("out", "签退", 80), ("status", "状态", 110)]:
            tree.heading(c, text=t)
            tree.column(c, width=w, minwidth=w, anchor="center", stretch=True)
        tree.tag_configure("anomaly", foreground="red", background="#FFEBEA")
        for r in rows:
            tags = ()
            status_str = str(r["status"])
            if any(x in status_str for x in ("异常", "拦截", "代签", "违规", "旷课", "缺签退", "缺勤", "无效")):
                tags = ("anomaly",)
            tree.insert("", "end", iid=str(r["id"]), values=(r["record_date"], r["course_name"], r["name"], self.hm(r["sign_in_time"]), self.hm(r["sign_out_time"]), r["status"]), tags=tags)
        
        ybar = ttk.Scrollbar(wrap, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(wrap, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        
        if editable:
            bar = tk.Frame(wrap, bg=CARD)
            bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=6)
            cb = refresh_callback or self.show_records
            self.small_button(bar, "标记正常", lambda: self.update_selected(tree, "已签到", cb), GREEN).pack(side="left", padx=3)
            self.small_button(bar, "标记请假", lambda: self.update_selected(tree, "请假", cb), ORANGE).pack(side="left", padx=3)
            self.small_button(bar, "删除", lambda: self.delete_selected(tree, cb), RED).pack(side="left", padx=3)

    def hm(self, value):
        if not value:
            return "-"
        return value[11:16] if len(value) >= 16 else value

    def update_selected(self, tree, status, refresh_callback):
        item = tree.focus()
        if not item:
            return
        if str(item).startswith("mock_"):
            parts = str(item).split("_")
            if len(parts) >= 4:
                sid = parts[1]
                cid = int(parts[2])
                date = parts[3]
                t = now_text()
                self.db.execute(
                    """INSERT OR REPLACE INTO attendance
                    (student_id, course_id, record_date, sign_in_time, sign_out_time, status, confidence, source, note, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (sid, cid, date, None, None, status, None, "teacher", "教师端修改状态", t, t)
                )
                self.db.log(self.user["username"], "create_attendance", f"{sid} -> {status}")
        else:
            self.db.execute("UPDATE attendance SET status=?, updated_at=?, note=? WHERE id=?", (status, now_text(), "教师端修改状态", item))
            self.db.log(self.user["username"], "update_attendance", f"{item} -> {status}")
        refresh_callback()

    def delete_selected(self, tree, refresh_callback):
        item = tree.focus()
        if not item:
            return
        if str(item).startswith("mock_"):
            messagebox.showinfo("提示", "该学生本来就没有签到记录，无需删除")
            return
        if messagebox.askyesno("确认删除", "确定删除这条签到记录吗？"):
            self.db.execute("DELETE FROM attendance WHERE id=?", (item,))
            self.db.log(self.user["username"], "delete_attendance", item)
            refresh_callback()

    def export_records(self, student_id: str | None = None, course_id: str | None = None, record_date: str | None = None, class_name: str | None = None,
                       student_ids: list[str] | None = None, course_ids: list[int] | None = None, start_date: str | None = None, end_date: str | None = None):
        rows = self.records_query(
            student_id=student_id, course_id=course_id, record_date=record_date, class_name=class_name,
            student_ids=student_ids, course_ids=course_ids, start_date=start_date, end_date=end_date
        )
        if not rows:
            messagebox.showinfo("无记录", "没有可导出的记录")
            return
        path = EXPORT_DIR / f"考勤明细与汇总_{now_dt().strftime('%Y%m%d_%H%M%S')}.xlsx"
        
        data = []
        for idx, r in enumerate(rows, 1):
            data.append({
                "序号": idx,
                "学号": r["student_id"],
                "姓名": r["name"],
                "班级": r["class_name"],
                "课程": r["course_name"],
                "日期": r["record_date"],
                "签到时间": r["sign_in_time"] or "-",
                "签退时间": r["sign_out_time"] or "-",
                "状态": r["status"],
                "备注": r["note"] or "-"
            })
            
        # Determine course IDs
        c_ids = []
        if course_ids:
            c_ids = [int(x) for x in course_ids]
        elif course_id:
            c_ids = [int(course_id)]
            
        summary_data = []
        if c_ids:
            for cid in c_ids:
                course = self.db.one("SELECT * FROM courses WHERE id=?", (cid,))
                if not course:
                    continue
                students = self.db.get_course_students(cid)
                if class_name:
                    students = [s for s in students if s["class_name"] == class_name]
                if student_ids:
                    students = [s for s in students if s["id"] in student_ids]
                elif student_id:
                    students = [s for s in students if s["id"] == student_id]
                    
                dates_in_attendance = {r["record_date"] for r in self.db.all("SELECT DISTINCT record_date FROM attendance WHERE course_id=?", (cid,))}
                dates_in_sessions = {r[0][:10] for r in self.db.all("SELECT DISTINCT start_at FROM attendance_sessions WHERE course_id=?", (cid,))}
                all_dates = sorted(dates_in_attendance.union(dates_in_sessions))
                
                # Apply date filter
                s_d = start_date or record_date or ""
                e_d = end_date or record_date or ""
                if s_d or e_d:
                    all_dates = [d for d in all_dates if (not s_d or d >= s_d) and (not e_d or d <= e_d)]
                    
                for idx, stu in enumerate(students, 1):
                    total_days = len(all_dates)
                    present_days = 0
                    leave_days = 0
                    absent_days = 0
                    for d in all_dates:
                        rec = self.db.one(
                            "SELECT status FROM attendance WHERE student_id=? AND course_id=? AND record_date=?",
                            (stu["id"], cid, d)
                        )
                        if rec:
                            status = rec["status"]
                            if status == "请假":
                                leave_days += 1
                            elif status in ("已签到-正常", "已签退-正常", "已签到-迟到", "已签退-早退", "正常", "正常-迟到", "正常-早退", "迟到", "早退") or any(x in status for x in ("正常", "已签到", "已签退")):
                                present_days += 1
                            else:
                                absent_days += 1
                        else:
                            absent_days += 1
                    
                    rate = f"{(present_days / total_days * 100):.1f}%" if total_days > 0 else "100.0%"
                    summary_data.append({
                        "序号": idx,
                        "学号": stu["id"],
                        "姓名": stu["name"],
                        "班级": stu["class_name"],
                        "课程": course["name"],
                        "总应到天数": total_days,
                        "签到次数": present_days,
                        "请假次数": leave_days,
                        "旷课次数": absent_days,
                        "出勤率": rate
                    })
                    
        try:
            if summary_data:
                with pd.ExcelWriter(path, engine="openpyxl") as writer:
                    pd.DataFrame(data).to_excel(writer, sheet_name="考勤明细", index=False)
                    pd.DataFrame(summary_data).to_excel(writer, sheet_name="考勤汇总", index=False)
            else:
                pd.DataFrame(data).to_excel(path, index=False)
            messagebox.showinfo("导出成功", f"考勤记录已成功导出！\n路径：{path}")
        except Exception as e:
            messagebox.showerror("导出失败", f"写入 Excel 失败：\n{str(e)}")

    def export_matrix_attendance(self):
        # Determine courses to export
        course_ids = self.filter_course_ids
        if not course_ids:
            all_courses = self.db.all("SELECT id FROM courses WHERE is_active=1")
            course_ids = [r["id"] for r in all_courses]
            
        if not course_ids:
            messagebox.showerror("导出错误", "没有找到有效的课程信息")
            return
            
        path = EXPORT_DIR / f"二维考勤点名册_{now_dt().strftime('%Y%m%d_%H%M%S')}.xlsx"
        any_written = False
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                for cid in course_ids:
                    course = self.db.one("SELECT * FROM courses WHERE id=?", (cid,))
                    if not course:
                        continue
                        
                    students = self.db.get_course_students(cid)
                    if self.filter_class_name != "全部班级":
                        students = [s for s in students if s["class_name"] == self.filter_class_name]
                    if self.filter_student_ids:
                        students = [s for s in students if s["id"] in self.filter_student_ids]
                        
                    if not students:
                        continue
                        
                    sql_dates = "SELECT DISTINCT record_date FROM attendance WHERE course_id=? "
                    params = [cid]
                    if self.filter_start_date:
                        sql_dates += " AND record_date >= ?"
                        params.append(self.filter_start_date)
                    if self.filter_end_date:
                        sql_dates += " AND record_date <= ?"
                        params.append(self.filter_end_date)
                    sql_dates += " ORDER BY record_date ASC"
                    
                    date_rows = self.db.all(sql_dates, tuple(params))
                    dates = [r["record_date"] for r in date_rows]
                    
                    rows = []
                    for idx, stu in enumerate(students, 1):
                        row = {
                            "序号": idx,
                            "学号": stu["id"],
                            "姓名": stu["name"],
                            "班级": stu["class_name"]
                        }
                        
                        cnt_present = 0
                        cnt_late = 0
                        cnt_early = 0
                        cnt_leave = 0
                        cnt_absent = 0
                        
                        for d in dates:
                            rec = self.db.one(
                                "SELECT status FROM attendance WHERE student_id=? AND course_id=? AND record_date=?",
                                (stu["id"], cid, d)
                            )
                            if rec:
                                status = rec["status"]
                                if "正常" in status:
                                    symbol = "✓"
                                    cnt_present += 1
                                elif "迟到" in status:
                                    symbol = "○"
                                    cnt_late += 1
                                    cnt_present += 1
                                elif "早退" in status:
                                    symbol = "◑"
                                    cnt_early += 1
                                    cnt_present += 1
                                elif "请假" in status:
                                    symbol = "▲"
                                    cnt_leave += 1
                                else:
                                    symbol = "×"
                                    cnt_absent += 1
                            else:
                                symbol = "×"
                                cnt_absent += 1
                            row[d] = symbol
                            
                        total_days = len(dates)
                        attendance_rate = f"{(cnt_present / total_days * 100):.1f}%" if total_days > 0 else "100.0%"
                        
                        row["出勤天数"] = cnt_present
                        row["迟到次数"] = cnt_late
                        row["早退次数"] = cnt_early
                        row["请假天数"] = cnt_leave
                        row["旷课天数"] = cnt_absent
                        row["出勤率"] = attendance_rate
                        
                        rows.append(row)
                        
                    if rows:
                        df = pd.DataFrame(rows)
                        sheet_name = sanitize_sheet_name(course["name"])
                        df.to_excel(writer, sheet_name=sheet_name, index=False)
                        any_written = True
                        
            if not any_written:
                if path.exists():
                    path.unlink()
                messagebox.showwarning("导出提示", "所选条件下无考勤数据。")
                return
            messagebox.showinfo("导出成功", f"二维考勤点名册已成功导出！\n路径：{path}")
        except Exception as e:
            messagebox.showerror("导出失败", f"导出二维考勤矩阵失败：\n{str(e)}")

    def export_roster_attendance(self, course_id: str | None = None, record_date: str | None = None):
        if not course_id:
            if self.filter_course_ids:
                course_id = str(self.filter_course_ids[0])
            elif self.active_course():
                course_id = str(self.active_course()["id"])
        if not record_date:
            if self.filter_start_date:
                record_date = self.filter_start_date
            else:
                record_date = now_dt().strftime("%Y-%m-%d")
        course = self.db.one("SELECT * FROM courses WHERE id=?", (course_id,))
        if not course:
            messagebox.showerror("课程错误", "请选择有效课程")
            return
            
        try:
            record_dt = datetime.strptime(record_date, "%Y-%m-%d")
        except ValueError:
            messagebox.showerror("格式错误", "日期格式不正确，应为 YYYY-MM-DD")
            return
            
        course_weekday = int(course["weekday"])
        selected_weekday = record_dt.weekday()
        
        reschedules = self.db.all("SELECT * FROM course_reschedules WHERE course_id=?", (course_id,))
        rescheduled_away = {r["original_date"] for r in reschedules}
        rescheduled_to = {r["rescheduled_date"] for r in reschedules}
        
        is_valid_date = False
        if selected_weekday == course_weekday and record_date not in rescheduled_away:
            is_valid_date = True
        elif record_date in rescheduled_to:
            is_valid_date = True
            
        if not is_valid_date:
            confirm = messagebox.askyesno(
                "日期不匹配",
                f"课程【{course['name']}】在 {record_date} 似乎没有安排上课（非常规排课星期或已被调走）。\n\n如果继续导出，所有没有打卡记录的学生在该表单中都将显示为“旷课”。\n\n是否仍然确定要强制导出？"
            )
            if not confirm:
                return

        # 获取属于这门课的所有学生 (支持行政班级 + 手动个别选课学生)
        students = self.db.get_course_students(int(course_id))
        
        if not students:
            messagebox.showwarning("无学生数据", "在该课程中未找到任何学生信息，请确保花名册已导入且关联正确。")
            return
        rows = []
        for idx, stu in enumerate(students, 1):
            rec = self.db.one(
                "SELECT * FROM attendance WHERE student_id=? AND course_id=? AND record_date=?",
                (stu["id"], course_id, record_date),
            )
            if rec:
                status = rec["status"]
                sign_in = self.hm(rec["sign_in_time"])
                sign_out = self.hm(rec["sign_out_time"])
            else:
                status, sign_in, sign_out = "旷课", "-", "-"
            rows.append({
                "序号": idx,
                "学号": stu["id"],
                "姓名": stu["name"],
                "班级": stu["class_name"],
                "课程": course["name"],
                "日期": record_date,
                "星期": WEEKDAYS[int(course["weekday"])],
                "签到": sign_in,
                "签退": sign_out,
                "状态": status,
            })
        course_name_clean = sanitize_filename(course['name'])
        path = EXPORT_DIR / f"课堂花名册_{course_name_clean}_{record_date}_{now_dt().strftime('%H%M%S')}.xlsx"
        pd.DataFrame(rows).to_excel(path, index=False)
        messagebox.showinfo("导出成功", f"课堂花名册已导出：\n{path}")

    def show_unknowns(self):
        p = self.screen()
        self.nav_header(p, "陌生人/异常记录", self.show_teacher)
        rows = self.db.all("SELECT * FROM unknown_events ORDER BY event_time DESC LIMIT 50")
        c = self.card(p, padx=6, pady=6)
        
        tree = ttk.Treeview(c, columns=("time", "action", "conf", "note"), show="headings", height=15)
        for col, text, width in [("time", "时间", 140), ("action", "类型", 66), ("conf", "置信度", 54), ("note", "异常备注", 146)]:
            tree.heading(col, text=text)
            tree.column(col, width=width, minwidth=width, anchor="center", stretch=True)
            
        for r in rows:
            tree.insert("", "end", iid=str(r["id"]), values=(r["event_time"], r["action"], f"{r['confidence']:.2f}" if r["confidence"] else "-", r["note"] or "陌生人脸"))
            
        ybar = ttk.Scrollbar(c, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(c, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        
        c.rowconfigure(0, weight=1)
        c.columnconfigure(0, weight=1)
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        tree.bind("<Double-1>", lambda event: self.view_anomaly_photo(tree))
        self.label(p, "* 双击记录可查看人脸抓拍现场照片", 10, MUTED).pack(pady=4)
        
        btn_bar = tk.Frame(p, bg=BG)
        btn_bar.pack(fill="x", pady=6)
        self.button(btn_bar, "解除该违规锁定/删除记录", lambda: self.clear_anomaly(tree), RED)

    def clear_anomaly(self, tree):
        item = tree.focus()
        if not item:
            messagebox.showwarning("提示", "请选择一条异常记录")
            return
        row = self.db.one("SELECT * FROM unknown_events WHERE id=?", (item,))
        if not row:
            return
        if messagebox.askyesno("确认解除", "确认删除该记录并解除相关学生今日的扫脸锁定吗？"):
            self.db.execute("DELETE FROM unknown_events WHERE id=?", (item,))
            self.db.log(self.user["username"], "clear_anomaly", f"Record ID {item} deleted")
            messagebox.showinfo("成功", "已成功解除账号锁定并清除了该记录。")
            self.show_unknowns()

    def view_anomaly_photo(self, tree):
        item = tree.focus()
        if not item:
            messagebox.showwarning("提示", "请选择一条记录")
            return
        req = self.db.one("SELECT snapshot_path FROM unknown_events WHERE id=?", (item,))
        if not req or not req["snapshot_path"]:
            messagebox.showinfo("提示", "该记录没有关联的现场照片")
            return
        path = Path(req["snapshot_path"])
        if not path.exists():
            messagebox.showerror("错误", f"找不到现场照片文件，文件可能已被移动或删除:\n{path}")
            return
        try:
            os.startfile(str(path))
        except Exception as exc:
            messagebox.showerror("错误", f"无法打开现场照片: {exc}")

    def show_notifications(self):
        p = self.scroll_screen()
        # 选择返回页面 (教师端或学生端)
        back_func = self.show_teacher if self.user["role"] == "teacher" else self.show_student
        self.nav_header(p, "消息中心", back_func)
        
        recipient = "teacher" if self.user["role"] == "teacher" else self.user["student_id"]
        
        # 提示说明
        self.label(p, "* 双击消息行可快速阅读详情并标为已读", 10, MUTED).pack(anchor="w", pady=(0, 6))
        
        wrap = self.card(p, padx=6, pady=6)
        cols = ("time", "category", "title", "status")
        tree = ttk.Treeview(wrap, columns=cols, show="headings", height=12)
        
        headers = [
            ("time", "时间", 140),
            ("category", "类型", 80),
            ("title", "标题", 180),
            ("status", "状态", 60)
        ]
        for col, text, width in headers:
            tree.heading(col, text=text)
            tree.column(col, width=width, minwidth=width, anchor="center", stretch=True)
            
        ybar = ttk.Scrollbar(wrap, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(wrap, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        
        cat_map = {
            "anomaly": "⚠️ 异常警告",
            "leave": "📅 请假流转",
            "session": "🔔 签到通知",
            "system": "⚙️ 系统通知"
        }
        
        notifications_list = []
        
        def refresh_list():
            nonlocal notifications_list
            # 清空旧行
            for item in tree.get_children():
                tree.delete(item)
            notifications_list = self.db.get_notifications(recipient)
            for idx, r in enumerate(notifications_list):
                status_str = "已读" if r["is_read"] == 1 else "未读 🔴"
                cat_str = cat_map.get(r["category"], r["category"])
                # 取前16位时间字符串 (YYYY-MM-DD HH:MM)
                time_str = r["created_at"][:16] if r["created_at"] else ""
                tree.insert("", "end", iid=str(idx), values=(time_str, cat_str, r["title"], status_str))

        refresh_list()
        
        btn_bar = self.card(p)
        
        def view_detail():
            item = tree.focus()
            if not item:
                messagebox.showwarning("提示", "请先在列表中选择一条消息")
                return
            idx = int(item)
            notification = notifications_list[idx]
            
            # 标记为已读
            self.db.mark_as_read(notification["id"])
            
            # 弹出显示对话框
            messagebox.showinfo(
                notification["title"],
                f"消息标题：{notification['title']}\n"
                f"发送时间：{notification['created_at']}\n"
                f"消息类型：{cat_map.get(notification['category'], notification['category'])}\n\n"
                f"消息内容：\n{notification['content']}"
            )
            refresh_list()
            
        def mark_all_read():
            self.db.mark_all_read(recipient)
            messagebox.showinfo("成功", "已将所有消息标记为已读")
            refresh_list()
            
        def clear_all():
            if messagebox.askyesno("确认清除", "确定要清空所有消息通知吗？此操作不可恢复。"):
                self.db.clear_notifications(recipient)
                refresh_list()
                
        self.button(btn_bar, "查看详情", view_detail, BLUE)
        self.button(btn_bar, "一键已读", mark_all_read, GREEN)
        self.button(btn_bar, "清空所有消息", clear_all, RED)
        
        tree.bind("<Double-1>", lambda event: view_detail())

    def backup_db(self):
        dest = EXPORT_DIR / f"attendance_backup_{now_dt().strftime('%Y%m%d_%H%M%S')}.db"
        shutil.copy2(DB_PATH, dest)
        self.db.log(self.user["username"], "backup_db", str(dest))
        
        # 发送数据库备份成功通知
        self.db.send_notification(
            "teacher",
            "数据库备份成功",
            f"系统于 {now_text()} 成功将当前考勤系统数据库备份至：\n{dest.name}",
            "system"
        )
        
        messagebox.showinfo("备份成功", f"数据库已备份：\n{dest}")

    def show_interactions(self):
        p = self.scroll_screen()
        self.nav_header(p, "课堂互动管理", self.show_teacher)

        if hasattr(self, "interaction_timer") and self.interaction_timer:
            try:
                self.after_cancel(self.interaction_timer)
            except Exception:
                pass
            self.interaction_timer = None

        active = self.db.one("SELECT * FROM classroom_interactions WHERE status='active'")
        if active:
            self.show_active_interaction_panel(p, active)
        else:
            self.show_create_interaction_panel(p)

        self.show_history_interactions_list(p)

    def update_active_interaction_results(self, results_frame, active):
        responses = self.db.all("SELECT * FROM interaction_responses WHERE interaction_id=?", (active["id"],))
        self.label(results_frame, f"已提交人数：{len(responses)} 人", 11, TEXT, "bold").pack(anchor="w", pady=(8, 4))

        if active["type"] == "word_cloud":
            canvas_frame = tk.Frame(results_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
            canvas_frame.pack(fill="x", pady=8)
            canvas = tk.Canvas(canvas_frame, width=380, height=260, bg="#FFFFFF", highlightthickness=0)
            canvas.pack(fill="both", expand=True, padx=6, pady=6)
            self.draw_word_cloud(canvas, responses)
        else:
            import json
            options = []
            if active["options"]:
                try:
                    options = json.loads(active["options"])
                except Exception:
                    options = [x.strip() for x in active["options"].split(",") if x.strip()]
            
            counts = {opt: 0 for opt in options}
            for r in responses:
                ans = r["selected_option"]
                for opt in options:
                    opt_code = opt.split(".")[0].strip()
                    if opt_code in [x.strip() for x in ans.split(",")]:
                        counts[opt] += 1
                        
            total = len(responses)
            for opt in options:
                count = counts[opt]
                pct = (count / total * 100) if total > 0 else 0
                
                row = tk.Frame(results_frame, bg=CARD)
                row.pack(fill="x", pady=4)
                
                opt_code = opt.split(".")[0].strip()
                is_correct_opt = active["correct_answer"] and opt_code in [x.strip() for x in active["correct_answer"].split(",")]
                fg_color = GREEN if is_correct_opt else TEXT
                bold_weight = "bold" if is_correct_opt else "normal"
                
                self.label(row, f"{opt} ({count}人)", 10, fg_color, bold_weight).pack(anchor="w")
                
                bar_bg = tk.Frame(row, bg="#E5E5EA", height=12)
                bar_bg.pack(fill="x", pady=(2, 6))
                
                bar_color = GREEN if is_correct_opt else BLUE
                bar_fill = tk.Frame(bar_bg, bg=bar_color, height=12)
                bar_fill.place(relwidth=(pct/100.0), relx=0, rely=0)

    def show_active_interaction_panel(self, parent, active):
        c = self.card(parent)
        self.label(c, "📢 进行中的互动", 13, BLUE, "bold").pack(anchor="w", pady=(0, 8))
        self.label(c, f"问题：{active['question']}", 12, TEXT, "bold").pack(anchor="w", pady=4)
        
        type_names = {
            "vote": "普通投票",
            "single_choice": "单选题",
            "multi_choice": "多选题",
            "true_false": "判断题",
            "word_cloud": "词云互动"
        }
        self.label(c, f"类型：{type_names.get(active['type'], active['type'])}", 10, MUTED).pack(anchor="w", pady=2)
        if active['correct_answer']:
            self.label(c, f"正确答案：{active['correct_answer']}", 10, GREEN, "bold").pack(anchor="w", pady=2)

        results_frame = tk.Frame(c, bg=CARD)
        results_frame.pack(fill="x", pady=4)
        self.update_active_interaction_results(results_frame, active)
                
        def close_interaction():
            self.db.execute("UPDATE classroom_interactions SET status='closed' WHERE id=?", (active["id"],))
            self.db.log(self.user["username"], "close_interaction", active["id"])
            if hasattr(self, "interaction_timer") and self.interaction_timer:
                try:
                    self.after_cancel(self.interaction_timer)
                except Exception:
                    pass
                self.interaction_timer = None
            self.show_interactions()
            
        self.button(c, "🛑 结束当前互动", close_interaction, RED)

        def auto_refresh():
            current_active = self.db.one("SELECT * FROM classroom_interactions WHERE id=? AND status='active'", (active["id"],))
            if not current_active:
                self.show_interactions()
                return
            if results_frame.winfo_exists():
                for widget in results_frame.winfo_children():
                    widget.destroy()
                self.update_active_interaction_results(results_frame, current_active)
                self.interaction_timer = self.after(3000, auto_refresh)
        self.interaction_timer = self.after(3000, auto_refresh)

    def show_create_interaction_panel(self, parent):
        c = self.card(parent)
        self.label(c, "➕ 发起课堂互动", 13, BLUE, "bold").pack(anchor="w", pady=(0, 8))

        self.label(c, "关联课程", 10, MUTED).pack(anchor="w")
        courses = self.db.all("SELECT * FROM courses ORDER BY is_active DESC, id DESC")
        course_map = {f"{r['id']} · {r['name']} · {r['class_name']}": r["id"] for r in courses}
        course_options = list(course_map.keys())
        course_var = tk.StringVar()
        if course_options:
            course_var.set(course_options[0])
        course_cb = ttk.Combobox(c, textvariable=course_var, values=course_options, state="readonly")
        course_cb.pack(fill="x", ipady=4, pady=4)

        self.label(c, "互动类型", 10, MUTED).pack(anchor="w", pady=(6, 0))
        types = [
            ("single_choice", "单项选择题"),
            ("multi_choice", "多项选择题"),
            ("true_false", "判断题"),
            ("vote", "普通投票"),
            ("word_cloud", "词云互动")
        ]
        type_names = [t[1] for t in types]
        type_var = tk.StringVar(value=type_names[0])
        type_cb = ttk.Combobox(c, textvariable=type_var, values=type_names, state="readonly")
        type_cb.pack(fill="x", ipady=4, pady=4)

        self.label(c, "问题/主题内容", 10, MUTED).pack(anchor="w", pady=(6, 0))
        q_frame = tk.Frame(c, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
        q_frame.pack(fill="x", pady=4)
        q_entry = tk.Entry(q_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        q_entry.pack(fill="x", padx=12, pady=8)

        dynamic_form_frame = tk.Frame(c, bg=CARD)
        dynamic_form_frame.pack(fill="x", pady=0)

        lbl_opt = self.label(dynamic_form_frame, "选项内容 (每行输入一个选项)", 10, MUTED)
        lbl_opt.pack(anchor="w", pady=(6, 0))
        opt_frame = tk.Frame(dynamic_form_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
        opt_frame.pack(fill="x", pady=4)
        opt_text = tk.Text(opt_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), height=4, bd=0, wrap="word")
        opt_text.pack(fill="x", padx=12, pady=8)
        opt_text.insert("1.0", "A. 选项A\nB. 选项B\nC. 选项C\nD. 选项D")

        lbl_ans = self.label(dynamic_form_frame, "标准答案 (多选题用逗号隔开，如 A,B；判断题输入 对 或 错)", 10, MUTED)
        lbl_ans.pack(anchor="w", pady=(6, 0))
        ans_frame = tk.Frame(dynamic_form_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
        ans_frame.pack(fill="x", pady=4)
        ans_entry = tk.Entry(ans_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
        ans_entry.pack(fill="x", padx=12, pady=8)

        def on_type_change(e):
            t_name = type_var.get()
            t_code = [t[0] for t in types if t[1] == t_name][0]
            if t_code == "word_cloud":
                lbl_opt.pack_forget()
                opt_frame.pack_forget()
                lbl_ans.pack_forget()
                ans_frame.pack_forget()
            elif t_code == "true_false":
                lbl_opt.pack_forget()
                opt_frame.pack_forget()
                lbl_ans.pack()
                ans_frame.pack()
            elif t_code == "vote":
                lbl_opt.pack()
                opt_frame.pack()
                lbl_ans.pack_forget()
                ans_frame.pack_forget()
            else:
                lbl_opt.pack()
                opt_frame.pack()
                lbl_ans.pack()
                ans_frame.pack()
                
        type_cb.bind("<<ComboboxSelected>>", on_type_change)

        def launch():
            q = q_entry.get().strip()
            if not q:
                messagebox.showwarning("提示", "请输入问题内容")
                return
            if not course_var.get():
                messagebox.showwarning("提示", "没有可选课程")
                return
            cid = course_map[course_var.get()]
            t_name = type_var.get()
            t_code = [t[0] for t in types if t[1] == t_name][0]

            import json
            import string
            options_list = []
            if t_code in ("single_choice", "multi_choice", "vote"):
                opts = opt_text.get("1.0", tk.END).strip().split("\n")
                raw_options = [o.strip() for o in opts if o.strip()]
                if not raw_options:
                    messagebox.showwarning("提示", "请输入至少一个选项")
                    return
                for idx, opt in enumerate(raw_options):
                    prefix = f"{string.ascii_uppercase[idx]}. "
                    if len(opt) >= 2 and opt[0].upper() in string.ascii_uppercase and opt[1] in (".", " ", ":"):
                        normalized = opt[0].upper() + ". " + opt[2:].strip()
                        options_list.append(normalized)
                    else:
                        options_list.append(prefix + opt)
            elif t_code == "true_false":
                options_list = ["对", "错"]

            options_json = json.dumps(options_list) if options_list else None
            
            correct = None
            if t_code in ("single_choice", "multi_choice", "true_false"):
                ans_raw = ans_entry.get().strip()
                if not ans_raw:
                    messagebox.showerror("格式错误", "单选题、多选题和判断题必须填写标准答案！")
                    return
                
                if t_code == "true_false":
                    ans_upper = ans_raw.upper()
                    if ans_upper in ("对", "T", "TRUE", "Y", "YES", "正确"):
                        correct = "对"
                    elif ans_upper in ("错", "F", "FALSE", "N", "NO", "错误"):
                        correct = "错"
                    else:
                        messagebox.showerror("格式错误", "判断题的标准答案只能为 '对' 或 '错'（或 T/F 等常用符号）")
                        return
                else:
                    valid_codes = [opt.split(".")[0].strip() for opt in options_list]
                    if t_code == "single_choice":
                        correct = ans_raw.upper()
                        if correct not in valid_codes:
                            messagebox.showerror("格式错误", f"单选题的标准答案必须是有效选项编码之一：{', '.join(valid_codes)}")
                            return
                    elif t_code == "multi_choice":
                        ans_parts = [x.strip().upper() for x in ans_raw.replace("，", ",").split(",") if x.strip()]
                        if not ans_parts:
                            messagebox.showerror("格式错误", "多选题必须填写标准答案！")
                            return
                        ans_parts = sorted(list(set(ans_parts)))
                        for p in ans_parts:
                            if p not in valid_codes:
                                messagebox.showerror("格式错误", f"多选题的选项编码 '{p}' 无效，标准答案只能由以下选项组成：{', '.join(valid_codes)}")
                                return
                        correct = ",".join(ans_parts)
            
            t = now_text()
            self.db.execute(
                "UPDATE classroom_interactions SET status='closed' WHERE course_id=? AND status='active'",
                (cid,)
            )
            self.db.execute(
                """INSERT INTO classroom_interactions (course_id, question, type, options, correct_answer, status, created_at)
                   VALUES (?, ?, ?, ?, ?, 'active', ?)""",
                (cid, q, t_code, options_json, correct, t)
            )
            self.db.log(self.user["username"], "launch_interaction", q)
            
            students = self.db.get_course_students(cid)
            for r in students:
                self.db.send_notification(
                    recipient=r["id"],
                    title="新课堂互动",
                    content=f"课程【{course_var.get().split(' · ')[1]}】发起了新的互动，请尽快参与！",
                    category="interaction"
                )
            
            messagebox.showinfo("成功", "课堂互动已发起！")
            self.show_interactions()

        self.button(c, "🚀 发起互动", launch, BLUE)
        on_type_change(None)

    def show_history_interactions_list(self, parent):
        c = self.card(parent, padx=6, pady=6)
        self.label(c, "📊 历史互动记录 (双击查看详情)", 13, TEXT, "bold").pack(anchor="w", pady=(0, 6))

        history = self.db.all(
            """SELECT i.*, c.name course_name FROM classroom_interactions i
               JOIN courses c ON c.id=i.course_id
               WHERE i.status='closed' ORDER BY i.created_at DESC"""
        )
        
        cols = ("date", "course", "question", "type", "count")
        tree = ttk.Treeview(c, columns=cols, show="headings", height=8)
        for col, text, w in [("date", "发起时间", 120), ("course", "课程", 100), ("question", "问题", 130), ("type", "类型", 70), ("count", "提交人数", 60)]:
            tree.heading(col, text=text)
            tree.column(col, width=w, minwidth=w, anchor="center", stretch=True)

        type_names = {
            "vote": "投票",
            "single_choice": "单选",
            "multi_choice": "多选",
            "true_false": "判断",
            "word_cloud": "词云"
        }

        for r in history:
            resp_cnt = self.db.one("SELECT COUNT(*) c FROM interaction_responses WHERE interaction_id=?", (r["id"],))["c"]
            tree.insert(
                "", "end", iid=str(r["id"]),
                values=(
                    r["created_at"][5:16] if len(r["created_at"]) >= 16 else r["created_at"],
                    r["course_name"],
                    r["question"],
                    type_names.get(r["type"], r["type"]),
                    f"{resp_cnt}人"
                )
            )

        ybar = ttk.Scrollbar(c, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=ybar.set)
        
        tree.pack(side="left", fill="both", expand=True)
        ybar.pack(side="right", fill="y")

        def on_double_click(e):
            item = tree.focus()
            if item:
                self.show_history_interaction_detail(int(item))

        tree.bind("<Double-1>", on_double_click)

    def show_history_interaction_detail(self, interaction_id):
        detail_win = tk.Toplevel(self)
        detail_win.title("历史互动详情")
        detail_win.geometry("500x550")
        detail_win.configure(bg=BG)
        detail_win.transient(self)
        detail_win.grab_set()

        interaction = self.db.one(
            """SELECT i.*, c.name course_name FROM classroom_interactions i
               JOIN courses c ON c.id=i.course_id
               WHERE i.id=?""",
            (interaction_id,)
        )
        if not interaction:
            detail_win.destroy()
            return

        p = tk.Frame(detail_win, bg=BG)
        p.pack(fill="both", expand=True, padx=16, pady=16)

        lbl_title = tk.Label(p, text="📊 历史互动详情数据", font=("Segoe UI", 14, "bold"), bg=BG, fg=TEXT)
        lbl_title.pack(anchor="w", pady=(0, 12))

        c = tk.Frame(p, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        c.pack(fill="both", expand=True, padx=2, pady=2)
        
        canvas = tk.Canvas(c, bg=CARD, highlightthickness=0)
        scroll = ttk.Scrollbar(c, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=CARD)
        
        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        
        canvas.pack(side="left", fill="both", expand=True, padx=12, pady=12)
        scroll.pack(side="right", fill="y")

        self.label(scroll_frame, f"课程：{interaction['course_name']}", 11, TEXT, "bold").pack(anchor="w", pady=2)
        self.label(scroll_frame, f"时间：{interaction['created_at']}", 10, MUTED).pack(anchor="w", pady=2)
        self.label(scroll_frame, f"题目：{interaction['question']}", 12, TEXT, "bold").pack(anchor="w", pady=(8, 4))
        
        if interaction["correct_answer"]:
            self.label(scroll_frame, f"标准答案：{interaction['correct_answer']}", 11, GREEN, "bold").pack(anchor="w", pady=2)

        responses = self.db.all(
            """SELECT r.*, s.name student_name FROM interaction_responses r
               JOIN students s ON s.id=r.student_id
               WHERE r.interaction_id=? ORDER BY r.created_at ASC""",
            (interaction_id,)
        )
        self.label(scroll_frame, f"总提交人数：{len(responses)} 人", 11, TEXT, "bold").pack(anchor="w", pady=(8, 4))

        if interaction["type"] == "word_cloud":
            canvas_frame = tk.Frame(scroll_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
            canvas_frame.pack(fill="x", pady=8)
            wc_canvas = tk.Canvas(canvas_frame, width=420, height=280, bg="#FFFFFF", highlightthickness=0)
            wc_canvas.pack(padx=4, pady=4)
            self.draw_word_cloud(wc_canvas, responses)
        else:
            import json
            options = []
            if interaction["options"]:
                try:
                    options = json.loads(interaction["options"])
                except Exception:
                    options = [x.strip() for x in interaction["options"].split(",") if x.strip()]
            
            counts = {opt: 0 for opt in options}
            for r in responses:
                ans = r["selected_option"]
                for opt in options:
                    opt_code = opt.split(".")[0].strip()
                    if opt_code in [x.strip() for x in ans.split(",")]:
                        counts[opt] += 1

            total = len(responses)
            for opt in options:
                count = counts[opt]
                pct = (count / total * 100) if total > 0 else 0
                
                row = tk.Frame(scroll_frame, bg=CARD)
                row.pack(fill="x", pady=4)
                
                opt_code = opt.split(".")[0].strip()
                is_correct_opt = interaction["correct_answer"] and opt_code in [x.strip() for x in interaction["correct_answer"].split(",")]
                fg_color = GREEN if is_correct_opt else TEXT
                bold_weight = "bold" if is_correct_opt else "normal"
                
                self.label(row, f"{opt} ({count}人)", 10, fg_color, bold_weight).pack(anchor="w")
                
                bar_bg = tk.Frame(row, bg="#E5E5EA", height=12)
                bar_bg.pack(fill="x", pady=(2, 6))
                
                bar_color = GREEN if is_correct_opt else BLUE
                bar_fill = tk.Frame(bar_bg, bg=bar_color, height=12)
                bar_fill.place(relwidth=(pct/100.0), relx=0, rely=0)

        self.label(scroll_frame, "💬 学生回答详情", 11, BLUE, "bold").pack(anchor="w", pady=(12, 4))
        for r in responses:
            is_right_text = ""
            right_color = TEXT
            if interaction["correct_answer"]:
                is_right_text = " (正确)" if r["is_correct"] else " (错误)"
                right_color = GREEN if r["is_correct"] else RED
            self.label(scroll_frame, f"{r['student_name']} ({r['student_id']})：{r['selected_option']}{is_right_text}", 10, right_color).pack(anchor="w", pady=2)

        tk.Button(p, text="关闭窗口", command=detail_win.destroy, bg=BLUE, fg="#FFFFFF", relief="flat", font=("Segoe UI", 10, "bold"), width=12, height=2).pack(pady=(12, 0))

        detail_win.update_idletasks()
        w = detail_win.winfo_width()
        h = detail_win.winfo_height()
        extra_w = detail_win.winfo_screenwidth() - w
        extra_h = detail_win.winfo_screenheight() - h
        detail_win.geometry(f"+{int(extra_w/2)}+{int(extra_h/2)}")

    def draw_word_cloud(self, canvas, responses):
        import random
        import math
        word_freqs = {}
        for r in responses:
            word = r["selected_option"].strip()
            if word:
                word_freqs[word] = word_freqs.get(word, 0) + 1
        
        # 获取实际渲染尺寸
        canvas.update_idletasks()
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        if canvas_width <= 1:
            try:
                canvas_width = int(canvas.cget("width"))
            except ValueError:
                canvas_width = 400
        if canvas_height <= 1:
            try:
                canvas_height = int(canvas.cget("height"))
            except ValueError:
                canvas_height = 250
                
        if not word_freqs:
            canvas.delete("all")
            canvas.create_text(canvas_width / 2, canvas_height / 2, text="暂无学生提交词语", font=("Segoe UI", 12), fill=MUTED, anchor="center")
            return
            
        freq_list = sorted(word_freqs.items(), key=lambda x: x[1], reverse=True)
        max_f = freq_list[0][1]
        min_f = freq_list[-1][1]
        
        canvas.delete("all")
        
        placed_boxes = []
        center_x = canvas_width / 2
        center_y = canvas_height / 2
        
        for word, freq in freq_list:
            font_size = int(10 + (24 - 10) * (freq - min_f) / (max_f - min_f)) if max_f != min_f else 16
            text_w = len(word) * font_size * 0.9 + 12
            text_h = font_size + 8
            
            placed = False
            # 从中心向外螺旋式搜索可用位置
            for attempt in range(100):
                radius_x = max(10, (canvas_width - text_w - 30) / 2)
                radius_y = max(10, (canvas_height - text_h - 30) / 2)
                
                # 范围随尝试次数增加而逐渐扩大
                factor = (attempt / 100.0) ** 0.5
                angle = random.uniform(0, 2 * math.pi)
                dist_factor = random.uniform(0, factor)
                
                dx = dist_factor * radius_x * math.cos(angle)
                dy = dist_factor * radius_y * math.sin(angle)
                
                x = int(center_x + dx - text_w / 2)
                y = int(center_y + dy + text_h / 2)
                
                # 约束在画布边界内
                x = max(15, min(x, canvas_width - int(text_w) - 15))
                y = max(15 + int(text_h), min(y, canvas_height - 15))
                
                overlap = False
                for bx, by, bw, bh in placed_boxes:
                    if not (x + text_w < bx or x > bx + bw or y - text_h > by or y < by - bh):
                        overlap = True
                        break
                        
                if not overlap:
                    import colorsys
                    hue = random.randint(0, 360)
                    r_val, g_val, b_val = colorsys.hls_to_rgb(hue / 360.0, 0.5, 0.65)
                    color = f"#{int(r_val*255):02x}{int(g_val*255):02x}{int(b_val*255):02x}"
                    canvas.create_text(x + text_w/2, y - text_h/2, text=word, font=("Segoe UI", font_size, "bold"), fill=color, anchor="center")
                    placed_boxes.append((x, y, text_w, text_h))
                    placed = True
                    break
                    
            if not placed:
                import colorsys
                hue = random.randint(0, 360)
                r_val, g_val, b_val = colorsys.hls_to_rgb(hue / 360.0, 0.5, 0.65)
                color = f"#{int(r_val*255):02x}{int(g_val*255):02x}{int(b_val*255):02x}"
                # 实在放不下时，降级放在中心区域的随机位置
                rx = random.randint(int(center_x - 50), int(center_x + 50))
                ry = random.randint(int(center_y - 50), int(center_y + 50))
                rx = max(15, min(rx, canvas_width - 15))
                ry = max(15, min(ry, canvas_height - 15))
                canvas.create_text(rx, ry, text=word, font=("Segoe UI", font_size, "bold"), fill=color, anchor="center")

    def show_student_interaction(self):
        p = self.scroll_screen()
        self.nav_header(p, "课堂互动答题", self.show_student)
        
        sid = self.user["student_id"]
        
        active = self.db.one(
            """SELECT i.*, c.name course_name FROM classroom_interactions i
               JOIN courses c ON c.id = i.course_id
               WHERE i.status = 'active'
               AND (
                   instr(',' || replace(replace(c.class_name, '，', ','), ' ', '') || ',', ',' || (SELECT class_name FROM students WHERE id = ?) || ',') > 0
                   OR
                   EXISTS (SELECT 1 FROM course_enrollments ce WHERE ce.course_id = i.course_id AND ce.student_id = ?)
               )
               LIMIT 1""",
            (sid, sid)
        )
        
        if not active:
            c = self.card(p)
            self.label(c, "😴 暂无正在进行的课堂互动", 13, MUTED, "bold").pack(anchor="center", pady=30)
            self.label(c, "当老师在课堂发起互动或答题时，您会在此处看到题目，请耐心等待。", 10, MUTED).pack(anchor="center", pady=(0, 20))
            return

        c = self.card(p)
        self.label(c, f"📢 课程【{active['course_name']}】的课堂互动", 13, BLUE, "bold").pack(anchor="w", pady=(0, 8))
        self.label(c, f"问题：{active['question']}", 12, TEXT, "bold").pack(anchor="w", pady=4)
        
        type_names = {
            "vote": "普通投票",
            "single_choice": "单选题",
            "multi_choice": "多选题",
            "true_false": "判断题",
            "word_cloud": "词云互动"
        }
        self.label(c, f"题型：{type_names.get(active['type'], active['type'])}", 10, MUTED).pack(anchor="w", pady=2)

        response = self.db.one(
            "SELECT * FROM interaction_responses WHERE interaction_id=? AND student_id=?",
            (active["id"], sid)
        )

        if response:
            self.label(c, "✅ 您已提交回答", 12, GREEN, "bold").pack(anchor="w", pady=(12, 4))
            self.label(c, f"您的提交：{response['selected_option']}", 11, TEXT).pack(anchor="w", pady=2)
            
            if active["correct_answer"] and active["type"] in ("single_choice", "multi_choice", "true_false"):
                is_user_correct = response["is_correct"] == 1
                result_text = f"正确答案：{active['correct_answer']}"
                result_color = GREEN
                
                feedback_str = "🎉 回答正确！" if is_user_correct else "❌ 回答错误！"
                feedback_color = GREEN if is_user_correct else RED
                
                res_frame = tk.Frame(c, bg=CARD)
                res_frame.pack(fill="x", pady=6)
                self.label(res_frame, result_text, 11, result_color, "bold").pack(side="left")
                self.label(res_frame, feedback_str, 11, feedback_color, "bold").pack(side="left", padx=15)
            
            if active["type"] != "word_cloud":
                self.label(c, "📊 当前实时统计：", 11, BLUE, "bold").pack(anchor="w", pady=(12, 4))
                responses = self.db.all("SELECT * FROM interaction_responses WHERE interaction_id=?", (active["id"],))
                
                import json
                options = []
                if active["options"]:
                    try:
                        options = json.loads(active["options"])
                    except Exception:
                        options = [x.strip() for x in active["options"].split(",") if x.strip()]
                
                counts = {opt: 0 for opt in options}
                for r in responses:
                    ans = r["selected_option"]
                    for opt in options:
                        opt_code = opt.split(".")[0].strip()
                        if opt_code in [x.strip() for x in ans.split(",")]:
                            counts[opt] += 1

                total = len(responses)
                for opt in options:
                    count = counts[opt]
                    pct = (count / total * 100) if total > 0 else 0
                    
                    row = tk.Frame(c, bg=CARD)
                    row.pack(fill="x", pady=4)
                    
                    opt_code = opt.split(".")[0].strip()
                    is_correct_opt = active["correct_answer"] and opt_code in [x.strip() for x in active["correct_answer"].split(",")]
                    fg_color = GREEN if is_correct_opt else TEXT
                    bold_weight = "bold" if is_correct_opt else "normal"
                    
                    self.label(row, f"{opt} ({count}人)", 10, fg_color, bold_weight).pack(anchor="w")
                    
                    bar_bg = tk.Frame(row, bg="#E5E5EA", height=12)
                    bar_bg.pack(fill="x", pady=(2, 6))
                    
                    bar_color = GREEN if is_correct_opt else BLUE
                    bar_fill = tk.Frame(bar_bg, bg=bar_color, height=12)
                    bar_fill.place(relwidth=(pct/100.0), relx=0, rely=0)
            else:
                self.label(c, "☁️ 词云互动暂不支持在学生端直接查看词云图形，请留意老师的投屏。", 10, MUTED).pack(anchor="w", pady=8)
                
            return

        import json
        options = []
        if active["options"]:
            try:
                options = json.loads(active["options"])
            except Exception:
                options = [x.strip() for x in active["options"].split(",") if x.strip()]

        if active["type"] in ("vote", "single_choice"):
            self.label(c, "请选择一个选项：", 11, TEXT, "bold").pack(anchor="w", pady=(12, 4))
            sel_var = tk.StringVar()
            for opt in options:
                opt_code = opt.split(".")[0].strip()
                rbtn = tk.Radiobutton(c, text=opt, variable=sel_var, value=opt_code, bg=CARD, fg=TEXT, activebackground=CARD, font=("Segoe UI", 11))
                rbtn.pack(anchor="w", pady=4)
                
            def submit_single():
                ans = sel_var.get()
                if not ans:
                    messagebox.showwarning("提示", "请先选择一个选项")
                    return
                is_correct = 1 if (active["correct_answer"] and ans == active["correct_answer"]) else 0
                t = now_text()
                self.db.execute(
                    """INSERT OR REPLACE INTO interaction_responses (interaction_id, student_id, selected_option, is_correct, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (active["id"], sid, ans, is_correct, t)
                )
                self.db.log(self.user["username"], "submit_interaction_response", active["id"])
                self.db.execute(
                    "UPDATE notifications SET is_read=1 WHERE recipient=? AND category='interaction'",
                    (sid,)
                )
                messagebox.showinfo("成功", "回答已提交！")
                self.show_student_interaction()

            self.button(c, "提交回答", submit_single, BLUE)

        elif active["type"] == "true_false":
            self.label(c, "请选择：", 11, TEXT, "bold").pack(anchor="w", pady=(12, 4))
            sel_var = tk.StringVar()
            for opt in ["对", "错"]:
                rbtn = tk.Radiobutton(c, text=opt, variable=sel_var, value=opt, bg=CARD, fg=TEXT, activebackground=CARD, font=("Segoe UI", 11))
                rbtn.pack(anchor="w", pady=4)
                
            def submit_tf():
                ans = sel_var.get()
                if not ans:
                    messagebox.showwarning("提示", "请选择对或错")
                    return
                is_correct = 1 if (active["correct_answer"] and ans == active["correct_answer"]) else 0
                t = now_text()
                self.db.execute(
                    """INSERT OR REPLACE INTO interaction_responses (interaction_id, student_id, selected_option, is_correct, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (active["id"], sid, ans, is_correct, t)
                )
                self.db.log(self.user["username"], "submit_interaction_response", active["id"])
                self.db.execute(
                    "UPDATE notifications SET is_read=1 WHERE recipient=? AND category='interaction'",
                    (sid,)
                )
                messagebox.showinfo("成功", "回答已提交！")
                self.show_student_interaction()

            self.button(c, "提交回答", submit_tf, BLUE)

        elif active["type"] == "multi_choice":
            self.label(c, "请选择（可多选）：", 11, TEXT, "bold").pack(anchor="w", pady=(12, 4))
            chk_vars = {}
            for opt in options:
                opt_code = opt.split(".")[0].strip()
                v = tk.BooleanVar()
                chk_vars[opt_code] = v
                chk = tk.Checkbutton(c, text=opt, variable=v, bg=CARD, fg=TEXT, activebackground=CARD, font=("Segoe UI", 11))
                chk.pack(anchor="w", pady=4)
                
            def submit_multi():
                sel = [k for k, v in chk_vars.items() if v.get()]
                if not sel:
                    messagebox.showwarning("提示", "请至少勾选一个选项")
                    return
                sel.sort()
                ans = ",".join(sel)
                
                is_correct = 0
                if active["correct_answer"]:
                    correct_sorted = sorted([x.strip() for x in active["correct_answer"].split(",")])
                    if sel == correct_sorted:
                        is_correct = 1
                
                t = now_text()
                self.db.execute(
                    """INSERT OR REPLACE INTO interaction_responses (interaction_id, student_id, selected_option, is_correct, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (active["id"], sid, ans, is_correct, t)
                )
                self.db.log(self.user["username"], "submit_interaction_response", active["id"])
                self.db.execute(
                    "UPDATE notifications SET is_read=1 WHERE recipient=? AND category='interaction'",
                    (sid,)
                )
                messagebox.showinfo("成功", "回答已提交！")
                self.show_student_interaction()

            self.button(c, "提交回答", submit_multi, BLUE)

        elif active["type"] == "word_cloud":
            self.label(c, "请输入当前感受或主题关键词（限15字内）：", 11, TEXT, "bold").pack(anchor="w", pady=(12, 4))
            
            entry_frame = tk.Frame(c, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
            entry_frame.pack(fill="x", pady=8)
            wc_entry = tk.Entry(entry_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), insertbackground=TEXT, bd=0)
            wc_entry.pack(fill="x", padx=12, pady=8)
            
            def submit_wc():
                word = wc_entry.get().strip()
                if not word:
                    messagebox.showwarning("提示", "请输入关键词")
                    return
                if len(word) > 15:
                    messagebox.showwarning("提示", "关键词长度不能超过 15 个字")
                    return
                
                t = now_text()
                self.db.execute(
                    """INSERT OR REPLACE INTO interaction_responses (interaction_id, student_id, selected_option, is_correct, created_at)
                       VALUES (?, ?, ?, 0, ?)""",
                    (active["id"], sid, word, t)
                )
                self.db.log(self.user["username"], "submit_interaction_response", active["id"])
                self.db.execute(
                    "UPDATE notifications SET is_read=1 WHERE recipient=? AND category='interaction'",
                    (sid,)
                )
                messagebox.showinfo("成功", "关键词已成功提交到词云！")
                self.show_student_interaction()

            self.button(c, "提交词云词条", submit_wc, BLUE)

    def show_student_feedback(self):
        p = self.scroll_screen()
        self.nav_header(p, "给老师留言反馈", self.show_student)

        sid = self.user["student_id"]
        
        self.db.execute(
            "UPDATE notifications SET is_read=1 WHERE recipient=? AND category='feedback'",
            (sid,)
        )

        c = self.card(p)
        self.label(c, "💬 给老师留言反馈", 13, BLUE, "bold").pack(anchor="w", pady=(0, 8))

        self.label(c, "关联课程", 10, MUTED).pack(anchor="w")
        all_courses = self.db.all("SELECT * FROM courses ORDER BY is_active DESC, id DESC")
        courses = [c for c in all_courses if self.db.is_student_enrolled(sid, c["id"])]
        course_map = {f"{r['id']} · {r['name']}": r["id"] for r in courses}
        course_options = list(course_map.keys())
        course_var = tk.StringVar()
        if course_options:
            course_var.set(course_options[0])
        course_cb = ttk.Combobox(c, textvariable=course_var, values=course_options, state="readonly")
        course_cb.pack(fill="x", ipady=4, pady=4)

        self.label(c, "反馈类别", 10, MUTED).pack(anchor="w", pady=(6, 0))
        categories = ["课堂疑问", "建议意见", "系统问题", "其他"]
        cat_var = tk.StringVar(value=categories[0])
        cat_cb = ttk.Combobox(c, textvariable=cat_var, values=categories, state="readonly")
        cat_cb.pack(fill="x", ipady=4, pady=4)

        self.label(c, "反馈内容", 10, MUTED).pack(anchor="w", pady=(6, 0))
        content_frame = tk.Frame(c, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
        content_frame.pack(fill="x", pady=4)
        content_text = tk.Text(content_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), height=4, bd=0, wrap="word")
        content_text.pack(fill="x", padx=12, pady=8)

        def submit_feedback():
            cnt = content_text.get("1.0", tk.END).strip()
            if not cnt:
                messagebox.showwarning("提示", "请输入反馈内容")
                return
            if not course_var.get():
                messagebox.showwarning("提示", "您没有选修任何课程，无法留言反馈")
                return
            cid = course_map[course_var.get()]
            cat = cat_var.get()
            t = now_text()
            
            self.db.execute(
                """INSERT INTO teacher_feedbacks (student_id, course_id, category, content, status, created_at)
                   VALUES (?, ?, ?, ?, 'unread', ?)""",
                (sid, cid, cat, cnt, t)
            )
            self.db.log(self.user["username"], "submit_feedback", cnt[:20])
            
            messagebox.showinfo("成功", "您的反馈已发送给老师！")
            self.show_student_feedback()

        self.button(c, "提交留言反馈", submit_feedback, BLUE)

        self.show_student_feedback_history(p, sid)

    def show_student_feedback_history(self, parent, student_id):
        c = self.card(parent, padx=6, pady=6)
        self.label(c, "📋 我的留言记录", 13, TEXT, "bold").pack(anchor="w", pady=(0, 6))

        feedbacks = self.db.all(
            """SELECT f.*, c.name course_name FROM teacher_feedbacks f
               JOIN courses c ON c.id=f.course_id
               WHERE f.student_id=? ORDER BY f.created_at DESC""",
            (student_id,)
        )

        if not feedbacks:
            self.label(c, "暂无留言记录", 10, MUTED).pack(anchor="w", pady=4)
            return

        for f in feedbacks:
            f_box = tk.Frame(c, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
            f_box.pack(fill="x", pady=4, ipady=6, ipadx=8)
            
            title_text = f"【{f['category']}】{f['course_name']} · {f['created_at'][5:16]}"
            status_text = "已回复" if f["status"] == "replied" else "未回复"
            status_color = GREEN if f["status"] == "replied" else ORANGE
            
            hdr = tk.Frame(f_box, bg=CARD)
            hdr.pack(fill="x", padx=4)
            self.label(hdr, title_text, 10, MUTED).pack(side="left")
            self.label(hdr, status_text, 10, status_color, "bold").pack(side="right")
            
            self.label(f_box, f["content"], 11, TEXT).pack(anchor="w", padx=4, pady=4)
            if f["reply"]:
                reply_frame = tk.Frame(f_box, bg="#F2F2F7", padx=8, pady=6)
                reply_frame.pack(fill="x", padx=4, pady=(4, 0))
                self.label(reply_frame, f"老师回复 ({f['replied_at'][5:16]})：", 10, BLUE, "bold").pack(anchor="w")
                self.label(reply_frame, f["reply"], 10, TEXT).pack(anchor="w", pady=(2, 0))

    def show_teacher_feedback(self):
        p = self.scroll_screen()
        self.nav_header(p, "学生留言反馈", self.show_teacher)

        c = self.card(p)
        self.label(c, "💬 学生留言列表 (双击留言进行回复)", 13, TEXT, "bold").pack(anchor="w", pady=(0, 6))

        filter_var = tk.StringVar(value="all")
        
        def reload_list():
            for item in tree.get_children():
                tree.delete(item)
            
            mode = filter_var.get()
            sql = """SELECT f.*, s.name student_name, c.name course_name FROM teacher_feedbacks f
                     JOIN students s ON s.id=f.student_id
                     JOIN courses c ON c.id=f.course_id"""
            params = []
            if mode == "unread":
                sql += " WHERE f.status='unread'"
            elif mode == "replied":
                sql += " WHERE f.status='replied'"
            sql += " ORDER BY f.created_at DESC"
            
            rows = self.db.all(sql, tuple(params))
            for r in rows:
                status_name = "未回复" if r["status"] == "unread" else "已回复"
                tree.insert(
                    "", "end", iid=str(r["id"]),
                    values=(
                        r["created_at"][5:16] if len(r["created_at"]) >= 16 else r["created_at"],
                        r["student_name"],
                        r["course_name"],
                        r["category"],
                        r["content"],
                        status_name
                    )
                )

        seg_frame = tk.Frame(c, bg=CARD)
        seg_frame.pack(fill="x", pady=6)

        tk.Radiobutton(seg_frame, text="全部", variable=filter_var, value="all", command=reload_list, bg=CARD, fg=TEXT, activebackground=CARD).pack(side="left", padx=10)
        tk.Radiobutton(seg_frame, text="未回复", variable=filter_var, value="unread", command=reload_list, bg=CARD, fg=TEXT, activebackground=CARD).pack(side="left", padx=10)
        tk.Radiobutton(seg_frame, text="已回复", variable=filter_var, value="replied", command=reload_list, bg=CARD, fg=TEXT, activebackground=CARD).pack(side="left", padx=10)

        cols = ("date", "student", "course", "category", "content", "status")
        grid_frame = tk.Frame(c, bg=CARD)
        grid_frame.pack(fill="both", expand=True)
        grid_frame.columnconfigure(0, weight=1)
        grid_frame.rowconfigure(0, weight=1)

        tree = ttk.Treeview(grid_frame, columns=cols, show="headings", height=14)
        for col, text, w in [("date", "日期", 100), ("student", "学生", 70), ("course", "课程", 90), ("category", "类型", 70), ("content", "留言内容", 170), ("status", "状态", 60)]:
            tree.heading(col, text=text)
            tree.column(col, width=w, minwidth=w, anchor="center", stretch=True)

        ybar = ttk.Scrollbar(grid_frame, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(grid_frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")

        def on_double_click(e):
            item = tree.focus()
            if item:
                self.show_feedback_detail_dialog(int(item))
                
        tree.bind("<Double-1>", on_double_click)
        reload_list()

    def show_feedback_detail_dialog(self, feedback_id):
        detail_win = tk.Toplevel(self)
        detail_win.title("留言详情与回复")
        detail_win.geometry("460x500")
        detail_win.configure(bg=BG)
        detail_win.transient(self)
        detail_win.grab_set()

        f = self.db.one(
            """SELECT f.*, s.name student_name, s.class_name, c.name course_name FROM teacher_feedbacks f
               JOIN students s ON s.id=f.student_id
               JOIN courses c ON c.id=f.course_id
               WHERE f.id=?""",
            (feedback_id,)
        )
        if not f:
            detail_win.destroy()
            return

        p = tk.Frame(detail_win, bg=BG)
        p.pack(fill="both", expand=True, padx=16, pady=16)

        self.label(p, "💬 留言详细内容", 14, TEXT, "bold").pack(anchor="w", pady=(0, 10))

        card_info = tk.Frame(p, bg=CARD, highlightthickness=1, highlightbackground=BORDER, padx=12, pady=12)
        card_info.pack(fill="x", pady=4)
        
        self.label(card_info, f"学生：{f['student_name']} ({f['student_id']}) · {f['class_name']}", 11, TEXT, "bold").pack(anchor="w", pady=2)
        self.label(card_info, f"课程：{f['course_name']} | 类别：{f['category']}", 10, MUTED).pack(anchor="w", pady=2)
        self.label(card_info, f"时间：{f['created_at']}", 10, MUTED).pack(anchor="w", pady=2)
        
        content_box = tk.Label(card_info, text=f["content"], bg=CARD, fg=TEXT, font=("Segoe UI", 11), justify="left", wraplength=400)
        content_box.pack(anchor="w", pady=(10, 4))

        if f["status"] == "replied":
            reply_card = tk.Frame(p, bg=CARD, highlightthickness=1, highlightbackground=BORDER, padx=12, pady=12)
            reply_card.pack(fill="x", pady=12)
            self.label(reply_card, f"已于 {f['replied_at']} 回复：", 11, GREEN, "bold").pack(anchor="w")
            self.label(reply_card, f["reply"], 11, TEXT, justify="left", wraplength=400).pack(anchor="w", pady=(6, 0))
            
            tk.Button(p, text="关闭", command=detail_win.destroy, bg=BLUE, fg="#FFFFFF", relief="flat", font=("Segoe UI", 10, "bold"), width=10).pack(pady=(12, 0))
        else:
            self.label(p, "✍️ 输入回复内容", 11, BLUE, "bold").pack(anchor="w", pady=(12, 4))
            
            reply_frame = tk.Frame(p, bg="#FFFFFF", highlightthickness=1, highlightbackground=BORDER)
            reply_frame.pack(fill="x", pady=4)
            reply_text = tk.Text(reply_frame, relief="flat", bg="#FFFFFF", fg=TEXT, font=("Segoe UI", 11), height=5, bd=0, wrap="word")
            reply_text.pack(fill="x", padx=12, pady=8)
            reply_text.focus_set()

            def submit_reply():
                reply_val = reply_text.get("1.0", tk.END).strip()
                if not reply_val:
                    messagebox.showwarning("提示", "请输入回复内容")
                    return
                t = now_text()
                self.db.execute(
                    "UPDATE teacher_feedbacks SET reply=?, status='replied', replied_at=? WHERE id=?",
                    (reply_val, t, feedback_id)
                )
                self.db.log(self.user["username"], "reply_feedback", reply_val[:20])
                
                self.db.send_notification(
                    recipient=f["student_id"],
                    title="您的留言收到回复了",
                    content=f"您关于【{f['course_name']}】的留言收到了老师的回复：{reply_val}",
                    category="feedback"
                )
                
                messagebox.showinfo("成功", "已成功提交回复！")
                detail_win.destroy()
                self.show_teacher_feedback()

            btn_frame = tk.Frame(p, bg=BG)
            btn_frame.pack(fill="x", pady=12)
            
            tk.Button(btn_frame, text="提交回复", command=submit_reply, bg=BLUE, fg="#FFFFFF", relief="flat", font=("Segoe UI", 10, "bold"), width=12, height=2).pack(side="left", padx=4)
            tk.Button(btn_frame, text="取消", command=detail_win.destroy, bg=CARD, fg=TEXT, relief="flat", font=("Segoe UI", 10), width=10, height=2).pack(side="left", padx=4)

        detail_win.update_idletasks()
        w = detail_win.winfo_width()
        h = detail_win.winfo_height()
        extra_w = detail_win.winfo_screenwidth() - w
        extra_h = detail_win.winfo_screenheight() - h
        detail_win.geometry(f"+{int(extra_w/2)}+{int(extra_h/2)}")


if __name__ == "__main__":
    try:
        app = App()
        app.mainloop()
    except Exception as exc:
        messagebox.showerror("系统错误", str(exc))
        raise
