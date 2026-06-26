"""
Smart Attendance System — Flask Application
app.py  |  Python 3.11+  |  SQLite + Flask
"""

import csv
import io
import os
import random
import secrets
import string
import threading
from datetime import datetime, timedelta
from functools import wraps

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
    make_response,
    send_from_directory,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from smart_ai import SmartAISystem, retrain_model

# ──────────────────────────────────────────────────────────────────────────────
# App Configuration
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "smart-attendance-secret-key-2024")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "attendance.db")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
VIDEO_FOLDER = os.path.join(BASE_DIR, "videos")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4"}
MAX_VIDEO_SIZE = 400 * 1024 * 1024  # 400 MB

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["VIDEO_FOLDER"] = VIDEO_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 400 * 1024 * 1024  # 400 MB for video uploads

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VIDEO_FOLDER, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Database helpers (raw sqlite3 — no ORM dependency)
# ──────────────────────────────────────────────────────────────────────────────

import sqlite3


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Create all tables and seed default admin accounts."""
    with get_db() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS admins (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                username  TEXT UNIQUE NOT NULL,
                password  TEXT NOT NULL,
                name      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS teachers (
                teacher_id      TEXT PRIMARY KEY,
                teacher_name    TEXT NOT NULL,
                designation     TEXT,
                department      TEXT NOT NULL,
                subject         TEXT NOT NULL,
                semester        TEXT NOT NULL,
                email           TEXT,
                phone           TEXT,
                profile_picture TEXT,
                password        TEXT NOT NULL,
                created_at      TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS students (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no         TEXT UNIQUE NOT NULL,
                name            TEXT NOT NULL,
                email           TEXT UNIQUE NOT NULL,
                phone           TEXT,
                department      TEXT NOT NULL,
                semester        TEXT NOT NULL,
                password        TEXT NOT NULL,
                date_of_birth   TEXT,
                gender          TEXT,
                address         TEXT,
                guardian_name   TEXT,
                guardian_phone  TEXT,
                video_filename  TEXT,
                status          TEXT DEFAULT 'approved',
                created_at      TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no     TEXT NOT NULL,
                subject     TEXT NOT NULL,
                department  TEXT NOT NULL,
                semester    TEXT NOT NULL,
                date        TEXT NOT NULL,
                teacher_id  TEXT NOT NULL,
                status      TEXT NOT NULL CHECK(status IN ('present','absent')),
                created_at  TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS invites (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                token       TEXT UNIQUE NOT NULL,
                department  TEXT,
                semester    TEXT,
                used        INTEGER DEFAULT 0,
                used_by     TEXT,
                expires_at  TEXT NOT NULL,
                created_at  TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS student_liveness_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no     TEXT NOT NULL,
                task        TEXT NOT NULL,
                completed_at TEXT DEFAULT (datetime('now')),
                UNIQUE(roll_no, task)
            );
            """
        )

        # Seed admin accounts
        admin_seeds = [
            ("swati",   "swati",   "Swati"),
            ("benjo",   "benjo",   "Benjo"),
            ("noren",   "noren",   "Noren"),
            ("sarjana", "sarjana", "Sarjana"),
        ]
        for uname, pwd, display in admin_seeds:
            existing = db.execute(
                "SELECT id FROM admins WHERE username = ?", (uname,)
            ).fetchone()
            if not existing:
                db.execute(
                    "INSERT INTO admins (username, password, name) VALUES (?, ?, ?)",
                    (uname, generate_password_hash(pwd), display),
                )

        db.commit()

    # Import teachers from CSV
    import_teachers_from_csv()


def import_teachers_from_csv():
    """Import teachers from Teachers.csv into the database."""
    csv_path = os.path.join(BASE_DIR, "Teachers.csv")
    if not os.path.exists(csv_path):
        return

    with get_db() as db:
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            imported = 0
            for row in reader:
                teacher_id = row.get('Teacher_ID', '').strip()
                teacher_name = row.get('Teacher_Name', '').strip()
                phone = row.get('Phone', '').strip()
                department = row.get('Department', '').strip()
                designation = row.get('Desigination', '').strip()
                subject = row.get('Subject', '').strip()
                semester = row.get('Semester', '').strip()
                password_raw = row.get('Password', '').strip()
                email = row.get('Email', '').strip()

                if not teacher_id or not teacher_name:
                    continue

                # Check if teacher already exists
                existing = db.execute(
                    "SELECT teacher_id FROM teachers WHERE teacher_id = ?", (teacher_id,)
                ).fetchone()

                if not existing:
                    # Store password as hash
                    hashed_pw = generate_password_hash(str(password_raw))
                    db.execute(
                        """INSERT INTO teachers
                           (teacher_id, teacher_name, designation, department, subject, semester, email, phone, password)
                           VALUES (?,?,?,?,?,?,?,?,?)""",
                        (teacher_id, teacher_name, designation, department, subject, semester, email, phone, hashed_pw),
                    )
                    imported += 1

            db.commit()
    print(f"[CSV Import] Imported {imported} teachers from Teachers.csv")


# ──────────────────────────────────────────────────────────────────────────────
# Auth decorators
# ──────────────────────────────────────────────────────────────────────────────


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "admin_id" not in session:
            flash("Please log in as admin.", "warning")
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)
    return decorated


def teacher_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "teacher_id" not in session:
            flash("Please log in as teacher.", "warning")
            return redirect(url_for("teacher_login"))
        return f(*args, **kwargs)
    return decorated


def student_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "student_id" not in session:
            flash("Please log in as student.", "warning")
            return redirect(url_for("student_login"))
        return f(*args, **kwargs)
    return decorated


# ──────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────────────────────────────────────


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def allowed_video(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS


def generate_token(length=32):
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def get_attendance_percentage(roll_no, subject=None):
    with get_db() as db:
        if subject:
            # Total = all sessions held for this subject (unique dates)
            total = db.execute(
                "SELECT COUNT(DISTINCT date) FROM attendance WHERE subject=?",
                (subject,),
            ).fetchone()[0]
            present = db.execute(
                "SELECT COUNT(*) FROM attendance WHERE roll_no=? AND subject=? AND status='present'",
                (roll_no, subject),
            ).fetchone()[0]
        else:
            total = db.execute(
                "SELECT COUNT(*) FROM attendance WHERE roll_no=?", (roll_no,)
            ).fetchone()[0]
            present = db.execute(
                "SELECT COUNT(*) FROM attendance WHERE roll_no=? AND status='present'",
                (roll_no,),
            ).fetchone()[0]
    if total == 0:
        return 0
    return round((present / total) * 100)

app.jinja_env.globals["get_attendance_percentage"] = get_attendance_percentage


# ──────────────────────────────────────────────────────────────────────────────
# Public routes
# ──────────────────────────────────────────────────────────────────────────────


@app.route("/")
def home():
    return render_template("home.html", now=datetime.utcnow())


# ──────────────────────────────────────────────────────────────────────────────
# Admin routes
# ──────────────────────────────────────────────────────────────────────────────


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if "admin_id" in session:
        return redirect(url_for("admin_dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_db() as db:
            admin = db.execute(
                "SELECT * FROM admins WHERE username = ?", (username,)
            ).fetchone()
        if admin and check_password_hash(admin["password"], password):
            session["admin_id"] = admin["id"]
            session["admin_name"] = admin["name"]
            session["admin_username"] = admin["username"]
            flash(f"Welcome back, {admin['name']}!", "success")
            return redirect(url_for("admin_dashboard"))
        flash("Invalid username or password.", "danger")
    return render_template("admin_login.html")


@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_id", None)
    session.pop("admin_name", None)
    session.pop("admin_username", None)
    flash("Logged out successfully.", "info")
    return redirect(url_for("admin_login"))


@app.route("/admin/dashboard", methods=["GET", "POST"])
@admin_required
def admin_dashboard():
    with get_db() as db:
        total_teachers = db.execute("SELECT COUNT(*) FROM teachers").fetchone()[0]
        total_students = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        total_departments = db.execute(
            "SELECT COUNT(DISTINCT department) FROM teachers"
        ).fetchone()[0]
        total_subjects = db.execute(
            "SELECT COUNT(DISTINCT subject) FROM teachers"
        ).fetchone()[0]
        recent_teachers = db.execute(
            "SELECT * FROM teachers ORDER BY created_at DESC LIMIT 5"
        ).fetchall()
    stats = {
        "total_teachers": total_teachers,
        "total_students": total_students,
        "total_departments": total_departments,
        "total_subjects": total_subjects,
    }
    return render_template(
        "admin_dashboard.html",
        stats=stats,
        recent_teachers=recent_teachers,
        admin_name=session.get("admin_name"),
    )


# ── Admin Teachers ──────────────────────────────────────────────────────────────


@app.route("/admin/teachers", methods=["GET", "POST"])
@admin_required
def admin_teachers():
    search = request.args.get("search", "").strip()
    with get_db() as db:
        if search:
            teachers = db.execute(
                """SELECT * FROM teachers
                   WHERE teacher_name LIKE ? OR department LIKE ? OR subject LIKE ?
                   ORDER BY created_at DESC""",
                (f"%{search}%", f"%{search}%", f"%{search}%"),
            ).fetchall()
        else:
            teachers = db.execute(
                "SELECT * FROM teachers ORDER BY created_at DESC"
            ).fetchall()
    return render_template(
        "admin_teachers.html",
        teachers=teachers,
        search=search,
        admin_name=session.get("admin_name"),
    )


@app.route("/admin/teachers/add", methods=["GET", "POST"])
@admin_required
def admin_add_teacher():
    if request.method == "POST":
        teacher_id = request.form.get("teacher_id", "").strip()
        teacher_name = request.form.get("teacher_name", "").strip()
        designation = request.form.get("designation", "").strip()
        department = request.form.get("department", "").strip()
        subject = request.form.get("subject", "").strip()
        semester = request.form.get("semester", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "").strip()

        if not all([teacher_id, teacher_name, department, subject, semester, password]):
            flash("Please fill all required fields.", "danger")
            return render_template("admin_teacher_form.html", teacher=None, admin_name=session.get("admin_name"))

        profile_picture = None
        if "profile_picture" in request.files:
            file = request.files["profile_picture"]
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(f"{teacher_id}_{file.filename}")
                file.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))
                profile_picture = filename

        try:
            with get_db() as db:
                db.execute(
                    """INSERT INTO teachers
                       (teacher_id, teacher_name, designation, department, subject, semester, email, phone, profile_picture, password)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (teacher_id, teacher_name, designation, department, subject, semester,
                     email, phone, profile_picture, generate_password_hash(password)),
                )
                db.commit()
            flash(f"Teacher {teacher_name} added successfully.", "success")
            return redirect(url_for("admin_teachers"))
        except sqlite3.IntegrityError:
            flash("Teacher ID already exists.", "danger")

    return render_template("admin_teacher_form.html", teacher=None, admin_name=session.get("admin_name"))


@app.route("/admin/teachers/edit/<teacher_id>", methods=["GET", "POST"])
@admin_required
def admin_edit_teacher(teacher_id):
    with get_db() as db:
        teacher = db.execute(
            "SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)
        ).fetchone()
    if not teacher:
        flash("Teacher not found.", "danger")
        return redirect(url_for("admin_teachers"))

    if request.method == "POST":
        teacher_name = request.form.get("teacher_name", "").strip()
        designation = request.form.get("designation", "").strip()
        department = request.form.get("department", "").strip()
        subject = request.form.get("subject", "").strip()
        semester = request.form.get("semester", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        new_password = request.form.get("password", "").strip()

        profile_picture = teacher["profile_picture"]
        if "profile_picture" in request.files:
            file = request.files["profile_picture"]
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(f"{teacher_id}_{file.filename}")
                file.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))
                profile_picture = filename

        with get_db() as db:
            if new_password:
                db.execute(
                    """UPDATE teachers SET teacher_name=?, designation=?, department=?, subject=?,
                       semester=?, email=?, phone=?, profile_picture=?, password=?
                       WHERE teacher_id=?""",
                    (teacher_name, designation, department, subject, semester, email, phone,
                     profile_picture, generate_password_hash(new_password), teacher_id),
                )
            else:
                db.execute(
                    """UPDATE teachers SET teacher_name=?, designation=?, department=?, subject=?,
                       semester=?, email=?, phone=?, profile_picture=?
                       WHERE teacher_id=?""",
                    (teacher_name, designation, department, subject, semester, email, phone,
                     profile_picture, teacher_id),
                )
            db.commit()
        flash("Teacher updated successfully.", "success")
        return redirect(url_for("admin_teachers"))

    return render_template("admin_teacher_form.html", teacher=teacher, admin_name=session.get("admin_name"))


@app.route("/admin/teachers/delete/<teacher_id>", methods=["POST"])
@admin_required
def admin_delete_teacher(teacher_id):
    with get_db() as db:
        db.execute("DELETE FROM teachers WHERE teacher_id = ?", (teacher_id,))
        db.commit()
    flash("Teacher deleted.", "info")
    return redirect(url_for("admin_teachers"))


# ── Admin Students ──────────────────────────────────────────────────────────────


@app.route("/admin/students", methods=["GET", "POST"])
@admin_required
def admin_students():
    search = request.args.get("search", "").strip()
    dept_filter = request.args.get("department", "").strip()
    sem_filter = request.args.get("semester", "").strip()

    with get_db() as db:
        query = "SELECT * FROM students WHERE 1=1"
        params = []
        if search:
            query += " AND (name LIKE ? OR roll_no LIKE ? OR email LIKE ?)"
            params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])
        if dept_filter:
            query += " AND department = ?"
            params.append(dept_filter)
        if sem_filter:
            query += " AND semester = ?"
            params.append(sem_filter)
        query += " ORDER BY created_at DESC"
        students = db.execute(query, params).fetchall()

        departments = [r[0] for r in db.execute(
            "SELECT DISTINCT department FROM students ORDER BY department"
        ).fetchall()]
        semesters = [r[0] for r in db.execute(
            "SELECT DISTINCT semester FROM students ORDER BY semester"
        ).fetchall()]

    students_with_att = []
    for s in students:
        pct = get_attendance_percentage(s["roll_no"])
        students_with_att.append({"student": s, "attendance_pct": pct})

    return render_template(
        "admin_students.html",
        students_with_att=students_with_att,
        departments=departments,
        semesters=semesters,
        search=search,
        dept_filter=dept_filter,
        sem_filter=sem_filter,
        admin_name=session.get("admin_name"),
    )


# ── Admin Attendance ──────────────────────────────────────────────────────────────


@app.route("/admin/attendance", methods=["GET", "POST"])
@admin_required
def admin_attendance():
    roll_no = request.args.get("roll_no", "").strip()
    department = request.args.get("department", "").strip()
    semester = request.args.get("semester", "").strip()
    subject = request.args.get("subject", "").strip()

    with get_db() as db:
        query = "SELECT * FROM attendance WHERE 1=1"
        params = []
        if roll_no:
            query += " AND roll_no LIKE ?"
            params.append(f"%{roll_no}%")
        if department:
            query += " AND department = ?"
            params.append(department)
        if semester:
            query += " AND semester = ?"
            params.append(semester)
        if subject:
            query += " AND subject LIKE ?"
            params.append(f"%{subject}%")
        query += " ORDER BY date DESC, created_at DESC LIMIT 500"
        records = db.execute(query, params).fetchall()

        total = len(records)
        present = sum(1 for r in records if r["status"] == "present")
        absent = total - present

        departments = [r[0] for r in db.execute(
            "SELECT DISTINCT department FROM attendance ORDER BY department"
        ).fetchall()]
        semesters = [r[0] for r in db.execute(
            "SELECT DISTINCT semester FROM attendance ORDER BY semester"
        ).fetchall()]

    return render_template(
        "admin_attendance.html",
        records=records,
        total=total,
        present=present,
        absent=absent,
        departments=departments,
        semesters=semesters,
        filters={"roll_no": roll_no, "department": department, "semester": semester, "subject": subject},
        admin_name=session.get("admin_name"),
    )


@app.route("/admin/attendance/export")
@admin_required
def admin_attendance_export():
    roll_no = request.args.get("roll_no", "").strip()
    department = request.args.get("department", "").strip()
    semester = request.args.get("semester", "").strip()
    subject = request.args.get("subject", "").strip()

    with get_db() as db:
        query = "SELECT * FROM attendance WHERE 1=1"
        params = []
        if roll_no:
            query += " AND roll_no LIKE ?"
            params.append(f"%{roll_no}%")
        if department:
            query += " AND department = ?"
            params.append(department)
        if semester:
            query += " AND semester = ?"
            params.append(semester)
        if subject:
            query += " AND subject LIKE ?"
            params.append(f"%{subject}%")
        query += " ORDER BY date DESC"
        records = db.execute(query, params).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Roll No", "Subject", "Department", "Semester", "Date", "Teacher ID", "Status"])
    for r in records:
        writer.writerow([r["roll_no"], r["subject"], r["department"], r["semester"], r["date"], r["teacher_id"], r["status"]])

    response = make_response(output.getvalue())
    response.headers["Content-Disposition"] = "attachment; filename=attendance_records.csv"
    response.headers["Content-Type"] = "text/csv"
    return response


# ── Admin Invites ──────────────────────────────────────────────────────────────


@app.route("/admin/invites", methods=["GET", "POST"])
@admin_required
def admin_invites():
    with get_db() as db:
        invites = db.execute("SELECT * FROM invites ORDER BY created_at DESC").fetchall()
    now = datetime.utcnow()
    invites_data = []
    for inv in invites:
        expires_at = datetime.fromisoformat(inv["expires_at"]) if inv["expires_at"] else None
        is_expired = expires_at and now > expires_at
        invites_data.append({"invite": inv, "is_expired": is_expired})
    return render_template(
        "admin_invites.html",
        invites_data=invites_data,
        admin_name=session.get("admin_name"),
    )


@app.route("/admin/invites/generate", methods=["POST"])
@admin_required
def admin_generate_invite():
    department = request.form.get("department", "").strip() or None
    semester = request.form.get("semester", "").strip() or None
    token = generate_token()
    expires_at = (datetime.utcnow() + timedelta(days=7)).isoformat()
    with get_db() as db:
        db.execute(
            "INSERT INTO invites (token, department, semester, expires_at) VALUES (?,?,?,?)",
            (token, department, semester, expires_at),
        )
        db.commit()
    flash(f"Invite link generated! Token: {token}", "success")
    return redirect(url_for("admin_invites"))


# ──────────────────────────────────────────────────────────────────────────────
# Teacher routes
# ──────────────────────────────────────────────────────────────────────────────


@app.route("/teacher/login", methods=["GET", "POST"])
def teacher_login():
    if "teacher_id" in session:
        return redirect(url_for("teacher_dashboard"))
    if request.method == "POST":
        teacher_id = request.form.get("teacher_id", "").strip()
        password = request.form.get("password", "")
        with get_db() as db:
            teacher = db.execute(
                "SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)
            ).fetchone()
        if teacher and check_password_hash(teacher["password"], password):
            session["teacher_id"] = teacher["teacher_id"]
            session["teacher_name"] = teacher["teacher_name"]
            session["teacher_dept"] = teacher["department"]
            flash(f"Welcome, {teacher['teacher_name']}!", "success")
            return redirect(url_for("teacher_dashboard"))
        flash("Invalid Teacher ID or password. Please check your credentials.", "danger")
    return render_template("teacher_login.html")


@app.route("/teacher/logout")
def teacher_logout():
    session.pop("teacher_id", None)
    session.pop("teacher_name", None)
    session.pop("teacher_dept", None)
    flash("Logged out successfully.", "info")
    return redirect(url_for("teacher_login"))


@app.route("/teacher/dashboard", methods=["GET", "POST"])
@teacher_required
def teacher_dashboard():
    teacher_id = session["teacher_id"]
    with get_db() as db:
        teacher = db.execute(
            "SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)
        ).fetchone()
        students = db.execute(
            "SELECT * FROM students WHERE department=? AND semester=? AND status='approved' ORDER BY name",
            (teacher["department"], teacher["semester"]),
        ).fetchall()
        recent_sessions = db.execute(
            """SELECT date, subject, COUNT(*) as total,
               SUM(CASE WHEN status='present' THEN 1 ELSE 0 END) as present
               FROM attendance WHERE teacher_id=?
               GROUP BY date, subject ORDER BY date DESC LIMIT 10""",
            (teacher_id,),
        ).fetchall()
        total_classes = db.execute(
            "SELECT COUNT(DISTINCT date||subject) FROM attendance WHERE teacher_id=?",
            (teacher_id,),
        ).fetchone()[0]
        total_present = db.execute(
            "SELECT COUNT(*) FROM attendance WHERE teacher_id=? AND status='present'",
            (teacher_id,),
        ).fetchone()[0]
        total_records = db.execute(
            "SELECT COUNT(*) FROM attendance WHERE teacher_id=?",
            (teacher_id,),
        ).fetchone()[0]
    avg_attendance = round((total_present / total_records) * 100) if total_records > 0 else 0
    return render_template(
        "teacher_dashboard.html",
        teacher=teacher,
        students=students,
        recent_sessions=recent_sessions,
        total_classes=total_classes,
        avg_attendance=avg_attendance,
        total_students=len(students),
        active_page="dashboard",
    )


@app.route("/teacher/profile", methods=["GET", "POST"])
@teacher_required
def teacher_profile():
    teacher_id = session["teacher_id"]
    with get_db() as db:
        teacher = db.execute(
            "SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)
        ).fetchone()
        total_classes = db.execute(
            "SELECT COUNT(DISTINCT date||subject) FROM attendance WHERE teacher_id=?",
            (teacher_id,),
        ).fetchone()[0]
        total_students_taught = db.execute(
            "SELECT COUNT(DISTINCT roll_no) FROM attendance WHERE teacher_id=?",
            (teacher_id,),
        ).fetchone()[0]

    edit_mode = request.args.get("edit") == "1"

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        designation = request.form.get("designation", "").strip()
        department = request.form.get("department", "").strip()
        subject = request.form.get("subject", "").strip()
        semester = request.form.get("semester", "").strip()
        new_password = request.form.get("new_password", "").strip()
        current_password = request.form.get("current_password", "").strip()

        if not all([name, email, department, subject, semester]):
            flash("Name, Email, Department, Subject and Semester are required.", "danger")
            return render_template("teacher_profile.html", teacher=teacher,
                                   total_classes=total_classes,
                                   total_students_taught=total_students_taught,
                                   edit_mode=True)

        if not current_password or not check_password_hash(teacher["password"], current_password):
            flash("Current password is required and must be correct to save changes.", "danger")
            return render_template("teacher_profile.html", teacher=teacher,
                                   total_classes=total_classes,
                                   total_students_taught=total_students_taught,
                                   edit_mode=True)

        password_hash = generate_password_hash(new_password) if new_password else teacher["password"]

        with get_db() as db:
            db.execute(
                """UPDATE teachers SET teacher_name=?, email=?, phone=?, designation=?,
                   department=?, subject=?, semester=?, password=? WHERE teacher_id=?""",
                (name, email, phone, designation, department, subject, semester,
                 password_hash, teacher_id),
            )
            db.commit()

        session["teacher_name"] = name
        session["teacher_dept"] = department
        flash("Profile updated successfully!", "success")
        return redirect(url_for("teacher_profile"))

    return render_template(
        "teacher_profile.html",
        teacher=teacher,
        total_classes=total_classes,
        total_students_taught=total_students_taught,
        edit_mode=edit_mode,
        active_page="profile",
    )


@app.route("/api/teacher/verify-password", methods=["POST"])
@teacher_required
def teacher_verify_password():
    data = request.get_json(silent=True)
    if not data or "password" not in data:
        return jsonify({"success": False})
    teacher_id = session["teacher_id"]
    with get_db() as db:
        teacher = db.execute("SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)).fetchone()
    if teacher and check_password_hash(teacher["password"], data["password"]):
        return jsonify({"success": True})
    return jsonify({"success": False})


@app.route("/teacher/students", methods=["GET", "POST"])
@teacher_required
def teacher_students():
    teacher_id = session["teacher_id"]
    with get_db() as db:
        teacher = db.execute(
            "SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)
        ).fetchone()
        students = db.execute(
            "SELECT * FROM students WHERE department=? AND semester=? AND status='approved' ORDER BY name",
            (teacher["department"], teacher["semester"]),
        ).fetchall()
    students_with_att = []
    for s in students:
        pct = get_attendance_percentage(s["roll_no"], teacher["subject"])
        students_with_att.append({"student": s, "attendance_pct": pct})
    return render_template(
        "teacher_students.html",
        teacher=teacher,
        students_with_att=students_with_att,
        active_page="students",
    )


@app.route("/teacher/attendance", methods=["GET", "POST"])
@teacher_required
def teacher_mark_attendance():
    teacher_id = session["teacher_id"]
    with get_db() as db:
        teacher = db.execute(
            "SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)
        ).fetchone()
        students = db.execute(
            "SELECT * FROM students WHERE department=? AND semester=? AND status='approved' ORDER BY name",
            (teacher["department"], teacher["semester"]),
        ).fetchall()

    if request.method == "POST":
        date = request.form.get("date", datetime.today().strftime("%Y-%m-%d"))
        subject = request.form.get("subject", teacher["subject"])
        with get_db() as db:
            existing = db.execute(
                "SELECT id FROM attendance WHERE teacher_id=? AND date=? AND subject=? LIMIT 1",
                (teacher_id, date, subject),
            ).fetchone()
            if existing:
                flash(f"Attendance for {subject} on {date} already marked.", "warning")
            else:
                for student in students:
                    status = request.form.get(f"status_{student['roll_no']}", "absent")
                    db.execute(
                        """INSERT INTO attendance (roll_no, subject, department, semester, date, teacher_id, status)
                           VALUES (?,?,?,?,?,?,?)""",
                        (student["roll_no"], subject, teacher["department"],
                         teacher["semester"], date, teacher_id, status),
                    )
                db.commit()
                flash(f"Attendance marked for {len(students)} students on {date}.", "success")
                return redirect(url_for("teacher_dashboard"))

    today = datetime.today().strftime("%Y-%m-%d")
    return render_template(
        "teacher_mark_attendance.html",
        teacher=teacher,
        students=students,
        today=today,
        active_page="attendance",
    )


@app.route("/teacher/attendance/mark-present", methods=["POST"])
@teacher_required
def teacher_mark_face_present():
    """API: mark a single student present in real-time via face recognition.
    Only inserts a 'present' record — no absent records are created."""
    teacher_id = session["teacher_id"]
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "message": "No data received"}), 400

    date = data.get("date", datetime.today().strftime("%Y-%m-%d"))
    subject = data.get("subject", "")
    roll_no = data.get("roll_no", "")
    status = data.get("status", "present")  # 'present' or 'fraud'

    if not roll_no:
        return jsonify({"success": False, "message": "Missing roll_no"}), 400

    with get_db() as db:
        teacher = db.execute(
            "SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)
        ).fetchone()

        # Verify student belongs to this teacher's class
        student = db.execute(
            "SELECT * FROM students WHERE roll_no=? AND department=? AND semester=? AND status='approved'",
            (roll_no, teacher["department"], teacher["semester"]),
        ).fetchone()
        if not student:
            return jsonify({"success": False, "message": "Student not found in this class"}), 404

        # Check if already marked for this session
        existing = db.execute(
            "SELECT id FROM attendance WHERE roll_no=? AND teacher_id=? AND date=? AND subject=? AND (status='present' OR status='fraud')",
            (roll_no, teacher_id, date, subject),
        ).fetchone()
        if existing:
            return jsonify({"success": False, "message": "Already marked"}), 200

        # Insert record
        db.execute(
            """INSERT INTO attendance (roll_no, subject, department, semester, date, teacher_id, status)
               VALUES (?,?,?,?,?,?,?)""",
            (roll_no, subject, teacher["department"], teacher["semester"], date, teacher_id, status),
        )
        db.commit()

    label = "marked present" if status == "present" else "marked FRAUD"
    return jsonify({"success": True, "message": f"{student['name']} {label}"})


@app.route("/teacher/attendance/export-csv")
@teacher_required
def teacher_attendance_export_csv():
    """Export attendance records as CSV for the logged-in teacher."""
    teacher_id = session["teacher_id"]
    date_from = request.args.get("from", "")
    date_to = request.args.get("to", "")
    with get_db() as db:
        query = "SELECT * FROM attendance WHERE teacher_id=?"
        params = [teacher_id]
        if date_from:
            query += " AND date >= ?"
            params.append(date_from)
        if date_to:
            query += " AND date <= ?"
            params.append(date_to)
        query += " ORDER BY date DESC, roll_no ASC"
        records = db.execute(query, params).fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Roll No", "Student Name", "Subject", "Department", "Semester", "Date", "Status"])
    for r in records:
        with get_db() as db2:
            student = db2.execute(
                "SELECT name FROM students WHERE roll_no=?", (r["roll_no"],)
            ).fetchone()
        name = student["name"] if student else "Unknown"
        writer.writerow([r["roll_no"], name, r["subject"], r["department"], r["semester"], r["date"], r["status"]])
    resp = make_response(output.getvalue())
    resp.headers["Content-Disposition"] = "attachment; filename=attendance_report.csv"
    resp.headers["Content-Type"] = "text/csv"
    return resp


@app.route("/teacher/reports", methods=["GET", "POST"])
@teacher_required
def teacher_reports():
    teacher_id = session["teacher_id"]
    with get_db() as db:
        teacher = db.execute(
            "SELECT * FROM teachers WHERE teacher_id = ?", (teacher_id,)
        ).fetchone()
        sessions_data = db.execute(
            """SELECT date, subject, COUNT(*) as total,
               SUM(CASE WHEN status='present' THEN 1 ELSE 0 END) as present,
               SUM(CASE WHEN status='fraud' THEN 1 ELSE 0 END) as fraud
               FROM attendance WHERE teacher_id=?
               GROUP BY date, subject ORDER BY date DESC""",
            (teacher_id,),
        ).fetchall()
        students = db.execute(
            "SELECT * FROM students WHERE department=? AND semester=? AND status='approved' ORDER BY name",
            (teacher["department"], teacher["semester"]),
        ).fetchall()

    students_report = []
    for s in students:
        pct = get_attendance_percentage(s["roll_no"], teacher["subject"])
        students_report.append({"student": s, "attendance_pct": pct})

    fraud_records = db.execute(
        """SELECT a.date, a.roll_no, a.subject, COALESCE(s.name,'Unknown') as student_name
           FROM attendance a LEFT JOIN students s ON a.roll_no=s.roll_no
           WHERE a.teacher_id=? AND a.status='fraud'
           ORDER BY a.date DESC, a.roll_no ASC""",
        (teacher_id,),
    ).fetchall()

    return render_template(
        "teacher_reports.html",
        teacher=teacher,
        sessions_data=sessions_data,
        students_report=students_report,
        fraud_records=fraud_records,
        active_page="reports",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Student routes
# ──────────────────────────────────────────────────────────────────────────────


@app.route("/student/login", methods=["GET", "POST"])
def student_login():
    if "student_id" in session:
        return redirect(url_for("student_dashboard"))
    if request.method == "POST":
        roll_no = request.form.get("roll_no", "").strip()
        password = request.form.get("password", "")
        with get_db() as db:
            student = db.execute(
                "SELECT * FROM students WHERE roll_no = ?", (roll_no,)
            ).fetchone()
        if student and check_password_hash(student["password"], password):
            session["student_id"] = student["id"]
            session["student_roll"] = student["roll_no"]
            session["student_name"] = student["name"]
            flash(f"Welcome, {student['name']}!", "success")
            return redirect(url_for("student_dashboard"))
        flash("Invalid Roll No or password.", "danger")
    return render_template("student_login.html")


@app.route("/student/logout")
def student_logout():
    session.pop("student_id", None)
    session.pop("student_roll", None)
    session.pop("student_name", None)
    flash("Logged out successfully.", "info")
    return redirect(url_for("student_login"))


@app.route("/student/register", methods=["GET", "POST"])
def student_register():
    """Open registration — no invite token required."""
    if request.method == "POST":
        step = request.form.get("step", "1")

        if step == "1":
            # Basic info step
            roll_no = request.form.get("roll_no", "").strip()
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip()
            phone = request.form.get("phone", "").strip()
            department = request.form.get("department", "").strip()
            semester = request.form.get("semester", "").strip()
            password = request.form.get("password", "").strip()
            confirm_password = request.form.get("confirm_password", "").strip()

            if not all([roll_no, name, email, department, semester, password]):
                flash("Please fill all required fields.", "danger")
                return render_template("student_register.html", step=1)

            if password != confirm_password:
                flash("Passwords do not match.", "danger")
                return render_template("student_register.html", step=1)

            # Check duplicates
            with get_db() as db:
                existing = db.execute(
                    "SELECT id FROM students WHERE roll_no=? OR email=?", (roll_no, email)
                ).fetchone()
            if existing:
                flash("Roll No or Email already registered.", "danger")
                return render_template("student_register.html", step=1)

            # Store in session for step 2
            session["reg_data"] = {
                "roll_no": roll_no, "name": name, "email": email,
                "phone": phone, "department": department, "semester": semester,
                "password": password
            }
            return render_template("student_register.html", step=2, reg_data=session["reg_data"])

        elif step == "2":
            # Bio data + video upload step
            reg_data = session.get("reg_data")
            if not reg_data:
                flash("Session expired. Please start registration again.", "warning")
                return redirect(url_for("student_register"))

            date_of_birth = request.form.get("date_of_birth", "").strip()
            gender = request.form.get("gender", "").strip()
            address = request.form.get("address", "").strip()
            guardian_name = request.form.get("guardian_name", "").strip()
            guardian_phone = request.form.get("guardian_phone", "").strip()

            video = request.files.get("video")
            if not video or not video.filename:
                flash("Face video upload is required.", "danger")
                return render_template("student_register.html", step=2, reg_data=reg_data)
            if not allowed_video(video.filename):
                flash("Only MP4 video files are allowed.", "danger")
                return render_template("student_register.html", step=2, reg_data=reg_data)
            safe_name = secure_filename(f"{reg_data['roll_no']}_{video.filename}")
            video_path = os.path.join(app.config["VIDEO_FOLDER"], safe_name)
            video_filename = safe_name

            try:
                video.save(video_path)
                with get_db() as db:
                    db.execute(
                        """INSERT INTO students
                           (roll_no, name, email, phone, department, semester, password,
                            date_of_birth, gender, address, guardian_name, guardian_phone, video_filename)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            reg_data["roll_no"], reg_data["name"], reg_data["email"],
                            reg_data["phone"], reg_data["department"], reg_data["semester"],
                            generate_password_hash(reg_data["password"]),
                            date_of_birth, gender, address, guardian_name, guardian_phone,
                            video_filename
                        ),
                    )
                    db.commit()
                session.pop("reg_data", None)
                # Extract face data immediately so student is recognized right away
                try:
                    from smart_ai import quick_add_student
                    quick_add_student(video_path, reg_data["roll_no"])
                except Exception as e:
                    print(f"[REG] quick_add_student error: {e}")
                # Full retrain in background for cleanup
                threading.Thread(target=retrain_model, daemon=True).start()
                flash("Registration successful! You can now log in.", "success")
                return redirect(url_for("student_login"))
            except sqlite3.IntegrityError:
                flash("Roll No or Email already registered.", "danger")
                return render_template("student_register.html", step=2, reg_data=reg_data)
            except Exception as e:
                print(f"[REG] registration error: {e}")
                flash("Registration failed due to a server error. Please try again.", "danger")
                return render_template("student_register.html", step=2, reg_data=reg_data)

    return render_template("student_register.html", step=1)


# Keep old invite-based route for backward compatibility
@app.route("/student/register/<token>", methods=["GET", "POST"])
def student_register_invite(token):
    with get_db() as db:
        invite = db.execute("SELECT * FROM invites WHERE token = ?", (token,)).fetchone()
    if not invite:
        flash("Invalid invite link.", "danger")
        return redirect(url_for("home"))
    now = datetime.utcnow()
    expires_at = datetime.fromisoformat(invite["expires_at"]) if invite["expires_at"] else None
    if invite["used"] or (expires_at and now > expires_at):
        flash("This invite link has expired or already been used.", "danger")
        return redirect(url_for("home"))

    if request.method == "POST":
        roll_no = request.form.get("roll_no", "").strip()
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        department = request.form.get("department", invite["department"] or "").strip()
        semester = request.form.get("semester", invite["semester"] or "").strip()
        password = request.form.get("password", "").strip()
        if not all([roll_no, name, email, department, semester, password]):
            flash("Please fill all required fields.", "danger")
            return render_template("student_register.html", step=1, invite=invite, token=token)
        try:
            with get_db() as db:
                db.execute(
                    """INSERT INTO students (roll_no, name, email, phone, department, semester, password)
                       VALUES (?,?,?,?,?,?,?)""",
                    (roll_no, name, email, phone, department, semester, generate_password_hash(password)),
                )
                db.execute("UPDATE invites SET used=1, used_by=? WHERE token=?", (roll_no, token))
                db.commit()
            flash("Registration successful! You can now log in.", "success")
            return redirect(url_for("student_login"))
        except sqlite3.IntegrityError:
            flash("Roll No or Email already registered.", "danger")
    return render_template("student_register.html", step=1, invite=invite, token=token)


@app.route("/student/profile", methods=["GET", "POST"])
@student_required
def student_profile():
    roll_no = session["student_roll"]
    with get_db() as db:
        student = db.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,)).fetchone()

    edit_mode = request.args.get("edit") == "1"

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        department = request.form.get("department", "").strip()
        semester = request.form.get("semester", "").strip()
        date_of_birth = request.form.get("date_of_birth", "").strip()
        gender = request.form.get("gender", "").strip()
        address = request.form.get("address", "").strip()
        guardian_name = request.form.get("guardian_name", "").strip()
        guardian_phone = request.form.get("guardian_phone", "").strip()
        new_password = request.form.get("new_password", "").strip()
        current_password = request.form.get("current_password", "").strip()

        if not all([name, email, department, semester]):
            flash("Name, Email, Department and Semester are required.", "danger")
            return render_template("student_profile.html", student=student, edit_mode=True)

        # Require current password for any save
        if not current_password or not check_password_hash(student["password"], current_password):
            flash("Current password is required and must be correct to save changes.", "danger")
            return render_template("student_profile.html", student=student, edit_mode=True)

        if new_password:
            password_hash = generate_password_hash(new_password)
        else:
            password_hash = student["password"]

        # Handle video re-upload
        video = request.files.get("video")
        video_filename = student["video_filename"]
        if video and video.filename:
            if not allowed_video(video.filename):
                flash("Only MP4 video files are allowed.", "danger")
                return render_template("student_profile.html", student=student, edit_mode=True)
            safe_name = secure_filename(f"{roll_no}_{video.filename}")
            video_path = os.path.join(app.config["VIDEO_FOLDER"], safe_name)
            video.save(video_path)
            if student["video_filename"]:
                old_path = os.path.join(app.config["VIDEO_FOLDER"], student["video_filename"])
                try:
                    if os.path.exists(old_path):
                        os.remove(old_path)
                except Exception:
                    pass
            video_filename = safe_name

        with get_db() as db:
            db.execute(
                """UPDATE students SET name=?, email=?, phone=?, department=?, semester=?,
                   date_of_birth=?, gender=?, address=?, guardian_name=?, guardian_phone=?,
                   password=?, video_filename=? WHERE roll_no=?""",
                (name, email, phone, department, semester,
                 date_of_birth, gender, address, guardian_name, guardian_phone,
                 password_hash, video_filename, roll_no),
            )
            db.commit()

        session["student_name"] = name
        flash("Profile updated successfully!", "success")

        if video and video.filename:
            try:
                from smart_ai import quick_add_student
                quick_add_student(video_path, roll_no)
            except Exception as e:
                print(f"[REG] quick_add_student error: {e}")
            threading.Thread(target=retrain_model, daemon=True).start()

        return redirect(url_for("student_profile"))

    return render_template("student_profile.html", student=student, edit_mode=edit_mode)


@app.route("/api/student/verify-password", methods=["POST"])
@student_required
def student_verify_password():
    data = request.get_json(silent=True)
    if not data or "password" not in data:
        return jsonify({"success": False})
    roll_no = session["student_roll"]
    with get_db() as db:
        student = db.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,)).fetchone()
    if student and check_password_hash(student["password"], data["password"]):
        return jsonify({"success": True})
    return jsonify({"success": False})


@app.route("/student/dashboard", methods=["GET", "POST"])
@student_required
def student_dashboard():
    roll_no = session["student_roll"]
    with get_db() as db:
        student = db.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,)).fetchone()
        all_records = db.execute(
            "SELECT * FROM attendance WHERE roll_no = ? ORDER BY date DESC", (roll_no,)
        ).fetchall()
        recent_records = list(all_records[:10])

        # Subjects from teachers matching student's dept+sem
        teacher_subjects = db.execute(
            "SELECT DISTINCT subject FROM teachers WHERE department=? AND semester=? ORDER BY subject",
            (student["department"], student["semester"]),
        ).fetchall()

        # Attendance stats per subject
        att_raw = db.execute(
            """SELECT subject, COUNT(*) as total,
               SUM(CASE WHEN status='present' THEN 1 ELSE 0 END) as present
               FROM attendance WHERE roll_no=? GROUP BY subject""",
            (roll_no,),
        ).fetchall()
        att_map = {r["subject"]: {"total": r["total"], "present": r["present"]} for r in att_raw}

    subjects = []
    for row in teacher_subjects:
        subj = row["subject"]
        stats = att_map.get(subj, {"total": 0, "present": 0})
        pct = round((stats["present"] / stats["total"]) * 100) if stats["total"] > 0 else 0
        subjects.append({"subject": subj, "total": stats["total"], "present": stats["present"], "pct": pct})

    total = len(all_records)
    present = sum(1 for r in all_records if r["status"] == "present")
    overall_pct = round((present / total) * 100) if total > 0 else 0

    return render_template(
        "student_dashboard.html",
        student=student,
        subjects=subjects,
        recent_records=recent_records,
        total=total,
        present=present,
        overall_pct=overall_pct,
    )


# ──────────────────────────────────────────────────────────────────────────────
# AI-powered face detection & liveness API endpoints
# ──────────────────────────────────────────────────────────────────────────────


@app.route("/api/ai/health")
def ai_health():
    return jsonify({"ready": smart_ai.models_ready})


@app.route("/api/ai/detect-faces", methods=["POST"])
@teacher_required
def ai_detect_faces():
    """Detect, recognize faces, and check for fraud objects in a frame."""
    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "No image data"}), 400
    img = smart_ai.decode_image(data["image"])
    if img is None:
        return jsonify({"success": False, "error": "Invalid image"}), 400
    results = smart_ai.detect_and_recognize(img)
    return jsonify({"success": True, **results})


@app.route("/api/ai/check-liveness", methods=["POST"])
@teacher_required
def ai_check_liveness():
    """Run a specific liveness task with optional identity re-verification."""
    data = request.get_json(silent=True)
    if not data or "image" not in data or "task" not in data:
        return jsonify({"success": False, "error": "Missing image or task"}), 400
    img = smart_ai.decode_image(data["image"])
    if img is None:
        return jsonify({"success": False, "error": "Invalid image"}), 400
    result = smart_ai.check_liveness_task(img, data["task"], data.get("roll_no"))
    return jsonify({"success": True, **result})


@app.route("/api/ai/reset-liveness", methods=["POST"])
@teacher_required
def ai_reset_liveness():
    smart_ai.reset_liveness()
    return jsonify({"success": True})


ALL_LIVENESS_TASKS = ["look_left", "look_right", "look_up", "look_down", "blink_once", "blink_twice"]


@app.route("/api/ai/assign-liveness-tasks", methods=["POST"])
@teacher_required
def ai_assign_liveness_tasks():
    """Assign liveness tasks avoiding previously completed tasks."""
    data = request.get_json(silent=True)
    if not data or "roll_no" not in data:
        return jsonify({"success": False, "error": "Missing roll_no"}), 400
    roll_no = data["roll_no"]

    # Get tasks this student has already completed
    with get_db() as db:
        done = db.execute(
            "SELECT DISTINCT task FROM student_liveness_history WHERE roll_no=?",
            (roll_no,),
        ).fetchall()
    done_tasks = set(r["task"] for r in done)

    # Available tasks = all tasks minus completed ones
    available = [t for t in ALL_LIVENESS_TASKS if t not in done_tasks]

    # If all tasks exhausted, reset history and use full pool
    if not available:
        with get_db() as db:
            db.execute("DELETE FROM student_liveness_history WHERE roll_no=?", (roll_no,))
            db.commit()
        available = list(ALL_LIVENESS_TASKS)

    # Pick at most 2 tasks for this session
    import random
    random.shuffle(available)
    session_tasks = available[:2]

    return jsonify({"success": True, "tasks": session_tasks})


@app.route("/api/ai/complete-liveness-task", methods=["POST"])
@teacher_required
def ai_complete_liveness_task():
    """Record that a student completed a liveness task (prevents reuse)."""
    data = request.get_json(silent=True)
    if not data or "roll_no" not in data or "task" not in data:
        return jsonify({"success": False, "error": "Missing roll_no or task"}), 400
    with get_db() as db:
        try:
            db.execute(
                "INSERT OR IGNORE INTO student_liveness_history (roll_no, task) VALUES (?, ?)",
                (data["roll_no"], data["task"]),
            )
            db.commit()
        except Exception:
            pass
    return jsonify({"success": True})


# ──────────────────────────────────────────────────────────────────────────────
# Static file serving for uploads
# ──────────────────────────────────────────────────────────────────────────────


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/videos/<filename>")
def uploaded_video(filename):
    return send_from_directory(app.config["VIDEO_FOLDER"], filename)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def import_teachers_from_csv(csv_path=None):
    """Import/update teachers from Teachers.csv into the database."""
    import csv
    if csv_path is None:
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Teachers.csv")
    if not os.path.exists(csv_path):
        return
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = row["Teacher_ID"].strip()
            name = row["Teacher_Name"].strip()
            dept = row["Department"].strip()
            sem = row["Semester"].strip()
            subject = row["Subject"].strip()
            designation = row.get("Desigination", "").strip()
            email = row.get("Email", "").strip()
            phone = row.get("Phone", "").strip()
            pwd = row.get("Password", "1234").strip()
            with get_db() as db:
                existing = db.execute("SELECT * FROM teachers WHERE teacher_id=?", (tid,)).fetchone()
                if existing:
                    db.execute(
                        """UPDATE teachers SET teacher_name=?, designation=?, department=?,
                           subject=?, semester=?, email=?, phone=? WHERE teacher_id=?""",
                        (name, designation, dept, subject, sem, email, phone, tid),
                    )
                else:
                    from werkzeug.security import generate_password_hash
                    db.execute(
                        """INSERT INTO teachers (teacher_id, teacher_name, designation, department,
                           subject, semester, email, phone, password) VALUES (?,?,?,?,?,?,?,?,?)""",
                        (tid, name, designation, dept, subject, sem, email, phone,
                         generate_password_hash(pwd)),
                    )
                db.commit()

# Initialize DB when app starts (works for both `flask run` and direct execution)
with app.app_context():
    init_db()
    import_teachers_from_csv()

# Initialize AI subsystem
smart_ai = SmartAISystem()

@app.after_request
def add_security_headers(response):
    response.headers["Permissions-Policy"] = "camera=*, microphone=*, display-capture=*"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
