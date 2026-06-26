# Smart Attendance System — AI-Powered Face Recognition

A complete academic attendance management system built with **Python Flask**, **SQLite**, and **Jinja2 HTML templates**. Features AI face recognition attendance, liveness detection, teacher portal with CSV import, and student registration with video upload.

## Quick Start

### 1. Install dependencies
```bash
pip install flask werkzeug
```

### 2. Run the application
```bash
python app.py
```
The app starts at **http://localhost:5000**

> **Note:** On first run, all teachers from `Teachers.csv` are automatically imported into the SQLite database with hashed passwords.

---

## Login Credentials

### Admin Accounts
| Username  | Password  |
|-----------|-----------|
| `swati`   | `swati`   |
| `benjo`   | `benjo`   |
| `noren`   | `noren`   |
| `sarjana` | `sarjana` |

### Teacher Accounts (from Teachers.csv)
| Teacher ID | Name                  | Password |
|------------|-----------------------|----------|
| `F001`     | Akangjungshi Jamir    | `1234`   |
| `F002`     | Imlitoshi Jamir       | `1234`   |
| `F003`     | Nore Kruse            | `1234`   |
| ... (32 teachers total — see Teachers.csv for all IDs and passwords) |

### Student Accounts
Students self-register at `/student/register` — no invite required.

---

## Features

### Landing Page (`/`)
- Professional dark AI-themed hero section with face recognition animation
- 3 portal cards: Teacher, Student, Admin
- Feature highlights: AI Face Recognition, Liveness Detection, Automated Records

### Teacher Portal (`/teacher/login`)
- **Login**: Teacher ID + Password (verified against CSV-imported SQLite records)
- **Dashboard**: Stats cards (students, classes, attendance %), recent sessions, class roster
- **Profile**: Real data from database — name, ID, email, phone, department, subject, semester
- **Attendance**: Face recognition camera module with liveness detection + manual entry fallback
  - Camera preview, face bounding boxes, liveness checks
  - Subject auto-filled from teacher profile; attendance linked to teacher ID
- **Students**: Class roster with attendance percentages
- **Reports**: Session history and per-student attendance summary
- **Sidebar**: Active page highlighting on all navigation items

### Student Portal (`/student/login`)
- **Register New Account** button (direct registration, no invite required)
- **2-Step Registration**:
  - Step 1: Roll number, name, email, phone, department, semester, password
  - Step 2: Bio data (DOB, gender, address, guardian) + face video upload
- **Video Upload**: MP4 only, max 1 minute, max 400 MB — saved to `uploads/` folder
  - Instructions: Turn left, right, up, down, smile, no mask, no spectacles

### Admin Portal (`/admin/login`)
- Dashboard with system-wide stats
- Manage teachers (add/edit/delete with profile pictures)
- View all students with attendance percentages
- Attendance records with filters and CSV export
- Generate invite links for students

---

## Database Schema

| Table       | Key Columns |
|-------------|-------------|
| `admins`    | id, username, password, name |
| `teachers`  | teacher_id (PK), teacher_name, designation, department, subject, semester, email, phone, password |
| `students`  | id, roll_no, name, email, department, semester, password, date_of_birth, gender, address, guardian_name, guardian_phone, video_filename |
| `attendance`| id, roll_no, subject, department, semester, date, teacher_id, status (present/absent) |
| `invites`   | id, token, department, semester, used, expires_at |

---

## Project Structure
```
smart-attendance/
├── app.py                          # Main Flask application
├── requirements.txt                # Python dependencies
├── Teachers.csv                    # Teacher data (auto-imported on startup)
├── attendance.db                   # SQLite database (auto-created)
├── uploads/                        # Student videos + profile pictures
├── templates/                      # All HTML templates
│   ├── home.html                   # Landing page
│   ├── dashboard_layout.html       # Shared sidebar layout
│   ├── teacher_login.html          # Teacher login
│   ├── teacher_dashboard.html      # Teacher dashboard
│   ├── teacher_profile.html        # Teacher profile (real DB data)
│   ├── teacher_mark_attendance.html # Face recognition attendance
│   ├── teacher_students.html       # Class roster
│   ├── teacher_reports.html        # Attendance reports
│   ├── student_login.html          # Student login + Register button
│   ├── student_register.html       # 2-step registration + video upload
│   ├── student_dashboard.html      # Student dashboard
│   ├── admin_login.html            # Admin login
│   ├── admin_dashboard.html        # Admin dashboard
│   ├── admin_teachers.html         # Teacher management
│   ├── admin_teacher_form.html     # Add/edit teacher
│   ├── admin_students.html         # Student management
│   ├── admin_attendance.html       # Attendance records
│   └── admin_invites.html          # Invite management
└── static/
    ├── css/style.css               # Dashboard stylesheet
    ├── css/home.css                # Landing page stylesheet
    └── js/main.js                  # Interactive JS
```

## Technology Stack
- **Backend**: Python 3.11+, Flask 3.x
- **Database**: SQLite (built-in `sqlite3` — no ORM)
- **Templates**: Jinja2 (Flask built-in)
- **Frontend**: Vanilla HTML/CSS/JS — no framework dependencies
- **Fonts**: Google Fonts (Inter + Plus Jakarta Sans)
