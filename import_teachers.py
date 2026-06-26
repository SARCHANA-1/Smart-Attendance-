"""One-click import: sync Teachers.csv into the database.
Run this anytime you update Teachers.csv:
    python import_teachers.py
"""
import sys, os, csv, sqlite3
from werkzeug.security import generate_password_hash

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendance.db")
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Teachers.csv")

if not os.path.exists(CSV_PATH):
    print(f"ERROR: {CSV_PATH} not found.")
    sys.exit(1)

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    count = 0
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

        existing = cur.execute("SELECT * FROM teachers WHERE teacher_id=?", (tid,)).fetchone()
        if existing:
            cur.execute(
                """UPDATE teachers SET teacher_name=?, designation=?, department=?,
                   subject=?, semester=?, email=?, phone=? WHERE teacher_id=?""",
                (name, designation, dept, subject, sem, email, phone, tid),
            )
        else:
            cur.execute(
                """INSERT INTO teachers (teacher_id, teacher_name, designation, department,
                   subject, semester, email, phone, password) VALUES (?,?,?,?,?,?,?,?,?)""",
                (tid, name, designation, dept, subject, sem, email, phone,
                 generate_password_hash(pwd)),
            )
        count += 1

conn.commit()
conn.close()
print(f"Imported/updated {count} teachers from Teachers.csv")
