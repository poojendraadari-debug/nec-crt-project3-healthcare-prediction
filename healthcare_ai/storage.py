from __future__ import annotations

import hashlib
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import data


DB_PATH = Path(__file__).resolve().parent.parent / "hospital.db"
UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"


def get_connection() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt_bytes = bytes.fromhex(salt) if salt else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 100_000)
    return salt_bytes.hex(), digest.hex()


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL,
            password_salt TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            doctor_name TEXT NOT NULL,
            department TEXT NOT NULL,
            slot TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            document_type TEXT NOT NULL,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            notes TEXT,
            created_at TEXT NOT NULL
        );
        """
    )


def initialize_database() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    connection = get_connection()
    try:
        _ensure_schema(connection)
        seed_users = [
            ("admin", "Admin User", "Admin", "admin123"),
            ("doctor", "Dr. Sample", "Doctor", "doctor123"),
            ("patient", "Patient Demo", "Patient", "patient123"),
        ]
        for username, full_name, role, password in seed_users:
            cursor = connection.execute("SELECT 1 FROM users WHERE username = ?", (username,))
            if cursor.fetchone() is None:
                salt, password_hash = _hash_password(password)
                connection.execute(
                    """
                    INSERT INTO users (username, full_name, role, password_salt, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (username, full_name, role, salt, password_hash, datetime.utcnow().isoformat()),
                )

        cursor = connection.execute("SELECT COUNT(*) FROM appointments")
        if cursor.fetchone()[0] == 0:
            seed_appointments = data.get_appointments()
            for _, row in seed_appointments.iterrows():
                connection.execute(
                    """
                    INSERT INTO appointments (patient_name, doctor_name, department, slot, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["Patient"],
                        row["Doctor"],
                        row["Department"],
                        row["Slot"],
                        row["Status"],
                        datetime.utcnow().isoformat(),
                    ),
                )
        connection.commit()
    finally:
        connection.close()


def create_user(username: str, full_name: str, role: str, password: str) -> bool:
    connection = get_connection()
    try:
        _ensure_schema(connection)
        salt, password_hash = _hash_password(password)
        try:
            connection.execute(
                """
                INSERT INTO users (username, full_name, role, password_salt, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (username.strip(), full_name.strip(), role.strip(), salt, password_hash, datetime.utcnow().isoformat()),
            )
            connection.commit()
            return True
        except sqlite3.IntegrityError:
            return False
    finally:
        connection.close()


def authenticate_user(username: str, password: str) -> dict[str, str] | None:
    connection = get_connection()
    try:
        _ensure_schema(connection)
        row = connection.execute(
            "SELECT username, full_name, role, password_salt, password_hash FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
        if row is None:
            return None
        _, digest = _hash_password(password, row["password_salt"])
        if digest != row["password_hash"]:
            return None
        return {"username": row["username"], "full_name": row["full_name"], "role": row["role"]}
    finally:
        connection.close()


def get_users_dataframe() -> pd.DataFrame:
    connection = get_connection()
    try:
        _ensure_schema(connection)
        rows = connection.execute(
            "SELECT username, full_name, role, created_at FROM users ORDER BY created_at DESC"
        ).fetchall()
        return pd.DataFrame([tuple(row) for row in rows], columns=["Username", "Full Name", "Role", "Created At"])
    finally:
        connection.close()


def get_appointments_dataframe() -> pd.DataFrame:
    connection = get_connection()
    try:
        _ensure_schema(connection)
        rows = connection.execute(
            "SELECT patient_name, doctor_name, department, slot, status, created_at FROM appointments ORDER BY id DESC"
        ).fetchall()
        return pd.DataFrame([tuple(row) for row in rows], columns=["Patient", "Doctor", "Department", "Slot", "Status", "Created At"])
    finally:
        connection.close()


def create_appointment(patient_name: str, doctor_name: str, department: str, slot: str, status: str = "Pending") -> None:
    connection = get_connection()
    try:
        _ensure_schema(connection)
        connection.execute(
            """
            INSERT INTO appointments (patient_name, doctor_name, department, slot, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (patient_name.strip(), doctor_name.strip(), department.strip(), slot.strip(), status, datetime.utcnow().isoformat()),
        )
        connection.commit()
    finally:
        connection.close()


def appointment_summary() -> dict[str, float]:
    appointments = get_appointments_dataframe()
    if appointments.empty:
        return {"Appointments": 0.0, "Pending": 0.0, "Approved": 0.0}
    return {
        "Appointments": float(len(appointments)),
        "Pending": float((appointments["Status"] == "Pending").sum()),
        "Approved": float((appointments["Status"] == "Approved").sum()),
    }


def save_uploaded_document(patient_name: str, document_type: str, uploaded_file, notes: str = "") -> bool:
    connection = get_connection()
    try:
        _ensure_schema(connection)
        safe_name = uploaded_file.name.replace(" ", "_")
        stored_name = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{safe_name}"
        stored_path = UPLOAD_DIR / stored_name
        with open(stored_path, "wb") as file_handle:
            file_handle.write(uploaded_file.getbuffer())
        connection.execute(
            """
            INSERT INTO documents (patient_name, document_type, file_name, file_path, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (patient_name.strip(), document_type.strip(), uploaded_file.name, str(stored_path), notes.strip(), datetime.utcnow().isoformat()),
        )
        connection.commit()
        return True
    finally:
        connection.close()


def get_documents_dataframe() -> pd.DataFrame:
    connection = get_connection()
    try:
        _ensure_schema(connection)
        rows = connection.execute(
            "SELECT patient_name, document_type, file_name, file_path, notes, created_at FROM documents ORDER BY id DESC"
        ).fetchall()
        return pd.DataFrame(
            [tuple(row) for row in rows],
            columns=["Patient", "Document Type", "File Name", "Stored Path", "Notes", "Created At"],
        )
    finally:
        connection.close()
