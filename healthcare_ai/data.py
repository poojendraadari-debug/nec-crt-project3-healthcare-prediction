from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HospitalSnapshot:
    patients: pd.DataFrame
    doctors: pd.DataFrame
    appointments: pd.DataFrame
    beds: pd.DataFrame
    staff: pd.DataFrame
    resources: pd.DataFrame
    reports: pd.DataFrame
    notifications: pd.DataFrame


def _rng(seed: int = 42) -> np.random.Generator:
    return np.random.default_rng(seed)


def _make_patient_row(index: int, rng: np.random.Generator) -> list[str | int]:
    first_names = ["Aarav", "Sara", "Riya", "Imran", "Neha", "Kabir", "Ananya", "Arjun", "Meera", "Vikram", "Naina", "Rohan"]
    last_names = ["Mehta", "Khan", "Sharma", "Ali", "Verma", "Kapoor", "Iyer", "Singh", "Nair", "Patel", "Das", "Chopra"]
    genders = ["Male", "Female", "Other"]
    conditions = [
        "Hypertension",
        "Diabetes",
        "Asthma",
        "Kidney Disorder",
        "Migraine",
        "High Cholesterol",
        "Cardiac Risk",
        "Thyroid Disorder",
        "Allergy",
        "Arthritis",
    ]
    histories = [
        "Normal",
        "Family history of heart disease",
        "Family history of diabetes",
        "Seasonal allergies",
        "No significant history",
        "Previous surgery",
    ]
    name = f"{rng.choice(first_names)} {rng.choice(last_names)}"
    age = int(rng.integers(18, 88))
    gender = str(rng.choice(genders))
    selected_conditions = ", ".join(rng.choice(conditions, size=int(rng.integers(1, 3)), replace=False))
    family_history = str(rng.choice(histories))
    return [f"P-{1000 + index:04d}", name, age, gender, selected_conditions, family_history]


def _make_doctor_row(index: int, rng: np.random.Generator) -> list[str | int]:
    names = [
        "Dr. Priya Nair", "Dr. Sameer Joshi", "Dr. Ayesha Khan", "Dr. Rohit Sen", "Dr. Meera Iyer",
        "Dr. Anil Kumar", "Dr. Farah Siddiqui", "Dr. Raj Malhotra", "Dr. Kavya Menon", "Dr. Sanjay Rao",
        "Dr. Aditi Bose", "Dr. Harish Bhat", "Dr. Nisha Kapoor", "Dr. Vikram Chandra", "Dr. Pooja Sharma",
    ]
    departments = [
        "Cardiology", "Endocrinology", "Nephrology", "Oncology", "General Medicine",
        "Neurology", "Orthopedics", "Pulmonology", "Dermatology", "Pediatrics",
    ]
    qualifications = ["MBBS", "MD", "MD, DM", "MBBS, MD", "MD, DNB", "MD, Fellowship"]
    slots = ["Mon-Fri 8:00-14:00", "Mon-Sat 10:00-16:00", "Tue-Sun 11:00-17:00", "Daily 9:00-15:00", "Mon-Fri 14:00-18:00"]
    return [
        f"D-{201 + index:03d}",
        names[index % len(names)] if index < len(names) else f"Dr. {rng.choice(['Aman', 'Ritika', 'Suresh', 'Divya', 'Karan', 'Lavanya'])} {rng.choice(['Shah', 'Iyer', 'Khan', 'Mehta', 'Rao', 'Bose'])}",
        str(rng.choice(departments)),
        int(rng.integers(5, 25)),
        str(rng.choice(qualifications)),
        str(rng.choice(slots)),
    ]


def get_patients() -> pd.DataFrame:
    rng = _rng(11)
    rows = [_make_patient_row(index, rng) for index in range(1, 121)]
    return pd.DataFrame(rows, columns=["Patient ID", "Name", "Age", "Gender", "Medical Conditions", "Family History"])


def get_doctors() -> pd.DataFrame:
    rng = _rng(19)
    rows = [_make_doctor_row(index, rng) for index in range(1, 31)]
    return pd.DataFrame(rows, columns=["Doctor ID", "Name", "Department", "Experience (Years)", "Qualification", "Available Slots"])


def get_appointments() -> pd.DataFrame:
    patients = get_patients()
    doctors = get_doctors()
    rng = _rng(23)
    statuses = ["Approved", "Pending", "Rescheduled"]
    rows: list[list[str]] = []
    for index in range(1, 81):
        patient = patients.iloc[index % len(patients)]
        doctor = doctors.iloc[index % len(doctors)]
        rows.append(
            [
                f"APT-{400 + index:03d}",
                str(patient["Name"]),
                str(doctor["Name"]),
                str(doctor["Department"]),
                str(rng.choice(statuses, p=[0.45, 0.35, 0.20])),
                f"2026-06-{12 + (index % 10):02d} {9 + (index % 8):02d}:{30 if index % 2 == 0 else 0:02d}",
            ]
        )
    return pd.DataFrame(rows, columns=["Appointment ID", "Patient", "Doctor", "Department", "Status", "Slot"])


def get_beds() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["General Ward", 120, 96, 24],
            ["ICU", 28, 24, 4],
            ["Emergency", 18, 15, 3],
            ["Private Room", 30, 22, 8],
            ["Isolation Ward", 16, 9, 7],
            ["Maternity", 22, 17, 5],
            ["Surgery Ward", 34, 28, 6],
            ["Pediatrics", 26, 19, 7],
        ],
        columns=["Bed Type", "Total", "Occupied", "Available"],
    )


def get_staff() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Nurse", 42, 6],
            ["Technician", 18, 2],
            ["Reception", 12, 1],
            ["Emergency Support", 14, 3],
            ["Pharmacist", 10, 1],
            ["Lab Assistant", 16, 2],
            ["Ward Assistant", 22, 4],
            ["Physiotherapist", 8, 2],
        ],
        columns=["Role", "Scheduled", "Open Shifts"],
    )


def get_resources() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Ventilators", 20, 16, 4],
            ["Oxygen Units", 60, 49, 11],
            ["ECG Machines", 15, 11, 4],
            ["MRI Slots", 8, 6, 2],
            ["CT Slots", 10, 8, 2],
            ["X-Ray Machines", 12, 10, 2],
            ["Dialysis Units", 14, 9, 5],
            ["Infusion Pumps", 50, 37, 13],
        ],
        columns=["Resource", "Capacity", "Used", "Remaining"],
    )


def get_reports() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Blood Test", "Hemoglobin slightly low", "Moderate", "Check iron levels"],
            ["ECG", "Sinus rhythm with mild variation", "Low", "Routine monitoring"],
            ["MRI", "No acute abnormality detected", "Low", "Normal follow-up"],
            ["CT Scan", "Inflammatory signs detected", "High", "Immediate review recommended"],
            ["X-Ray", "Minor opacity in lower lobe", "Moderate", "Pulmonary consultation"],
            ["Blood Test", "High blood sugar observed", "High", "Endocrine review"],
            ["ECG", "Possible left ventricular strain", "Moderate", "Cardiology consultation"],
            ["CT Scan", "Mild chest congestion", "Moderate", "Respiratory follow-up"],
        ],
        columns=["Report Type", "Finding", "Risk", "Action"],
    )


def get_notifications() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Appointment Reminder", "SMS + Push", "Due today"],
            ["Lab Report Ready", "Email + App", "Completed"],
            ["Medicine Reminder", "WhatsApp", "Scheduled"],
            ["Emergency Alert", "Call + SMS", "Critical"],
            ["Follow-up Visit", "Email + SMS", "Upcoming"],
            ["Vaccination Due", "Push", "Planned"],
        ],
        columns=["Notification", "Channel", "Status"],
    )


def get_snapshot() -> HospitalSnapshot:
    return HospitalSnapshot(
        patients=get_patients(),
        doctors=get_doctors(),
        appointments=get_appointments(),
        beds=get_beds(),
        staff=get_staff(),
        resources=get_resources(),
        reports=get_reports(),
        notifications=get_notifications(),
    )


def get_hospital_overview() -> dict[str, float]:
    beds = get_beds()
    resources = get_resources()
    appointments = get_appointments()
    patients = get_patients()
    return {
        "Patients": float(len(patients)),
        "Doctors": float(len(get_doctors())),
        "Appointments": float(len(appointments)),
        "Bed Occupancy %": round(float(beds["Occupied"].sum() / beds["Total"].sum() * 100), 1),
        "Resource Utilization %": round(float(resources["Used"].sum() / resources["Capacity"].sum() * 100), 1),
    }


def make_patient_flow_series() -> pd.DataFrame:
    rng = _rng()
    dates = pd.date_range("2026-06-01", periods=14, freq="D")
    inflow = np.array([52, 54, 58, 63, 67, 72, 70, 66, 74, 79, 82, 78, 84, 88])
    discharges = inflow - rng.integers(6, 12, size=len(inflow))
    return pd.DataFrame({"Date": dates, "Inflow": inflow, "Discharges": discharges})


def make_recovery_series() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Recovery Band": ["0-25%", "26-50%", "51-75%", "76-100%"],
            "Patients": [12, 18, 34, 56],
        }
    )


def make_alert_triggers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Condition": ["Oxygen < 92%", "BP > 160/100", "Sugar > 250 mg/dL", "Heart rate > 130"],
            "Action": ["Doctor alert", "Nurse escalation", "Family notification", "Ambulance request"],
        }
    )
