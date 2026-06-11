from __future__ import annotations

from io import BytesIO
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import data
from .ml import get_model_catalogue, predict_disease, predict_outcome
from .storage import (
    appointment_summary,
    authenticate_user,
    create_appointment,
    create_user,
    get_appointments_dataframe,
    get_documents_dataframe,
    get_users_dataframe,
    save_uploaded_document,
)


def _card(title: str, body: str, pill: str | None = None) -> None:
    pill_html = f'<span class="module-pill">{pill}</span>' if pill else ""
    st.markdown(
        f'<div class="surface-card"><h3>{title}</h3>{pill_html}<p class="subtle-note">{body}</p></div>',
        unsafe_allow_html=True,
    )


def _hero(title: str, subtitle: str, kicker: str = "Healthcare Intelligence") -> None:
    st.markdown(
        f"""
        <div class="dashboard-hero">
          <div class="hero-kicker">{kicker}</div>
          <div class="hero-title">{title}</div>
          <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _two_col_metrics(left_label: str, left_value: str, right_label: str, right_value: str) -> None:
    left, right = st.columns(2)
    left.metric(left_label, left_value)
    right.metric(right_label, right_value)


def _download_csv_button(label: str, dataframe: pd.DataFrame, file_name: str) -> None:
    st.download_button(
        label,
        dataframe.to_csv(index=False).encode("utf-8"),
        file_name=file_name,
        mime="text/csv",
        use_container_width=True,
    )


def _dataframe_to_pdf_bytes(title: str, dataframe: pd.DataFrame) -> bytes:
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=landscape(letter),
        leftMargin=0.5 * inch,
        rightMargin=0.5 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.5 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    heading_style = ParagraphStyle(
        "ExportHeading",
        parent=styles["Title"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#1f2937"),
        spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "ExportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#374151"),
    )
    story: list = [Paragraph(title, heading_style), Spacer(1, 0.12 * inch)]
    if dataframe.empty:
        story.append(Paragraph("No records available.", body_style))
    else:
        table_data = [list(dataframe.columns)]
        for _, row in dataframe.iterrows():
            table_data.append([Paragraph(str(value), body_style) for value in row.tolist()])
        table = Table(table_data, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("LEADING", (0, 0), (-1, -1), 10),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#eaf2f8")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(table)
    document.build(story)
    return output.getvalue()


def _download_pdf_button(label: str, dataframe: pd.DataFrame, file_name: str, title: str) -> None:
    st.download_button(
        label,
        _dataframe_to_pdf_bytes(title, dataframe),
        file_name=file_name,
        mime="application/pdf",
        use_container_width=True,
    )


def _chatbot_state() -> list[dict[str, str]]:
    if "medical_chat_messages" not in st.session_state:
        st.session_state["medical_chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "I can help you interpret symptoms, explain common medical terms, and suggest what details to share with a clinician. "
                    "I am not a doctor, so if you have chest pain, trouble breathing, fainting, severe bleeding, stroke symptoms, or a severe allergic reaction, seek emergency care now."
                ),
            }
        ]
    return st.session_state["medical_chat_messages"]


def _find_keywords(message: str, keywords: list[str]) -> list[str]:
    lowered = message.lower()
    return [keyword for keyword in keywords if keyword in lowered]


def _health_follow_up_questions(message: str) -> list[str]:
    lowered = message.lower()
    questions: list[str] = []
    if any(term in lowered for term in ["pain", "ache", "pressure", "tightness"]):
        questions.append("Where exactly is the pain, and how severe is it on a 0-10 scale?")
    if any(term in lowered for term in ["fever", "cough", "cold", "sore throat", "runny nose"]):
        questions.append("How long have the symptoms been present, and do you have a fever reading or shortness of breath?")
    if any(term in lowered for term in ["headache", "dizzy", "blurred", "vision"]):
        questions.append("Do you have nausea, weakness, confusion, or any vision changes with it?")
    if any(term in lowered for term in ["stomach", "abdominal", "nausea", "vomit", "diarrhea"]):
        questions.append("Is the discomfort constant or on and off, and can you point to one specific area?")
    if any(term in lowered for term in ["blood pressure", "sugar", "diabetes", "asthma", "heart", "kidney"]):
        questions.append("Do you have a recent reading, medication list, or past condition history that could change the advice?")
    if re.search(r"\b\d{1,2}\s?yo\b|age\s?\d{1,2}|\b\d{1,2}\s?years? old\b", lowered):
        questions.append("Thanks for the age detail; please also share any medications, allergies, and when the symptoms started.")
    if not questions:
        questions.extend([
            "When did this start, and what makes it better or worse?",
            "Do you have any allergies, current medicines, or chronic conditions I should know about?",
        ])
    return questions[:3]


def _emergency_flags(message: str) -> list[str]:
    return _find_keywords(
        message,
        [
            "chest pain",
            "trouble breathing",
            "shortness of breath",
            "fainting",
            "severe bleeding",
            "stroke",
            "face drooping",
            "arm weakness",
            "speech trouble",
            "allergic reaction",
            "anaphylaxis",
            "suicidal",
            "overdose",
        ],
    )


def _medical_response(message: str) -> str:
    lowered = message.lower().strip()
    emergency = _emergency_flags(lowered)
    if emergency:
        return (
            "This sounds urgent. Please call emergency services or go to the nearest ER now. "
            f"I picked up the following warning terms: {', '.join(sorted(set(emergency)))}. "
            "If the person is alone, call someone nearby immediately."
        )

    if any(term in lowered for term in ["fever", "cough", "sore throat", "runny nose", "flu", "infection"]):
        return (
            "Those symptoms often point to a respiratory or viral illness, but I need a bit more detail before narrowing it down. "
            "Tell me the temperature, how many days it has been going on, whether there is shortness of breath, and whether you have any asthma or lung disease."
        )

    if any(term in lowered for term in ["chest pain", "pressure", "tightness", "palpitations"]):
        return (
            "Chest symptoms can have several causes, some of them serious. If the pain is new, severe, or comes with sweating, nausea, or breathing trouble, seek urgent care. "
            "Otherwise, share where the pain is, how long it lasts, and whether it changes with movement or deep breaths."
        )

    if any(term in lowered for term in ["stomach", "abdominal", "nausea", "vomit", "diarrhea"]):
        return (
            "Digestive symptoms can come from infection, food-related illness, medication side effects, or inflammation. "
            "Please tell me the pain location, whether you have fever or vomiting, and whether you can keep fluids down."
        )

    if any(term in lowered for term in ["headache", "migraine", "dizzy", "dizziness", "blurred vision"]):
        return (
            "Headache and dizziness are common, but the cause depends on timing and associated symptoms. "
            "Let me know if it started suddenly, whether you have vision changes, weakness, vomiting, fever, or high blood pressure."
        )

    if any(term in lowered for term in ["blood pressure", "bp", "sugar", "glucose", "diabetes", "cholesterol"]):
        return (
            "I can help interpret those health numbers. Share the reading, when it was taken, whether it was fasting, and any medicines you already use. "
            "If you want, I can also explain what a normal range looks like in plain language."
        )

    if any(term in lowered for term in ["lab report", "report", "test result", "scan", "xray", "x-ray", "mri", "ct"]):
        return (
            "Paste the key findings or values from the report and I will translate them into plain language. "
            "If there are numbers, mention the reference range too so I can explain whether they are high, low, or normal."
        )

    return (
        "I can help, but I need a little more detail to make the guidance useful. "
        "Tell me the main symptom, when it started, how severe it feels, your age, any chronic conditions, and any medicines or allergies."
    )


def _append_chat_message(role: str, content: str) -> None:
    messages = _chatbot_state()
    messages.append({"role": role, "content": content})
    st.session_state["medical_chat_messages"] = messages[-20:]


def render_overview() -> None:
    snapshot = data.get_snapshot()
    overview = data.get_hospital_overview()
    _hero(
        "AI-Powered Healthcare Prediction & Resource Management System",
        "A Streamlit-based command center for patient care, disease prediction, treatment planning, resource forecasting, and hospital operations management.",
        kicker="Hospital Command Dashboard",
    )
    cols = st.columns(5)
    metrics = list(overview.items())
    for col, (label, value) in zip(cols, metrics, strict=False):
        col.metric(label, value)

    st.subheader("At a Glance")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        flow = data.make_patient_flow_series()
        fig = px.line(flow, x="Date", y=["Inflow", "Discharges"], markers=True, title="Patient Flow Trend")
        fig.update_layout(height=360, legend_title_text="Metric")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.pie(snapshot.beds, values="Occupied", names="Bed Type", title="Occupied Bed Mix")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Core Modules")
    module_groups = [
        ("Authentication", "Role-based access control, password encryption, and profile management."),
        ("Patient Management", "Medical history, allergies, lab reports, insurance, and personal details."),
        ("Doctor Management", "Specializations, schedules, appointments, and treatment guidance."),
        ("AI Prediction", "Disease risk, recovery chance, and readmission forecasting."),
        ("Operations", "Beds, staff, equipment, resources, and analytics dashboards."),
        ("Alerts & Reports", "Emergency alerts, notifications, and report generation."),
    ]
    cards = st.columns(2)
    for index, (title, description) in enumerate(module_groups):
        with cards[index % 2]:
            _card(title, description)

    st.info("Use the left sidebar to switch between every module. Each page keeps the dashboard context visible while surfacing one operational area at a time.")


def render_authentication() -> None:
    _hero("Authentication & User Management", "Secure sign-in, role-aware access, and profile handling for patients, doctors, staff, and admins.")
    user = st.session_state.get("auth_user")
    if user:
        st.success(f"Logged in as {user['full_name']} ({user['role']})")
    _two_col_metrics("Roles Covered", "4", "Security", "Encrypted Passwords")
    login_tab, register_tab, users_tab = st.tabs(["Login", "Register", "Users"])

    with login_tab:
        left, right = st.columns([0.9, 1.1])
        with left:
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            if st.button("Login", use_container_width=True):
                auth_user = authenticate_user(username, password)
                if auth_user:
                    st.session_state["auth_user"] = auth_user
                    st.success("Login successful")
                    st.rerun()
                else:
                    st.error("Invalid credentials")
        with right:
            _card("Demo Accounts", "Use admin / admin123, doctor / doctor123, or patient / patient123 to explore the dashboard.", "Seeded")
            st.write("- Role-based access control")
            st.write("- Password hashing with local SQLite storage")
            st.write("- Session-based login state")

    with register_tab:
        left, right = st.columns([0.9, 1.1])
        with left:
            full_name = st.text_input("Full Name", key="register_full_name")
            new_username = st.text_input("Username", key="register_username")
            role = st.selectbox("Role", ["Patient", "Doctor", "Admin", "Hospital Staff"], key="register_role")
            new_password = st.text_input("Password", type="password", key="register_password")
            if st.button("Create Account", use_container_width=True):
                if not full_name or not new_username or not new_password:
                    st.error("All fields are required")
                else:
                    created = create_user(new_username, full_name, role, new_password)
                    if created:
                        st.success("Account created successfully")
                    else:
                        st.error("Username already exists")
        with right:
            _card("Registration Storage", "New users are stored locally in SQLite, so the demo behaves like a persistent hospital portal instead of a temporary mockup.", "Persistent")

    with users_tab:
        users_df = get_users_dataframe()
        st.dataframe(users_df, use_container_width=True, hide_index=True)
        _download_csv_button("Download Users CSV", users_df, "hospital-users.csv")


def render_patient_management() -> None:
    _hero("Patient Management Module", "Capture patient identity, clinical history, allergies, treatments, insurance details, and uploaded reports.")
    patients = data.get_patients()
    c1, c2 = st.columns([1.2, 0.8])
    with c1:
        st.dataframe(patients, use_container_width=True, hide_index=True)
    with c2:
        st.metric("Registered Patients", len(patients))
        st.metric("Age Range", f"{patients['Age'].min()} - {patients['Age'].max()}")
        st.metric("Medical Conditions Tracked", patients['Medical Conditions'].nunique())
        st.write("Collected fields include name, age, gender, weight, height, blood group, medical conditions, and family history.")


def render_doctor_management() -> None:
    _hero("Doctor Management Module", "Maintain doctor profiles, departments, available slots, appointment queues, and patient history access.")
    doctors = data.get_doctors()
    left, right = st.columns([1.1, 0.9])
    with left:
        st.dataframe(doctors, use_container_width=True, hide_index=True)
    with right:
        dept_counts = doctors.groupby("Department")["Doctor ID"].count().reset_index(name="Doctors")
        fig = px.bar(dept_counts, x="Department", y="Doctors", title="Doctors by Department", color="Doctors")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)


def render_appointments() -> None:
    _hero("Appointment Scheduling Module", "Patients select a doctor, choose an available slot, confirm the request, and wait for doctor approval.")
    appointments = get_appointments_dataframe()
    summary = appointment_summary()
    cols = st.columns(3)
    cols[0].metric("Appointments", summary["Appointments"])
    cols[1].metric("Pending", summary["Pending"])
    cols[2].metric("Approved", summary["Approved"])
    st.divider()
    book_tab, list_tab = st.tabs(["Book Appointment", "Appointment List"])

    with book_tab:
        left, right = st.columns([0.95, 1.05])
        with left:
            patient_name = st.text_input("Patient Name", key="appointment_patient_name")
            doctor_name = st.selectbox("Doctor", ["Dr. Priya Nair", "Dr. Sameer Joshi", "Dr. Ayesha Khan", "Dr. Rohit Sen", "Dr. Meera Iyer"], key="appointment_doctor_name")
            department = st.selectbox("Department", ["Cardiology", "Endocrinology", "Nephrology", "Oncology", "General Medicine"], key="appointment_department")
            slot = st.text_input("Slot", placeholder="2026-06-15 10:30", key="appointment_slot")
            if st.button("Confirm Appointment", use_container_width=True):
                if not patient_name or not slot:
                    st.error("Patient name and slot are required")
                else:
                    create_appointment(patient_name, doctor_name, department, slot)
                    st.success("Appointment booked and stored locally")
                    st.rerun()
        with right:
            st.info("Workflow: Patient → Select Doctor → Choose Slot → Confirm Appointment → Doctor Approval")
            _card("Persistence", "Booked appointments are stored in SQLite and remain available across reruns and sessions.", "Local DB")

    with list_tab:
        status_counts = appointments["Status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        c1, c2 = st.columns([1.15, 0.85])
        with c1:
            st.dataframe(appointments, use_container_width=True, hide_index=True)
            _download_csv_button("Download Appointments CSV", appointments, "appointments.csv")
        with c2:
            fig = px.pie(status_counts, names="Status", values="Count", title="Appointment Status Mix")
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)


def render_ehr() -> None:
    _hero("Electronic Health Record (EHR)", "Centralized storage for prescriptions, diagnostics, vaccination records, and treatment history.")
    _two_col_metrics("EHR Benefit", "Faster Retrieval", "Clinical Value", "Better Decisions")
    upload_tab, archive_tab = st.tabs(["Upload Records", "Document Archive"])
    with upload_tab:
        left, right = st.columns([0.95, 1.05])
        with left:
            patient_name = st.text_input("Patient Name", key="ehr_patient_name")
            document_type = st.selectbox(
                "Document Type",
                ["Lab Report", "Prescription", "Diagnostic Scan", "Vaccination Record", "Treatment Note"],
                key="ehr_document_type",
            )
            uploaded_file = st.file_uploader("Upload Document", type=["pdf", "png", "jpg", "jpeg", "csv", "txt", "docx"], key="ehr_upload")
            notes = st.text_area("Notes", placeholder="Add context for this EHR item", key="ehr_notes")
            if st.button("Save Document", use_container_width=True):
                if not patient_name or uploaded_file is None:
                    st.error("Patient name and file are required")
                else:
                    saved = save_uploaded_document(patient_name, document_type, uploaded_file, notes)
                    if saved:
                        st.success("Document saved to local EHR archive")
                        st.rerun()
                    else:
                        st.error("Unable to save document")
        with right:
            _card("Stored Content", "Medical records, prescription history, treatment timelines, vaccination logs, and diagnostic outcomes.", "Centralized")
            _card("Operational Value", "Clinicians can retrieve a single source of truth, reducing duplicated tests and improving continuity of care.", "Decision Support")

    with archive_tab:
        documents = get_documents_dataframe()
        st.dataframe(documents, use_container_width=True, hide_index=True)
        _download_csv_button("Download EHR Archive CSV", documents, "ehr-archive.csv")


def render_disease_prediction() -> None:
    _hero("AI Disease Prediction Module", "Predict likely diseases from symptoms and medical measurements using lightweight ML models.")
    st.caption("Supported approaches: " + ", ".join(get_model_catalogue()))
    left, right = st.columns([0.95, 1.05])
    with left:
        age = st.slider("Age", 18, 90, 52)
        systolic = st.slider("Blood Pressure (Systolic)", 90, 200, 138)
        sugar = st.slider("Sugar Level", 70, 320, 176)
        cholesterol = st.slider("Cholesterol", 120, 360, 220)
        bmi = st.slider("BMI", 16.0, 45.0, 29.5)
        symptom_load = st.slider("Symptom Severity Score", 0, 10, 6)
        result = predict_disease(age, systolic, sugar, cholesterol, bmi, symptom_load)
        st.success(f"Predicted Disease: {result.disease}")
        st.metric("Disease Risk Score", f"{result.risk_score}%")
        st.metric("Severity Level", result.severity)
        st.metric("Best Model", f"{result.model_name} ({result.model_accuracy}%)")
    with right:
        disease_frame = pd.DataFrame(
            {
                "Disease": ["Diabetes", "Heart Disease", "Kidney Disease", "Cancer Risk", "Low Risk"],
                "Use Case": ["Glucose and BMI patterns", "BP and cholesterol risk", "Renal markers and age", "High symptom and lab burden", "Normal check-up profile"],
            }
        )
        st.dataframe(disease_frame, use_container_width=True, hide_index=True)
        st.write("Risk modeling can later be expanded with real hospital datasets, XGBoost, or calibrated probability outputs.")


def render_treatment_recommendation() -> None:
    _hero("Treatment Recommendation Engine", "Suggest specialist pathways, diagnostic tests, medication guidance, and care plans after disease prediction.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Treatment Plan", "Care protocol")
    c2.metric("Specialist Recommendation", "Matched department")
    c3.metric("Diagnostic Tests", "Targeted workup")
    _card("Decision Flow", "Patient symptoms → disease prediction → severity ranking → treatment recommendations and specialist routing.", "AI Guidance")


def render_outcome_prediction() -> None:
    _hero("Patient Outcome Prediction Module", "Estimate recovery probability, ICU need, readmission risk, mortality risk, and stay duration.")
    left, right = st.columns([0.95, 1.05])
    with left:
        age = st.slider("Age ", 18, 90, 61)
        severity = st.slider("Condition Severity", 1, 10, 7)
        oxygen = st.slider("Oxygen Level", 70, 100, 91)
        comorbidities = st.slider("Comorbidity Count", 0, 5, 2)
        result = predict_outcome(age, severity, oxygen, comorbidities)
        st.success(f"Recovery Probability: {result.recovery_probability}%")
        st.metric("Expected Stay Duration", f"{result.stay_days} days")
        st.metric("ICU Requirement", result.icu_requirement)
        st.metric("Readmission Risk", result.readmission_risk)
        st.metric("Mortality Risk", result.mortality_risk)
    with right:
        _card("Model Output", f"Classification accuracy: {result.model_accuracy}%. Duration forecast MAE: {result.duration_mae} days.", "Outcome ML")


def render_bed_management() -> None:
    _hero("Bed Management System", "Track real-time availability, ICU status, ward allocation, emergency reservations, and forecast future demand.")
    beds = data.get_beds()
    c1, c2 = st.columns([1.1, 0.9])
    with c1:
        st.dataframe(beds, use_container_width=True, hide_index=True)
    with c2:
        fig = px.bar(beds, x="Bed Type", y=["Occupied", "Available"], barmode="group", title="Bed Occupancy Snapshot")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)


def render_staff_scheduling() -> None:
    _hero("Staff Scheduling Optimization", "Forecast peak load and align doctor, nurse, and emergency staff shifts to patient demand.")
    staff = data.get_staff()
    left, right = st.columns([1.1, 0.9])
    with left:
        st.dataframe(staff, use_container_width=True, hide_index=True)
    with right:
        fig = px.bar(staff, x="Role", y="Scheduled", color="Open Shifts", title="Staff Allocation")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)


def render_resource_allocation() -> None:
    _hero("Resource Allocation Module", "Forecast and distribute beds, ventilators, oxygen units, and medical equipment where demand is highest.")
    resources = data.get_resources()
    c1, c2 = st.columns([1.1, 0.9])
    with c1:
        st.dataframe(resources, use_container_width=True, hide_index=True)
    with c2:
        fig = px.treemap(resources, path=["Resource"], values="Used", color="Remaining", title="Resource Usage Overview")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)


def render_report_analysis() -> None:
    _hero("Medical Report Analysis Module", "Inspect blood tests, ECGs, MRI/CT scans, and X-ray reports for abnormal findings and risk alerts.")
    reports = data.get_reports()
    left, right = st.columns([1.05, 0.95])
    with left:
        st.dataframe(reports, use_container_width=True, hide_index=True)
        _download_csv_button("Download Report Analysis CSV", reports, "report-analysis.csv")
        _download_pdf_button("Download Report Analysis PDF", reports, "report-analysis.pdf", "Report Analysis")
    with right:
        risk_counts = reports["Risk"].value_counts().reset_index()
        risk_counts.columns = ["Risk", "Count"]
        fig = px.bar(risk_counts, x="Risk", y="Count", color="Risk", title="Report Risk Distribution")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)


def render_emergency_alerts() -> None:
    _hero("Emergency Alert System", "Trigger immediate notifications when critical thresholds are breached.")
    alerts = data.make_alert_triggers()
    st.dataframe(alerts, use_container_width=True, hide_index=True)
    st.warning("Example rule: if oxygen level drops below 92%, notify the doctor, nurse, family contact, and emergency desk.")


def render_chatbot() -> None:
    _hero("AI Chatbot Assistant", "A conversational medical helper that asks follow-up questions, explains terms in plain language, and flags urgent symptoms.")
    messages = _chatbot_state()

    left, right = st.columns([1.15, 0.85])
    with left:
        for message in messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        user_prompt = st.chat_input("Describe the symptom, lab value, report finding, or medication question")
        if user_prompt:
            _append_chat_message("user", user_prompt)
            with st.chat_message("user"):
                st.write(user_prompt)
            with st.chat_message("assistant"):
                with st.spinner("Analyzing the medical context..."):
                    reply = _medical_response(user_prompt)
                    follow_ups = _health_follow_up_questions(user_prompt)
                    response = reply + "\n\nTo help me narrow it down, answer these: " + " ".join([f"{index + 1}. {question}" for index, question in enumerate(follow_ups)])
                    st.write(response)
            _append_chat_message("assistant", response)
            st.rerun()

    with right:
        st.subheader("Quick Prompts")
        quick_prompts = [
            "Explain my lab report in simple terms",
            "I have fever and cough for 3 days",
            "What does chest tightness mean?",
            "How do I understand high blood sugar?",
            "Help me decide if this is urgent",
        ]
        for prompt in quick_prompts:
            if st.button(prompt, use_container_width=True):
                _append_chat_message("user", prompt)
                _append_chat_message("assistant", _medical_response(prompt) + "\n\n" + " ".join(_health_follow_up_questions(prompt)))
                st.rerun()
        st.divider()
        _card(
            "How it helps",
            "This bot stays in the conversation, remembers the latest context, and asks the missing details that matter most for medical clarity.",
            "Stateful",
        )
        _card(
            "Safety boundary",
            "It can explain and triage, but it does not replace a clinician. Emergency warning signs are surfaced immediately.",
            "Clinical guardrails",
        )


def render_analytics() -> None:
    _hero("Analytics & Dashboard Module", "Monitor patient trends, appointments, reports, prescriptions, staff load, bed occupancy, and revenue signals.")
    series = data.make_patient_flow_series()
    recovery = data.make_recovery_series()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(series, x="Date", y="Inflow", title="Daily Patient Inflow")
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(recovery, x="Recovery Band", y="Patients", title="Recovery Distribution", color="Patients")
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)


def render_notifications() -> None:
    _hero("Notification Module", "Send appointment reminders, medicine reminders, emergency alerts, and lab report updates across channels.")
    notifications = data.get_notifications()
    st.dataframe(notifications, use_container_width=True, hide_index=True)
    st.caption("Channels supported: Email, SMS, WhatsApp, and push notifications.")


def render_admin_console() -> None:
    _hero("Admin Console", "Monitor local users, appointments, and exported records from one operational page.")
    users_df = get_users_dataframe()
    appointments = get_appointments_dataframe()
    documents = get_documents_dataframe()
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Users", len(users_df))
        st.dataframe(users_df, use_container_width=True, hide_index=True)
        _download_csv_button("Download Users CSV", users_df, "admin-users.csv")
        _download_pdf_button("Download Users PDF", users_df, "admin-users.pdf", "Users Export")
    with c2:
        st.metric("Appointments", len(appointments))
        st.dataframe(appointments, use_container_width=True, hide_index=True)
        _download_csv_button("Download Appointments CSV", appointments, "admin-appointments.csv")
        _download_pdf_button("Download Appointments PDF", appointments, "admin-appointments.pdf", "Appointments Export")
    st.subheader("EHR Documents")
    st.dataframe(documents, use_container_width=True, hide_index=True)
    _download_csv_button("Download Documents CSV", documents, "admin-documents.csv")
    _download_pdf_button("Download Documents PDF", documents, "admin-documents.pdf", "Documents Export")


def render_reporting() -> None:
    _hero("Reporting Module", "Generate disease, resource usage, bed occupancy, doctor performance, and patient recovery reports.")
    disease_stats = pd.DataFrame(
        {
            "Disease": ["Diabetes", "Heart Disease", "Kidney Disease", "Cancer Risk", "Low Risk"],
            "Cases": [18, 11, 7, 4, 32],
        }
    )
    resource_usage = data.get_resources().copy()
    bed_usage = data.get_beds().copy()
    doctor_performance = pd.DataFrame(
        {
            "Doctor": ["Dr. Priya Nair", "Dr. Sameer Joshi", "Dr. Ayesha Khan", "Dr. Rohit Sen", "Dr. Meera Iyer"],
            "Patients Seen": [34, 29, 26, 18, 41],
            "Avg Satisfaction": [4.8, 4.6, 4.7, 4.5, 4.9],
        }
    )
    patient_recovery = data.make_recovery_series().copy()

    tabs = st.tabs(["Disease Statistics", "Resource Usage", "Bed Occupancy", "Doctor Performance", "Patient Recovery"])
    with tabs[0]:
        st.dataframe(disease_stats, use_container_width=True, hide_index=True)
        _download_csv_button("Download Disease CSV", disease_stats, "disease-statistics.csv")
        _download_pdf_button("Download Disease PDF", disease_stats, "disease-statistics.pdf", "Disease Statistics")
    with tabs[1]:
        st.dataframe(resource_usage, use_container_width=True, hide_index=True)
        _download_csv_button("Download Resource CSV", resource_usage, "resource-usage.csv")
        _download_pdf_button("Download Resource PDF", resource_usage, "resource-usage.pdf", "Resource Usage")
    with tabs[2]:
        st.dataframe(bed_usage, use_container_width=True, hide_index=True)
        _download_csv_button("Download Bed CSV", bed_usage, "bed-occupancy.csv")
        _download_pdf_button("Download Bed PDF", bed_usage, "bed-occupancy.pdf", "Bed Occupancy")
    with tabs[3]:
        st.dataframe(doctor_performance, use_container_width=True, hide_index=True)
        _download_csv_button("Download Doctor CSV", doctor_performance, "doctor-performance.csv")
        _download_pdf_button("Download Doctor PDF", doctor_performance, "doctor-performance.pdf", "Doctor Performance")
    with tabs[4]:
        st.dataframe(patient_recovery, use_container_width=True, hide_index=True)
        _download_csv_button("Download Recovery CSV", patient_recovery, "patient-recovery.csv")
        _download_pdf_button("Download Recovery PDF", patient_recovery, "patient-recovery.pdf", "Patient Recovery")


PAGE_RENDERERS = {
    "Overview": render_overview,
    "Authentication & User Management": render_authentication,
    "Patient Management": render_patient_management,
    "Doctor Management": render_doctor_management,
    "Appointment Scheduling": render_appointments,
    "Electronic Health Record (EHR)": render_ehr,
    "AI Disease Prediction": render_disease_prediction,
    "Treatment Recommendation": render_treatment_recommendation,
    "Patient Outcome Prediction": render_outcome_prediction,
    "Bed Management": render_bed_management,
    "Staff Scheduling Optimization": render_staff_scheduling,
    "Resource Allocation": render_resource_allocation,
    "Medical Report Analysis": render_report_analysis,
    "Emergency Alert System": render_emergency_alerts,
    "AI Chatbot Assistant": render_chatbot,
    "Analytics & Dashboard": render_analytics,
    "Notification Module": render_notifications,
    "Admin Console": render_admin_console,
    "Reporting Module": render_reporting,
}
