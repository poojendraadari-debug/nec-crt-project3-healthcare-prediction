# AI-Powered Healthcare Prediction & Resource Management System

Live Application:https://nec-crt-project3-healthcare-prediction.onrender.com

Streamlit dashboard for healthcare prediction, patient management, resource planning, and AI-assisted clinical operations.

## Features

- Left sidebar navigation with module pages
- Local login/register flow with SQLite persistence
- Appointment booking stored across reruns
- CSV downloads for users, appointments, and report views
- EHR document uploads with a local file archive and metadata table
- PDF exports for the admin console and reporting pages
- Patient, doctor, appointment, EHR, alert, chatbot, analytics, and reporting views
- AI disease prediction and patient outcome prediction demos
- Bed, staff, and resource planning panels
- Custom CSS styling for a cleaner dashboard layout

## Run Locally

1. Create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

## Project Structure

- `app.py` - Streamlit entrypoint and navigation
- `healthcare_ai/data.py` - demo datasets and synthetic hospital data
- `healthcare_ai/ml.py` - lightweight ML models for disease and outcome prediction
- `healthcare_ai/storage.py` - SQLite auth and appointment persistence
- `healthcare_ai/storage.py` - SQLite auth, appointment persistence, and EHR document storage
- `healthcare_ai/pages.py` - all dashboard page renderers
- `.streamlit/config.toml` - Streamlit theme settings
- `styles.css` - custom dashboard styles
