import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
from flask import Flask, render_template, request, redirect, url_for, send_file, session
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import os
import cv2
import numpy as np
from fpdf import FPDF
from tensorflow.keras.models import load_model
from functools import wraps
import secrets
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///eyehospital.db'
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
db = SQLAlchemy(app)

MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dr_model.h5')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_PATH, exist_ok=True)
IMG_SIZE = 224
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']

print("Loading model...")
model = load_model(MODEL_PATH)
print("Model ready!")

# ---- DATABASE MODELS ----
class Doctor(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    specialization = db.Column(db.String(100), nullable=False)

class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.String(50), unique=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer, nullable=False)
    gender = db.Column(db.String(10), nullable=False)
    phone = db.Column(db.String(15), nullable=False)
    doctor_id = db.Column(db.Integer, db.ForeignKey('doctor.id'), nullable=True)
    reports = db.relationship('Report', backref='patient', lazy=True)

class Report(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.String(50), db.ForeignKey('patient.patient_id'), nullable=False)
    date = db.Column(db.DateTime, default=datetime.utcnow)
    image_path = db.Column(db.String(200), nullable=False)
    severity = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    microaneurysms = db.Column(db.Integer, default=0)
    hemorrhages = db.Column(db.Integer, default=0)
    exudates = db.Column(db.Integer, default=0)
    eye_side = db.Column(db.String(10), default='Left')

# ---- LOGIN REQUIRED ----
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'doctor_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ---- LESION DETECTION ----
def detect_lesions(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (512, 512))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    green = img[:, :, 1]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(green)
    _, thresh = cv2.threshold(enhanced, 30, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3,3), np.uint8)
    micro = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    contours_micro, _ = cv2.findContours(micro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    microaneurysms = len([c for c in contours_micro if 5 < cv2.contourArea(c) < 50])

    _, thresh2 = cv2.threshold(green, 40, 255, cv2.THRESH_BINARY_INV)
    hemorrhage = cv2.morphologyEx(thresh2, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    contours_hemo, _ = cv2.findContours(hemorrhage, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hemorrhages = len([c for c in contours_hemo if 50 < cv2.contourArea(c) < 500])

    _, thresh3 = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    exudate = cv2.morphologyEx(thresh3, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    contours_exu, _ = cv2.findContours(exudate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    exudates = len([c for c in contours_exu if cv2.contourArea(c) > 10])

    return microaneurysms, hemorrhages, exudates

# ---- PREDICT ----
def predict(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    prediction = model.predict(img)
    class_idx = np.argmax(prediction)
    confidence = float(prediction[0][class_idx] * 100)
    return CLASS_NAMES[class_idx], confidence

# ---- ROUTES ----
@app.route('/')
def index():
    if 'doctor_id' not in session:
        return redirect(url_for('login'))
    doctor = Doctor.query.get(session['doctor_id'])
    patients = Patient.query.filter_by(doctor_id=session['doctor_id']).all()
    total_reports = Report.query.join(Patient).filter(
        Patient.doctor_id == session['doctor_id']).count()
    severity_counts = {}
    for s in CLASS_NAMES:
        count = Report.query.join(Patient).filter(
            Patient.doctor_id == session['doctor_id'],
            Report.severity == s).count()
        severity_counts[s] = count
    return render_template('index.html', doctor=doctor, patients=patients,
                           total_reports=total_reports, severity_counts=severity_counts)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        doctor = Doctor.query.filter_by(username=username).first()
        if doctor and check_password_hash(doctor.password, password):
            session['doctor_id'] = doctor.id
            session['doctor_name'] = doctor.name
            return redirect(url_for('index'))
        return render_template('login.html', error="Invalid username or password!")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
@login_required
def register():
    if request.method == 'POST':
        patient_id = request.form['patient_id']
        existing = Patient.query.filter_by(patient_id=patient_id).first()
        if existing:
            return render_template('register.html', error="Patient ID already exists!")
        patient = Patient(
            patient_id=patient_id,
            name=request.form['name'],
            age=request.form['age'],
            gender=request.form['gender'],
            phone=request.form['phone'],
            doctor_id=session['doctor_id']
        )
        db.session.add(patient)
        db.session.commit()
        return redirect(url_for('patient_detail', patient_id=patient_id))
    return render_template('register.html')

@app.route('/patient/<patient_id>')
@login_required
def patient_detail(patient_id):
    patient = Patient.query.filter_by(patient_id=patient_id, doctor_id=session['doctor_id']).first_or_404()
    reports = Report.query.filter_by(patient_id=patient_id).order_by(Report.date.desc()).all()
    return render_template('patient.html', patient=patient, reports=reports)

@app.route('/upload/<patient_id>', methods=['POST'])
@login_required
def upload(patient_id):
    Patient.query.filter_by(patient_id=patient_id, doctor_id=session['doctor_id']).first_or_404()
    if 'image' not in request.files:
        return redirect(url_for('patient_detail', patient_id=patient_id))
    file = request.files['image']
    eye_side = request.form.get('eye_side', 'Left')
    if file.filename == '':
        return redirect(url_for('patient_detail', patient_id=patient_id))

    filename = f"{patient_id}_{eye_side}_{datetime.now().strftime('%d%m%Y_%H%M%S')}.png"
    img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(img_path)

    severity, confidence = predict(img_path)
    micro, hemo, exu = detect_lesions(img_path)

    report = Report(
        patient_id=patient_id,
        image_path=img_path,
        severity=severity,
        confidence=confidence,
        microaneurysms=micro,
        hemorrhages=hemo,
        exudates=exu,
        eye_side=eye_side
    )
    db.session.add(report)
    db.session.commit()
    return redirect(url_for('patient_detail', patient_id=patient_id))

@app.route('/report/<int:report_id>')
@login_required
def generate_report(report_id):
    report = Report.query.get_or_404(report_id)
    patient = Patient.query.filter_by(patient_id=report.patient_id, doctor_id=session['doctor_id']).first_or_404()
    all_reports = Report.query.filter_by(patient_id=report.patient_id).order_by(Report.date).all()

    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", 'B', 18)
    pdf.set_text_color(128, 0, 128)
    pdf.cell(0, 12, "Eye Hospital - DR Detection Report", new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.set_draw_color(128, 0, 128)
    pdf.line(10, 25, 200, 25)
    pdf.ln(5)

    pdf.set_font("Helvetica", 'B', 12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 8, "Patient Information", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 7, f"Patient ID: {patient.patient_id}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Name: {patient.name}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Age: {patient.age}  |  Gender: {patient.gender}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Eye: {report.eye_side} Eye", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Report Date: {report.date.strftime('%d-%m-%Y %H:%M')}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Helvetica", 'B', 12)
    pdf.cell(0, 8, "Retinal Fundus Image", new_x="LMARGIN", new_y="NEXT")
    pdf.image(report.image_path, x=65, w=80)
    pdf.ln(4)

    pdf.set_font("Helvetica", 'B', 12)
    pdf.cell(0, 8, "Current Diagnosis", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", 'B', 14)
    colors = {'No_DR': (0,150,0), 'Mild': (180,180,0),
              'Moderate': (255,140,0), 'Severe': (200,0,0), 'Proliferate_DR': (150,0,150)}
    c = colors.get(report.severity, (0,0,0))
    pdf.set_text_color(c[0], c[1], c[2])
    pdf.cell(0, 8, f"DR Severity: {report.severity} ({report.eye_side} Eye)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0,0,0)
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 7, f"Confidence: {report.confidence:.2f}%", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Helvetica", 'B', 12)
    pdf.cell(0, 8, "Lesion Analysis", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 7, f"Microaneurysms: {report.microaneurysms}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Hemorrhages: {report.hemorrhages}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Exudates: {report.exudates}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    if len(all_reports) > 1:
        pdf.set_font("Helvetica", 'B', 12)
        pdf.cell(0, 8, "Past vs Current Comparison", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        pdf.set_fill_color(230, 220, 255)
        pdf.cell(35, 7, "Date", border=1, fill=True, new_x="RIGHT", new_y="TOP")
        pdf.cell(15, 7, "Eye", border=1, fill=True, new_x="RIGHT", new_y="TOP")
        pdf.cell(35, 7, "Severity", border=1, fill=True, new_x="RIGHT", new_y="TOP")
        pdf.cell(30, 7, "Confidence", border=1, fill=True, new_x="RIGHT", new_y="TOP")
        pdf.cell(25, 7, "Micro", border=1, fill=True, new_x="RIGHT", new_y="TOP")
        pdf.cell(25, 7, "Hemo", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
        for r in all_reports:
            pdf.cell(35, 7, r.date.strftime('%d-%m-%Y'), border=1, new_x="RIGHT", new_y="TOP")
            pdf.cell(15, 7, r.eye_side, border=1, new_x="RIGHT", new_y="TOP")
            pdf.cell(35, 7, r.severity, border=1, new_x="RIGHT", new_y="TOP")
            pdf.cell(30, 7, f"{r.confidence:.1f}%", border=1, new_x="RIGHT", new_y="TOP")
            pdf.cell(25, 7, str(r.microaneurysms), border=1, new_x="RIGHT", new_y="TOP")
            pdf.cell(25, 7, str(r.hemorrhages), border=1, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    pdf.set_font("Helvetica", 'B', 12)
    pdf.cell(0, 8, "Recommendation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    recs = {
        'No_DR': 'No DR detected. Annual checkup recommended.',
        'Mild': 'Mild DR. Consult ophthalmologist within 6 months.',
        'Moderate': 'Moderate DR. Consult ophthalmologist within 1 month.',
        'Severe': 'Severe DR. Immediate consultation required.',
        'Proliferate_DR': 'Proliferative DR. Urgent treatment required!'
    }
    pdf.multi_cell(0, 7, recs.get(report.severity, ''))
    pdf.ln(3)
    pdf.set_font("Helvetica", 'I', 9)
    pdf.set_text_color(128,128,128)
    pdf.multi_cell(0, 6, "Disclaimer: AI-based screening tool. Consult a qualified ophthalmologist for final diagnosis.")

    report_filename = f"report_{patient.patient_id}_{report.eye_side}_{report.date.strftime('%d%m%Y')}.pdf"
    report_path = os.path.join(RESULTS_PATH, report_filename)
    pdf.output(report_path)
    return send_file(report_path, as_attachment=True)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        if not Doctor.query.filter_by(username='admin').first():
            admin_password = os.environ.get('ADMIN_PASSWORD') or secrets.token_urlsafe(8)
            admin = Doctor(username='admin', password=generate_password_hash(admin_password),
                          name='Dr. Admin', specialization='Ophthalmology')
            db.session.add(admin)
            db.session.commit()
            print(f"Default doctor created: admin / {admin_password}")
    app.run(debug=False)