import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import os
import numpy as np
import cv2
from datetime import datetime
from fpdf import FPDF
from tensorflow.keras.models import load_model

# ---- PATHS ----
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dr_model.h5')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_PATH, exist_ok=True)

IMG_SIZE = 224
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']

# ---- LOAD MODEL ----
print("Loading model...")
model = load_model(MODEL_PATH)

def predict(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    prediction = model.predict(img)
    class_idx = np.argmax(prediction)
    confidence = prediction[0][class_idx] * 100
    return CLASS_NAMES[class_idx], confidence

def generate_report(patient_name, patient_age, img_path):
    result, confidence = predict(img_path)

    pdf = FPDF()
    pdf.add_page()

    # Header
    pdf.set_font("Arial", 'B', 20)
    pdf.set_text_color(128, 0, 128)
    pdf.cell(200, 15, "Diabetic Retinopathy Detection Report", ln=True, align='C')

    pdf.set_draw_color(128, 0, 128)
    pdf.line(10, 30, 200, 30)
    pdf.ln(5)

    # Patient Info
    pdf.set_font("Arial", 'B', 13)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(200, 10, "Patient Information", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 8, f"Name: {patient_name}", ln=True)
    pdf.cell(200, 8, f"Age: {patient_age}", ln=True)
    pdf.cell(200, 8, f"Date: {datetime.now().strftime('%d-%m-%Y %H:%M')}", ln=True)
    pdf.ln(5)

    # Retinal Image
    pdf.set_font("Arial", 'B', 13)
    pdf.cell(200, 10, "Retinal Fundus Image", ln=True)
    pdf.image(img_path, x=60, w=90)
    pdf.ln(5)

    # Result
    pdf.set_font("Arial", 'B', 13)
    pdf.cell(200, 10, "Diagnosis Result", ln=True)
    pdf.set_font("Arial", 'B', 16)

    if result == 'No_DR':
        pdf.set_text_color(0, 150, 0)
    elif result == 'Mild':
        pdf.set_text_color(200, 200, 0)
    elif result == 'Moderate':
        pdf.set_text_color(255, 140, 0)
    else:
        pdf.set_text_color(200, 0, 0)

    pdf.cell(200, 10, f"DR Severity: {result}", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 8, f"Confidence: {confidence:.2f}%", ln=True)
    pdf.ln(5)

    # Recommendation
    pdf.set_font("Arial", 'B', 13)
    pdf.cell(200, 10, "Recommendation", ln=True)
    pdf.set_font("Arial", size=11)

    if result == 'No_DR':
        pdf.multi_cell(0, 8, "No Diabetic Retinopathy detected. Regular annual eye checkup recommended.")
    elif result == 'Mild':
        pdf.multi_cell(0, 8, "Mild DR detected. Please consult an ophthalmologist within 6 months.")
    elif result == 'Moderate':
        pdf.multi_cell(0, 8, "Moderate DR detected. Please consult an ophthalmologist within 1 month.")
    elif result == 'Severe':
        pdf.multi_cell(0, 8, "Severe DR detected. Immediate consultation with ophthalmologist required.")
    else:
        pdf.multi_cell(0, 8, "Proliferative DR detected. Urgent treatment required immediately.")

    pdf.ln(5)
    pdf.set_font("Arial", 'I', 9)
    pdf.set_text_color(128, 128, 128)
    pdf.multi_cell(0, 6, "Disclaimer: This is an AI-based screening tool. Please consult a qualified ophthalmologist for final diagnosis.")

    # Save
    report_path = os.path.join(RESULTS_PATH, f"report_{patient_name}_{datetime.now().strftime('%d%m%Y')}.pdf")
    pdf.output(report_path)
    print(f"Report saved: {report_path}")
    return report_path

# ---- TEST ----
print("Testing report generation...")
test_image = os.path.join(BASE_DIR, 'dataset', 'gaussian_filtered_images', 'Moderate', '000c1434d8d7.png')
generate_report("Test Patient", "45", test_image)
print("Done!")
