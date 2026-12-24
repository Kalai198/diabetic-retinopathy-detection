import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import cv2
import os
from datetime import datetime
from fpdf import FPDF
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dr_model.h5')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_PATH, exist_ok=True)
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']
CLASS_COLORS = ['green', 'yellow', 'orange', 'red', 'darkred']
IMG_SIZE = 224

window = tk.Tk()
window.title("Diabetic Retinopathy Detection")
window.geometry("520x780")
window.configure(bg="#1e1e2e")
window.resizable(False, False)

tk.Label(window, text="Diabetic Retinopathy Detection",
         font=("Arial", 16, "bold"), bg="#1e1e2e", fg="white").pack(pady=10)

tk.Label(window, text="Upload a retinal fundus image to detect DR severity",
         font=("Arial", 10), bg="#1e1e2e", fg="#a0a0b0").pack()

# Patient Info
info_frame = tk.Frame(window, bg="#1e1e2e")
info_frame.pack(pady=10)

tk.Label(info_frame, text="Patient Name:", font=("Arial", 11),
         bg="#1e1e2e", fg="white").grid(row=0, column=0, padx=5, pady=5)
name_entry = tk.Entry(info_frame, font=("Arial", 11), width=20)
name_entry.grid(row=0, column=1, padx=5, pady=5)

tk.Label(info_frame, text="Age:", font=("Arial", 11),
         bg="#1e1e2e", fg="white").grid(row=1, column=0, padx=5, pady=5)
age_entry = tk.Entry(info_frame, font=("Arial", 11), width=20)
age_entry.grid(row=1, column=1, padx=5, pady=5)

image_label = tk.Label(window, bg="#2e2e3e", width=40, height=15)
image_label.pack(pady=10)

result_label = tk.Label(window, text="Result: --",
                        font=("Arial", 20, "bold"), bg="#1e1e2e", fg="white")
result_label.pack(pady=5)

confidence_label = tk.Label(window, text="Confidence: --",
                             font=("Arial", 13), bg="#1e1e2e", fg="#a0a0b0")
confidence_label.pack(pady=5)

status_label = tk.Label(window, text="Loading model... please wait",
                        font=("Arial", 10), bg="#1e1e2e", fg="yellow")
status_label.pack(pady=5)

pdf_status = tk.Label(window, text="",
                      font=("Arial", 10), bg="#1e1e2e", fg="lightgreen")
pdf_status.pack()

window.update()
model = load_model(MODEL_PATH)
status_label.config(text="Model ready!", fg="green")
window.update()

selected_image_path = [None]

def predict_image():
    file_path = filedialog.askopenfilename(
        title="Select Retinal Image",
        filetypes=[("Image files", "*.png *.jpg *.jpeg")]
    )
    if not file_path:
        return

    selected_image_path[0] = file_path

    img_display = Image.open(file_path).resize((280, 280))
    img_tk = ImageTk.PhotoImage(img_display)
    image_label.config(image=img_tk)
    image_label.image = img_tk

    img = cv2.imread(file_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_idx = np.argmax(prediction)
    confidence = prediction[0][class_idx] * 100

    result_label.config(text=f"Result: {CLASS_NAMES[class_idx]}",
                        fg=CLASS_COLORS[class_idx])
    confidence_label.config(text=f"Confidence: {confidence:.2f}%")
    pdf_status.config(text="")

def generate_pdf():
    if not selected_image_path[0]:
        pdf_status.config(text="Please upload an image first!", fg="red")
        return

    name = name_entry.get().strip()
    age = age_entry.get().strip()

    if not name or not age:
        pdf_status.config(text="Please enter patient name and age!", fg="red")
        return

    result_text = result_label.cget("text").replace("Result: ", "")
    confidence_text = confidence_label.cget("text").replace("Confidence: ", "")

    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", 'B', 20)
    pdf.set_text_color(128, 0, 128)
    pdf.cell(0, 15, "Diabetic Retinopathy Detection Report", new_x="LMARGIN", new_y="NEXT", align='C')

    pdf.set_draw_color(128, 0, 128)
    pdf.line(10, 30, 200, 30)
    pdf.ln(5)

    pdf.set_font("Helvetica", 'B', 13)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, "Patient Information", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 8, f"Name: {name}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Age: {age}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Date: {datetime.now().strftime('%d-%m-%Y %H:%M')}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    pdf.set_font("Helvetica", 'B', 13)
    pdf.cell(0, 10, "Retinal Fundus Image", new_x="LMARGIN", new_y="NEXT")
    pdf.image(selected_image_path[0], x=60, w=90)
    pdf.ln(5)

    pdf.set_font("Helvetica", 'B', 13)
    pdf.cell(0, 10, "Diagnosis Result", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", 'B', 16)

    if result_text == 'No_DR':
        pdf.set_text_color(0, 150, 0)
    elif result_text == 'Mild':
        pdf.set_text_color(200, 200, 0)
    elif result_text == 'Moderate':
        pdf.set_text_color(255, 140, 0)
    else:
        pdf.set_text_color(200, 0, 0)

    pdf.cell(0, 10, f"DR Severity: {result_text}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 8, f"Confidence: {confidence_text}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    pdf.set_font("Helvetica", 'B', 13)
    pdf.cell(0, 10, "Recommendation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)

    if result_text == 'No_DR':
        pdf.multi_cell(0, 8, "No Diabetic Retinopathy detected. Regular annual eye checkup recommended.")
    elif result_text == 'Mild':
        pdf.multi_cell(0, 8, "Mild DR detected. Please consult an ophthalmologist within 6 months.")
    elif result_text == 'Moderate':
        pdf.multi_cell(0, 8, "Moderate DR detected. Please consult an ophthalmologist within 1 month.")
    elif result_text == 'Severe':
        pdf.multi_cell(0, 8, "Severe DR detected. Immediate consultation required.")
    else:
        pdf.multi_cell(0, 8, "Proliferative DR detected. Urgent treatment required immediately.")

    pdf.ln(3)
    pdf.set_font("Helvetica", 'I', 9)
    pdf.set_text_color(128, 128, 128)
    pdf.multi_cell(0, 6, "Disclaimer: This is an AI-based screening tool. Please consult a qualified ophthalmologist for final diagnosis.")

    report_path = os.path.join(RESULTS_PATH, f"report_{name}_{datetime.now().strftime('%d%m%Y')}.pdf")
    pdf.output(report_path)
    pdf_status.config(text=f"PDF saved: report_{name}_{datetime.now().strftime('%d%m%Y')}.pdf", fg="lightgreen")

tk.Button(window, text="Upload Retinal Image",
          font=("Arial", 12, "bold"), bg="#7c3aed", fg="white",
          padx=20, pady=10, cursor="hand2",
          command=predict_image).pack(pady=8)

tk.Button(window, text="Generate PDF Report",
          font=("Arial", 12, "bold"), bg="#059669", fg="white",
          padx=20, pady=10, cursor="hand2",
          command=generate_pdf).pack(pady=5)

window.mainloop()
