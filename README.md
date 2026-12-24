# Diabetic Retinopathy Diagnosis Using Digital Image Processing

Classifies retinal fundus images into 5 stages (No DR, Mild, Moderate, Severe, Proliferative DR) using a ResNet50 transfer-learning model.

## Features
- Flask web app: doctor login, patient records, image upload and PDF reports
- Tkinter desktop app
- Grad-CAM visualisation
- Blood vessel segmentation and rule-based lesion counts (approximate, not clinically validated)
- Comparison of ResNet50, VGG16 and MobileNetV2

## Setup
1. `pip install -r requirements.txt`
2. Put the Gaussian-filtered retinopathy dataset (Kaggle) in `dataset/gaussian_filtered_images/`, one folder per class.
3. Create a `models` folder. Train with `python main.py`, or put `dr_model.h5` there.
4. Run `python webapp.py` (the admin password is printed on first run) or `python app.py`.

## Disclaimer
Academic project only, not for medical use.
