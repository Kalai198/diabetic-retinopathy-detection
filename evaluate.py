import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model

# ---- PATHS ----
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dr_model.h5')
IMAGE_DIR = os.path.join(BASE_DIR, 'dataset', 'gaussian_filtered_images')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_PATH, exist_ok=True)

# ---- SETTINGS ----
IMG_SIZE = 224
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']

# ---- LOAD MODEL ----
print("Loading model...")
model = load_model(MODEL_PATH)

# ---- LOAD IMAGES ----
print("Loading images...")
X = []
y_true = []

for label, class_name in enumerate(CLASS_NAMES):
    folder = os.path.join(IMAGE_DIR, class_name)
    print(f"Loading {class_name}...")
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img / 255.0
            X.append(img)
            y_true.append(label)

X = np.array(X)
y_true = np.array(y_true)

# same split as main.py, so only unseen images are scored
_, X, _, y_true = train_test_split(X, y_true, test_size=0.2, random_state=42)

# ---- PREDICT ----
print("Predicting...")
y_pred_probs = model.predict(X)
y_pred = np.argmax(y_pred_probs, axis=1)

# ---- CONFUSION MATRIX ----
print("Generating confusion matrix...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES)
plt.title('Confusion Matrix', fontsize=16)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "confusion_matrix.png"))
plt.show()
print("Confusion matrix saved!")

# ---- CLASSIFICATION REPORT ----
print("\n--- Classification Report ---")
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
print(report)

# Save report
with open(os.path.join(RESULTS_PATH, "classification_report.txt"), 'w', encoding='utf-8') as f:
    f.write(report)
print("Classification report saved!")