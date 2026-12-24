import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorflow.keras.applications import ResNet50, VGG16, MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# ---- PATHS ----
IMAGE_DIR = os.path.join(BASE_DIR, 'dataset', 'gaussian_filtered_images')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_PATH, exist_ok=True)

IMG_SIZE = 224
NUM_CLASSES = 5
EPOCHS = 5
BATCH_SIZE = 32
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']

# ---- LOAD IMAGES ----
print("Loading images...")
X = []
y = []

for label, class_name in enumerate(CLASS_NAMES):
    folder = os.path.join(IMAGE_DIR, class_name)
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img / 255.0
            X.append(img)
            y.append(label)

X = np.array(X)
y_cat = to_categorical(y, NUM_CLASSES)
print(f"Total images: {X.shape[0]}")

X_train, X_val, y_train, y_val = train_test_split(
    X, y_cat, test_size=0.2, random_state=42)

# ---- BUILD MODEL FUNCTION ----
def build_model(base):
    base.trainable = False
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    output = Dense(NUM_CLASSES, activation='softmax')(x)
    model = Model(inputs=base.input, outputs=output)
    model.compile(optimizer=Adam(0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# ---- TRAIN AND COMPARE ----
results = {}
models_to_compare = {
    'ResNet50': ResNet50(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    'VGG16': VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    'MobileNetV2': MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
}

for model_name, base in models_to_compare.items():
    print(f"\nTraining {model_name}...")
    model = build_model(base)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )
    val_acc = max(history.history['val_accuracy']) * 100
    results[model_name] = val_acc
    print(f"{model_name} — Val Accuracy: {val_acc:.2f}%")

# ---- PLOT COMPARISON ----
print("\n--- Model Comparison ---")
for model_name, acc in results.items():
    print(f"{model_name}: {acc:.2f}%")

plt.figure(figsize=(8, 5))
colors = ['#7c3aed', '#059669', '#f59e0b']
bars = plt.bar(results.keys(), results.values(), color=colors, width=0.4)
plt.title('Model Comparison — Validation Accuracy', fontsize=14)
plt.ylabel('Accuracy (%)')
plt.ylim(0, 100)

for bar, acc in zip(bars, results.values()):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 1,
             f'{acc:.2f}%', ha='center', fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "model_comparison.png"))
plt.show()
print("Model comparison saved!")
