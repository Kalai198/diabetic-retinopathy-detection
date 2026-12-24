import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# ---- PATHS ----
IMAGE_DIR = os.path.join(BASE_DIR, 'dataset', 'gaussian_filtered_images')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dr_model.h5')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_PATH, exist_ok=True)

# ---- SETTINGS ----
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
NUM_CLASSES = 5

# ---- CLASS FOLDERS ----
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']

# ---- LOAD IMAGES ----
print("Loading images...")
X = []
y = []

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
            y.append(label)

X = np.array(X)
y = to_categorical(y, NUM_CLASSES)
print(f"Total images loaded: {X.shape[0]}")

# ---- SPLIT DATA ----
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape}, Val: {X_val.shape}")

# ---- BUILD MODEL ----
print("Building CNN model...")
base_model = ResNet50(weights='imagenet', include_top=False,
                      input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu')(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer=Adam(0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# ---- TRAIN ----
print("Training started...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# ---- SAVE MODEL ----
model.save(MODEL_PATH)
print(f"Model saved!")

# ---- PLOT RESULTS ----
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.legend()

plt.savefig(os.path.join(RESULTS_PATH, "training_plot.png"))
plt.show()
print("Done! 🎉")
