import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

# ---- PATHS ----
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dr_model.h5')
IMAGE_DIR = os.path.join(BASE_DIR, 'dataset', 'gaussian_filtered_images')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_PATH, exist_ok=True)

IMG_SIZE = 224
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']

# ---- LOAD MODEL ----
print("Loading model...")
model = load_model(MODEL_PATH)

# ---- GRAD-CAM FUNCTION ----
def get_gradcam(model, img_array, layer_name='conv5_block3_out'):
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), CLASS_NAMES[pred_index]

# ---- APPLY HEATMAP ----
def apply_heatmap(img_path):
    img_orig = cv2.imread(img_path)
    img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
    img_orig = cv2.resize(img_orig, (IMG_SIZE, IMG_SIZE))

    img_array = img_orig / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    heatmap, predicted_class = get_gradcam(model, img_array)

    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(img_orig, 0.6, heatmap_color, 0.4, 0)

    return img_orig, heatmap_color, superimposed, predicted_class

# ---- TEST ON SAMPLE IMAGES ----
sample_images = []
for class_name in CLASS_NAMES:
    folder = os.path.join(IMAGE_DIR, class_name)
    files = os.listdir(folder)
    if files:
        sample_images.append((os.path.join(folder, files[0]), class_name))

fig, axes = plt.subplots(len(sample_images), 3, figsize=(12, 20))
fig.suptitle('Grad-CAM Visualization', fontsize=16)

for i, (img_path, actual_class) in enumerate(sample_images):
    orig, heatmap, superimposed, predicted = apply_heatmap(img_path)

    axes[i, 0].imshow(orig)
    axes[i, 0].set_title(f'Original\nActual: {actual_class}')
    axes[i, 0].axis('off')

    axes[i, 1].imshow(heatmap)
    axes[i, 1].set_title('Heatmap')
    axes[i, 1].axis('off')

    axes[i, 2].imshow(superimposed)
    axes[i, 2].set_title(f'Grad-CAM\nPredicted: {predicted}')
    axes[i, 2].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "gradcam_results.png"))
plt.show()
print("Grad-CAM saved!")
