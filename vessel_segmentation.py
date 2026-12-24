import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---- PATHS ----
IMAGE_DIR = os.path.join(BASE_DIR, 'dataset', 'gaussian_filtered_images')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_PATH, exist_ok=True)

def segment_vessels(img_path):
    # Load image
    img = cv2.imread(img_path)
    img = cv2.resize(img, (512, 512))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Green channel extract — vessels clearly visible
    green_channel = img[:, :, 1]

    # CLAHE — contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green_channel)

    # Gaussian blur — noise remove
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # Threshold — vessels extract
    _, thresh = cv2.threshold(blurred, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological operations — clean up
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    # Green overlay on original
    overlay = img_rgb.copy()
    overlay[cleaned == 255] = [0, 255, 0]
    result = cv2.addWeighted(img_rgb, 0.7, overlay, 0.3, 0)

    return img_rgb, green_channel, cleaned, result

# ---- RUN ON SAMPLE IMAGES ----
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']

fig, axes = plt.subplots(5, 4, figsize=(16, 20))
fig.suptitle('Blood Vessel Segmentation', fontsize=18)

for i, class_name in enumerate(CLASS_NAMES):
    folder = os.path.join(IMAGE_DIR, class_name)
    files = os.listdir(folder)
    img_path = os.path.join(folder, files[0])

    original, green, vessels, overlay = segment_vessels(img_path)

    axes[i, 0].imshow(original)
    axes[i, 0].set_title(f'Original\n{class_name}')
    axes[i, 0].axis('off')

    axes[i, 1].imshow(green, cmap='gray')
    axes[i, 1].set_title('Green Channel')
    axes[i, 1].axis('off')

    axes[i, 2].imshow(vessels, cmap='gray')
    axes[i, 2].set_title('Vessels Detected')
    axes[i, 2].axis('off')

    axes[i, 3].imshow(overlay)
    axes[i, 3].set_title('Green Overlay')
    axes[i, 3].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "vessel_segmentation.png"))
plt.show()
print("Blood vessel segmentation saved!")
