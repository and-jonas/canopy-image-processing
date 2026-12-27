
import cv2
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import sobel, gaussian_filter

crop_path = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/04_DL_datasets_updates/symptoms/batch1/patches")

crops = sorted(
    p for p in crop_path.iterdir()
    if p.is_file() and p.suffix in {".png"}
)


for i in crops:

    print(i)
    name = i.stem

    # get image
    image = cv2.imread(str(i))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # =========================================================
    # 1. DoG
    # =========================================================

    k1 = 5
    k2 = 11
    dog_offset = 12
    feature_threshold = 1e4
    outlier_factor = 3

    # image: (H, W, 3)
    # Equivalent to torch.moveaxis(image.squeeze(), 2, 0)
    # followed by torchvision gaussian_blur on each channel.
    blur1 = cv2.GaussianBlur(
        image,
        (5, 5),
        sigmaX=0
    )

    blur2 = cv2.GaussianBlur(
        image,
        (11, 11),
        sigmaX=0
    )

    # Raw DoG
    dog = blur1 - blur2

    # Offset version for your original thresholding
    img_dog1 = dog + dog_offset

    # Original binary threshold
    rgb_thresh = img_dog1 >= 14
    bin_thresh = np.sum(rgb_thresh, axis=2) >= 3

    # Continuous DoG magnitude
    dog_score = np.sqrt(np.sum(dog**2, axis=2))

    # Local sharpness score
    window_size = 31

    dog_score_local = cv2.GaussianBlur(
        dog_score,
        (window_size, window_size),
        0
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(18, 6),
        sharex=True,
        sharey=True
    )

    axes[0].imshow(image)
    axes[0].set_title("Original image")

    axes[1].imshow(
        dog_score_local,
        cmap="inferno"
    )
    axes[1].set_title("Local DoG sharpness")

    # Keep the coordinate system visible so you can zoom/pan
    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    plt.show()



    # thresholded
    dog_threshold = 10

    strong_features = dog_score >= dog_threshold

    fig, axes = plt.subplots(
        1, 2,
        figsize=(18, 6),
        sharex=True,
        sharey=True
    )

    axes[0].imshow(image)
    axes[0].set_title("Image")

    axes[1].imshow(strong_features, cmap="gray")
    axes[1].set_title("Strong features")

    plt.tight_layout()
    plt.show()