
import cv2
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import sobel, gaussian_filter

img_path = r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/04_DL_datasets_updates/symptoms/batch1/img"
coord_path = r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/04_DL_datasets_updates/symptoms/batch1/control"
depth_path = r"O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/E_Work/91_DL/focus_segmentation/output/scale100/batch1/img"
debug_path = Path(img_path) / "debug"
debug_path.mkdir(parents=True, exist_ok=True)

CROPPING = True

images = sorted(
    p for p in Path(img_path).iterdir()
    if p.is_file() and p.suffix in {".jpg", ".jpeg", ".JPG", ".JPEG"}
)


for i in images:

    print(i)

    name = i.stem

    # get image
    image0 = cv2.imread(str(i))
    image0 = cv2.cvtColor(image0, cv2.COLOR_BGR2RGB)
    image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    csx1, csx2 = [6144, 4096]
    cox1, cox2 = [1750, 500]

    img_rotate = image
    if image.shape == (5464, 8192, 3):
        img_rotate = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

    # perform cropping
    if CROPPING:
        y1 = int(cox1)
        x1 = int(cox2)
        y2 = y1 + int(csx1)
        x2 = x1 + int(csx2)
        if 0 <= y1 < y2 <= img_rotate.shape[0] and 0 <= x1 < x2 <= img_rotate.shape[1]:
            img_crop = img_rotate[y1:y2, x1:x2, :]
        image = img_crop
    else:
        image = img_rotate
    # plt.imshow(image)
    # plt.show()

    # get depth map (vis)
    depth_m = cv2.imread(str(Path(depth_path) / f"{name}_depth.png"))
    depth_m = cv2.cvtColor(depth_m, cv2.COLOR_BGR2RGB)
    # plt.imshow(depth_m)
    # plt.show()

    # get depth map (val)
    depth = np.load(str(Path(depth_path) / f"{name}.npy"))    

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
    blur1 = gaussian_filter(
        image,
        sigma=(k1, k1, 0)
    )

    blur2 = gaussian_filter(
        image,
        sigma=(k2, k2, 0)
    )

    dog = blur1 - blur2 + dog_offset

    rgb_thresh = dog >= 14
    bin_thresh = np.sum(rgb_thresh, axis=2) >= 3

    dog_score = np.sqrt(np.sum(dog_score**2, axis=2))

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6),
        sharex=True,
        sharey=True
    )

    axes[0].imshow(blur1)
    axes[0].set_title("Image 1")

    axes[1].imshow(blur2)
    axes[1].set_title("Image 2")

    axes[2].imshow(dog)
    axes[2].set_title("Image 3")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    dog_vis = np.clip(
        dog * 255 / 14,
        0,
        255
    ).astype(np.uint8)
    plt.imshow(dog)
    plt.show()


    # =========================================================
    # Tenengrad
    # =========================================================

    gray = image.mean(axis=2)

    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)

    tenengrad = gaussian_filter(
        gx**2 + gy**2,
        sigma=1
    )

    # Threshold
    mask = tenengrad >= 2000

    # Convert mask to RGB so it can be placed next to RGB image
    mask_rgb = np.stack([mask * 255] * 3, axis=2).astype(np.uint8)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 8),
        sharex=True,
        sharey=True
    )

    axes[0].imshow(image)
    axes[0].set_title("Image")
    axes[0].axis("on")

    axes[1].imshow(mask_rgb)
    axes[1].set_title("Mask")
    axes[1].axis("on")

    axes[2].imshow(depth)
    axes[2].set_title("Depth")
    axes[2].axis("on")

    plt.tight_layout()
    plt.show()

    # coordinates of the crop
    row = pd.read_csv(Path(coord_path) / f"{name}_coords.csv").iloc[0]

    x1 = int(row["x1"])
    y1 = int(row["y1"])
    x2 = int(row["x2"])
    y2 = int(row["y2"])

    crop = image0[y1:y2, x1:x2, :]

    # crop depth and feature maps
    features = cv2.rotate(mask_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    feature_crop = features[y1:y2, x1:x2, :]
    depths = cv2.rotate(depth, cv2.ROTATE_90_COUNTERCLOCKWISE)
    depth_crop = depths[y1:y2, x1:x2]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 8),
        sharex=True,
        sharey=True
    )

    axes[0].imshow(crop)
    axes[0].set_title("Image")
    axes[0].axis("on")

    axes[1].imshow(feature_crop)
    axes[1].set_title("Mask")
    axes[1].axis("on")

    axes[2].imshow(depth_crop)
    axes[2].set_title("Depth")
    axes[2].axis("on")

    plt.tight_layout()
    plt.show()

relevant_depths = depth_crop[feature_crop[:, :, 0] > 0]
outlier_factor = 3
feature_threshold = 1e3
buffer_scaling = 1.0

center = np.median(relevant_depths)
std = np.std(relevant_depths)

# Filter outliers
relevant_depths_filtered = relevant_depths[
    np.abs(relevant_depths - center) < outlier_factor * std
]

# Check if sufficient number of features has been found
if len(relevant_depths_filtered) < feature_threshold:
    mask = np.zeros_like(depth_crop, dtype=int)

else:
    # Number of histogram bins
    num_bins = 50

    # Histogram
    hist, bin_edges = np.histogram(
        relevant_depths_filtered,
        bins=num_bins,
        range=(
            relevant_depths_filtered.min(),
            relevant_depths_filtered.max()
        )
    )

    # Find the peak bin
    peak_bin = np.argmax(hist)
    peak_value = hist[peak_bin]

    # Calculate bin centers
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Center = center of the peak bin
    center = bin_centers[peak_bin]

    # Standard deviation
    std = np.std(relevant_depths_filtered)

    # Final depth mask
    mask = np.logical_and(
        depth_crop > (center - std * buffer_scaling),
        depth_crop < (center + std * buffer_scaling)
    )
    
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 8),
        sharex=True,
        sharey=True
    )

    axes[0].imshow(crop)
    axes[0].set_title("Image")
    axes[0].axis("on")

    axes[1].imshow(feature_crop)
    axes[1].set_title("Mask")
    axes[1].axis("on")

    axes[2].imshow(mask)
    axes[2].set_title("Depth")
    axes[2].axis("on")

    plt.tight_layout()
    plt.show()






    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)

    image.shape




    # =========================================================
    # Side-by-side
    # =========================================================

    combined = np.hstack([
        image,
        mask_rgb
    ])

    # Convert RGB -> BGR for OpenCV writing
    combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)

    cv2.imwrite(
        str(debug_path / f"{name}_Tenengrad-debug.png"),
        combined
    )
    







    # # =========================================================
    # # 1. DoG
    # # =========================================================

    # k1 = 5
    # k2 = 11
    # dog_offset = 12
    # feature_threshold = 1e4
    # outlier_factor = 3

    # # image: (H, W, 3)
    # # Equivalent to torch.moveaxis(image.squeeze(), 2, 0)
    # # followed by torchvision gaussian_blur on each channel.
    # blur1 = gaussian_filter(
    #     image,
    #     sigma=(k1, k1, 0)
    # )

    # blur2 = gaussian_filter(
    #     image,
    #     sigma=(k2, k2, 0)
    # )

    # dog_score = blur1 - blur2 + dog_offset

    # rgb_thresh = dog_score >= 14
    # bin_thresh = np.sum(rgb_thresh, axis=2) >= 3

    # dog_score = np.sqrt(np.sum(dog_score**2, axis=2))

    

#     # k1 = 5
#     # k2 = 11

#     # blur1 = gaussian_filter(image, sigma=(k1, k1, 0))
#     # blur2 = gaussian_filter(image, sigma=(k2, k2, 0))

#     # dog = blur1 - blur2

#     # # One focus score per pixel
#     # dog_score = np.sqrt(np.sum(dog**2, axis=2))


#     # =========================================================
#     # 2. Tenengrad
#     # =========================================================


#     # on gray
#     gray = image.mean(axis=2)

#     gx = sobel(gray, axis=1)
#     gy = sobel(gray, axis=0)

#     tenengrad = gaussian_filter(
#         gx**2 + gy**2,
#         sigma=10
#     )

#     # threshold the channels simultaneously
#     rgb_thresh = tenengrad >= 5000

#     cv2.imwrite(f"{debug_path}_RGB-DoG-threshold.png", rgb_thresh.astype(np.uint8) * 255)


# # fig, axes = plt.subplots(
# #     1, 3,
# #     figsize=(18, 6),
# #     sharex=True,
# #     sharey=True
# # )

# # axes[0].imshow(image)
# # axes[0].set_title("Image 1")

# # axes[1].imshow(tenengrad)
# # axes[1].set_title("Image 2")

# # axes[2].imshow(rgb_thresh)
# # axes[2].set_title("Image 3")

# # for ax in axes:
# #     ax.axis("off")

# # plt.tight_layout()
# # plt.show()


# # =========================================================
# # 3. Normalize each method independently
# # =========================================================

# def normalize_score(score):
#     vmin = np.percentile(score, 1)
#     vmax = np.percentile(score, 99)

#     return np.clip(
#         (score - vmin) / (vmax - vmin),
#         0,
#         1
#     )

# dog_norm = normalize_score(dog_score)
# tenengrad_norm = normalize_score(tenengrad)


# # =========================================================
# # 4. Select the same fraction of pixels for each method
# # =========================================================

# # Example: top 10% highest-scoring pixels
# percentile = 90

# dog_mask = dog_norm >= np.percentile(dog_norm, percentile)
# tenengrad_mask = tenengrad_norm >= np.percentile(
#     tenengrad_norm,
#     percentile
# )


# # =========================================================
# # 5. Plot
# # =========================================================

# fig, axes = plt.subplots(
#     2, 3,
#     figsize=(20, 12),
#     sharex=True,
#     sharey=True
# )

# # Original
# axes[0, 0].imshow(image)
# axes[0, 0].set_title("Original")

# # DoG
# axes[0, 1].imshow(
#     dog_norm,
#     cmap="viridis",
#     vmin=0,
#     vmax=1
# )
# axes[0, 1].set_title("DoG")

# # Tenengrad
# axes[0, 2].imshow(
#     tenengrad_norm,
#     cmap="viridis",
#     vmin=0,
#     vmax=1
# )
# axes[0, 2].set_title("Tenengrad")

# # DoG selected regions
# axes[1, 1].imshow(dog_mask, cmap="gray")
# axes[1, 1].set_title("DoG: top 10%")

# # Tenengrad selected regions
# axes[1, 2].imshow(tenengrad_mask, cmap="gray")
# axes[1, 2].set_title("Tenengrad: top 10%")

# # Original again
# axes[1, 0].imshow(image)
# axes[1, 0].set_title("Original")

# for ax in axes.ravel():
#     ax.axis("off")

# plt.tight_layout()
# plt.show()


# #####






# from scipy.ndimage import laplace

# gray = image.mean(axis=0)  # if image is C,H,W

# lap = laplace(gray)
# focus = lap ** 2

# from scipy.ndimage import uniform_filter

# window = 31

# local_mean = uniform_filter(focus, size=window)
# local_mean_sq = uniform_filter(focus ** 2, size=window)

# focus_score = local_mean

# lap = laplace(gray)

# mean = uniform_filter(lap, size=window)
# mean_sq = uniform_filter(lap ** 2, size=window)

# focus_score = mean_sq - mean ** 2





# # threshold the channels simultaneously
# rgb_thresh = img_dog1 >= 14
# bin_tresh = np.sum(rgb_thresh, axis=0) >= 3




# relevant_depths = depth[bin_tresh]
# center = np.median(relevant_depths)
# std = np.std(relevant_depths)

# # filter outliers
# relevant_depths_filtered  = relevant_depths[np.abs(relevant_depths - center) < outlier_factor * std]




# blur1 = F.gaussian_blur(image, k1)
# blur2 = F.gaussian_blur(image, k2)

# img_dog1 = blur1 - blur2 + dog_offset

# # threshold the channels simultaneously
# rgb_thresh = img_dog1 >= 14
# bin_tresh = torch.sum(rgb_thresh, axis=0) >= 3

# relevant_depths = depth[bin_tresh]
# center = torch.median(relevant_depths)
# std = torch.std(relevant_depths)

# # filter outliers
# relevant_depths_filtered  = relevant_depths[torch.abs(relevant_depths - center) < outlier_factor * std]

# # check if sufficient number of features has been found
# # TODO tune this number
# if len(relevant_depths_filtered) < feature_threshold:
#     return torch.zeros_like(depth, dtype=int)

# # center = torch.median(relevant_depths_filtered)
# num_bins = 50  # Define the number of bins
# hist = torch.histc(relevant_depths_filtered, bins=num_bins, min=relevant_depths_filtered.min(), max=relevant_depths_filtered.max())

# # Step 3: Find the peak (the bin with the highest frequency)
# peak_bin = torch.argmax(hist)  # Index of the bin with the maximum frequency
# peak_value = hist[peak_bin]  # The frequency (value) of the peak

# # Step 4: Calculate the bin edges
# bin_edges = torch.linspace(relevant_depths_filtered.min(), relevant_depths_filtered.max(), num_bins + 1)

# # Step 5: Calculate the bin center for each bin
# bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# # The bin center for the peak bin
# center = bin_centers[peak_bin.item()]


# std = torch.std(relevant_depths_filtered)

# mask = torch.bitwise_and(depth > (center - std*buffer_scaling), depth < (center + std*buffer_scaling))

# # Setup paths
# src_path = Path(self.current_input_name)
# debug_root = 'debug'
# debug_path = Path(debug_root) / src_path.stem
# debug_path.parent.mkdir(parents=True, exist_ok=True)

# # Save RGB image
# img_rgb = torch.moveaxis(image.squeeze(), 0, 2)
# save_image(f"{debug_path}_rgb.png", img_rgb, color_convert=cv2.COLOR_RGB2BGR)

# # Save DoG image
# dog_img = (torch.moveaxis(img_dog1, 0, 2).cpu().numpy().astype(float) * 255 / 14).astype(np.uint8)
# cv2.imwrite(f"{debug_path}_DoG.png", dog_img)

# # Save RGB-DoG threshold image
# rgb_thresh_img = (torch.moveaxis(rgb_thresh, 0, 2).cpu().numpy().astype(np.uint8)) * 255
# cv2.imwrite(f"{debug_path}_RGB-DoG-threshold.png", rgb_thresh_img)

# # Save DoG threshold image
# bin_thresh_img = (1 - bin_tresh.cpu().numpy()).astype(np.uint8) * 255
# cv2.imwrite(f"{debug_path}_DoG-threshold.png", bin_thresh_img)

# # Analyze depth stats
# depth_np = relevant_depths.cpu().numpy()
# initial_mean, initial_std = np.mean(depth_np), np.std(depth_np)

# filtered = depth_np[(depth_np >= initial_mean - 3 * initial_std) & 
#                     (depth_np <= initial_mean + 3 * initial_std)]
# mean_d = center.cpu().numpy()
# std_d = std.cpu().numpy()

# # Normalize depth map for visualization
# float_image = depth.cpu().numpy()
# min_val, max_val = float_image.min(), float_image.max()
# normalized_image = (float_image - min_val) / (max_val - min_val) if max_val > min_val else np.zeros_like(float_image)

# # Save normalized depth image
# plt.figure(figsize=(6, 9), dpi=320)
# plt.imshow(normalized_image, cmap='Spectral_r')
# plt.axis('off')
# plt.tight_layout()
# plt.savefig(f"{debug_path}_normalized_depth.png")
# plt.close()

# # Save accepted depth overlay
# save_depth_overlay(normalized_image, mask, f"{debug_path}_accepted_depth.png")

# # Save colored histogram with peak highlight
# save_histogram(
#     data=depth_np,
#     mean_d=mean_d,
#     std_d=std_d,
#     initial_mean=initial_mean,
#     initial_std=initial_std,
#     output_path=f"{debug_path}_colored_hist.png",
#     highlight_line=mean_d + 0.065
# )