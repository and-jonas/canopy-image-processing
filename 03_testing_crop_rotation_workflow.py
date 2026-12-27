import cv2 
from pathlib import Path
from tqdm import tqdm 
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import utils
import matplotlib.pyplot as plt

root_folder = 'O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/03_PreDiMix/Uitikon/20260423_Uitikon/Camera0'
cropping_offset_x1 = 1750
cropping_offset_x2 = 500
cropsize_x1 = 6144
cropsize_x2 = 4096


# find all directories in root folder, corresponding to plots
dirs = [d for d in Path(root_folder).iterdir() if d.is_dir()]

# Group directories by their last 5 characters
groups = defaultdict(list)

for plot_dir in dirs:
    # check if is a plot directory name (8 characters)
    if len(plot_dir.name) != 8:
        continue
    group_id = plot_dir.name[-5:]
    groups[group_id].append(plot_dir)

# Process each plot
for group_id, plot_dirs in tqdm(groups.items(), desc="Processing plots"):
    # Combine images from all folders belonging to this group
    images = []
    for plot_dir in sorted(plot_dirs):
        images.extend(utils.get_images(plot_dir))
    for idx, image_path in enumerate(images, start=0):

        img = cv2.imread(str(image_path))

        if img is None:
            print(f"reading image: {str(image_path)} was unsuccessful")
            continue

        if img.shape == (cropsize_x1, cropsize_x2, 3):
            print(f"image {str(image_path)} , is already cropped to: {img.shape}")
            continue

        elif img.shape != (5464, 8192, 3) and img.shape != (8192, 5464, 3):
            print(f"image {str(image_path)} , has unexpected shape: {img.shape}")
            continue

        # Detect marker on initial focal plane
        if idx % 15 == 0:
            marker, score, best_corner = utils.find_marker(img)
            # m = cv2.resize(marker, (100, 100), interpolation=cv2.INTER_AREA)
            # output_path = image_path.parents[2] / "markers2" / f"marker_{image_path.parents[0].name}_{image_path.name}"
            # output_path.parent.mkdir(exist_ok=True, parents=True)
            # cv2.imwrite(str(output_path), cv2.cvtColor(m, cv2.COLOR_BGR2RGB))

        # Rotate if needed
        if img.shape == (5464, 8192, 3) and best_corner == 'bottom_left':
            img_rotate = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif img.shape == (5464, 8192, 3) and best_corner == 'top_right':
            img_rotate = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif img.shape == (5464, 8192, 3) and best_corner != 'bottom_left':
            Warning(f"shape: {img.shape} and best_corner: {best_corner} not matching for image {str(image_path)}. Rotating based on image shape.")
            img_rotate = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif img.shape == (8192, 5464, 3) and best_corner == 'bottom_left':
            img_rotate = cv2.rotate(img, cv2.ROTATE_180)
        else:
            img_rotate = img

        # Test ROI
        test_img = img_rotate.copy()
        cv2.rectangle(test_img,(cropping_offset_x2, cropping_offset_x1), (cropping_offset_x2 + cropsize_x2, cropping_offset_x1 + cropsize_x1),(0,255,0),10)
        plt.imshow(test_img)
        plt.show()

        img_crop = img_rotate[cropping_offset_x1:cropping_offset_x1+cropsize_x1, cropping_offset_x2:cropping_offset_x2+cropsize_x2, :]

        if img_crop.shape != (cropsize_x1, cropsize_x2, 3):
            print(f"cropping image failed somehow {str(image_path)} , it is cropped to: {img_crop.shape}")
            continue

        








# # Find all files in root
# files = Path(root_folder).rglob("*.*")
# files = sorted([file for file in files])

# # Iterate all found files
# for file in tqdm(files):
    
#     # read in the image
#     img = cv2.imread(str(file))

#     if img is None:
#         print(f"reading image: {str(file)} was unsuccessfull")
#         continue

#     if img.shape == (cropsize_x1, cropsize_x2, 3):
#         print(f"image {str(file)} , is already cropped to: {img.shape}")
#         continue
    
#     elif img.shape != (5463, 8191, 3):
#         print(f"image {str(file)} , has unexpected shape: {img.shape}")
#         continue

#     # Test ROI
#     # cv2.rectangle(img,(cropping_offset_x2, cropping_offset_x1), (cropping_offset_x2 + cropsize_x2, cropping_offset_x1 + cropsize_x1),(0,255,0),10)

#     img_crop = img[cropping_offset_x1:cropping_offset_x1+cropsize_x1, cropping_offset_x2:cropping_offset_x2+cropsize_x2, :]

#     if img_crop.shape != (cropsize_x1, cropsize_x2, 3):
#         print(f"cropping image failed somehow {str(file)} , it is cropped to: {img_crop.shape}")
#         continue
    
#     if rotate_image:
#         img_crop = cv2.rotate(img_crop, cv2.ROTATE_90_CLOCKWISE)

#     # determine the new export path
#     export_path = Path(str(file).replace(*export_replace))
#     export_path = export_path.with_suffix(export_params['extension'])

#     # create folders if necessary
#     export_path.parent.mkdir(parents=True, exist_ok=True)

#     # Write image
#     cv2.imwrite(str(export_path), img_crop, export_params['cv2_params'])

# # Define a function to process each file
# def process_file(file):
#     # read in the image
#     img = cv2.imread(str(file))

#     if img is None:
#         return f"reading image: {str(file)} was unsuccessful"

#     if img.shape == (cropsize_x1, cropsize_x2, 3):
#         return f"image {str(file)} is already cropped to: {img.shape}"
    
#     elif img.shape != (5463, 8191, 3):
#         return f"image {str(file)} has unexpected shape: {img.shape}"

#     img_crop = img[cropping_offset_x1:cropping_offset_x1 + cropsize_x1, cropping_offset_x2:cropping_offset_x2 + cropsize_x2, :]

#     if img_crop.shape != (cropsize_x1, cropsize_x2, 3):
#         return f"cropping image failed somehow {str(file)}, it is cropped to: {img_crop.shape}"

#     if rotate_image:
#         img_crop = cv2.rotate(img_crop, cv2.ROTATE_90_CLOCKWISE)

#     # determine the new export path
#     export_path = Path(str(file).replace(*export_replace))
#     export_path = export_path.with_suffix(export_params['extension'])

#     # create folders if necessary
#     export_path.parent.mkdir(parents=True, exist_ok=True)

#     # Write image
#     cv2.imwrite(str(export_path), img_crop, export_params['cv2_params'])

#     return f"Processed {str(file)}"

# # Find all files in root
# files = Path(root_folder).rglob("*.*")
# files = sorted([file for file in files])

# # Use ThreadPoolExecutor to process files in parallel
# with ThreadPoolExecutor() as executor:
#     results = list(tqdm(executor.map(process_file, files), total=len(files)))

# # Print results
# for result in results:
#     print(result)
