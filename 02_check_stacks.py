from pathlib import Path
from collections import defaultdict
import cv2
from tqdm import tqdm
import utils
import csv

# base path
BASE = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/03_PreDiMix/Uitikon/")
# BASE = Path("/agroscope/Data-Work-CH/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/03_PreDiMix/Uitikon/")

csv_path = BASE / "marker_scores.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["image_path", "score"])

for camera_dir in BASE.rglob("Camera*"):

    print(f'PROCESSING: {str(camera_dir)}')

    # Group directories by their last 5 characters
    groups = defaultdict(list)

    for plot_dir in camera_dir.iterdir():

        if len(plot_dir.name) < 5:
            continue

        group_id = plot_dir.name[-5:]
        groups[group_id].append(plot_dir)

    # Process each plot
    for group_id, plot_dirs in tqdm(groups.items(), desc="Processing plots"):

        # Combine images from all folders belonging to this group
        images = []
        for plot_dir in sorted(plot_dirs):
            images.extend(utils.get_images(plot_dir))

        # Sample images 1, 16, 31, 46, ...
        sampled_images = images[0::15]

        for image_path in sampled_images:
            img = cv2.imread(str(image_path))
            marker, score, best_corner = utils.find_marker(img)
            with open(csv_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow([str(image_path), float(score)])
            m = cv2.resize(marker, (100, 100), interpolation=cv2.INTER_AREA)
            output_path = image_path.parents[2] / "markers2" / f"marker_{image_path.parents[0].name}_{image_path.name}"
            output_path.parent.mkdir(exist_ok=True, parents=True)
            cv2.imwrite(str(output_path), cv2.cvtColor(m, cv2.COLOR_BGR2RGB))


