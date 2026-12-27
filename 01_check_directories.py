
from pathlib import Path
from collections import defaultdict
import cv2
from tqdm import tqdm
import utils
import csv

# base path
# BASE = Path("O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/03_PreDiMix/Uitikon/")
BASE = Path("/agroscope/Data-Work-CH/22_Plant_Production-CH/224_Digitalisation/Jonas_Anderegg_Files/B_Data/03_PreDiMix/Uitikon/")

# =================================================================================================
# Ensure that a multiple of 15 images is present for each plot
# =================================================================================================

# get paths
folders = []

for sub_dir in BASE.iterdir():
    if not sub_dir.is_dir():
        continue

    for camera_dir in sub_dir.iterdir():
        if camera_dir.exists():
            # collect only directories whose name starts with 8 digits (YYYYMMDD)
            # and exclude any that contain "Leaf" (case-insensitive)
            for p in camera_dir.iterdir():
                if not p.is_dir():
                    continue
                name = p.name
                if not re.match(r'^\d{8}', name):
                    continue
                if 'leaf' in name.lower():
                    continue
                folders.append(p)


problem_folders = []

for folder in tqdm(folders, desc="Processing folders"):

    # Only keep folders whose name starts with CHWW
    if not re.match(r'^\d{8}', folder.name):
        continue

    # Count JPG files (adjust pattern if needed)
    n_files = len(list(folder.glob("*.JPG")))

    if n_files % 15 != 0:
        problem_folders.append({
            "folder": str(folder),
            "n_files": n_files,
            "remainder": n_files % 15
        })

# Save log
log_file = BASE / "folders_with_incorrect_file_count.csv"

pd.DataFrame(problem_folders).to_csv(
    log_file,
    index=False
)