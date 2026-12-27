import importlib
import leaf
import leaf.models
import leaf.visualization
import leaf.inference
import leaf.metrics

importlib.reload(leaf.models)
importlib.reload(leaf.visualization)
importlib.reload(leaf.inference)
importlib.reload(leaf.metrics)
importlib.reload(leaf)

from leaf import get_model_urls_for_config, download_models_for_config
from leaf import models
from leaf.visualization import CanopyVisualizer
from leaf.inference import Predictor
from leaf.metrics import canopy_evaluation_wrapper
from pathlib import Path
import re
from tqdm import tqdm
import os

# # pre-download models, default canopy_portrait
# downloaded = download_models_for_config()

# determine which root path to use based on existence of local or server path
ROOT_LOCAL = Path(
    "O:/Data-Work/22_Plant_Production-CH/224_Digitalisation/"
    "Jonas_Anderegg_Files/B_Data/02_CHWW001/Phenomobile"
)
ROOT_SERVER = Path(
    "/agroscope/Data-Work-CH/22_Plant_Production-CH/224_Digitalisation/"
    "Jonas_Anderegg_Files/B_Data/02_CHWW001/Phenomobile"
)
if ROOT_LOCAL.exists():
    ROOT = ROOT_LOCAL
elif ROOT_SERVER.exists():
    ROOT = ROOT_SERVER
else:
    raise FileNotFoundError("Could not find root directory.")

# list all plot directories in the data structure
DATE_DIRS = [d for d in ROOT.iterdir() if d.is_dir()]
CAMERA_DIRS = [
    d
    for date_dir in DATE_DIRS
    for d in date_dir.iterdir()
    if d.is_dir() and d.name.startswith("Camera")
]
PLOT_DIRS = [
    d
    for plot_dir in CAMERA_DIRS
    for d in plot_dir.iterdir()
    if d.is_dir() and re.fullmatch(r"[A-Za-z0-9]{11}", d.name)
]

PLOT_DIRS = sorted(PLOT_DIRS)

# temporary
PLOT_DIRS = PLOT_DIRS[:20]


print(f"Found {len(PLOT_DIRS)} plot directories to process")

task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
num_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))

PLOT_DIRS_TASK = PLOT_DIRS[task_id::num_tasks]

print(
    f"Task {task_id}/{num_tasks - 1}: "
    f"assigned {len(PLOT_DIRS_TASK)} plot directories"
)

# intialize predictor (adapt to canopy images!!)
pred = Predictor(config_name='changins_canopy')

# predict each plot directory, skipping those that have already been processed
for d in tqdm(
    PLOT_DIRS_TASK,
    desc=f"Task {task_id}",
    position=0,
    leave=True
    ):

    export_dst = Path(str(d).replace("B_Data", "E_Work")) / "predictions"
    if export_dst.exists():
        print(f"Skipping, output already exists: {export_dst}")
        continue

    pred.predict(
        images_src=d,
        export_dst=export_dst,
        sample_step=15,
        sample_random=True
    )

# get metrics for each plot directory
for d in tqdm(
    PLOT_DIRS_TASK,
    desc=f"Task {task_id}",
    position=0,
    leave=True
    ):
    export_dst = Path(str(d).replace("B_Data", "E_Work")) / "predictions"
    canopy_evaluation_wrapper(root_folder=export_dst, results_path=export_dst / 'canopy_results.csv')


# visualize
for d in tqdm(
    PLOT_DIRS_TASK,
    desc=f"Task {task_id}",
    position=0,
    leave=True
    ):
    vis = CanopyVisualizer(
        config_path="config", config_name='changins_canopy',
        vis_all=True,
        src_root=Path(str(d).replace("B_Data", "E_Work")) / "predictions",
        rgb_root=d,
        export_root=Path(str(d).replace("B_Data", "E_Work")) / "predictions",
        match_predictions=True
        )
    vis.visualize(parallel=True)
