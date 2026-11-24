"""FULL backup to Hugging Face — everything that is ours.

Adds to the existing repo:
  checkpoints/<run>/   training checkpoints incl. optimizer states (~4.7GB)
  refs/                cloned KDG + W2T source data used by eval (~532MB)
  paper/               PAPER.md + paper.tex drafts
  data_root/           data/trivia_dataset.csv
  hf_upload.py, hf_backup.py, .gitignore -> code/
Skips: ARPO/ (not ours), .venv (reinstallable), .git (backed via GitHub),
__pycache__, stray 'nul'.
"""
import os, glob, shutil
from huggingface_hub import HfApi

REPO = "vweixin/knowing-doing-generalizing"
api = HfApi()
OUT = "out"

def up(local, remote):
    print(f"  {local} -> {remote}", flush=True)
    api.upload_folder(folder_path=local, path_in_repo=remote, repo_id=REPO)

# --- checkpoints: every checkpoint-* dir inside each run folder ---
for run in sorted(os.listdir(OUT)):
    rdir = os.path.join(OUT, run)
    if not os.path.isdir(rdir):
        continue
    for ck in sorted(os.listdir(rdir)):
        cdir = os.path.join(rdir, ck)
        if os.path.isdir(cdir) and ck.startswith("checkpoint-"):
            up(cdir, f"checkpoints/{run}/{ck}")

# --- cloned reference data ---
up("refs", "refs")

# --- paper drafts ---
os.makedirs(".hf_stage2/paper", exist_ok=True)
shutil.copy("PAPER.md", ".hf_stage2/paper/")
shutil.copy("paper.tex", ".hf_stage2/paper/")
up(".hf_stage2/paper", "paper")

# --- root data dir + root files ---
os.makedirs(".hf_stage2/data_root", exist_ok=True)
for f in glob.glob("../data/*"):
    shutil.copy(f, ".hf_stage2/data_root/")
up(".hf_stage2/data_root", "data_root")

for f, dst in [("hf_upload.py", "code/hf_upload.py"),
               ("hf_backup.py", "code/hf_backup.py"),
               ("../.gitignore", "code/.gitignore"),
               ("../README.md", "docs/README_root.md")]:
    api.upload_file(path_or_fileobj=f, path_in_repo=dst, repo_id=REPO)
    print(f"  {f} -> {dst}", flush=True)

shutil.rmtree(".hf_stage2")
print("BACKUP DONE ->", f"https://huggingface.co/{REPO}")
