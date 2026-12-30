"""
Download and extract the FULL open-access PhysioNet PTB-XL v1.0.3 dataset
(21,799 real 12-lead ECGs, ~1.71 GB official ZIP) with resume support.

Extracts `ptbxl_database.csv`, `scp_statements.csv`, and all `records100/` waveforms
into `datasets/raw/ptbxl/` (skipping `records500/` to save disk space and time),
then deletes the temporary ZIP once extraction completes cleanly.
"""
from __future__ import annotations

import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PTBXL_DIR = REPO_ROOT / "datasets" / "raw" / "ptbxl"
ZIP_PATH = REPO_ROOT / "datasets" / "raw" / "ptbxl_v1_0_3.zip"
ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MB


def download_with_resume(url: str, dest: Path, max_retries: int = 12) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ADME-CDSS-Research/1.0"})
    with urllib.request.urlopen(head_req, timeout=30) as resp:
        total_bytes = int(resp.headers.get("Content-Length", 0))

    for attempt in range(1, max_retries + 1):
        existing = dest.stat().st_size if dest.exists() else 0
        if total_bytes > 0 and existing >= total_bytes:
            print(f"ZIP already fully downloaded ({existing/1048576:.1f} MB).", flush=True)
            return

        headers = {"User-Agent": "ADME-CDSS-Research/1.0"}
        mode = "wb"
        if existing > 0 and existing < total_bytes:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
            print(f"[Attempt {attempt}/{max_retries}] Resuming from {existing/1048576:.1f} / {total_bytes/1048576:.1f} MB...", flush=True)
        else:
            existing = 0
            print(f"[Attempt {attempt}/{max_retries}] Downloading full PTB-XL v1.0.3 ZIP ({total_bytes/1048576:.1f} MB)...", flush=True)

        req = urllib.request.Request(url, headers=headers)
        t0 = time.time()
        downloaded = existing
        next_log_mb = ((existing // (100 * 1048576)) + 1) * 100

        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, mode) as f:
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    mb = downloaded / 1048576
                    if mb >= next_log_mb or (total_bytes > 0 and downloaded >= total_bytes):
                        elapsed = max(time.time() - t0, 1e-3)
                        rate = (downloaded - existing) / 1048576 / elapsed
                        pct = (downloaded / total_bytes * 100.0) if total_bytes else 0.0
                        print(
                            f"  {mb:6.1f} / {total_bytes/1048576:.1f} MB ({pct:5.1f}%) | {rate:.2f} MB/s",
                            flush=True,
                        )
                        next_log_mb += 100
        except Exception as exc:
            print(f"  Transient error ({exc}); retrying in 5s...", flush=True)
            time.sleep(5)
            continue

    final_size = dest.stat().st_size if dest.exists() else 0
    if total_bytes > 0 and final_size < total_bytes:
        raise RuntimeError(f"Download incomplete after {max_retries} attempts: {final_size}/{total_bytes} bytes")


def extract_records100(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting metadata + all records100/ waveforms into {out_dir}...", flush=True)
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        # Strip top-level folder prefix inside the PhysioNet zip
        prefix = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/"
        for name in members:
            if not name.startswith(prefix):
                continue
            rel = name[len(prefix):]
            if not rel or rel.endswith("/"):
                continue
            keep = rel in ("ptbxl_database.csv", "scp_statements.csv") or rel.startswith("records100/")
            if not keep:
                continue
            target = out_dir / rel
            if target.exists() and target.stat().st_size > 0 and rel.startswith("records100/"):
                extracted += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
            if extracted % 5000 == 0:
                print(f"  Extracted {extracted} files...", flush=True)

    print(f"Extraction complete: {extracted} files ready in {out_dir}", flush=True)


def main(keep_zip: bool = False) -> None:
    download_with_resume(ZIP_URL, ZIP_PATH)
    extract_records100(ZIP_PATH, PTBXL_DIR)
    if not keep_zip and ZIP_PATH.exists():
        ZIP_PATH.unlink()
        print(f"Cleaned up temporary archive {ZIP_PATH.name}.", flush=True)
    # Count exact .hea waveform headers
    n_hea = sum(1 for _ in (PTBXL_DIR / "records100").rglob("*.hea"))
    print(f"Verified {n_hea} real 100Hz 12-lead ECG header files on disk.", flush=True)


if __name__ == "__main__":
    main(keep_zip=False)
