"""Download locked Direction A model checkpoints from Google Drive with SHA-256 verification.

Usage:
    python -m scripts.download_weights                 # download all 11 locked checkpoints (~531 MB)
    python -m scripts.download_weights --preset live   # download all Live Demo checkpoints (~313 MB)
    python -m scripts.download_weights --preset uca    # download only Official UCA weights (~74 MB)
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1F1C_---ODC6z5p2XAnBWNUg7EdZsgNeN?usp=sharing"

WEIGHTS: list[dict[str, str | float]] = [
    {
        "key": "c1_person_gpt2",
        "preset": "live",
        "drive_name": "c1_person_gpt2_best.pt",
        "rel_path": "output/pt_n4/c1_person_gpt2/best.pt",
        "mb": 77.00,
        "drive_id": "1xBIF8wf_HLj1UiS2gwxt6-oXRXTmNCzu",
        "sha256": "dff36886319237fb907f94050fc3f599a93d9ba600b11f66a56eab7ba03ebfd0",
    },
    {
        "key": "c1_uca_gpt2",
        "preset": "uca",
        "drive_name": "c1_uca_gpt2_best.pt",
        "rel_path": "output/pt_uca/official_test/c1_uca_gpt2_best.pt",
        "mb": 74.02,
        "drive_id": "1pDpYDZcAxFuXi-NIHzglkquNUoo7BZZp",
        "sha256": "f3a4a2484255a4841c0a82aea78dd9bc7140dbeb7997a5b31a7517e70aab4cbf",
    },
    {
        "key": "c1_activitynet",
        "preset": "live",
        "drive_name": "c1_activitynet_main_s22_best.pt",
        "rel_path": "output/pt_c1/main_s22/best.pt",
        "mb": 122.39,
        "drive_id": "1V158-6Ia-V30RyLHIW8-Kv9MHOWWHS8Q",
        "sha256": "cdf29af4229ea600a740f13643e3116d5b5aff1578d05915a802ca38aa0b4c7f",
    },
    {
        "key": "c1_youcook2",
        "preset": "bench",
        "drive_name": "c1_youcook2_main_best.pt",
        "rel_path": "output/pt_c1/e7_youcook2_main/best.pt",
        "mb": 120.39,
        "drive_id": "1P2yeFTnboeAbgM7e_fzfnmOPHh65aDrz",
        "sha256": "3373c424ca020b95f73da573275f787e50d7c9d8787e28e818d6b7348dc3420a",
    },
    {
        "key": "r1_app",
        "preset": "live",
        "drive_name": "r1a_app_temporal_causal.pt",
        "rel_path": "output/pt_n1_part_a/r1a_app_temporal_causal.pt",
        "mb": 33.76,
        "drive_id": "1ENhFyUo4pawTQPjyZr9BRovoQoUST_L3",
        "sha256": "90a7052b50854dda12d9b8f202d86a72756b9c1529a5278f1a8f5a7a2e0b5a89",
    },
    {
        "key": "r1_traj",
        "preset": "live",
        "drive_name": "r1a_traj_only_ema.pt",
        "rel_path": "output/pt_n1_part_a/r1a_traj_only_ema.pt",
        "mb": 26.23,
        "drive_id": "1IBznIZCKxG9bxy6j-sT4LI4JZSAXU05U",
        "sha256": "99f31718d2f6df8ff48171a45fb29695163962ce52576a55676f40f527286aa2",
    },
    {
        "key": "r2",
        "preset": "live",
        "drive_name": "r2_late_gated_det.pt",
        "rel_path": "output/pt_n2/r2_late_gated_det.pt",
        "mb": 23.55,
        "drive_id": "1LrEOYVsjo2o3pw6HhYdujWgKP7VNdZ4o",
        "sha256": "4d4ee3983321c353947517d68af7c5c47b811d19595df4d7bd8ca2d471973e27",
    },
    {
        "key": "r3",
        "preset": "live",
        "drive_name": "r3_causal_temporal_det.pt",
        "rel_path": "output/pt_n2/r3_causal_temporal_det.pt",
        "mb": 19.66,
        "drive_id": "1pQvRnKTRoneNu1Q6bwxfhPqZNUp7xHiH",
        "sha256": "78cd17ecc12ce94b0f0a14049f6ab149ae8dba9b7a852b1b6d420e0addbc5c75",
    },
    {
        "key": "r4",
        "preset": "live",
        "drive_name": "r4_causal_trained.pt",
        "rel_path": "output/pt_n3/r4_causal_trained.pt",
        "mb": 6.91,
        "drive_id": "1EiccFUKbY59B_WfTPi_Js-b4byLyisJ6",
        "sha256": "e85c14585d0e94aeb90fbb9b3d90dfe9ce586984b01a2040475df1c6c4c21b52",
    },
    {
        "key": "c2",
        "preset": "live",
        "drive_name": "c2_event_captioner.pt",
        "rel_path": "output/pt_stage3/c2_event_captioner.pt",
        "mb": 3.55,
        "drive_id": "1kO0zrP64DxtooZNX5HAULo0m22wkNgUe",
        "sha256": "bedd28ee7aae0096db7265fff07f9d02b2e0233e1dc547156abd52714eca5893",
    },
    {
        "key": "c1_person_scratch_bpe",
        "preset": "ablation",
        "drive_name": "c1_person_scratch_bpe_best.pt",
        "rel_path": "output/pt_n4/c1_person/best.pt",
        "mb": 23.45,
        "drive_id": "11TNL3RXPXXzx4qYuf8_y7Y9B6DCJMK-a",
        "sha256": "6ace226a81d7c0310797ac95b6050248e81e10a670269c118676f39b895916cd",
    },
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=("all", "live", "uca", "bench"), default="all")
    args = ap.parse_args()

    try:
        import gdown
    except ImportError as exc:
        raise SystemExit("Please install gdown first: pip install gdown") from exc

    root = Path(__file__).resolve().parents[1]
    selected = [w for w in WEIGHTS if args.preset == "all" or w["preset"] == args.preset]
    print(f"Google Drive Folder: {DRIVE_FOLDER_URL}")
    print(f"Downloading {len(selected)} checkpoint(s) for preset='{args.preset}'...")

    for item in selected:
        dst = root / str(item["rel_path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        expected = str(item["sha256"])
        if dst.is_file() and _sha256(dst) == expected:
            print(f"[SKIP] {item['rel_path']} already verified (SHA-256 OK)")
            continue
        url = f"https://drive.google.com/uc?id={item['drive_id']}"
        print(f"[DL] {item['drive_name']} ({item['mb']} MB) -> {item['rel_path']}")
        gdown.download(url, str(dst), quiet=False)
        got = _sha256(dst)
        if got != expected:
            raise RuntimeError(f"SHA-256 mismatch for {dst}: expected {expected}, got {got}")
        print(f"[OK] Verified SHA-256: {got[:16]}...")
    print("All requested checkpoints downloaded and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
