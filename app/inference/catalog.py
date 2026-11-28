"""Stable model identifiers and capture profiles shared through the API."""

import json
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]
PBL6_WEIGHTS = ROOT / "PBL6_AI" / "pbl6_ai_package" / "weights"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    sample_frames: int
    frame_interval_ms: int
    window_ms: int
    inference_interval_ms: int
    output_types: tuple[str, ...]
    required_paths: tuple[Path, ...]

    @property
    def available(self) -> bool:
        if not all(path.is_file() for path in self.required_paths):
            return False
        if self.model_id == "full075":
            try:
                manifest = json.loads(self.required_paths[1].read_text(encoding="utf-8"))
                return all((self.required_paths[1].parent / name).is_file()
                           for name in manifest["files"])
            except (OSError, ValueError, KeyError, TypeError):
                return False
        return True

    @property
    def training_evaluation(self) -> list[dict]:
        if not self.model_id.startswith("pbl6:"):
            return []
        manifest_path = PBL6_WEIGHTS / "MANIFEST.json"
        try:
            entry = json.loads(manifest_path.read_text(encoding="utf-8"))["models"][self.model_id.split(":", 1)[1]]
        except (OSError, ValueError, KeyError, TypeError):
            return []
        epoch = entry.get("epoch")
        source = "PBL6_AI/pbl6_ai_package/weights/MANIFEST.json"
        snapshots = []
        for field, dataset, keys in (
            ("val_metrics", "Validation ghi trong manifest", ("LS", "wLS", "hLS", "hwLS")),
            ("charades_metrics", "Charades", ("bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider")),
            ("cctv_metrics", "CCTV", ("bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider")),
            ("public_csg_389", "Public CSG 389", ("bleu4", "meteor", "rouge_l", "cider", "verb_acc", "same_cam_grounding", "directional_rev_grounding", "black_silence_rate")),
            ("uca_official_test_207v", "UCA official test 207 videos", ("task1_bleu1", "task1_bleu2", "task1_bleu4", "task1_rouge_l", "task1_cider", "task2_avg_chapters", "task2_loc_f1", "task2_bleu4", "task2_meteor", "task2_cider", "task2_soda_c")),
        ):
            values = entry.get(field)
            if isinstance(values, dict):
                metrics = {key: float(values[key]) for key in keys
                           if isinstance(values.get(key), (int, float))}
                if metrics:
                    snapshots.append({"dataset": dataset, "epoch": epoch, "metrics": metrics, "source": source})
        boundary = {key: float(entry[key]) for key in (
            "boundary_f1_4s", "boundary_f1_4s_uca", "boundary_f1_4s_charades")
            if isinstance(entry.get(key), (int, float))}
        if boundary:
            snapshots.append({"dataset": "Boundary evaluation (4s)", "epoch": epoch,
                              "metrics": boundary, "source": source})
        return snapshots

    def as_dict(self, active_model_id: str | None) -> dict:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "available": self.available,
            "loaded": self.model_id == active_model_id,
            "sample_frames": self.sample_frames,
            "frame_interval_ms": self.frame_interval_ms,
            "window_ms": self.window_ms,
            "inference_interval_ms": self.inference_interval_ms,
            "output_types": list(self.output_types),
            "training_evaluation": self.training_evaluation,
        }


def model_catalog(settings: Settings) -> dict[str, ModelSpec]:
    full = Path(settings.model_checkpoint_path) if settings.model_checkpoint_path else ROOT / "PBL6_Full075_Test_077" / "model075"
    scratch = Path(settings.scratch110k_checkpoint_path) if settings.scratch110k_checkpoint_path else ROOT / "models" / "scratch110k" / "cap_110k_best.pt"
    vocab = Path(settings.scratch110k_vocab_path) if settings.scratch110k_vocab_path else ROOT / "models" / "scratch110k" / "vocab_40k.json"
    specs = [
        ModelSpec("full075", "Full075 Qwen3-VL-2B", 4, 500, 1500, 3000, ("caption",), (full / "model.safetensors", full / "full-manifest.json")),
        ModelSpec("scratch110k", "Scratch110k Conv3D Transformer", 16, 250, settings.scratch110k_window_ms, settings.scratch110k_interval_ms, ("caption",), (scratch, vocab)),
    ]
    for key, name in (
        ("online_lvc_v2_purescratch", "OnlineLVC V2.5 Pure Scratch"),
        ("online_lvc_chapter_scratch", "OnlineLVC Chapter Scratch"),
        ("online_lvc_scratch", "OnlineLVC Scratch"),
        ("temporal_attn_scratch", "Temporal Attention Scratch"),
        ("s2vt_scratch", "S2VT Scratch"),
    ):
        paths = [PBL6_WEIGHTS / f"{key}.pt", PBL6_WEIGHTS / "vocabulary.json"]
        if key == "online_lvc_chapter_scratch":
            paths.append(PBL6_WEIGHTS / "chapter_vocabulary.json")
        elif key == "online_lvc_v2_purescratch":
            paths.append(PBL6_WEIGHTS / "pure_bpe_vocab.json")
        specs.append(ModelSpec(f"pbl6:{key}", name, 8, 250, 1750, 1500,
                               ("micro_step", "scene_popup", "chapter_summary"), tuple(paths)))
    return {spec.model_id: spec for spec in specs}
