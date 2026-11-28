"""Automated End-to-End Verification Client for PBL6 100% Zero-Pretrain AI Package.

Verifies:
  1. Static & runtime Zero-Pretrain audit (no pretrained weight imports; random-init weights only).
  2. Direct Python SDK (`PBL6AIEngine`) across all 3 models (`online_lvc_scratch`, `temporal_attn_scratch`, `s2vt_scratch`).
  3. REST API: `/health`, `/api/v1/models`, `/api/v1/analyze/clip`, `/api/v1/analyze/video-chapters`.
  4. Stateful Live Camera HTTP Push (`/api/v1/sessions/{cam}/frame-b64` + `/flush`).
  5. Full-Duplex WebSocket Live Stream (`WS /ws/v1/stream/{cam}`) verifying `ready`, `scene_popup`,
     `micro_update`, and flexible `chapter_summary` JSON events!

Run:
    python test_client.py
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

PKG_DIR = Path(__file__).resolve().parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ai_engine import PBL6AIEngine
from ai_server import create_app


def audit_zero_pretrain_codebase() -> None:
    forbidden = ("IMAGENET1K", "KINETICS400", "Swin3D_T_Weights", "FasterRCNN", "SSDLite", "from_pretrained")
    py_files = sorted((PKG_DIR / "ai_core").rglob("*.py"))
    for py in py_files:
        txt = py.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in txt, f"Forbidden pretrained token '{token}' found in {py.relative_to(PKG_DIR)}!"
    print(f"[PASS 1/5] Static Zero-Pretrain audit: 0 pretrained weight references across {len(py_files)} files in ai_core/.")


def test_python_sdk_all_3_models(engine: PBL6AIEngine) -> None:
    npz_path = PKG_DIR / "samples/sample_action_8f.npz"
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as arc:
            clip = arc["pixels"].copy()
    else:
        clip = np.full((8, 224, 224, 3), 80, dtype=np.uint8)
        for i in range(8):
            clip[i, 50:150, 30 + i * 8 : 80 + i * 8] = 220

    sdk_keys = ["online_lvc_scratch", "temporal_attn_scratch", "s2vt_scratch"]
    if "online_lvc_v2_purescratch" in engine.available_ckpts:
        sdk_keys.insert(0, "online_lvc_v2_purescratch")

    for key in sdk_keys:
        res = engine.analyze_clip(clip, model_key=key, multi_region=True, reset_tracker=True)
        assert res["zero_pretrain"] is True
        assert res["model_key"] == key
        assert len(res["closed_probs"]) == 6
        assert len(res["motion_roi_box"]) == 4
        print(
            f"  - SDK {key:25s}: action={res['action']:8s} | cap='{res['caption'][:42]}' "
            f"| regions={res['multi_region']['region_count']} | {res['latency_ms']:.1f} ms"
        )

    # Also verify pure-physics static & black-frame silence guard
    static_clip = np.full((8, 224, 224, 3), 110, dtype=np.uint8)
    s_res = engine.analyze_clip(static_clip, model_key="online_lvc_scratch", multi_region=True)
    assert s_res["is_silence"] is True, f"Static clip should be silence, got {s_res}"
    if "online_lvc_v2_purescratch" in engine.available_ckpts:
        black_clip = np.zeros((8, 224, 224, 3), dtype=np.uint8)
        b_res = engine.analyze_clip(black_clip, model_key="online_lvc_v2_purescratch", multi_region=True)
        assert b_res["is_silence"] is True, f"V2 black clip should be silence, got {b_res}"
    print(f"[PASS 2/5] Direct Python SDK passed on all {len(sdk_keys)} 100% From-Scratch models + Silence Guard.")


def test_rest_api_endpoints(client: TestClient) -> None:
    # /health
    r = client.get("/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok" and h["zero_pretrain"] is True and h["online_causal"] is True

    # /api/v1/models
    r = client.get("/api/v1/models")
    assert r.status_code == 200
    models = r.json()["models"]
    expected_keys = {"online_lvc_scratch", "temporal_attn_scratch", "s2vt_scratch"}
    if (PKG_DIR / "weights/online_lvc_chapter_scratch.pt").is_file():
        expected_keys.add("online_lvc_chapter_scratch")
    if (PKG_DIR / "weights/online_lvc_v2_purescratch.pt").is_file():
        expected_keys.add("online_lvc_v2_purescratch")
    assert {m["key"] for m in models} == expected_keys
    assert all(m["zero_pretrain"] is True for m in models)

    primary_key = "online_lvc_v2_purescratch" if "online_lvc_v2_purescratch" in expected_keys else "online_lvc_scratch"

    # /api/v1/analyze/clip
    npz_path = PKG_DIR / "samples/sample_action_8f.npz"
    with npz_path.open("rb") as f:
        r = client.post(
            f"/api/v1/analyze/clip?model_key={primary_key}&multi_region=true",
            files={"file": (npz_path.name, f, "application/octet-stream")},
        )
    assert r.status_code == 200, r.text
    clip_json = r.json()
    assert clip_json["zero_pretrain"] is True and "action_vi" in clip_json
    if primary_key == "online_lvc_v2_purescratch":
        exp = clip_json.get("explainability", {})
        assert len(exp.get("motion_roi_box", [])) == 4
        assert "boundary_prob" in exp and isinstance(exp.get("top_verbs"), list) and isinstance(exp.get("top_objects"), list)

    # /api/v1/analyze/video-chapters (real 22s Trinh Ca Phe video -> popup + flexible ~15s chapter summary!)
    vid_path = PKG_DIR / "samples/sample_trinhcaphe_22s.mp4"
    assert vid_path.exists(), f"Missing sample video {vid_path}"
    with vid_path.open("rb") as f:
        r = client.post(
            f"/api/v1/analyze/video-chapters?model_key={primary_key}&min_sec=6&target_sec=15&max_sec=28&step_sec=1.5",
            files={"file": (vid_path.name, f, "video/mp4")},
        )
    assert r.status_code == 200, r.text
    ch_json = r.json()
    assert ch_json["stats"]["chapters_count"] >= 1
    assert ch_json["stats"]["popups_count"] >= 1
    print(
        f"[PASS 3/5] REST API passed! Video '{vid_path.name}' ({ch_json['meta']['duration_sec']}s) -> "
        f"{ch_json['stats']['popups_count']} scene popups, {ch_json['stats']['chapters_count']} flexible chapters, "
        f"avg {ch_json['stats']['avg_step_latency_ms']} ms/step ({ch_json['stats']['realtime_speedup_x']}x realtime)."
    )
    for ch in ch_json["chapters"]:
        print(
            f"    * Chapter #{ch['chapter_id']} [{ch['time_range']} | {ch['duration_sec']}s]: "
            f"{ch['title_vi']} ({ch['close_reason']})"
        )


def test_stateful_http_camera_session(client: TestClient) -> None:
    cam_id = "cam_cafe_http_01"
    r = client.post(
        f"/api/v1/sessions/{cam_id}",
        json={"model_key": "s2vt_scratch", "min_sec": 4.0, "target_sec": 8.0, "max_sec": 15.0, "step_sec": 1.5},
    )
    assert r.status_code == 200

    popups = []
    summaries = []
    for i in range(18):
        img = np.full((240, 320, 3), 70, dtype=np.uint8)
        x0 = 20 + (i * 12) % 200
        cv2.rectangle(img, (x0, 50), (x0 + 60, 190), (220, 200, 180), -1)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        resp = client.post(
            f"/api/v1/sessions/{cam_id}/frame-b64",
            json={"image_b64": b64, "timestamp_sec": round(i * 0.5, 2)},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        if data["scene_popup"]:
            popups.append(data["scene_popup"])
        if data["chapter_summary"]:
            summaries.append(data["chapter_summary"])

    fl = client.post(f"/api/v1/sessions/{cam_id}/flush")
    assert fl.status_code == 200
    if fl.json()["chapter_summary"]:
        summaries.append(fl.json()["chapter_summary"])

    dl = client.delete(f"/api/v1/sessions/{cam_id}")
    assert dl.status_code == 200
    assert len(popups) >= 1 and len(summaries) >= 1
    print(f"[PASS 4/5] Stateful HTTP Session passed! Emitted {len(popups)} popup(s) & {len(summaries)} chapter summary(ies).")


def test_websocket_live_stream(client: TestClient) -> None:
    received_types: list[str] = []
    ws_model = (
        "online_lvc_v2_purescratch"
        if (PKG_DIR / "weights/online_lvc_v2_purescratch.pt").is_file()
        else "online_lvc_scratch"
    )
    with client.websocket_connect(
        f"/ws/v1/stream/cam_ws_01?model_key={ws_model}&min_sec=4&target_sec=8&max_sec=14&step_sec=1.5"
    ) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["zero_pretrain"] is True
        received_types.append(ready["type"])

        # Send 18 frames with timestamps (0.0s .. 8.5s) -> triggers scene_popup + micro_updates
        for i in range(18):
            img = np.full((240, 320, 3), 65, dtype=np.uint8)
            x0 = 30 + (i * 10) % 190
            cv2.rectangle(img, (x0, 45), (x0 + 55, 185), (230, 190, 120), -1)
            ok, buf = cv2.imencode(".jpg", img)
            assert ok
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            ws.send_json({"type": "frame", "image_b64": b64, "t_sec": round(i * 0.5, 2)})

        ws.send_json({"type": "flush"})
        while True:
            msg = ws.receive_json()
            received_types.append(msg["type"])
            if msg["type"] == "flushed":
                break

    assert "scene_popup" in received_types, f"Missing scene_popup in {received_types}"
    assert "micro_update" in received_types, f"Missing micro_update in {received_types}"
    assert "chapter_summary" in received_types, f"Missing chapter_summary in {received_types}"
    print(f"[PASS 5/5] WebSocket Live Stream passed! Event sequence types: {sorted(set(received_types))}.")


def main() -> None:
    audit_zero_pretrain_codebase()
    engine = PBL6AIEngine()
    test_python_sdk_all_3_models(engine)
    app = create_app(engine=engine)
    client = TestClient(app)
    test_rest_api_endpoints(client)
    test_stateful_http_camera_session(client)
    test_websocket_live_stream(client)
    print("\nALL 5/5 VERIFICATION SUITES PASSED — PACKAGE READY FOR BE/FE HANDOFF!")


if __name__ == "__main__":
    main()
