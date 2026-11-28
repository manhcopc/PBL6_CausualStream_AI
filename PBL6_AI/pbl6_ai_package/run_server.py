"""One-command launcher for the PBL6 100% From-Scratch Online LVC AI Microservice."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PBL6 100% From-Scratch Online LVC AI Service")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--default-model",
        default="online_lvc_v2_purescratch",
        choices=[
            "online_lvc_v2_purescratch",
            "online_lvc_chapter_scratch",
            "online_lvc_scratch",
            "temporal_attn_scratch",
            "s2vt_scratch",
        ],
        help="Default 100% from-scratch model (default: online_lvc_v2_purescratch — V2.5 Pure-Scratch exp013)",
    )
    parser.add_argument("--device", default="", help="Force 'cuda' or 'cpu' (auto-detected if omitted)")
    parser.add_argument(
        "--video-dirs",
        default="",
        help="Optional extra directories (os.pathsep-separated) to expose in /demo random video pool",
    )
    args = parser.parse_args()

    os.environ["PBL6_DEFAULT_MODEL"] = args.default_model
    if args.device:
        os.environ["PBL6_DEVICE"] = args.device
    if args.video_dirs:
        os.environ["PBL6_VIDEO_DIRS"] = args.video_dirs

    project = Path(__file__).resolve().parents[1]
    if (project / "online_lvc/multiperson.py").is_file():
        sys.path.append(str(project))

    print(f"[PBL6 AI Service] Starting on http://{args.host}:{args.port}")
    print(f"[PBL6 AI Service] Live Demo UI: http://127.0.0.1:{args.port}/demo")
    print(f"[PBL6 AI Service] Swagger UI:   http://127.0.0.1:{args.port}/docs")
    print(f"[PBL6 AI Service] Mode: 100% Zero-Pretrain From-Scratch (default={args.default_model})")
    uvicorn.run("ai_server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
