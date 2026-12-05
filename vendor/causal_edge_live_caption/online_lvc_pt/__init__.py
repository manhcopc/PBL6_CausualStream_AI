"""Direction A (main system from 2026-12-01): frozen pretrained infrastructure + self-trained recognition and
captioning. Rules: AGENTS.md §3b. Pretrained weights load only in `online_lvc_pt.infra`; this package may reuse
pure layers from `online_lvc_v2`, never the other way round."""
