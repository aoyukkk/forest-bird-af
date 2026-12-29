"""Central paths, constants, cache roots, and curated dev/regression sets for Video-AF v4.2."""
from __future__ import annotations

import os
import pathlib

VAF_DIR = pathlib.Path(os.environ.get("VAF_DIR", str(pathlib.Path.cwd() / "video_af_work")))
OPEN_ROOT = pathlib.Path(os.environ.get("VAF_OPEN_ROOT", str(VAF_DIR / "videos")))
MANIFEST_PATH = pathlib.Path(os.environ.get("VAF_MANIFEST_PATH", str(OPEN_ROOT / "manifest.json")))
RUN_ROOT = pathlib.Path(os.environ.get("VAF_RUN_ROOT", str(VAF_DIR / "open248_run")))
SHARD_RESULTS = pathlib.Path(os.environ.get("VAF_SHARD_RESULTS", str(RUN_ROOT / "results")))
PILOT6_OUT = pathlib.Path(os.environ.get("VAF_PILOT6_OUT", str(VAF_DIR / "pilot6" / "out_v2")))
V3_DRAFTS_DIR = pathlib.Path(os.environ.get("VAF_V3_DRAFTS_DIR", str(VAF_DIR / "open248_drafts")))
V4_ROOT = pathlib.Path(os.environ.get("VAF_V4_ROOT", str(RUN_ROOT / "v4")))
# Isolated v4.2 cache root so v4.1 caches (body_masks/head_masks/local_rechecks) remain read-only.
V4_CACHE_ROOT = pathlib.Path(os.environ.get("VAF_CACHE_ROOT", str(V4_ROOT / "v4_2_cache")))
COTRACKER_LOCAL_REPO = pathlib.Path(os.environ.get("VAF_COTRACKER_REPO", str(pathlib.Path.home() / ".cache" / "co-tracker")))
DECISIONS_V3_BACKUP = V4_ROOT / "open248_review_decisions.v3_50_backup.json"

SCORE_W = 384.0
SCORE_H = 256.0
V4_VERSION = "v4.2"
BODY_RAW_CACHE_VERSION = "body-raw-4.2-3"
BODY_CACHE_VERSION = "body-4.2-5"
BODY_FILTER_VERSION = "body-filter-4.2-4"
AUDIT_VERSION = "audit-4.2-1"
HEAD_CACHE_VERSION = "head-4.2-1"
VLM_CACHE_VERSION = "vlm-4.2-1"
SAM_MODEL = "facebook/sam2.1-hiera-large"

BODY_SAM_CONFIG = {
    "model": SAM_MODEL,
    "size": [576, 384],
    "probe_radius": 8,
    "seam_overlap": 4,
    "early_stop_empty_frames": 8,
    "multi_anchor_small_area": 600.0,
    "jump_anchor_diag_mult": 0.90,
    "jump_anchor_cw_frac": 0.16,
}

BODY_FILTER_CONFIG = {
    "version": BODY_FILTER_VERSION,
    "min_root_iou": 0.12,
    "min_pix": 6,
    "ar_floor": 5.8,
    "ar_mult": 2.2,
    "area_lo": 0.16,
    "area_hi": 3.8,
    "max_q_strong": 1.15,
    "max_q_weak": 1.75,
    "seam_agree_iou": 0.35,
    "cut_disagree_iou": 0.15,
    "dominant_area_ratio": 4.0,
    "dominant_overlap": 0.45,
    "lab_max_dist_root": 0.56,
    "lab_ring_margin": 0.04,
    "lab_reject_dist": 0.62,
    "static_frames": 4,
    "static_disp": 0.75,
    "static_iou": 0.85,
    "static_prior_speed": 2.0,
    "border_edge_px": 2.0,
    "single_anchor_block": 8,
}

HEAD_SAM_CONFIG = {"model": SAM_MODEL, "roi_net_size": 384}
TTA_CONFIG = {
    "original": 2.8,
    "tight": 1.8,
    "min_side": 160,
    "tight_min": 48,
    "flip": True,
    "floor": 2.5,
    "fraction": 0.06,
    "large_side": 45,
}
OCCLUSIONS = {"facing_away", "reed", "leaf_or_twig", "head_hidden"}


def pts_us(fi: int) -> int:
    return round(fi * 1_000_000 / 24)


# All 19 human-flagged clips from v3 review (12 head/exit/dive/cross/turn + 7 eye)
DEV_FLAGGED_19 = [
    "V1031", "V1079", "V1323", "V1023", "V1151", "V1279", "V1343",
    "V1271", "V1431", "V1463", "V1495", "V1315", "V015", "V1291",
    "V1267", "V1003", "V1035", "V1055", "V1059",
]

# 10 diverse human-approved regression clips (zero regression gate)
DEV_APPROVED_10 = [
    "V1015", "V1095", "V1163", "V1535", "V1207",
    "V1027", "V021", "V1231", "V1289", "V1047",
]

DEV_29_IDS = DEV_FLAGGED_19 + DEV_APPROVED_10

PROBE5_IDS = ["V019", "V1143", "V1415", "V1225", "V1405"]
DEV34_IDS = DEV_29_IDS + PROBE5_IDS

# +6 non-dev high-risk probes from Astra v4.2 audit:
#   V1065/V1321 (FoliageOccl multi-KF), V1375 (TwoBirdCross edge entry),
#   V1507/V1539 (DiveTurn late entry), V009 (FrameInOut both borders)
PROBE6_V42_IDS = ["V1065", "V1321", "V1375", "V1507", "V1539", "V009"]
DEV40_IDS = DEV34_IDS + PROBE6_V42_IDS

SMOKE6_IDS = [DEV_FLAGGED_19[i] for i in (17, 16, 3, 18, 9, 14)]

SCENE_ASCII = {
    "俯冲转向": "DiveTurn",
    "动态空林": "EmptyForest",
    "动态空水": "EmptyWater",
    "双鸟交叉": "TwoBirdCross",
    "头身回退": "HeadBodyBack",
    "小鸟接近": "SmallApproach",
    "枝叶遮挡": "FoliageOccl",
    "潜水再现": "DiveResurface",
    "画面进出": "FrameInOut",
    "短时全遮": "ShortFullOccl",
    "穿越芦苇": "Reeds",
    "脱焦恢复": "DefocusRecover",
    "起飞跟随": "TakeoffTrack",
    "转头露眼": "HeadTurnEye",
    "近岸倒影": "Reflection",
    "遮眼露头": "EyeOcclHeadVis",
}
