"""Brand-neutral multi-model annotation architecture for Forest Bird AF benchmarks.

Packages:
  - ``brand_neutral_annotator.still``: Tri-model static image annotation
    (Qwen3-VL-32B/8B + SAM 2.1 Hiera Large + Molmo3-8B), 3-panel visual audit
    sheet generation, human/VLM verdict fusion with strict geometric invariants,
    and an SVG browser review workbench.
  - ``brand_neutral_annotator.video``: Video-AF v4.2 continuous-video auto-labeling
    (Qwen3-VL keyframes + multi-source SAM 2.1 body/head tracking + CoTracker3
    bidirectional point tracking + local TTA recheck + temporal anti-drift fusion)
    and Video-AF Studio v2 browser workbench.
"""

__all__ = ["still", "video"]
