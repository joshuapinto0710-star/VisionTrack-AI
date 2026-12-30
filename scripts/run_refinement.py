import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.annotation.refinement import refine_annotations

OUT = Path(__file__).resolve().parent.parent / "evaluation" / "four_video_validation"
videos = ["2024-04-21 10-25-27", "2024-04-23 10-31-54", "2024-04-24 10-35-00", "2024-04-26 10-38-50"]

for stem in videos:
    rf_path = OUT / f"{stem.replace(' ','_')}_rf_detr_annotations.json"
    rt_path = OUT / f"{stem.replace(' ','_')}_rtdetr_annotations.json"
    if not rf_path.exists() or not rt_path.exists():
        print(f"skip {stem}: missing files")
        continue
    rf = json.loads(rf_path.read_text(encoding="utf-8"))
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    refined = refine_annotations(
        rf["frames"], rt["frames"],
        primary_model="rf-detr-nano",
        secondary_model="rtdetr-v2-r18vd",
    )
    out_path = OUT / f"{stem.replace(' ','_')}_refined_annotations.json"
    out_path.write_text(json.dumps(refined, indent=2), encoding="utf-8")
    n_orig = sum(len(f.get("annotations",[])) for f in rf["frames"])
    n_ref = sum(len(f.get("annotations",[])) for f in refined["frames"])
    print(f"{stem}: orig={n_orig} refined={n_ref} reasons={len(refined['reasons'])}")
print("done")
