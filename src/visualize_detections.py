"""Save labelled prediction-versus-ground-truth images for the report and PPT."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2

def visualize(annotations: Path, predictions: Path, output_dir: Path, limit: int = 12) -> int:
    records=json.loads(annotations.read_text(encoding="utf-8")); pred={r["image_name"]:r["detections"] for r in json.loads(predictions.read_text(encoding="utf-8"))}; output_dir.mkdir(parents=True,exist_ok=True)
    for stale in output_dir.glob("*_detection.jpg"):
        stale.unlink()
    saved=0
    for rec in records:
        if saved >= limit: break
        image=cv2.imread(rec["image_path"])
        if image is None: continue
        for b in rec["boxes"]:
            cv2.rectangle(image,(round(b["x1"]),round(b["y1"])),(round(b["x2"]),round(b["y2"])),(0,220,0),2); cv2.putText(image,f"GT {b['category']}",(round(b["x1"]),max(14,round(b["y1"])-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,220,0),1)
        for d in pred.get(rec["image_name"],[]):
            cv2.rectangle(image,(d["x1"],d["y1"]),(d["x2"],d["y2"]),(0,80,255),2); cv2.putText(image,f"{d['category']} {d['score']:.2f}",(d["x1"],min(image.shape[0]-4,d["y2"]+14)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,80,255),1)
        cv2.putText(image,"GT: green | prediction: orange",(12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2); cv2.putText(image,"GT: green | prediction: orange",(12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
        cv2.imwrite(str(output_dir/f"{Path(rec['image_name']).stem}_detection.jpg"),image); saved+=1
    return saved

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--annotations",type=Path,default=Path("data/interim/validation_annotations.json")); p.add_argument("--predictions",type=Path,required=True); p.add_argument("--output-dir",type=Path,default=Path("reports/figures/detections")); p.add_argument("--limit",type=int,default=12); a=p.parse_args(); print(f"Saved {visualize(a.annotations,a.predictions,a.output_dir,a.limit)} images.")
