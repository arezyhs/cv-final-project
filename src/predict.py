"""Selective Search inference for one saved HOG or HOG-LBP model."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from typing import Any
import cv2, joblib, numpy as np
from tqdm import tqdm
from src.features import extract_feature
from src.make_manifest import load_config

def selective_search(image: np.ndarray, cfg: dict[str, Any]) -> list[tuple[int,int,int,int]]:
    inf=cfg["inference"]; scale=float(inf["downscale"]); h,w=image.shape[:2]
    small=cv2.resize(image, (round(w*scale),round(h*scale)), interpolation=cv2.INTER_AREA)
    ss=cv2.ximgproc.segmentation.createSelectiveSearchSegmentation(); ss.setBaseImage(small)
    ss.switchToSelectiveSearchQuality() if inf["selective_search_mode"]=="quality" else ss.switchToSelectiveSearchFast()
    boxes=[]
    for x,y,bw,bh in ss.process():
        x1,y1,x2,y2=round(x/scale),round(y/scale),round((x+bw)/scale),round((y+bh)/scale)
        if x2-x1 >= inf["min_proposal_width"] and y2-y1 >= inf["min_proposal_height"]:
            boxes.append((max(0,x1),max(0,y1),min(w,x2),min(h,y2)))
        if len(boxes)>=inf["max_proposals"]: break
    return boxes

def detect(
    image: np.ndarray,
    bundle: dict[str, Any],
    cfg: dict[str, Any],
    confidence_thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    proposals=selective_search(image,cfg); inf=cfg["inference"]; background=cfg["dataset"]["background_label"]
    if not proposals: return []
    feats=np.vstack([extract_feature(image[y1:y2,x1:x2],cfg["features"],bundle["variant"]) for x1,y1,x2,y2 in proposals])
    scores=bundle["model"].decision_function(feats); scores=np.asarray(scores)
    if scores.ndim==1: scores=np.column_stack((-scores,scores))
    classes=np.asarray(bundle["classes"]); winners=scores.argmax(axis=1); detections=[]
    candidate_floor = float(inf["candidate_confidence_threshold"])
    for box,idx,row in zip(proposals,winners,scores):
        label,score=str(classes[idx]),float(row[idx])
        threshold = confidence_thresholds.get(label, candidate_floor) if confidence_thresholds else candidate_floor
        if label != background and score >= threshold:
            x1,y1,x2,y2=box; detections.append({"category":label,"score":score,"x1":x1,"y1":y1,"x2":x2,"y2":y2})
    final=[]
    for label in cfg["dataset"]["classes"]:
        items=[d for d in detections if d["category"]==label]
        if not items: continue
        threshold = confidence_thresholds.get(label, candidate_floor) if confidence_thresholds else candidate_floor
        indices=cv2.dnn.NMSBoxes([[d["x1"],d["y1"],d["x2"]-d["x1"],d["y2"]-d["y1"]] for d in items], [d["score"] for d in items], max(0.0, threshold), float(inf["nms_iou_threshold"]))
        final.extend(items[int(i)] for i in np.asarray(indices).reshape(-1))
    return sorted(final,key=lambda d:d["score"],reverse=True)

def predict_manifest(
    config: Path,
    model: Path,
    annotations: Path,
    output: Path,
    confidence_thresholds: dict[str, float] | None = None,
) -> dict[str,Any]:
    cfg=load_config(config); bundle=joblib.load(model); records=json.loads(annotations.read_text(encoding="utf-8")); output.parent.mkdir(parents=True,exist_ok=True); results=[]; total=0.0
    for rec in tqdm(records, desc=f"Inference {bundle['variant']}", unit="image", file=sys.stdout, dynamic_ncols=True):
        image=cv2.imread(rec["image_path"])
        if image is None: continue
        started=time.perf_counter(); detections=detect(image,bundle,cfg,confidence_thresholds); elapsed=time.perf_counter()-started; total+=elapsed
        results.append({"image_name":rec["image_name"],"detections":detections,"seconds":elapsed})
    output.write_text(json.dumps(results,indent=2),encoding="utf-8")
    return {"images":len(results),"seconds_per_image": total/max(len(results),1),"predictions":str(output)}

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,default=Path("configs/project_config.yaml")); p.add_argument("--model",type=Path,required=True); p.add_argument("--annotations",type=Path,default=Path("data/interim/validation_annotations.json")); p.add_argument("--output",type=Path,required=True); a=p.parse_args(); print(json.dumps(predict_manifest(a.config,a.model,a.annotations,a.output),indent=2))
