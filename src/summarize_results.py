"""Create one comparison table and chart for the HOG versus HOG-LBP ablation."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import matplotlib.pyplot as plt

def summarize(metric_files: list[Path], reports_dir: Path, figures_dir: Path) -> list[dict]:
    rows=[]
    for path in metric_files:
        data=json.loads(path.read_text(encoding="utf-8")); variant=path.stem.replace("_metrics", "").replace("validation_", "")
        rows.append({"model":variant, "mAP@0.5":data["mAP@0.5"], "precision":sum(v["precision"] for v in data["classes"].values())/len(data["classes"]), "recall":sum(v["recall"] for v in data["classes"].values())/len(data["classes"]), "F1":sum(v["f1"] for v in data["classes"].values())/len(data["classes"]), "seconds/image":data["seconds_per_image"]})
    reports_dir.mkdir(parents=True,exist_ok=True); figures_dir.mkdir(parents=True,exist_ok=True)
    with (reports_dir/"model_comparison.csv").open("w",newline="",encoding="utf-8") as f: writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    metrics=["mAP@0.5","precision","recall","F1"]; x=range(len(rows)); fig,ax=plt.subplots(figsize=(8,4.5)); width=.18
    for i,key in enumerate(metrics): ax.bar([v+(i-1.5)*width for v in x],[r[key] for r in rows],width,label=key)
    ax.set_xticks(list(x),[r["model"] for r in rows]); ax.set_ylim(0,1); ax.set_ylabel("Score"); ax.set_title("Ablation comparison"); ax.legend(ncol=2); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(figures_dir/"model_comparison.png",dpi=160); plt.close(fig)
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("metrics",nargs="+",type=Path); p.add_argument("--reports-dir",type=Path,default=Path("reports")); p.add_argument("--figures-dir",type=Path,default=Path("reports/figures")); a=p.parse_args(); print(json.dumps(summarize(a.metrics,a.reports_dir,a.figures_dir),indent=2))
