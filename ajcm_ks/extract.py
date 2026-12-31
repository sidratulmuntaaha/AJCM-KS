"""Extract RGB keyframes with an explicit manifest; save rawframe annotations and diagnostics."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .datasets import read_manifest
from .experiments import experiment
from .selector import analysis_frames, select_gray

def decode_video(path):
    import cv2
    cap=cv2.VideoCapture(str(path));frames=[]
    try:
        if not cap.isOpened(): raise IOError(f"Cannot open {path}")
        while True:
            ok,frame=cap.read()
            if not ok: break
            frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    finally: cap.release()
    if not frames: raise IOError(f"No frames decoded from {path}")
    return frames

def augment(frames,variant,seed):
    """Apply the configured MSR augmentation variant."""
    import cv2
    if variant=="original": return frames
    if variant=="flip": return [np.ascontiguousarray(f[:,::-1]) for f in frames]
    if variant in ("shear1","shear2"):
        rng=np.random.default_rng(seed+(0 if variant=="shear1" else 1))
        s=float(rng.uniform(-.15,.15))
        return [cv2.warpAffine(f,np.array([[1,s,-s*f.shape[0]/2],[0,1,0]],np.float32),
                 (f.shape[1],f.shape[0]),borderMode=cv2.BORDER_REFLECT_101) for f in frames]
    if variant=="saltpepper":
        rng=np.random.default_rng(seed)
        augmented=[]
        for f in frames:
            g=f.copy();mask=rng.random(f.shape[:2]);g[mask<.005]=0;g[mask>.995]=255
            augmented.append(g)
        return augmented
    raise ValueError(variant)

def write_frames(frames,indices,folder):
    import cv2
    folder.mkdir(parents=True,exist_ok=False)
    for k,idx in enumerate(indices,1):
        if not cv2.imwrite(str(folder/f"img_{k:05d}.jpg"),cv2.cvtColor(frames[idx],cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY,95]):
            raise IOError(f"Could not save {folder}")

def run(root,manifest,out,config,short_policy="error",augmentation_seed=42):
    rows=read_manifest(manifest)
    if out.exists(): raise FileExistsError(f"Use a fresh output directory: {out}")
    out.mkdir(parents=True)
    labels={v:i for i,v in enumerate(sorted({r["label"] for r in rows}))}
    ann=out/"annotations";ann.mkdir()
    (ann/"class_to_id.json").write_text(json.dumps(labels,indent=2))
    (out/"manifest.csv").write_bytes(Path(manifest).read_bytes())
    counts=Counter()
    with (out/"diagnostics.jsonl").open("w") as diag:
        handles={k:(ann/f"{k}.txt").open("w") for k in ("train","val","test")}
        try:
            for row in rows:
                start=time.perf_counter()
                frames=decode_video(root/row["path"])
                aug_seed=int.from_bytes(hashlib.sha256(f"{augmentation_seed}:{row['path']}".encode()).digest()[:4],"little")
                frames=augment(frames,row["variant"],aug_seed)
                if config.method in ("uniform","random"):
                    # No analysis preprocessing for non-motion baselines.
                    gray=np.zeros((len(frames),1,1),dtype=np.uint8)
                else: gray=analysis_frames(frames)
                indices,info=select_gray(gray,config)
                elapsed=(time.perf_counter()-start)*1000
                if len(indices)<config.budget:
                    if short_policy=="error": raise ValueError(f"Short video {row['path']}; explicitly choose --short-policy pad")
                    # Chronological repeated positions only for recognizer input.
                    export_indices=indices[np.linspace(0,len(indices)-1,config.budget).astype(int)]
                else: export_indices=indices
                relative=f"{row['label']}/{row['video_id']}"
                write_frames(frames,export_indices,out/"rawframes"/row["split"]/relative)
                handles[row["split"]].write(f"{relative} {len(export_indices)} {labels[row['label']]}\n")
                info.update(row,extraction_ms=elapsed,export_indices=export_indices.tolist(),augmentation_seed=augmentation_seed)
                diag.write(json.dumps(info)+"\n");diag.flush()
                counts[row["split"]]+=1
                if sum(counts.values())%100==0: print("Processed",sum(counts.values()),"/",len(rows),flush=True)
        finally:
            for h in handles.values(): h.close()
    (out/"complete.json").write_text(json.dumps({"counts":dict(counts),"budget":config.budget},indent=2))
    print("Complete:",dict(counts))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--experiment",default="ajcm")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--budget",type=int,default=8)
    p.add_argument("--augmentation-seed",type=int,default=42)
    p.add_argument("--short-policy",choices=["error","pad"],default="error")
    a=p.parse_args()
    run(a.root,a.manifest,a.out,experiment(a.experiment,a.seed,a.budget),a.short_policy,a.augmentation_seed)

if __name__=="__main__": main()
