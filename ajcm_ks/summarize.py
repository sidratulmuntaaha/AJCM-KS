"""Summarize measured extraction JSONL and independent test metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics as st

def extraction(path):
    rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out={}
    for split in ("train","val","test","train+val"):
        r=[x for x in rows if x["split"]==split or (split=="train+val" and x["split"] in ("train","val"))]
        if not r: continue
        pools=[x["candidate_count"] for x in r if x["candidate_count"] is not None]
        searches=[x["evaluated_populations"] for x in r if x["evaluated_populations"]>0]
        out[split]={"videos":len(r),"mean_extraction_ms":st.mean(x["extraction_ms"] for x in r),
                    "short_videos":sum(x["short_video"] for x in r)}
        if pools:
            out[split].update(pool_range=[min(pools),max(pools)],mean_pool=st.mean(pools),median_pool=st.median(pools),
                              mean_retention_pct=100*st.mean(x["candidate_count"]/x["input_frames"] for x in r),
                              bypass_count=len(pools)-len(searches),
                              evaluated_populations_histogram=dict(Counter(searches)),
                              mean_evaluated_populations=st.mean(searches) if searches else None)
    return out

def aggregate(paths):
    rows=[json.loads(p.read_text()) for p in paths]
    if len(rows)<2: raise ValueError("Need at least two independent runs for sample SD")
    if len({r["n"] for r in rows})!=1: raise ValueError("Test sizes differ")
    return {key:{"mean":st.mean(r[key] for r in rows),"sample_sd":st.stdev(r[key] for r in rows)}
            for key in ("top1_pct","macro_f1_pct","top5_pct","nll","errors")}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="mode",required=True)
    e=s.add_parser("extraction");e.add_argument("diagnostics",type=Path)
    a=s.add_parser("aggregate");a.add_argument("metrics",type=Path,nargs="+")
    args=p.parse_args()
    print(json.dumps(extraction(args.diagnostics) if args.mode=="extraction" else aggregate(args.metrics),indent=2))
if __name__=="__main__": main()
