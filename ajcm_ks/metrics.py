"""Compute classification metrics only from real predicted probabilities."""
import numpy as np

def classification_metrics(probabilities,labels):
    p=np.asarray(probabilities,dtype=float); y=np.asarray(labels,dtype=int)
    if p.ndim!=2 or len(p)!=len(y) or len(y)==0 or np.any(y<0) or np.any(y>=p.shape[1]):
        raise ValueError("Invalid prediction/label shape")
    if not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=2e-3):
        raise ValueError("Expect normalized class probabilities")
    pred=p.argmax(1); c=p.shape[1]
    cm=np.zeros((c,c),dtype=int);np.add.at(cm,(y,pred),1)
    denom=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*cm.diagonal(),denom,out=np.zeros(c,dtype=float),where=denom>0)
    k=min(5,c)
    topk=np.argsort(-p,axis=1,kind="stable")[:,:k]
    return {"top1_pct":float(100*np.mean(pred==y)), "macro_f1_pct":float(100*f1.mean()),
            "top5_pct":float(100*np.mean(np.any(topk==y[:,None],axis=1))),
            "nll":float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),
            "errors":int(np.count_nonzero(pred!=y)),"n":len(y),"confusion_matrix":cm.tolist()}

if __name__=="__main__":
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("predictions",type=Path)
    a=p.parse_args();d=np.load(a.predictions,allow_pickle=False)
    print(json.dumps(classification_metrics(d["probabilities"],d["labels"]),indent=2))
