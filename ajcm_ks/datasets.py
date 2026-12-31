"""Build explicit manifests; never split at the individual frame level."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import random
import re

UCF25 = ("Typing","WritingOnBoard","Knitting","BrushingTeeth","PlayingPiano",
    "JumpRope","HulaHoop","JumpingJack","BoxingSpeedBag","Biking",
    "BasketballDunk","CliffDiving","HighJump","VolleyballSpiking","SoccerPenalty",
    "CuttingInKitchen","Hammering","JugglingBalls","FrisbeeCatch","PlayingGuitar",
    "HorseRiding","Skiing","Surfing","SkateBoarding","WalkingWithDog")
EXTS={".avi",".mp4",".mpg",".mpeg",".mov",".mkv",".wmv"}
FIELDS=("path","label","split","group","variant","video_id")
EXPECTED={"ucf101":(101,9537,3783),"ucf101-25":(25,2342,935),
          "ucf11":(11,1142,463),"hmdb51":(51,3570,1530),"msr":(16,1120,480)}

def record(path,label,split,group,variant="original",video_id=None):
    return dict(path=str(path),label=label,split=split,group=str(group),variant=variant,
                video_id=video_id or Path(path).stem)

def ucf_group(name):
    match=re.search(r"_g(\d+)_c\d+",name,re.I)
    if not match:
        raise ValueError(f"No UCF group in {name}")
    return int(match.group(1))

def ucf101(root,split_root,subset=False):
    records=[]
    for split,fn in [("train","trainlist01.txt"),("test","testlist01.txt")]:
        for line in (split_root/fn).read_text().splitlines():
            if not line.strip(): continue
            rel=line.split()[0].replace("\\","/")
            label=rel.split("/")[0]
            if subset and label not in UCF25: continue
            if not (root/rel).is_file(): raise FileNotFoundError(root/rel)
            records.append(record(rel,label,split,f"{label}:{ucf_group(rel)}"))
    return records

def hmdb51(root,split_root):
    records=[]
    for f in sorted(split_root.glob("*_test_split1.txt")):
        label=f.name.removesuffix("_test_split1.txt")
        for line in f.read_text().splitlines():
            if not line.strip(): continue
            name,tag=line.rsplit(maxsplit=1)
            if int(tag)==0: continue
            if int(tag) not in (1,2): raise ValueError(f"Bad HMDB tag: {line}")
            rel=Path(label)/name
            if not (root/rel).is_file(): raise FileNotFoundError(root/rel)
            records.append(record(rel.as_posix(),label,"train" if tag=="1" else "test",rel))
    if not records: raise ValueError("No HMDB split1 files found")
    return records

def ucf11(root):
    ids=list(range(1,26)); random.Random(42).shuffle(ids)
    train=set(ids[:18])
    records=[]
    for cls in sorted(root.iterdir()):
        if not cls.is_dir() or cls.name.lower()=="annotation": continue
        for group in sorted(cls.iterdir()):
            if not group.is_dir(): continue
            match=re.search(r"_(\d+)$",group.name)
            if not match: continue
            gid=int(match.group(1))
            if gid not in range(1,26): raise ValueError(f"Invalid group {group}")
            for video in sorted(group.rglob("*")):
                if video.suffix.lower() not in EXTS or not video.is_file(): continue
                rel=video.relative_to(root)
                # Prefix group to avoid collisions; global group IDs are held intact.
                vid=f"{group.name}__{video.stem}"
                records.append(record(rel.as_posix(),cls.name,"train" if gid in train else "test",f"{cls.name}:{gid}",video_id=vid))
    return records

MSR_PATTERN=re.compile(r"^(a\d+)_s(\d+)_e(\d+)_rgb$",re.I)
MSR_VARIANTS=("original","flip","shear1","shear2","saltpepper")
# Default 7/3 subject-wise partition; configurable via the CLI.
MSR_TRAIN_SUBJECTS=(1,2,3,4,5,7,9)
MSR_TEST_SUBJECTS=tuple(i for i in range(1,11) if i not in MSR_TRAIN_SUBJECTS)
def msr(root,train_subjects=MSR_TRAIN_SUBJECTS):
    train=set(train_subjects)
    if len(train)!=7 or not train<=set(range(1,11)):
        raise ValueError("MSR requires seven distinct training-side subject IDs in 1..10")
    records=[]
    for video in sorted(root.rglob("*")):
        if not video.is_file() or video.suffix.lower() not in EXTS: continue
        m=MSR_PATTERN.fullmatch(video.stem)
        if not m: continue
        action,subject,episode=m.groups()
        label=action.lower()
        # Canonical original naming only, not anonymous duplicate suffixes.
        for variant in MSR_VARIANTS:
            records.append(record(video.relative_to(root).as_posix(),label,
                                  "train" if int(subject) in train else "test",
                                  f"subject:{int(subject)}",variant,f"{video.stem}__{variant}"))
    return records

def add_validation(records, dataset, seed=42, fraction=.2):
    """Create a deterministic, group-aware validation holdout."""
    rng=random.Random(seed); train=[r for r in records if r["split"]=="train"]
    if dataset=="msr":
        groups=sorted({r["group"] for r in train})
        val=set(rng.sample(groups,max(1,round(len(groups)*fraction))))
    else:
        by_class=defaultdict(set)
        for r in train: by_class[r["label"]].add(r["group"])
        val=set()
        for label,groups in sorted(by_class.items()):
            groups=sorted(groups)
            if len(groups)<2: raise ValueError(f"Cannot hold out a group from {label}")
            k=min(len(groups)-1,max(1,round(len(groups)*fraction)))
            val.update(rng.sample(groups,k))
    return [dict(r,split="val") if r["split"]=="train" and r["group"] in val else r for r in records]

def validate(records):
    if not records: raise ValueError("Empty manifest")
    groups=defaultdict(set); ids=set(); by_split=defaultdict(set)
    for r in records:
        if r["split"] not in ("train","val","test"): raise ValueError("Unknown split")
        p=Path(r["path"])
        if p.is_absolute() or ".." in p.parts: raise ValueError("Path must be relative to root")
        if r["variant"] not in MSR_VARIANTS: raise ValueError("Unknown variant")
        for field in ("label","video_id"):
            v=r[field]
            if not v or v in (".","..") or "/" in v or "\\" in v or any(c.isspace() for c in v):
                raise ValueError(f"Unsafe/invalid {field}: {v}")
        key=(r["label"],r["video_id"])
        if key in ids: raise ValueError(f"Duplicate video id: {key}")
        ids.add(key); groups[r["group"]].add(r["split"]); by_split[r["split"]].add(r["label"])
    leaking=[k for k,v in groups.items() if len(v)>1]
    if leaking: raise ValueError(f"Group leakage: {leaking[:5]}")
    if set(by_split)!={"train","val","test"} or any(v!=by_split["train"] for v in by_split.values()):
        raise ValueError("Require all classes in train, val and test")

def read_manifest(path):
    with open(path,newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    validate(rows); return rows

def write_manifest(rows,path):
    validate(rows)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=EXPECTED)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--split-root",type=Path)
    p.add_argument("--msr-train-subjects",type=int,nargs=7,default=MSR_TRAIN_SUBJECTS,
                   help="Seven training-side subject IDs (default: 1 2 3 4 5 7 9)")
    p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--val-fraction",type=float,default=.20)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--allow-count-mismatch",action="store_true")
    a=p.parse_args()
    if not 0<a.val_fraction<1: p.error("val-fraction must be in (0,1)")
    if a.dataset.startswith("ucf101") or a.dataset=="hmdb51":
        if not a.split_root: p.error("--split-root required")
        rows=hmdb51(a.root,a.split_root) if a.dataset=="hmdb51" else ucf101(a.root,a.split_root,a.dataset=="ucf101-25")
    elif a.dataset=="ucf11": rows=ucf11(a.root)
    else:
        print("MSR train+val subjects:",sorted(a.msr_train_subjects),
              "Test subjects:",sorted(set(range(1,11))-set(a.msr_train_subjects)))
        if tuple(sorted(a.msr_train_subjects))==MSR_TRAIN_SUBJECTS:
            print("Using default MSR subject partition; see docs/PROVENANCE.md.")
        rows=msr(a.root,a.msr_train_subjects)
    rows=add_validation(rows,a.dataset,a.split_seed,a.val_fraction)
    counts=Counter(r["split"] for r in rows)
    actual=(len({r["label"] for r in rows}),counts["train"]+counts["val"],counts["test"])
    print("Observed class/train+val/test:",actual,"Expected:",EXPECTED[a.dataset],"Detailed:",dict(counts))
    if actual!=EXPECTED[a.dataset] and not a.allow_count_mismatch:
        raise RuntimeError("Counts differ from manuscript; verify dataset/split, or explicitly allow a new experiment")
    if a.dataset=="ucf101-25" and counts["val"]!=533:
        print("Validation count differs from the manuscript (533); use the archived manifest for exact split reproduction.")
    write_manifest(rows,a.out)

if __name__=="__main__": main()
