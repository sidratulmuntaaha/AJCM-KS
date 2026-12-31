"""Configure/run the official ZeroI2V fork using extracted chronological rawframes.

Requires locally installed official ZeroI2V and a trusted Kinetics-400 checkpoint.
No weights or third-party source are redistributed in this repository.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

EPOCHS={"msr":40,"ucf11":40,"ucf101":16,"ucf101-25":16,"hmdb51":15}

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def prepare_checkpoint(source,target,allow_legacy):
    import torch
    try:
        checkpoint=torch.load(source,map_location="cpu",weights_only=True)
    except Exception as e:
        if not allow_legacy:
            raise RuntimeError("Tensor-only load failed. Convert a trusted official checkpoint or explicitly pass --trusted-legacy-checkpoint.") from e
        checkpoint=torch.load(source,map_location="cpu",weights_only=False)
    state=checkpoint.get("state_dict",checkpoint.get("model",checkpoint))
    clean={k.removeprefix("module."):v.detach().cpu() for k,v in state.items() if torch.is_tensor(v) and "cls_head" not in k.lower() and "fc_cls" not in k.lower()}
    if not clean: raise ValueError("No transfer tensors found")
    torch.save({"state_dict":clean},target)
    return len(clean)

def make_config(a):
    from mmengine.config import Config
    cfg=Config.fromfile(str(a.base_config))
    backbone=cfg.model.backbone
    expected={"type":"ViT_Zero_CLIP","patch_size":14,"width":1024,"layers":24,"heads":16}
    for k,v in expected.items():
        if backbone.get(k)!=v: raise ValueError(f"Expected official ViT-L/14 {k}={v}: {backbone.get(k)}")
    complete=json.loads((a.frames/"complete.json").read_text())
    if complete["budget"]!=a.budget: raise ValueError("Extraction and training budgets differ")
    labels=json.loads((a.frames/"annotations/class_to_id.json").read_text())
    expected_classes={"msr":16,"ucf11":11,"ucf101":101,"ucf101-25":25,"hmdb51":51}
    if len(labels)!=expected_classes[a.dataset]: raise ValueError("Dataset/class mapping mismatch")
    for split in ("train","val","test"):
        lines=(a.frames/"annotations"/f"{split}.txt").read_text().splitlines()
        if len(lines)!=complete["counts"][split]: raise ValueError(f"Incomplete annotation: {split}")
        for line in lines:
            rel,n,c=line.rsplit(maxsplit=2)
            if int(n)!=a.budget or not 0<=int(c)<len(labels):
                raise ValueError(f"Bad rawframe annotation {line}")
            if len(list((a.frames/"rawframes"/split/rel).glob("img_*.jpg")))!=a.budget:
                raise ValueError(f"Missing extracted frames: {line}")
    cfg.custom_imports=dict(imports=["zeroi2v_keyframe_ext"],allow_failed_imports=False)
    backbone.pretrained=None
    backbone.input_resolution=224
    backbone.num_frames=a.budget
    cfg.model.cls_head.num_classes=len(labels)
    cfg.model.cls_head.in_channels=1024
    cfg.model.cls_head.dropout_ratio=.5
    cfg.model.cls_head.average_clips="prob"
    cfg.model.cls_head.loss_cls=dict(type="CrossEntropyLoss",loss_weight=1.)
    def pipeline(training):
        spatial=([dict(type="Resize",scale=(-1,256)),dict(type="RandomResizedCrop"),
                  dict(type="Resize",scale=(224,224),keep_ratio=False),dict(type="Flip",flip_ratio=.5)]
                 if training else [dict(type="Resize",scale=(-1,256)),dict(type="CenterCrop",crop_size=224)])
        return [dict(type="ChronologicalKeyframes",clip_len=a.budget),dict(type="RawFrameDecode"),*spatial,
                dict(type="FormatShape",input_format="NCTHW"),dict(type="PackActionInputsWithLabel")]
    def loader(split):
        return dict(batch_size=1,num_workers=a.workers,persistent_workers=a.workers>0,
                    sampler=dict(type="DefaultSampler",shuffle=split=="train"),
                    dataset=dict(type="RawframeDataset",ann_file=str(a.frames/"annotations"/f"{split}.txt"),
                        data_prefix=dict(img=str(a.frames/"rawframes"/split)),filename_tmpl="img_{:05}.jpg",
                        start_index=1,modality="RGB",pipeline=pipeline(split=="train"),test_mode=split!="train"))
    cfg.train_dataloader=loader("train")
    cfg.val_dataloader=loader("val")
    cfg.test_dataloader=loader("test")
    cfg.val_evaluator=dict(type="ValidationLossMetric")
    cfg.test_evaluator=dict(type="AJCMTestMetric",output_dir=str(a.out/"evaluation"))
    cfg.train_cfg=dict(type="EpochBasedTrainLoop",max_epochs=a.epochs,val_begin=1,val_interval=1)
    cfg.val_cfg=dict(type="ValLoop");cfg.test_cfg=dict(type="TestLoop")
    cfg.optim_wrapper=dict(type="AmpOptimWrapper",accumulative_counts=8,loss_scale="dynamic",
        clip_grad=dict(max_norm=1.,norm_type=2),
        optimizer=dict(type="AdamW",lr=1e-4,betas=(.9,.999),weight_decay=.05),
        paramwise_cfg=dict(custom_keys={"cls_head":dict(lr_mult=5.),"class_embedding":dict(decay_mult=0.),
            "positional_embedding":dict(decay_mult=0.),"temporal_embedding":dict(decay_mult=0.),"ln_":dict(decay_mult=0.)}))
    warmup=min(2,a.epochs-1)
    cfg.param_scheduler=[]
    if warmup:
        cfg.param_scheduler.append(dict(type="LinearLR",start_factor=.1,by_epoch=True,begin=0,end=warmup,convert_to_iter_based=True))
    cfg.param_scheduler.append(dict(type="CosineAnnealingLR",T_max=a.epochs-warmup,eta_min=1e-6,by_epoch=True,begin=warmup,end=a.epochs))
    cfg.custom_hooks=[dict(type="ZeroI2VAdapterOnlyHook",head_only_epochs=2)]
    cfg.default_hooks.checkpoint=dict(type="CheckpointHook",interval=1,max_keep_ckpts=3,save_best="val_loss",rule="less",save_last=True)
    cfg.default_hooks.logger=dict(type="LoggerHook",interval=20)
    cfg.load_from=str(a.out/"transfer.pth");cfg.resume=False
    cfg.work_dir=str(a.out/"work")
    cfg.randomness=dict(seed=a.seed,deterministic=False)
    cfg.find_unused_parameters=True;cfg.auto_scale_lr=dict(enable=False,base_batch_size=64);cfg.launcher="none"
    return cfg

def verify_transfer(runner, path):
    """Reject missing/mismatched backbone parameters before training."""
    import torch
    state=torch.load(path,map_location="cpu",weights_only=True)["state_dict"]
    model=runner.model.module if hasattr(runner.model,"module") else runner.model
    required={k:v for k,v in model.named_parameters() if not ("cls_head" in k.lower() or "fc_cls" in k.lower())}
    missing=[k for k in required if k not in state]
    mismatched=[(k,tuple(state[k].shape),tuple(v.shape)) for k,v in required.items()
                if k in state and state[k].shape!=v.shape]
    if not required or missing or mismatched:
        raise RuntimeError(f"Incompatible K400 transfer: {len(missing)} missing; {len(mismatched)} mismatched. "
                           f"Missing examples: {missing[:8]}; shape examples: {mismatched[:8]}. "
                           "Select the matching official checkpoint/config; do not silently initialize backbone parameters.")
    print(f"Verified {len(required)} non-classifier parameter tensors against checkpoint.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True,help="Official ZeroI2V checkout")
    p.add_argument("--base-config",type=Path,required=True,help="Official ViT-L/14 K400 config")
    p.add_argument("--checkpoint",type=Path,required=True,help="Trusted official K400 checkpoint")
    p.add_argument("--frames",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dataset",choices=EPOCHS,required=True)
    p.add_argument("--budget",type=int,default=8);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--trusted-legacy-checkpoint",action="store_true")
    p.add_argument("--config-only",action="store_true",help="Prepare config and transfer checkpoint, do not train")
    a=p.parse_args();a.epochs=a.epochs or EPOCHS[a.dataset]
    if a.epochs<1: p.error("epochs must be positive")
    for attr in ("repo","base_config","checkpoint","frames","out"):
        setattr(a,attr,getattr(a,attr).resolve())
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0,str(a.repo))
    import torch
    from mmengine.runner import Runner
    import zeroi2v_keyframe_ext
    if not a.config_only and not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required for this training configuration")
    if a.out.exists(): raise FileExistsError("Use a fresh training output directory")
    a.out.mkdir(parents=True)
    config=make_config(a)
    kept=prepare_checkpoint(a.checkpoint,a.out/"transfer.pth",a.trusted_legacy_checkpoint)
    config.dump(str(a.out/"resolved_config.py"))
    import subprocess
    try: revision=subprocess.check_output(["git","-C",str(a.repo),"rev-parse","HEAD"],text=True).strip()
    except Exception: revision="unknown"
    (a.out/"provenance.json").write_text(json.dumps({"dataset":a.dataset,"seed":a.seed,"budget":a.budget,
        "epochs":a.epochs,"checkpoint_sha256":sha256(a.checkpoint),"tensor_count":kept,
        "base_config_sha256":sha256(a.base_config),"zeroi2v_revision":revision,"torch":torch.__version__,
        "manifest_sha256":sha256(a.frames/"manifest.csv")},indent=2))
    if a.config_only: return
    runner=Runner.from_cfg(config)
    verify_transfer(runner,a.out/"transfer.pth")
    runner.train()
    candidates=sorted((a.out/"work").glob("best_val_loss*.pth"))
    if len(candidates)!=1: raise RuntimeError(f"Expected one best validation checkpoint, got {candidates}")
    # Fresh test runner, with the best validation-loss checkpoint only.
    config.load_from=str(candidates[0]);config.resume=False
    test_runner=Runner.from_cfg(config);test_runner.test()

if __name__=="__main__": main()
