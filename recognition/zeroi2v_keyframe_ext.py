"""MMAction2 extensions for sparse-keyframe training with ZeroI2V.

This module provides:
1. UniformSegmentSampleFrames: sample sparse keyframes across the whole sequence.
2. PackActionInputsWithLabel: pack both modern gt_label and ZeroI2V gt_labels.
3. ValidationLossMetric: compute mean validation cross-entropy.
4. ZeroI2VAdapterOnlyHook: freeze CLIP and train only adapters + classifier.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from mmcv.transforms import BaseTransform, to_tensor
from mmengine.evaluator import BaseMetric
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from mmengine.structures import LabelData
from mmaction.registry import METRICS, TRANSFORMS
from mmaction.structures import ActionDataSample


@TRANSFORMS.register_module(force=True)
class UniformSegmentSampleFrames(BaseTransform):
    """Sample one frame from every temporal segment of a raw-frame sequence.

    During training, the frame inside each segment is random. During validation
    and testing, deterministic locations are used. Multiple test clips use
    different offsets inside each segment.
    """

    def __init__(
        self,
        clip_len: int = 8,
        num_clips: int = 1,
        test_mode: bool = False,
    ) -> None:
        if clip_len <= 0:
            raise ValueError("clip_len must be positive")
        if num_clips <= 0:
            raise ValueError("num_clips must be positive")
        self.clip_len = int(clip_len)
        self.num_clips = int(num_clips)
        self.test_mode = bool(test_mode)

    @staticmethod
    def _segment_bounds(total_frames: int, clip_len: int) -> np.ndarray:
        return np.linspace(0.0, float(total_frames), clip_len + 1)

    def _training_clip(self, total_frames: int) -> np.ndarray:
        bounds = self._segment_bounds(total_frames, self.clip_len)
        sampled = []
        for i in range(self.clip_len):
            lo = int(np.floor(bounds[i]))
            hi = int(np.floor(bounds[i + 1]))
            lo = min(max(lo, 0), total_frames - 1)
            hi = min(max(hi, lo + 1), total_frames)
            sampled.append(np.random.randint(lo, hi))
        return np.asarray(sampled, dtype=np.int32)

    def _test_clip(self, total_frames: int, clip_id: int) -> np.ndarray:
        bounds = self._segment_bounds(total_frames, self.clip_len)
        fraction = (clip_id + 0.5) / self.num_clips
        sampled = []
        for i in range(self.clip_len):
            lo = float(bounds[i])
            hi = float(bounds[i + 1])
            idx = int(np.floor(lo + fraction * max(hi - lo, 1.0)))
            sampled.append(min(max(idx, 0), total_frames - 1))
        return np.asarray(sampled, dtype=np.int32)

    def transform(self, results: Dict[str, Any]) -> Dict[str, Any]:
        total_frames = int(results["total_frames"])
        if total_frames <= 0:
            raise ValueError(f"total_frames must be positive, got {total_frames}")

        start_index = int(results.get("start_index", 0))
        if self.test_mode:
            clips = [
                self._test_clip(total_frames, clip_id)
                for clip_id in range(self.num_clips)
            ]
            frame_inds = np.concatenate(clips)
        else:
            frame_inds = self._training_clip(total_frames)

        results["frame_inds"] = frame_inds + start_index
        results["clip_len"] = self.clip_len
        results["frame_interval"] = 1
        results["num_clips"] = self.num_clips
        return results

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(clip_len={self.clip_len}, "
            f"num_clips={self.num_clips}, test_mode={self.test_mode})"
        )


@TRANSFORMS.register_module(force=True)
class PackActionInputsWithLabel(BaseTransform):
    """Pack labels for both modern MMAction2 and the bundled ZeroI2V fork.

    ZeroI2V bundles an MMAction2 fork, while Kaggle supplies a newer surrounding
    OpenMMLab stack. Depending on the exact combination, the stock packing
    transform can return an ``ActionDataSample`` without the class label. This
    transform keeps the active raw-frame path small and explicit.
    """

    LABEL_KEYS = ("label", "gt_label", "gt_labels", "labels")

    def __init__(
        self,
        meta_keys: Sequence[str] = (
            "img_shape",
            "original_shape",
            "frame_dir",
            "filename",
            "total_frames",
            "frame_inds",
            "start_index",
        ),
    ) -> None:
        self.meta_keys = tuple(meta_keys)

    @classmethod
    def _read_scalar_label(cls, results: Dict[str, Any]) -> tuple[int, str]:
        for key in cls.LABEL_KEYS:
            if key not in results:
                continue

            value = results[key]
            if torch.is_tensor(value):
                if value.numel() != 1:
                    raise ValueError(
                        f"Expected one class id in results[{key!r}], got "
                        f"tensor shape {tuple(value.shape)}."
                    )
                return int(value.reshape(-1)[0].item()), key

            array = np.asarray(value)
            if array.size != 1:
                raise ValueError(
                    f"Expected one class id in results[{key!r}], got "
                    f"shape {array.shape}."
                )
            return int(array.reshape(-1)[0]), key

        raise KeyError(
            "No action label was present before packing. Expected one of "
            f"{cls.LABEL_KEYS}; available result keys are "
            f"{sorted(results.keys())}. Check the RawframeDataset annotation "
            "format '<relative_path> <total_frames> <label>'."
        )

    def transform(self, results: Dict[str, Any]) -> Dict[str, Any]:
        if "imgs" not in results:
            raise KeyError(
                "PackActionInputsWithLabel requires results['imgs']; available "
                f"keys are {sorted(results.keys())}."
            )

        label, source_key = self._read_scalar_label(results)
        data_sample = ActionDataSample()

        label_tensor = torch.tensor([label], dtype=torch.long)

        # Newer MMAction2 utilities and metrics use the singular tensor field.
        if hasattr(data_sample, "set_gt_label"):
            data_sample.set_gt_label(label_tensor)
        else:
            data_sample.set_field(
                label_tensor,
                "gt_label",
                dtype=torch.Tensor,
            )

        # ZeroI2V's bundled BaseHead reads ``x.gt_labels.item``.  That is a
        # different, legacy field containing LabelData, not an alias of
        # ``gt_label``.  Store both representations so training and evaluation
        # remain compatible with either side of the mixed OpenMMLab stack.
        legacy_label = LabelData(item=label_tensor)
        try:
            data_sample.gt_labels = legacy_label
        except (AttributeError, TypeError):
            data_sample.set_field(
                legacy_label,
                "_gt_labels",
                dtype=LabelData,
            )

        metainfo = {
            key: results[key]
            for key in self.meta_keys
            if key in results
        }
        metainfo["label_source_key"] = source_key
        data_sample.set_metainfo(metainfo)

        missing = [
            name
            for name in ("gt_label", "gt_labels")
            if not hasattr(data_sample, name)
        ]
        if missing:
            raise RuntimeError(
                "The custom packer did not create all required label fields. "
                f"Missing: {missing}."
            )
        if not hasattr(data_sample.gt_labels, "item"):
            raise RuntimeError(
                "ActionDataSample.gt_labels exists but is not LabelData-like; "
                "ZeroI2V requires data_sample.gt_labels.item."
            )

        return {
            "inputs": to_tensor(results["imgs"]),
            "data_samples": data_sample,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(meta_keys={self.meta_keys})"


@METRICS.register_module(force=True)
class ValidationLossMetric(BaseMetric):
    """Compute mean cross-entropy on the existing validation split.

    MMEngine's standard validation loop calls the model in prediction mode,
    so this metric recovers each predicted score vector and ground-truth label
    from the returned ``ActionDataSample``. ZeroI2V uses ``average_clips='prob'``;
    therefore probability outputs are evaluated with ``-log(p_target)``. The
    fallback path also supports raw logits through standard cross-entropy.

    This metric changes only what is measured during validation. It does not
    alter the validation dataset, sampler, subjects, annotations, or pipeline.
    """

    default_prefix = None

    def __init__(
        self,
        eps: float = 1e-12,
        collect_device: str = "cpu",
        prefix: str | None = None,
    ) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.eps = float(eps)

    @staticmethod
    def _get_field(sample: Any, *names: str) -> Any:
        if sample is None:
            return None
        for name in names:
            if isinstance(sample, dict) and name in sample:
                return sample[name]
            try:
                value = sample.get(name, None)
            except Exception:
                value = getattr(sample, name, None)
            if value is not None:
                return value
        return None

    @staticmethod
    def _unwrap_tensor(value: Any) -> torch.Tensor | None:
        """Unwrap Tensor/LabelData/dict-like values into a tensor."""
        seen: set[int] = set()
        while value is not None and id(value) not in seen:
            seen.add(id(value))

            if torch.is_tensor(value):
                return value
            if isinstance(value, np.ndarray):
                return torch.as_tensor(value)
            if isinstance(value, (list, tuple)):
                return torch.as_tensor(value)
            if isinstance(value, (int, float, np.number)):
                return torch.as_tensor(value)

            if isinstance(value, dict):
                moved = False
                for key in ("item", "label", "score", "data"):
                    if key in value:
                        value = value[key]
                        moved = True
                        break
                if moved:
                    continue

            moved = False
            for attribute in ("item", "label", "score", "data"):
                if not hasattr(value, attribute):
                    continue
                candidate = getattr(value, attribute)
                if callable(candidate):
                    try:
                        candidate = candidate()
                    except Exception:
                        continue
                value = candidate
                moved = True
                break
            if not moved:
                break

        return None

    @classmethod
    def _data_batch_samples(cls, data_batch: Any) -> list[Any]:
        samples = cls._get_field(data_batch, "data_samples")
        if samples is None:
            return []
        if isinstance(samples, (list, tuple)):
            return list(samples)
        return [samples]

    def process(self, data_batch: Any, data_samples: Sequence[Any]) -> None:
        if not isinstance(data_samples, (list, tuple)):
            data_samples = [data_samples]
        batch_samples = self._data_batch_samples(data_batch)

        for index, sample in enumerate(data_samples):
            score_value = self._get_field(sample, "pred_score", "pred_scores")
            label_value = self._get_field(sample, "gt_label", "gt_labels")

            # Fallback to the original batch label if prediction-mode output
            # does not carry the ground-truth field in a particular fork.
            if label_value is None and index < len(batch_samples):
                label_value = self._get_field(
                    batch_samples[index], "gt_label", "gt_labels"
                )

            score_tensor = self._unwrap_tensor(score_value)
            label_tensor = self._unwrap_tensor(label_value)
            if score_tensor is None:
                raise RuntimeError(
                    "ValidationLossMetric could not recover pred_score(s) "
                    f"from validation output {index}."
                )
            if label_tensor is None or label_tensor.numel() == 0:
                raise RuntimeError(
                    "ValidationLossMetric could not recover gt_label(s) "
                    f"from validation output {index}."
                )

            scores = score_tensor.detach().float().reshape(-1).cpu()
            target = int(label_tensor.detach().reshape(-1)[0].item())
            if not 0 <= target < scores.numel():
                raise ValueError(
                    f"Validation target {target} is outside the score vector "
                    f"of length {scores.numel()}."
                )
            if not torch.isfinite(scores).all():
                raise RuntimeError("Non-finite validation scores were produced.")

            probability_like = bool(
                (scores >= -1e-6).all().item()
                and (scores <= 1.0 + 1e-6).all().item()
                and torch.isclose(
                    scores.sum(),
                    torch.tensor(1.0, dtype=scores.dtype),
                    rtol=2e-3,
                    atol=2e-3,
                ).item()
            )

            if probability_like:
                target_probability = scores[target].clamp(
                    min=self.eps,
                    max=1.0,
                )
                loss = -torch.log(target_probability)
            else:
                loss = F.cross_entropy(
                    scores.unsqueeze(0),
                    torch.tensor([target], dtype=torch.long),
                )

            self.results.append({"loss": float(loss.item())})

    def compute_metrics(self, results: list[dict[str, float]]) -> dict[str, float]:
        if not results:
            raise RuntimeError("No validation samples were collected.")
        losses = [float(item["loss"]) for item in results]
        return {"val_loss": float(np.mean(losses))}

@HOOKS.register_module(force=True)
class ZeroI2VAdapterOnlyHook(Hook):
    """Train only the classifier, then adapters + classifier.

    The optimizer is created before this hook runs, so all parameters remain in
    its parameter groups. ``requires_grad`` controls which tensors actually
    receive gradients. Frozen CLIP modules are also kept in evaluation mode so
    dropout/stochastic layers do not drift while their weights are frozen.
    """

    priority = "VERY_HIGH"

    def __init__(
        self,
        head_only_epochs: int = 2,
        adapter_name_token: str = "adapter",
    ) -> None:
        if head_only_epochs < 0:
            raise ValueError("head_only_epochs cannot be negative")
        self.head_only_epochs = int(head_only_epochs)
        self.adapter_name_token = adapter_name_token.lower()
        self._adapters_enabled = False

    @staticmethod
    def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
        return model.module if hasattr(model, "module") else model

    @staticmethod
    def _is_head(name: str) -> bool:
        lowered = name.lower()
        return "cls_head" in lowered or "fc_cls" in lowered

    def _is_adapter(self, name: str) -> bool:
        return self.adapter_name_token in name.lower()

    def _set_trainable(
        self,
        model: torch.nn.Module,
        include_adapters: bool,
    ) -> tuple[int, int, list[str]]:
        trainable = 0
        total = 0
        adapter_names: list[str] = []

        for name, param in model.named_parameters():
            is_head = self._is_head(name)
            is_adapter = self._is_adapter(name)
            param.requires_grad = is_head or (include_adapters and is_adapter)

            total += param.numel()
            if param.requires_grad:
                trainable += param.numel()
            if is_adapter:
                adapter_names.append(name)

        if include_adapters and not adapter_names:
            sample_names = [name for name, _ in list(model.named_parameters())[:80]]
            raise RuntimeError(
                "No ZeroI2V adapter parameters were found. The official model "
                "normally includes 'adapter' in their names. First parameters: "
                + ", ".join(sample_names)
            )

        return trainable, total, adapter_names

    def _set_module_modes(
        self,
        model: torch.nn.Module,
        include_adapters: bool,
    ) -> None:
        model.eval()
        for name, module in model.named_modules():
            if self._is_head(name) or (
                include_adapters and self._is_adapter(name)
            ):
                module.train()

    def _apply(self, runner: Any, include_adapters: bool) -> None:
        model = self._unwrap(runner.model)
        trainable, total, adapter_names = self._set_trainable(
            model,
            include_adapters=include_adapters,
        )
        self._set_module_modes(model, include_adapters=include_adapters)

        phase = "adapters + classifier" if include_adapters else "classifier only"
        runner.logger.info(
            "ZeroI2V freezing phase: %s | trainable %.3fM / %.3fM parameters",
            phase,
            trainable / 1e6,
            total / 1e6,
        )
        if adapter_names:
            runner.logger.info(
                "Detected %d adapter tensors. Examples: %s",
                len(adapter_names),
                ", ".join(adapter_names[:8]),
            )

    def before_train(self, runner: Any) -> None:
        self._adapters_enabled = self.head_only_epochs == 0
        self._apply(runner, include_adapters=self._adapters_enabled)

    def before_train_epoch(self, runner: Any) -> None:
        if (
            not self._adapters_enabled
            and int(runner.epoch) >= self.head_only_epochs
        ):
            self._adapters_enabled = True
            self._apply(runner, include_adapters=True)
        else:
            model = self._unwrap(runner.model)
            self._set_module_modes(
                model,
                include_adapters=self._adapters_enabled,
            )

    def before_train_iter(
        self,
        runner: Any,
        batch_idx: int,
        data_batch: Any = None,
    ) -> None:
        model = self._unwrap(runner.model)
        self._set_module_modes(
            model,
            include_adapters=self._adapters_enabled,
        )


@TRANSFORMS.register_module(force=True)
class ChronologicalKeyframes(BaseTransform):
    """Pass exactly B stored RGB keyframes through once, preserving order."""
    def __init__(self, clip_len=8):
        self.clip_len = int(clip_len)

    def transform(self, results):
        n = int(results["total_frames"])
        if n != self.clip_len:
            raise ValueError(f"Expected {self.clip_len} extracted frames, got {n}")
        results["frame_inds"] = np.arange(n, dtype=np.int32) + int(results.get("start_index", 1))
        results["clip_len"] = n
        results["frame_interval"] = 1
        results["num_clips"] = 1
        return results


@METRICS.register_module(force=True)
class AJCMTestMetric(ValidationLossMetric):
    """Compute test Top-1, Macro-F1, NLL and confusion matrix from predictions."""
    def __init__(self, output_dir, **kwargs):
        super().__init__(**kwargs)
        self.output_dir = output_dir

    def process(self, data_batch, data_samples):
        batch = self._data_batch_samples(data_batch)
        for i, sample in enumerate(data_samples):
            scores = self._unwrap_tensor(self._get_field(sample, "pred_score", "pred_scores"))
            label = self._unwrap_tensor(self._get_field(sample, "gt_label", "gt_labels"))
            if label is None and i < len(batch):
                label = self._unwrap_tensor(self._get_field(batch[i], "gt_label", "gt_labels"))
            if scores is None or label is None:
                raise RuntimeError("Missing test scores/label")
            scores = scores.detach().float().cpu().numpy().reshape(-1)
            self.results.append({"probabilities": scores, "label": int(label.reshape(-1)[0])})

    def compute_metrics(self, results):
        import json
        from pathlib import Path
        from ajcm_ks.metrics import classification_metrics
        p = np.stack([r["probabilities"] for r in results])
        y = np.array([r["label"] for r in results])
        scores = classification_metrics(p,y)
        out=Path(self.output_dir);out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"predictions.npz", probabilities=p, labels=y)
        (out/"metrics.json").write_text(json.dumps(scores,indent=2))
        return {k:v for k,v in scores.items() if k!="confusion_matrix"}
