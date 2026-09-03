# Adapted from LIGHT's cross-modal evaluator and MotionGPT3's motion-to-text evaluation interface.
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
import re
import warnings

import numpy as np
import torch
from tqdm.auto import tqdm

from evaluation.flow_generation import _grouped_r_precision
from evaluation.light_fid import LIGHTReconstructionFID
from model.hoi_language.tasks import (
    HOILanguageInstruction,
    HOILanguageTaskFactory,
    format_hoi_question,
    infer_object_category,
)
from model.hoi_language.unified import UnifiedHOILanguageModel
from model.latent_hoi import SplitTemporalVAE
from model.latent_hoi.temporal import latent_lengths
from train.online_latents import StreamLatentNormalizer, encode_posterior_means


class UnifiedHOITextEvaluator:
    """Evaluate HOI-to-text retrieval, caption quality, and closed-form geometric QA."""

    def __init__(
        self,
        model: UnifiedHOILanguageModel,
        vae: SplitTemporalVAE,
        normalizer: StreamLatentNormalizer,
        light_evaluator: LIGHTReconstructionFID | None,
        task_factory: HOILanguageTaskFactory,
        device: torch.device,
        r_precision_batch_size: int,
        generation_tokens: int,
        generation_steps: int,
        temperature: float = 0.0,
        cfg_scale: float = 0.0,
        bertscore_model_path: str | None = None,
        enabled_streams: Sequence[str] | None = None,
        use_hoi_prefix: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.vae = vae.to(device).eval()
        self.normalizer = normalizer
        self.light_evaluator = light_evaluator
        self.task_factory = task_factory
        self.device = device
        self.r_precision_batch_size = int(r_precision_batch_size)
        self.generation_tokens = int(generation_tokens)
        self.generation_steps = int(generation_steps)
        self.temperature = float(temperature)
        self.cfg_scale = float(cfg_scale)
        self.bertscore_model_path = bertscore_model_path
        self.enabled_streams = (
            None if enabled_streams is None else tuple(enabled_streams)
        )
        self.use_hoi_prefix = bool(use_hoi_prefix)

    @torch.no_grad()
    def evaluate_captions(
        self, loader: Iterable[Mapping[str, object]]
    ) -> tuple[dict[str, float], list[dict[str, object]]]:
        self.model.eval()
        predictions: list[str] = []
        references: list[list[str]] = []
        text_features: list[np.ndarray] = []
        reference_text_features: list[np.ndarray] = []
        motion_features: list[np.ndarray] = []
        categories: list[str] = []
        records: list[dict[str, object]] = []
        progress = tqdm(
            loader, desc="caption-eval", unit="batch", dynamic_ncols=True, leave=False
        )
        for batch in progress:
            instructions = self.task_factory.caption_instructions(batch)
            prompts = _prompts(instructions)
            prefix, lengths = self._prefix(batch)
            generated = self.model.language.generate_answers(
                prompts,
                prefix,
                generation_tokens=self.generation_tokens,
                generation_steps=self.generation_steps,
                temperature=self.temperature,
                cfg_scale=self.cfg_scale,
            )
            batch_references = _caption_references(batch)
            predictions.extend(generated)
            references.extend(batch_references)
            light_evaluator = self._require_light_evaluator()
            text_features.append(
                light_evaluator._get_text_encoder()(generated).loc.float().cpu().numpy()
            )
            reference_text_features.append(
                light_evaluator._get_text_encoder()(
                    [refs[0] for refs in batch_references]
                )
                .loc.float()
                .cpu()
                .numpy()
            )
            motion_features.append(self._motion_features(batch, lengths))
            names = _strings(batch, "sequence_names")
            categories.extend(infer_object_category(name) for name in names)
            for name, prompt, prediction, refs in zip(
                names, prompts, generated, batch_references, strict=True
            ):
                records.append(
                    {
                        "sequence_name": name,
                        "prompt": prompt,
                        "prediction": prediction,
                        "references": refs,
                    }
                )
            progress.set_postfix(samples=len(predictions))
        if not predictions:
            raise RuntimeError("HOI-to-text evaluation loader produced no captions")
        text = np.concatenate(text_features)
        reference_text = np.concatenate(reference_text_features)
        motion = np.concatenate(motion_features)
        r_precision = _grouped_r_precision(text, motion, self.r_precision_batch_size)
        reference_r_precision = _grouped_r_precision(
            reference_text, motion, self.r_precision_batch_size
        )
        metrics = {
            "light_m2t_r_precision_top1": float(r_precision[0]),
            "light_m2t_r_precision_top2": float(r_precision[1]),
            "light_m2t_r_precision_top3": float(r_precision[2]),
            "light_m2t_matching": float(np.linalg.norm(text - motion, axis=1).mean()),
            "light_m2t_gt_r_precision_top1": float(reference_r_precision[0]),
            "light_m2t_gt_r_precision_top2": float(reference_r_precision[1]),
            "light_m2t_gt_r_precision_top3": float(reference_r_precision[2]),
            "light_m2t_gt_matching": float(
                np.linalg.norm(reference_text - motion, axis=1).mean()
            ),
        }
        normalized_predictions = [
            prediction.strip().lower() for prediction in predictions
        ]
        metrics.update(
            {
                "text_empty_rate": float(
                    np.mean([not prediction for prediction in normalized_predictions])
                ),
                "text_unique_ratio": len(set(normalized_predictions))
                / len(normalized_predictions),
                "text_mean_words": float(
                    np.mean(
                        [
                            len(re.findall(r"[a-z0-9]+", prediction.lower()))
                            for prediction in predictions
                        ]
                    )
                ),
            }
        )
        metrics.update(
            _same_category_retrieval(
                text, motion, categories, self.r_precision_batch_size
            )
        )
        metrics.update(
            _caption_quality_metrics(
                predictions, references, self.bertscore_model_path, self.device
            )
        )
        return metrics, records

    @torch.no_grad()
    def evaluate_qa(
        self,
        loader: Iterable[Mapping[str, object]],
        tasks: Sequence[str] = (
            "duration",
            "object_motion",
            "contact",
            "contact_phase",
            "active_hand",
            "event_order",
        ),
    ) -> tuple[dict[str, float], list[dict[str, object]]]:
        self.model.eval()
        correct = {task: 0 for task in tasks}
        totals = {task: 0 for task in tasks}
        predictions_by_task = {task: [] for task in tasks}
        targets_by_task = {task: [] for task in tasks}
        records: list[dict[str, object]] = []
        for batch in loader:
            prefix, _ = self._prefix(batch)
            for task in tasks:
                instructions = self.task_factory.build(
                    batch, epoch=0, global_step=0, force_task=task
                )
                prompts = _prompts(instructions)
                generated = self.model.language.generate_answers(
                    prompts,
                    prefix,
                    generation_tokens=self.generation_tokens,
                    generation_steps=self.generation_steps,
                    temperature=self.temperature,
                    cfg_scale=self.cfg_scale,
                )
                names = _strings(batch, "sequence_names")
                for name, instruction, prediction in zip(
                    names, instructions, generated, strict=True
                ):
                    predicted_label = _qa_label(task, prediction)
                    target_label = _qa_label(task, instruction.answer)
                    is_correct = predicted_label == target_label
                    correct[task] += int(is_correct)
                    totals[task] += 1
                    predictions_by_task[task].append(predicted_label)
                    targets_by_task[task].append(target_label)
                    records.append(
                        {
                            "sequence_name": name,
                            "task": task,
                            "prompt": format_hoi_question(
                                instruction.object_category, instruction.prompt
                            ),
                            "prediction": prediction,
                            "target": instruction.answer,
                            "prediction_label": predicted_label,
                            "target_label": target_label,
                            "correct": is_correct,
                        }
                    )
        if not records:
            raise RuntimeError("HOI QA evaluation loader produced no answers")
        metrics = {
            f"qa_{task}_accuracy": correct[task] / totals[task]
            for task in tasks
            if totals[task] > 0
        }
        metrics["qa_macro_accuracy"] = float(np.mean(list(metrics.values())))
        for task in tasks:
            if task == "duration":
                duration_mae, parse_rate = _duration_mae(
                    predictions_by_task[task], targets_by_task[task]
                )
                metrics["qa_duration_parse_rate"] = parse_rate
                if duration_mae is not None:
                    metrics["qa_duration_mae_frames"] = duration_mae
            elif totals[task] > 0:
                metrics[f"qa_{task}_macro_f1"] = _macro_f1(
                    predictions_by_task[task], targets_by_task[task]
                )
        return metrics, records

    def _prefix(
        self, batch: Mapping[str, object]
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        lengths = _tensor(batch, "lengths").to(self.device, non_blocking=True).long()
        if not self.use_hoi_prefix:
            return None, lengths
        motion = _tensor(batch, "motion").to(self.device, non_blocking=True)
        latents = encode_posterior_means(self.vae, motion)
        normalized = self.normalizer.normalize(latents)
        stream_lengths = latent_lengths(lengths, self.vae.downsample_levels)
        return (
            self.model.encode_prefix(normalized, stream_lengths, self.enabled_streams),
            lengths,
        )

    def _motion_features(
        self, batch: Mapping[str, object], lengths: torch.Tensor
    ) -> np.ndarray:
        raw_motion = _tensor(batch, "motion_raw").to(self.device, non_blocking=True)
        object_points = _tensor(batch, "object_points").to(
            self.device, non_blocking=True
        )
        light_evaluator = self._require_light_evaluator()
        features = light_evaluator._features(
            raw_motion,
            object_points,
            _strings(batch, "collections"),
            _strings(batch, "sequence_names"),
        )
        return (
            light_evaluator.encoder(features, lengths.detach().cpu().tolist())
            .loc.float()
            .cpu()
            .numpy()
        )

    def _require_light_evaluator(self) -> LIGHTReconstructionFID:
        if self.light_evaluator is None:
            raise RuntimeError(
                "LIGHT evaluator is required for HOI-to-text retrieval metrics"
            )
        return self.light_evaluator


def _prompts(instructions: Sequence[HOILanguageInstruction]) -> list[str]:
    return [
        format_hoi_question(item.object_category, item.prompt) for item in instructions
    ]


def _caption_references(batch: Mapping[str, object]) -> list[list[str]]:
    options = batch.get("caption_options")
    captions = _strings(batch, "captions")
    if not isinstance(options, list) or len(options) != len(captions):
        return [[caption] for caption in captions]
    references: list[list[str]] = []
    for primary, candidates in zip(captions, options, strict=True):
        if isinstance(candidates, tuple) and all(
            isinstance(item, str) and item for item in candidates
        ):
            references.append(list(candidates))
        else:
            references.append([primary])
    return references


def _caption_quality_metrics(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    bertscore_model_path: str | None,
    device: torch.device,
) -> dict[str, float]:
    tokenized_references = [
        [_tokens(reference) for reference in item] for item in references
    ]
    tokenized_predictions = [_tokens(item) for item in predictions]
    metrics = {
        "text_rouge_l": float(
            np.mean(
                [
                    _rouge_l(prediction, refs)
                    for prediction, refs in zip(
                        tokenized_predictions, tokenized_references, strict=True
                    )
                ]
            )
        ),
    }
    try:
        from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    except ImportError:
        warnings.warn(
            "nltk is unavailable; skipping HOI caption BLEU metrics", stacklevel=2
        )
    else:
        smoothing = SmoothingFunction().method1
        metrics.update(
            {
                "text_bleu1": float(
                    corpus_bleu(
                        tokenized_references,
                        tokenized_predictions,
                        weights=(1.0, 0.0, 0.0, 0.0),
                        smoothing_function=smoothing,
                    )
                ),
                "text_bleu4": float(
                    corpus_bleu(
                        tokenized_references,
                        tokenized_predictions,
                        smoothing_function=smoothing,
                    )
                ),
            }
        )
    try:
        from pycocoevalcap.cider.cider import Cider

        cider_references = {
            str(index): list(item) for index, item in enumerate(references)
        }
        cider_predictions = {
            str(index): [item] for index, item in enumerate(predictions)
        }
        metrics["text_cider"] = float(
            Cider().compute_score(cider_references, cider_predictions)[0]
        )
    except ImportError:
        pass
    if bertscore_model_path:
        try:
            from bert_score import score
            from bert_score.utils import model2layers
            import bert_score
        except ImportError as error:
            raise ImportError("Install bert-score to compute BERTScore") from error
        bertscore_options = _local_bertscore_options(
            bertscore_model_path,
            model2layers,
            Path(bert_score.__file__).resolve().parent,
        )
        first_references = [item[0] for item in references]
        _, _, f1 = score(
            list(predictions),
            first_references,
            model_type=bertscore_model_path,
            lang="en",
            idf=True,
            rescale_with_baseline=True,
            device=str(device),
            verbose=False,
            **bertscore_options,
        )
        metrics["text_bertscore_f1"] = float(f1.mean().cpu())
    return metrics


def _local_bertscore_options(
    model_path: str,
    model2layers: Mapping[str, int],
    package_dir: Path,
) -> dict[str, object]:
    path = Path(model_path)
    model_name = path.name if path.name else model_path
    num_layers = model2layers.get(model_name)
    if num_layers is None:
        config_path = path / "config.json"
        if not config_path.is_file():
            raise ValueError(
                f"BERTScore model {model_path!r} is not registered and has no local config.json"
            )
        config = json.loads(config_path.read_text())
        num_layers = config.get("num_hidden_layers")
        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError(
                f"Cannot determine BERTScore layer count from {config_path}"
            )
    baseline_path = package_dir / "rescale_baseline" / "en" / f"{model_name}.tsv"
    if not baseline_path.is_file():
        raise FileNotFoundError(
            f"BERTScore rescale baseline for {model_name!r} was not installed: {baseline_path}"
        )
    return {"num_layers": int(num_layers), "baseline_path": str(baseline_path)}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower()) or ["<empty>"]


def _rouge_l(prediction: Sequence[str], references: Sequence[Sequence[str]]) -> float:
    return max(
        (_rouge_l_pair(prediction, reference) for reference in references), default=0.0
    )


def _rouge_l_pair(prediction: Sequence[str], reference: Sequence[str]) -> float:
    table = [0] * (len(reference) + 1)
    for token in prediction:
        previous = 0
        for index, other in enumerate(reference, start=1):
            saved = table[index]
            table[index] = (
                previous + 1 if token == other else max(table[index], table[index - 1])
            )
            previous = saved
    lcs = table[-1]
    precision = lcs / max(len(prediction), 1)
    recall = lcs / max(len(reference), 1)
    return (
        0.0
        if precision + recall == 0.0
        else 2.0 * precision * recall / (precision + recall)
    )


def _qa_label(task: str, text: str) -> str:
    lower = text.lower()
    if task == "duration":
        match = re.search(r"\b(\d+)\b", lower)
        return match.group(1) if match else "unknown"
    if task == "object_motion":
        if "both" in lower or ("translate" in lower and "rotat" in lower):
            return "both"
        if "translate" in lower:
            return "translate"
        if "rotat" in lower:
            return "rotate"
        if "stationary" in lower or "still" in lower:
            return "stationary"
    if task == "contact":
        return (
            "no"
            if re.search(r"\bno\b|does not", lower)
            else "yes"
            if "yes" in lower or "contact" in lower
            else "unknown"
        )
    if task == "contact_phase":
        if "no geometric contact" in lower or "none" in lower:
            return "none"
        for phase in ("early", "middle", "late"):
            if phase in lower:
                return phase
    if task == "active_hand":
        if "neither" in lower:
            return "neither"
        if "left" in lower:
            return "left"
        if "right" in lower:
            return "right"
    if task == "event_order":
        if "no geometric contact" in lower:
            return "no_contact"
        if "no substantial motion" in lower:
            return "no_motion"
        if "before" in lower:
            return "before"
        if "after" in lower:
            return "after"
    return "unknown"


def _same_category_retrieval(
    text: np.ndarray,
    motion: np.ndarray,
    categories: Sequence[str],
    batch_size: int,
) -> dict[str, float]:
    totals = np.zeros(3, dtype=np.float64)
    count = 0
    for category in sorted(set(categories)):
        indices = [index for index, value in enumerate(categories) if value == category]
        if len(indices) < 3:
            continue
        category_batch_size = min(batch_size, len(indices))
        used = _r_precision_sample_count(len(indices), category_batch_size)
        if used == 0:
            continue
        score = _grouped_r_precision(
            text[indices], motion[indices], category_batch_size
        )
        totals += score * used
        count += used
    if count == 0:
        return {}
    values = totals / count
    return {
        "light_m2t_same_object_r_precision_top1": float(values[0]),
        "light_m2t_same_object_r_precision_top2": float(values[1]),
        "light_m2t_same_object_r_precision_top3": float(values[2]),
    }


def _r_precision_sample_count(total: int, batch_size: int) -> int:
    return sum(
        min(batch_size, total - start)
        for start in range(0, total, batch_size)
        if min(batch_size, total - start) >= 3
    )


def _duration_mae(
    predictions: Sequence[str], targets: Sequence[str]
) -> tuple[float | None, float]:
    pairs = [
        (int(prediction), int(target))
        for prediction, target in zip(predictions, targets, strict=True)
        if prediction.isdigit() and target.isdigit()
    ]
    if not pairs:
        return None, 0.0
    return float(
        np.mean([abs(prediction - target) for prediction, target in pairs])
    ), len(pairs) / max(len(targets), 1)


def _macro_f1(predictions: Sequence[str], targets: Sequence[str]) -> float:
    labels = sorted(set(predictions).union(targets))
    if not labels:
        return 0.0
    scores = []
    for label in labels:
        true_positive = sum(
            prediction == label and target == label
            for prediction, target in zip(predictions, targets, strict=True)
        )
        false_positive = sum(
            prediction == label and target != label
            for prediction, target in zip(predictions, targets, strict=True)
        )
        false_negative = sum(
            prediction != label and target == label
            for prediction, target in zip(predictions, targets, strict=True)
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def _tensor(batch: Mapping[str, object], name: str) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"HOI text evaluation requires tensor {name}")
    return value


def _strings(batch: Mapping[str, object], name: str) -> list[str]:
    value = batch.get(name)
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise TypeError(f"HOI text evaluation requires non-empty strings {name}")
    return [str(item) for item in value]
