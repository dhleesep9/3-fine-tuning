import argparse
import os
import random
import shutil
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset as HFDataset
from datasets import DatasetDict, disable_progress_bar, load_dataset
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed as hf_set_seed,
)
from transformers.utils import logging as hf_logging

from peft import LoraConfig, TaskType, get_peft_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KLUE YNAT 일반 파인튜닝 vs LoRA 파인튜닝 비교"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="klue/bert-base",
        help="사전학습 모델 이름",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="모델 저장 경로",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="토크나이저 최대 길이",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="학습/평가 배치 크기",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=1.0,
        help="학습 에폭 수",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="학습률",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="가중치 감쇠",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="난수 시드",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="학습 데이터 샘플 수 제한",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="검증 데이터 샘플 수 제한",
    )
    parser.add_argument(
        "--max_test_samples",
        type=int,
        default=None,
        help="테스트 데이터 샘플 수 제한",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="LoRA 랭크",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
        help="LoRA 알파",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.1,
        help="LoRA 드롭아웃",
    )
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="query,value",
        help="LoRA 적용 모듈 (콤마로 구분)",
    )
    return parser.parse_args()


def configure_logging() -> None:
    hf_logging.set_verbosity_error()
    disable_progress_bar()
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def select_subset(dataset: HFDataset, max_samples: Optional[int], seed: int) -> HFDataset:
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(max_samples))


def tokenize_datasets(
    raw_datasets: DatasetDict,
    tokenizer: AutoTokenizer,
    max_length: int,
    seed: int,
    max_train_samples: Optional[int],
    max_eval_samples: Optional[int],
    max_test_samples: Optional[int],
) -> DatasetDict:
    def preprocess(examples: Dict[str, list]) -> Dict[str, list]:
        return tokenizer(
            examples["title"],
            truncation=True,
            max_length=max_length,
        )

    tokenized = raw_datasets.map(
        preprocess,
        batched=True,
        remove_columns=[col for col in raw_datasets["train"].column_names if col != "label"],
    )
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(type="torch")

    tokenized["train"] = select_subset(tokenized["train"], max_train_samples, seed)
    tokenized["validation"] = select_subset(
        tokenized["validation"], max_eval_samples, seed
    )
    tokenized["test"] = select_subset(tokenized["test"], max_test_samples, seed)

    return tokenized


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = accuracy_score(labels, preds)
    return {"accuracy": accuracy}


def build_training_args(output_dir: str, args: argparse.Namespace) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )


def measure_model_dir_size(path: str) -> float:
    total_bytes = 0
    for root, _, files in os.walk(path):
        for f in files:
            total_bytes += os.path.getsize(os.path.join(root, f))
    return total_bytes / (1024 ** 2)


def train_and_evaluate(
    model: AutoModelForSequenceClassification,
    tokenized_datasets: DatasetDict,
    data_collator: DataCollatorWithPadding,
    training_args: TrainingArguments,
    device: torch.device,
) -> Tuple[Trainer, Dict[str, float]]:
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=None,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - start_time

    metrics_val = trainer.evaluate(tokenized_datasets["validation"])
    metrics_test = trainer.evaluate(tokenized_datasets["test"])

    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
    else:
        peak_memory = float("nan")

    metrics = {
        "train_time": train_time,
        "val_accuracy": metrics_val["eval_accuracy"],
        "test_accuracy": metrics_test["eval_accuracy"],
        "peak_memory": peak_memory,
    }
    return trainer, metrics


def format_value(value: float, decimals: int = 2) -> str:
    if np.isnan(value):
        return "N/A"
    return f"{value:.{decimals}f}"


def main() -> None:
    args = parse_args()
    configure_logging()
    set_all_seeds(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_datasets = load_dataset("klue", "ynat")
    if "test" not in raw_datasets:
        if "validation" not in raw_datasets:
            raise ValueError("검증 또는 테스트 데이터 분할을 찾을 수 없습니다.")
        split = raw_datasets["validation"].train_test_split(
            test_size=0.5, seed=args.seed
        )
        raw_datasets["validation"] = split["train"]
        raw_datasets["test"] = split["test"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    tokenized_datasets = tokenize_datasets(
        raw_datasets=raw_datasets,
        tokenizer=tokenizer,
        max_length=args.max_length,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        max_test_samples=args.max_test_samples,
    )

    data_collator = DataCollatorWithPadding(tokenizer)

    os.makedirs(args.output_dir, exist_ok=True)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=raw_datasets["train"].features["label"].num_classes,
    )
    base_model.to(device)

    base_args = build_training_args(
        output_dir=os.path.join(args.output_dir, "full_finetune"),
        args=args,
    )

    base_trainer, base_metrics = train_and_evaluate(
        model=base_model,
        tokenized_datasets=tokenized_datasets,
        data_collator=data_collator,
        training_args=base_args,
        device=device,
    )

    base_save_dir = os.path.join(args.output_dir, "full_finetune_saved")
    base_trainer.save_model(base_save_dir)
    tokenizer.save_pretrained(base_save_dir)
    base_model_size = measure_model_dir_size(base_save_dir)

    lora_model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=raw_datasets["train"].features["label"].num_classes,
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[module.strip() for module in args.lora_target_modules.split(",")],
    )
    lora_model = get_peft_model(lora_model, lora_config)
    lora_model.to(device)

    lora_args = build_training_args(
        output_dir=os.path.join(args.output_dir, "lora_finetune"),
        args=args,
    )

    lora_trainer, lora_metrics = train_and_evaluate(
        model=lora_model,
        tokenized_datasets=tokenized_datasets,
        data_collator=data_collator,
        training_args=lora_args,
        device=device,
    )

    lora_save_dir = os.path.join(args.output_dir, "lora_finetune_saved")
    lora_trainer.save_model(lora_save_dir)
    tokenizer.save_pretrained(lora_save_dir)
    lora_model_size = measure_model_dir_size(lora_save_dir)

    base_peak = base_metrics["peak_memory"]
    lora_peak = lora_metrics["peak_memory"]

    validation_row = (
        f"{format_value(base_metrics['val_accuracy'] * 100, 2)}%/"
        f"{format_value(base_metrics['test_accuracy'] * 100, 2)}%"
    )
    lora_validation_row = (
        f"{format_value(lora_metrics['val_accuracy'] * 100, 2)}%/"
        f"{format_value(lora_metrics['test_accuracy'] * 100, 2)}%"
    )

    print("항목,일반 파인튜닝,LoRA 파인튜닝")
    print(
        "정확도 (Validation/Test),"
        f"{validation_row},"
        f"{lora_validation_row}"
    )
    print(
        "학습 시간 (초),"
        f"{format_value(base_metrics['train_time'], 2)},"
        f"{format_value(lora_metrics['train_time'], 2)}"
    )
    print(
        "GPU 메모리 사용량 (GB),"
        f"{format_value(base_peak, 2)},"
        f"{format_value(lora_peak, 2)}"
    )
    print(
        "모델 저장 용량 (MB),"
        f"{format_value(base_model_size, 2)},"
        f"{format_value(lora_model_size, 2)}"
    )

    shutil.rmtree(base_save_dir, ignore_errors=True)
    shutil.rmtree(lora_save_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

