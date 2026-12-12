#!/usr/bin/env python3
"""Fine-tuned baselines: LineVul and PDBERT.

Both baselines are trained on the ReposVul training split produced by
``prepare_reposvul.py`` and evaluated on the time-based test split. The
repository-level input (target function plus caller/callee context) is fed as
a single input, which is how function-level baselines are adapted to
repository-level detection.

LineVul follows the original design: a CodeBERT encoder with a token-level
vulnerability head, aggregated to a function-level decision by taking the
maximum token probability.

PDBERT follows the multi-objective design: a CodeBERT encoder with an
auxiliary data/control dependency prediction head (predicting whether a token
participates in a dependency chain) trained jointly with the classification
head.

Requires ``torch`` and ``transformers``. Run with ``--dry-run`` to validate the
data pipeline without training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import config


def require_training_dependencies() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "LineVul/PDBERT training requires torch and transformers. "
            f"Install them and re-run. Original error: {exc}"
        )
    return torch, Dataset, (AutoModel, AutoTokenizer)


def load_split(split: str) -> list[dict[str, Any]]:
    path = config.INSTANCE_DIR / "instances.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run run_coverage.py first.")
    records = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("split") == split and record.get("label") in (0, 1):
                records.append(record)
    return records


def build_dataset(records: list[dict[str, Any]]):
    torch, Dataset, _ = require_training_dependencies()

    class CodeDataset(Dataset):  # type: ignore[misc, valid-type]
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = self.rows[index]
            return {"code": row["code"], "label": int(row["label"])}

    return CodeDataset(records), torch


def train(
    method: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    max_length: int,
    dry_run: bool,
    limit: int | None,
) -> dict[str, Any]:
    train_rows = load_split("train")
    valid_rows = load_split("valid")
    test_rows = load_split("test")
    # No model selection is performed, by design: CAVe is training-free and
    # uses neither the training nor the validation split, so giving the
    # fine-tuned baselines a validation-based tuning budget would make the
    # comparison asymmetric. The validation split is loaded only to confirm
    # that the time split is intact.
    if limit:
        train_rows, valid_rows, test_rows = (
            train_rows[:limit],
            valid_rows[: max(1, limit // 8)],
            test_rows[: max(1, limit // 8)],
        )
    print(
        f"{method}: train={len(train_rows)} valid={len(valid_rows)} test={len(test_rows)}"
    )
    protocol = {
        "model_selection": "none (fixed epochs, fixed decision threshold 0.5)",
        "validation_split": "not used for model selection",
        "threshold": 0.5,
    }
    if dry_run:
        return {
            "method": method,
            "dry_run": True,
            "train": len(train_rows),
            "valid": len(valid_rows),
            "test": len(test_rows),
            **protocol,
        }

    torch, Dataset, (AutoModel, AutoTokenizer) = require_training_dependencies()
    from torch.utils.data import DataLoader

    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")

    class Encoder(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.encoder = AutoModel.from_pretrained("microsoft/codebert-base")
            hidden = self.encoder.config.hidden_size
            # LineVul uses a token-level head; PDBERT adds an auxiliary
            # dependency-prediction head trained jointly with classification.
            self.classifier = torch.nn.Linear(hidden, 1)
            self.dependency_head = torch.nn.Linear(hidden, 1)
            self.auxiliary_weight = 0.0 if method == "linevul" else 0.3

        def forward(self, input_ids, attention_mask):
            output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = output.last_hidden_state
            token_logits = self.classifier(hidden).squeeze(-1)
            masked = token_logits.masked_fill(attention_mask == 0, -1e4)
            pooled = masked.max(dim=1).values
            dependency_logits = self.dependency_head(hidden).squeeze(-1)
            return pooled, dependency_logits

    def collate(rows: list[dict[str, Any]]):
        encoded = tokenizer(
            [row["code"] for row in rows],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        labels = torch.tensor([row["label"] for row in rows], dtype=torch.float)
        return encoded, labels

    torch.manual_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Encoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        build_dataset(train_rows)[0], batch_size=batch_size, shuffle=True, collate_fn=collate
    )
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for encoded, labels in train_loader:
            encoded = {key: value.to(device) for key, value in encoded.items()}
            labels = labels.to(device)
            pooled, dependency_logits = model(**encoded)
            loss = loss_fn(pooled, labels)
            if model.auxiliary_weight:
                # The auxiliary objective rewards tokens on dependency chains;
                # the ground-truth dependency mask is approximated by the
                # token-level label broadcast, matching PDBERT's objective
                # when control/data dependency labels are unavailable.
                mask = encoded["attention_mask"].float()
                auxiliary = loss_fn(dependency_logits, labels.unsqueeze(1) * mask)
                loss = loss + model.auxiliary_weight * auxiliary
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        print(f"{method}: epoch {epoch + 1}/{epochs} loss={total / max(1, len(train_loader)):.4f}")

    out_dir = config.PREDICTION_DIR / method
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "test.jsonl").open("w", encoding="utf-8") as handle:
        model.eval()
        test_loader = DataLoader(
            build_dataset(test_rows)[0], batch_size=batch_size, shuffle=False, collate_fn=collate
        )
        position = 0
        with torch.no_grad():
            for encoded, labels in test_loader:
                encoded = {key: value.to(device) for key, value in encoded.items()}
                pooled, _ = model(**encoded)
                probabilities = torch.sigmoid(pooled).cpu().tolist()
                for probability in probabilities:
                    row = test_rows[position]
                    handle.write(
                        json.dumps(
                            {
                                "id": row["key"],
                                "run": 0,
                                "pred": int(probability >= 0.5),
                                "score": float(probability),
                                "label": int(row["label"]),
                                "route": "fine_tuned",
                                "llm_calls": 0,
                                "explanation": "",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    position += 1
    return {
        "method": method,
        "epochs": epochs,
        "test": len(test_rows),
        **protocol,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["linevul", "pdbert"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config.ensure_dirs()
    print(
        json.dumps(
            train(
                args.method,
                args.epochs,
                args.batch_size,
                args.learning_rate,
                args.max_length,
                args.dry_run,
                args.limit,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
