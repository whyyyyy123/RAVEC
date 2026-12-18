"""Train the shared scalar ORM using rank-16 attention LoRA.

Inputs: JSONL with question_id, prompt, text, correct. The validation split is
used for checkpoint selection; a third disjoint calibration split fits temperature.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ravec.records import read_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "validation", "calibration", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--microbatch", type=int, default=1)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    train, validation, calibration = [
        read_jsonl(x) for x in (args.train, args.validation, args.calibration)
    ]
    ids = [{x["question_id"] for x in rows} for rows in (train, validation, calibration)]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i)):
        raise ValueError("Selector splits must be question-disjoint")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, dtype=torch.bfloat16, pad_token_id=tokenizer.pad_token_id
    ).to(args.device)
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="SEQ_CLS",
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            modules_to_save=["score"],
        ),
    )
    optimizer = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], lr=2e-5)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    def logits(rows):
        data = tokenizer(
            [r["prompt"] + "\n\n" + r["text"] for r in rows], padding=True, return_tensors="pt"
        ).to(args.device)
        return model(**data).logits.float().flatten()

    best, history = float("inf"), []
    for epoch in range(3):
        model.train()
        order = torch.randperm(len(train)).tolist()
        for start in range(0, len(order), 64):
            batch = [train[i] for i in order[start : start + 64]]
            optimizer.zero_grad(set_to_none=True)
            for at in range(0, len(batch), args.microbatch):
                micro = batch[at : at + args.microbatch]
                target = torch.tensor(
                    [r["correct"] for r in micro], device=args.device, dtype=torch.float32
                )
                loss = F.binary_cross_entropy_with_logits(
                    logits(micro), target, reduction="sum"
                ) / len(batch)
                loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            values = [
                F.binary_cross_entropy_with_logits(
                    logits([r]), torch.tensor([float(r["correct"])], device=args.device)
                ).item()
                for r in validation
            ]
        val = sum(values) / len(values)
        history.append({"epoch": epoch + 1, "validation_bce": val})
        if val < best:
            best = val
            model.save_pretrained(output / "adapter")
    from peft import PeftModel

    # Release trained copy before reloading the best adapter.
    del model, base, optimizer
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, dtype=torch.bfloat16, pad_token_id=tokenizer.pad_token_id
    ).to(args.device)
    model = PeftModel.from_pretrained(base, output / "adapter").eval()
    with torch.no_grad():
        heldout = torch.cat([logits([r]).cpu() for r in calibration])
    labels = torch.tensor([r["correct"] for r in calibration], dtype=torch.float32)
    log_t = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([log_t], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(heldout / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    model.merge_and_unload().save_pretrained(output / "merged")
    tokenizer.save_pretrained(output / "merged")
    (output / "training.json").write_text(
        json.dumps({"history": history, "temperature": log_t.exp().item()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
