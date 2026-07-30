import json
import argparse
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import Trainer, TrainingArguments
from torch.nn.utils.rnn import pad_sequence

from src.model.pianoformer import PianoT5Gemma, PianoT5GemmaConfig

def group_ids(examples, block_size=4096, overlap_ratio=0.5):
    def slide_window(total_len, window_len):
        window_len = window_len // 8 * 8
        out = []
        start = 0
        while start + window_len <= total_len:
            out.append((start, start + window_len))
            start += int(window_len * (1 - overlap_ratio)) // 8 * 8
        if len(out) == 0 or out[-1][1] != total_len:
            out.append((start, total_len))
        return out

    def random_cut(windows):
        out = []
        for start, end in windows:
            origin_len = end - start
            rand_len = random.randint(8, origin_len) // 8 * 8
            rand_start = random.randint(start, end - rand_len) // 8 * 8
            out.append((rand_start, rand_start + rand_len))
        return out

    xs = []
    labels = []
    for i in range(len(examples["x"])):
        label_ = []
        for j in range(len(examples["label"][i])):
            if j % 8 > 3:
                if examples["label"][i][j] >= 5261 + 64:
                    label_.append(5261 + 127)
                else:
                    label_.append(5261)
            else:
                label_.append(examples["label"][i][j])
        windows = slide_window(len(examples["x"][i]), block_size)
        random_windows = random_cut(windows)
        for start, end in windows:
            xs.append(examples["x"][i][start:end])
            labels.append(label_[start:end])
        for start, end in random_windows:
            xs.append(examples["x"][i][start:end])
            labels.append(label_[start:end])
    return {"input_ids": xs, "labels": labels}


class DistillationSFTDataCollator:
    def __init__(self, config):
        self.pad_token_id = config.pad_token_id
        self.bos_token_id = config.bos_token_id

    def __call__(self, examples):
        x_tensors = [torch.tensor(f["input_ids"]).long() for f in examples]
        label_tensors = [torch.tensor(f["labels"]).long() for f in examples]

        input_ids = pad_sequence(x_tensors, batch_first=True, padding_value=self.pad_token_id)
        labels = pad_sequence(label_tensors, batch_first=True, padding_value=-100)

        attention_mask = (input_ids != self.pad_token_id).long()

        decoder_input_ids = labels.clone()
        decoder_input_ids[decoder_input_ids == -100] = self.pad_token_id
        decoder_input_ids_shifted = decoder_input_ids.new_zeros(decoder_input_ids.shape)
        decoder_input_ids_shifted[:, 1:] = decoder_input_ids[:, :-1].clone()
        decoder_input_ids_shifted[:, 0] = self.bos_token_id

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_ids_shifted,
            "labels": labels
        }


class DistillationTrainer(Trainer):
    def __init__(self, teacher_model, temperature=2.0, alpha_kd=0.7, alpha_ce=0.3, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        self.temperature = temperature
        self.alpha_kd = alpha_kd
        self.alpha_ce = alpha_ce

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels", None)
        
        # Student forward pass
        outputs = model(**inputs)
        student_logits = outputs.logits

        # Teacher forward pass (no gradient)
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**inputs)
            teacher_logits = teacher_outputs.logits

        # 1. Knowledge Distillation Loss (KL-Divergence on temperature-scaled probabilities)
        T = self.temperature
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)
        
        kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (T ** 2)

        # 2. Cross-Entropy Loss on ground truth labels
        ce_loss = 0.0
        if labels is not None:
            vocab_size = student_logits.size(-1)
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            ce_loss = loss_fct(student_logits.view(-1, vocab_size), labels.view(-1))

        loss = self.alpha_kd * kd_loss + self.alpha_ce * ce_loss

        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser(description="Distill PianistTransformer into Nano Model.")
    parser.add_argument("--config", type=str, default="configs/distill_config.json")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Using device for distillation: {device}")

    # 1. Load Teacher Model
    teacher_path = cfg["teacher_model"]
    if os.path.exists("models/sft"):
        teacher_path = os.path.abspath("models/sft")
    elif os.path.exists(teacher_path):
        teacher_path = os.path.abspath(teacher_path)

    print(f"Loading Teacher Model from {teacher_path}...")
    teacher = PianoT5Gemma.from_pretrained(
        teacher_path,
        torch_dtype=dtype
    )
    teacher.to(device)
    teacher.eval()

    # 2. Instantiate Student Nano Config & Model
    scfg = cfg["student_config"]
    student_config = PianoT5GemmaConfig(
        encoder_layers_num=scfg["encoder_layers_num"],
        decoder_layers_num=scfg["decoder_layers_num"],
        hidden_size=scfg["hidden_size"],
        intermediate_size=scfg["intermediate_size"],
        num_attention_heads=scfg["num_attention_heads"],
        num_key_value_heads=scfg["num_key_value_heads"],
        head_dim=scfg["head_dim"],
        torch_dtype=dtype
    )
    student = PianoT5Gemma(student_config)
    student.to(device)

    student_params = sum(p.numel() for p in student.parameters())
    teacher_params = sum(p.numel() for p in teacher.parameters())
    print(f"Teacher Parameters: {teacher_params / 1e6:.2f}M")
    print(f"Student Nano Parameters: {student_params / 1e6:.2f}M ({teacher_params/student_params:.1f}x smaller)")

    # 3. Load & Process Dataset
    dataset = load_dataset("json", data_files=cfg["data_paths"])
    dataset = dataset["train"].shuffle(seed=42)

    # Map raw entries to sliding window input_ids/labels if needed
    if "x" in dataset.column_names:
        dataset = dataset.map(
            group_ids,
            batched=True,
            remove_columns=[c for c in dataset.column_names if c not in ["input_ids", "labels"]]
        )

    split_ds = dataset.train_test_split(test_size=0.05, seed=42)
    collator = DistillationSFTDataCollator(student_config)

    output_dir = os.path.abspath(cfg["output_dir"])
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        fp16=(device == "cuda"),
        logging_steps=cfg.get("logging_steps", 25),
        save_steps=cfg.get("save_steps", 100),
        eval_steps=cfg.get("eval_steps", 100),
        eval_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        save_total_limit=3,
        report_to="none"
    )

    from transformers import EarlyStoppingCallback
    trainer = DistillationTrainer(
        teacher_model=teacher,
        temperature=cfg["temperature"],
        alpha_kd=cfg["alpha_kd"],
        alpha_ce=cfg["alpha_ce"],
        model=student,
        args=training_args,
        train_dataset=split_ds["train"],
        eval_dataset=split_ds["test"],
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.get("patience", 15))]
    )

    print("Starting Knowledge Distillation Training...")
    trainer.train()
    
    save_path = os.path.abspath(os.path.join(cfg["output_dir"], "final_student"))
    os.makedirs(save_path, exist_ok=True)
    student.config.save_pretrained(save_path)
    trainer.save_model(save_path)
    print(f"Distilled Nano Model saved to {save_path}")

if __name__ == "__main__":
    main()
