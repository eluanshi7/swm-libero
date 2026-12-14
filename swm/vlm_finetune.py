"""LoRA fine-tuning of the perception VLM on simulator labels (DESIGN §10.12, data v1). Runs inside the PPU training
container (tools/ppu/trainbox.py: PPU torch, transformers ≥ 5 for Qwen3.5, peft 0.22 + PPU fla from /root/pylib).

The training text is exactly what vLLM builds at test time (swm/vlm_perception.ask): system prompt, two images then
the 35 questions, generation prompt with thinking off; the loss is on the answer JSON only.

  python -m swm.vlm_finetune train data=<dir with train.jsonl> out=<dir> steps=1500
  python -m swm.vlm_finetune merge out=<dir>          # LoRA folded into a full checkpoint vLLM can serve
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time

MODEL = os.environ.get("SWM_VLM_BASE", "/path/to/workspace/models/Qwen3.5-4B")   # L20: ~/models/Qwen3.5-4B
LORA_TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))"
                r"|.*visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2))"
                r"|.*visual\.merger\.(linear_fc1|linear_fc2)")


_VALUE = re.compile(r'"(Q\d+)": "([a-z]+)"')


def _masked_spans(ans: str, keys) -> list:
    """Character spans of the answer words of the questions in keys (e.g. {"Q7"}) inside the answer JSON."""
    keys = set(keys)
    return [m.span(2) for m in _VALUE.finditer(ans) if m.group(1) in keys]


def _batch(proc, recs, root):
    """Right-padded batch; the loss covers each example's answer JSON + <|im_end|> only (its last tokens).
    A record may carry "loss_mask": question keys (e.g. ["Q7", "Q31"]) whose answer word is not trained on — the
    state model left them undetermined (boundary band, DESIGN §17 / §10.12); the word stays in the text."""
    from PIL import Image
    fulls, imgs, tails = [], [], []
    for rec in recs:
        sys_msg, user, ans = (m["content"] for m in rec["messages"])
        msgs = [{"role": "system", "content": sys_msg},
                {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                             {"type": "text", "text": user.replace("<image>", "")}]}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        tail = ans + "<|im_end|>"
        fulls.append(prompt + tail + "\n")
        t = proc.tokenizer(tail, add_special_tokens=False, return_offsets_mapping=bool(rec.get("loss_mask")))
        spans = _masked_spans(ans, rec.get("loss_mask") or ())
        keep = [not any(a < e and s < b for s, e in spans) for a, b in t["offset_mapping"]] if spans else None
        tails.append((t["input_ids"], keep))
        imgs += [Image.open(os.path.join(root, p)).convert("RGB") for p in rec["images"]]
    proc.tokenizer.padding_side = "right"
    # pad to a multiple of 64: fewer distinct lengths, fewer Triton (fla) recompilations
    enc = proc(text=fulls, images=imgs, return_tensors="pt", padding=True, pad_to_multiple_of=64)
    labels = enc["input_ids"].clone().fill_(-100)
    lengths = enc["attention_mask"].sum(1).tolist()
    for b, (L, (ids, keep)) in enumerate(zip(lengths, tails)):
        n = len(ids)
        end = L - 1                             # the trailing "\n" after <|im_end|> is not trained on
        labels[b, end - n:end] = enc["input_ids"][b, end - n:end]
        if keep is not None:
            if enc["input_ids"][b, end - n:end].tolist() != list(ids):
                raise ValueError("answer tokens differ in context; cannot place the per-question loss mask")
            for j, k in enumerate(keep):
                if not k:
                    labels[b, end - n + j] = -100
    enc["labels"] = labels
    return enc


def train(data: str = "/root/vlm-data-v1", out: str = "/root/vlm-ft/q35-4b-v1", split: str = "",
          steps: int = 1500, accum: int = 1, bs: int = 8, lr: float = 1e-4, rank: int = 32, seed: int = 0,
          eval_every: int = 250, n_eval: int = 64) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)                    # the PPU host's 24 cores are shared and oversubscribed
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train.log"), "a")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, use_kernels=False,
                                                        trust_remote_code=True).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    say(f"trainable params {n_tr / 1e6:.1f}M")
    tr = [json.loads(l) for l in open(os.path.join(data, f"train{split}.jsonl"))]       # split="-nounsure": ablation
    va = [json.loads(l) for l in open(os.path.join(data, f"val{split}.jsonl"))]
    random.shuffle(tr)
    random.Random(1).shuffle(va)
    va = va[:n_eval]
    say(f"train {len(tr)} examples, val {len(va)} (subset); steps {steps} × batch {bs} × accum {accum} = "
        f"{steps * bs * accum / len(tr):.2f} epochs")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

    def batch(recs):
        enc = _batch(proc, recs, data)
        return {k: v.cuda() for k, v in enc.items()}

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot, n = 0.0, 0
        for j in range(0, len(va), bs):
            tot += model(**batch(va[j:j + bs])).loss.item()
            n += 1
        model.train()
        return tot / max(1, n)

    model.train()
    i, t0 = 0, time.time()
    say(f"step 0 val_loss {evaluate():.4f}")
    for step in range(1, steps + 1):
        loss_acc = 0.0
        for _ in range(accum):
            recs = [tr[(i + j) % len(tr)] for j in range(bs)]
            i += bs
            loss = model(**batch(recs)).loss / accum
            loss.backward()
            loss_acc += loss.item()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            say(f"step {step} loss {loss_acc:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
        if step % eval_every == 0 or step == steps:
            say(f"step {step} val_loss {evaluate():.4f}")
            model.save_pretrained(os.path.join(out, "lora"))
    say("TRAIN_DONE")


def merge(out: str = "/root/vlm-ft/q35-4b-v1") -> None:
    import shutil
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, os.path.join(out, "lora")).merge_and_unload()
    dst = os.path.join(out, "merged")
    model.save_pretrained(dst, safe_serialization=True)
    AutoProcessor.from_pretrained(MODEL).save_pretrained(dst)
    for f in os.listdir(MODEL):                 # tokenizer / template / preprocessor files vLLM reads
        if not f.endswith(".safetensors") and not f.endswith(".index.json") and not os.path.exists(os.path.join(dst, f)):
            src = os.path.join(MODEL, f)
            if os.path.isfile(src):
                shutil.copy(src, dst)
    print("merged →", dst, flush=True)


if __name__ == "__main__":  # pragma: no cover
    cmd = sys.argv[1]
    kw = {}
    for a in sys.argv[2:]:
        k, v = a.split("=", 1)
        try:
            kw[k] = int(v)
        except ValueError:
            try:
                kw[k] = float(v)
            except ValueError:
                kw[k] = v
    {"train": train, "merge": merge}[cmd](**kw)
