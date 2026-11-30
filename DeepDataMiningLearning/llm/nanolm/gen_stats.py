"""Measure what post-training changed in the GENERATIONS, on held-out prompts (not 5 hand-picked ones).

    python -m nanolm.gen_stats --base HuggingFaceTB/SmolLM2-360M --prompts alpaca \
        --runs outputs/nanolm/sweeps/llm_sft_size/*_s1337 --out <dir>/sft_gen
    python -m nanolm.gen_stats --base Qwen/Qwen2.5-0.5B-Instruct --prompts ultrafeedback \
        --runs outputs/nanolm/sweeps/llm_dpo_beta/*_s1337 --out <dir>/dpo_gen

For the base model (adapter off) and every run's LoRA adapter, greedy-decode `--n` held-out prompts with
the same prompt format as finetune.py (chat template if the tokenizer has one, else ### Instruction/Response):
  * alpaca        : prompts from the first 5*n_val shuffled examples, the block finetune.py holds out for validation
  * ultrafeedback : prompts from the test split (DPO's validation split)
Per model it reports: the fraction that end their turn (EOS) within --max-new tokens, the mean length in
tokens, the fraction that restart a new "### Instruction"/"Question:" block (continuing a document instead
of answering), markdown use (bold, lists, headers), and openers such as "Certainly". Writes <out>.csv,
<out>.md and <out>_samples.jsonl (every generation, for reading).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch


def held_out_prompts(kind: str, n: int) -> list[str]:
    from datasets import load_dataset
    rng = random.Random(0)                                   # the same shuffle as finetune.load_examples
    if kind == "alpaca":
        ds = load_dataset("yahma/alpaca-cleaned", split="train")
        idx = list(range(len(ds)))
        rng.shuffle(idx)
        rows = [ds[i] for i in idx[:n]]                      # inside the held-out block idx[:5 * n_val]
        return [r["instruction"] + (f"\n\n{r['input']}" if r.get("input") else "") for r in rows]
    ds = load_dataset("trl-lib/ultrafeedback_binarized", split="test")
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    return [ds[i]["chosen"][0]["content"] for i in idx[:n]]


def encode(tok, p: str) -> list[int]:
    if tok.chat_template:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True)
        return list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)
    return tok.encode(f"### Instruction:\n{p}\n\n### Response:\n", add_special_tokens=False)


@torch.no_grad()
def generate_all(model, tok, prompts, max_new, bs, dev):
    out = []
    eos = {tok.eos_token_id} | ({tok.convert_tokens_to_ids("<|im_end|>")} if "<|im_end|>" in tok.get_vocab() else set())
    for i in range(0, len(prompts), bs):
        enc = [encode(tok, p) for p in prompts[i: i + bs]]
        T = max(map(len, enc))
        ids = torch.full((len(enc), T), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for j, e in enumerate(enc):                          # left padding for batched generation
            ids[j, T - len(e):] = torch.tensor(e)
            att[j, T - len(e):] = 1
        g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new,
                           do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=list(eos))
        for j in range(len(enc)):
            new = g[j, T:].tolist()
            stop = next((k for k, t in enumerate(new) if t in eos), None)
            body = new[:stop] if stop is not None else new
            out.append({"text": tok.decode(body, skip_special_tokens=True), "n_tokens": len(body), "stopped": stop is not None})
    return out


def stats(gens: list[dict]) -> dict:
    n = len(gens)
    t = [g["text"] for g in gens]
    return {"n": n,
            "stopped": sum(g["stopped"] for g in gens) / n,
            "mean_tokens": sum(g["n_tokens"] for g in gens) / n,
            "restarts_doc": sum(bool(re.search(r"###\s*(Instruction|Question|Response)|\nQuestion\s*\d*:", x)) for x in t) / n,
            "markdown_bold": sum("**" in x for x in t) / n,
            "markdown_list": sum(bool(re.search(r"^\s*(\d+\.|[-*•])\s", x, re.M)) for x in t) / n,
            "markdown_header": sum(bool(re.search(r"^#{1,4}\s(?!Instruction|Response|Question)", x, re.M)) for x in t) / n,
            "opener_certainly": sum(bool(re.match(r"\s*(Certainly|Sure|Of course|Absolutely)", x)) for x in t) / n,
            "apology_refusal": sum(bool(re.search(r"\b(I'm sorry|I apologize|I cannot|I can't|As an AI)\b", x)) for x in t) / n}


def main(argv=None):
    ap = argparse.ArgumentParser(description="generation statistics before/after SFT or DPO")
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="finetune run dirs (each with adapter/)")
    ap.add_argument("--prompts", choices=["alpaca", "ultrafeedback"], required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--bs", type=int, default=25)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    prompts = held_out_prompts(args.prompts, args.n)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(dev).eval()
    rows, samples = [], []
    todo = [("base", None)] + [(Path(r).name, Path(r) / "adapter") for r in sorted(args.runs)]
    for name, ad in todo:
        if ad is None:
            model = base
        else:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, str(ad)).eval()
        g = generate_all(model, tok, prompts, args.max_new, args.bs, dev)
        rows.append({"model": name, **stats(g)})
        samples += [{"model": name, "prompt": p, **x} for p, x in zip(prompts, g)]
        print(f"[gen_stats] {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in rows[-1].items() if k not in ("model", "n")))
        if ad is not None:
            base = model.unload()                            # remove the adapter, keep the base weights
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text(df.to_markdown(index=False, floatfmt=".3f") + "\n")
    Path(str(out) + "_samples.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
