"""
Llama-3.2-1B NLP continual learning with post-hoc SLoRA.
SLoRA sits outside the residual path: frozen Llama -> pool -> SLoRA -> classifier.
Paper target: 92.75% (with TREC; we use AG News as substitute).
"""

import modal, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
app = modal.App("slora-llama-nlp")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1.0", "transformers>=4.36.0", "datasets>=2.18.0,<2.21.0",
        "huggingface-hub>=0.20,<0.24", "numpy>=1.24.0", "tqdm>=4.65.0",
        "peft>=0.7.0", "accelerate>=0.25.0",
    )
    .add_local_python_source("slora")
)


def get_task(name: str, tokenizer, subset: int = 10000):
    import torch, numpy as np
    from torch.utils.data import DataLoader, TensorDataset
    from datasets import load_dataset

    if name == "sst2":
        ds = load_dataset("nyu-mll/glue", "sst2", split="train")
        ts, ls, nl = ds["sentence"], ds["label"], 2
        td = load_dataset("nyu-mll/glue", "sst2", split="validation")
        tts, tls = td["sentence"], td["label"]
    elif name == "ag_news":
        ds = load_dataset("ag_news", split="train")
        td = load_dataset("ag_news", split="test")
        ts, ls, nl = ds["text"], ds["label"], 4
        tts, tls = td["text"], td["label"]
    elif name == "yelp_polarity":
        ds = load_dataset("yelp_polarity", split="train")
        td = load_dataset("yelp_polarity", split="test")
        ts, ls, nl = ds["text"], ds["label"], 2
        tts, tls = td["text"], td["label"]
    elif name == "amazon_polarity":
        ds = load_dataset("amazon_polarity", split="train")
        td = load_dataset("amazon_polarity", split="test")
        ts, ls, nl = ds["content"], ds["label"], 2
        tts, tls = td["content"], td["label"]
    else:
        raise ValueError(name)

    rng = np.random.RandomState(42)
    idx = rng.permutation(len(ts))[:subset]
    ts = [ts[i] for i in idx]; ls = [ls[i] for i in idx]
    enc = tokenizer(list(ts), padding="max_length", truncation=True, max_length=128, return_tensors="pt")
    tr = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(ls)), batch_size=16, shuffle=True)

    tidx = rng.permutation(len(tts))[:min(subset, len(tts))]
    tts = [tts[i] for i in tidx]; tls = [tls[i] for i in tidx]
    enc_t = tokenizer(list(tts), padding="max_length", truncation=True, max_length=128, return_tensors="pt")
    te = DataLoader(TensorDataset(enc_t["input_ids"], enc_t["attention_mask"], torch.tensor(tls)), batch_size=16, shuffle=False)
    return tr, te, nl


def run(seed: int = 42):
    import torch, torch.nn as nn, numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from slora.posthoc import LlamaPostHocModel

    device = torch.device("cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model_id = "meta-llama/Llama-3.2-1B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

    model = LlamaPostHocModel(
        base, base.config.hidden_size,
        base_rank=64, base_alpha=128, stack_rank=32, stack_alpha=64,
    ).to(device)

    names = ["sst2", "ag_news", "yelp_polarity", "amazon_polarity"]
    tasks = []
    for n in names:
        print(f"  Loading {n}...")
        tasks.append(get_task(n, tok))

    heads = []
    crit = nn.CrossEntropyLoss()

    for tid, (tr, te, nl, nm) in enumerate((*t, n) for t, n in zip(tasks, names)):
        print(f"\n--- Task {tid}: {nm} ({nl} classes) ---")
        head = nn.Linear(model.hidden_size, nl).to(device)
        heads.append(head)

        if tid == 0:
            model.add_base_adapter()
        else:
            model.add_stack_adapter()

        model.freeze_all()
        if tid == 0:
            for p in model.slora.base_adapter.parameters():
                p.requires_grad_(True)
        else:
            lk = list(model.slora.stack_adapters.keys())[-1]
            for p in model.slora.stack_adapters[lk].parameters():
                p.requires_grad_(True)

        trainable = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
        opt = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=0.01)

        model.train()
        head.train()
        for epoch in range(5):
            ep_loss = 0
            for ids, am, y in tr:
                ids, am, y = ids.to(device), am.to(device), y.to(device)
                opt.zero_grad()
                model.set_active_task(tid)
                adapted = model(input_ids=ids, attention_mask=am)
                loss = crit(head(adapted), y)
                loss.backward()
                opt.step()
                ep_loss += loss.item()
            print(f"    epoch {epoch}: loss={ep_loss/len(tr):.4f}")

        # Evaluate
        accs = []
        for et in range(tid + 1):
            model.set_active_task(et)
            model.eval()
            heads[et].eval()
            correct, total = 0, 0
            with torch.no_grad():
                for ids, am, y in tasks[et][1]:
                    ids, am, y = ids.to(device), am.to(device), y.to(device)
                    adapted = model(input_ids=ids, attention_mask=am)
                    preds = heads[et](adapted).argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)
            accs.append(100.0 * correct / total if total > 0 else 0.0)
        print(f"    Accs: {[f'{a:.2f}' for a in accs]}")

    avg = np.mean(accs)
    print(f"\nSLoRA (post-hoc) Llama final avg: {avg:.2f}%")
    return {"avg": avg, "accs": accs}


@app.function(image=image, gpu="A100", timeout=28800, secrets=[modal.Secret.from_name("huggingface")])
def train():
    return run(seed=42)


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"Final avg: {result['avg']:.2f}%")
    print(f"Per-task: {result['accs']}")
