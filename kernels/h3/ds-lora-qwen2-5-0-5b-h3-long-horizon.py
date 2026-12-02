import os, sys, json, time, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

print("CUDA available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0), flush=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading 8 NLP datasets + WikiText-2...", flush=True)
sst2 = load_dataset("nyu-mll/glue", "sst2")
ag = load_dataset("fancyzhx/ag_news")
boolq = load_dataset("google/boolq")
sciq = load_dataset("allenai/sciq")
mnli = load_dataset("nyu-mll/glue", "mnli")
qnli = load_dataset("nyu-mll/glue", "qnli")
cola = load_dataset("nyu-mll/glue", "cola")
rotten = load_dataset("cornell-movie-review-data/rotten_tomatoes")
wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

def get_8tasks(seed=42, n_train=128, n_test=64):
    rng = random.Random(seed)
    # 1. SST-2
    t1_tr = [(f"Review: {x['sentence'][:200]} | Sentiment:", " positive" if x["label"]==1 else " negative")
             for x in sst2["train"].shuffle(seed=seed).select(range(n_train))]
    t1_te = [(f"Review: {x['sentence'][:200]} | Sentiment:", " positive" if x["label"]==1 else " negative")
             for x in sst2["validation"].shuffle(seed=seed).select(range(n_test))]
    # 2. AG News
    ag_map = {0:" World", 1:" Sports", 2:" Business", 3:" Science"}
    t2_tr = [(f"Article: {x['text'][:200]} | Category:", ag_map[x["label"]])
             for x in ag["train"].shuffle(seed=seed).select(range(n_train))]
    t2_te = [(f"Article: {x['text'][:200]} | Category:", ag_map[x["label"]])
             for x in ag["test"].shuffle(seed=seed).select(range(n_test))]
    # 3. BoolQ
    t3_tr = [(f"Passage: {x['passage'][:220]} Question: {x['question']}? Answer:", " yes" if x["answer"] else " no")
             for x in boolq["train"].shuffle(seed=seed).select(range(n_train))]
    t3_te = [(f"Passage: {x['passage'][:220]} Question: {x['question']}? Answer:", " yes" if x["answer"] else " no")
             for x in boolq["validation"].shuffle(seed=seed).select(range(n_test))]
    # 4. SciQ
    t4_tr, t4_te = [], []
    for sp, tgt, n in [("train", t4_tr, n_train), ("validation", t4_te, n_test)]:
        for x in sciq[sp].shuffle(seed=seed).select(range(n)):
            opts = [x["correct_answer"], x["distractor1"], x["distractor2"], x["distractor3"]]
            rng.shuffle(opts)
            ans = [" A", " B", " C", " D"][opts.index(x["correct_answer"])]
            tgt.append((f"Question: {x['question']} (A) {opts[0]} (B) {opts[1]} (C) {opts[2]} (D) {opts[3]} Answer:"[:280], ans))
    # 5. MNLI (3-class: entailment, neutral, contradiction)
    mnli_map = {0: " entailment", 1: " neutral", 2: " contradiction"}
    t5_tr = [(f"Premise: {x['premise'][:140]} Hypothesis: {x['hypothesis'][:120]} | Relation:", mnli_map[x["label"]])
             for x in mnli["train"].shuffle(seed=seed).select(range(n_train))]
    t5_te = [(f"Premise: {x['premise'][:140]} Hypothesis: {x['hypothesis'][:120]} | Relation:", mnli_map[x["label"]])
             for x in mnli["validation_matched"].shuffle(seed=seed).select(range(n_test))]
    # 6. QNLI (2-class)
    t6_tr = [(f"Question: {x['question'][:120]} Sentence: {x['sentence'][:150]} | Entails:", " yes" if x["label"]==0 else " no")
             for x in qnli["train"].shuffle(seed=seed).select(range(n_train))]
    t6_te = [(f"Question: {x['question'][:120]} Sentence: {x['sentence'][:150]} | Entails:", " yes" if x["label"]==0 else " no")
             for x in qnli["validation"].shuffle(seed=seed).select(range(n_test))]
    # 7. Rotten Tomatoes
    t7_tr = [(f"Movie critic: {x['text'][:200]} | Tone:", " fresh" if x["label"]==1 else " rotten")
             for x in rotten["train"].shuffle(seed=seed).select(range(n_train))]
    t7_te = [(f"Movie critic: {x['text'][:200]} | Tone:", " fresh" if x["label"]==1 else " rotten")
             for x in rotten["test"].shuffle(seed=seed).select(range(n_test))]
    # 8. CoLA
    t8_tr = [(f"Grammar check: {x['sentence'][:200]} | Acceptable:", " valid" if x["label"]==1 else " invalid")
             for x in cola["train"].shuffle(seed=seed).select(range(n_train))]
    t8_te = [(f"Grammar check: {x['sentence'][:200]} | Acceptable:", " valid" if x["label"]==1 else " invalid")
             for x in cola["validation"].shuffle(seed=seed).select(range(n_test))]

    tasks = {
        "T1_SST2": {"train": t1_tr, "test": t1_te},
        "T2_AGNews": {"train": t2_tr, "test": t2_te},
        "T3_BoolQ": {"train": t3_tr, "test": t3_te},
        "T4_SciQ": {"train": t4_tr, "test": t4_te},
        "T5_MNLI": {"train": t5_tr, "test": t5_te},
        "T6_QNLI": {"train": t6_tr, "test": t6_te},
        "T7_Rotten": {"train": t7_tr, "test": t7_te},
        "T8_CoLA": {"train": t8_tr, "test": t8_te},
    }
    gen_texts = [x["text"] for x in wt2 if len(x["text"].strip()) > 120][:32]
    return tasks, gen_texts


class DualSpectralLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, self.in_features, device=DEVICE, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(self.out_features, r, device=DEVICE, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.register_buffer("P_left", torch.eye(self.out_features, device=DEVICE, dtype=torch.float32))

        W0 = base_linear.weight.data.float()
        U0, S0, _ = torch.linalg.svd(W0, full_matrices=False)
        self.register_buffer("U0", U0)
        self.register_buffer("S0", S0)
        self.register_buffer("C_task", torch.zeros(self.out_features, self.out_features, device=DEVICE, dtype=torch.float32))

    def reset_lora(self):
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def delta_w(self):
        return self.P_left @ ((self.B @ self.A) * self.scale)

    def forward(self, x):
        dw = self.delta_w().to(x.dtype)
        return self.base(x) + F.linear(x, dw)

    @torch.no_grad()
    def merge_and_reset(self):
        dw = self.delta_w().data.float()
        self.base.weight.data += dw.to(self.base.weight.dtype)
        self.C_task += dw @ dw.T
        self.reset_lora()

    @torch.no_grad()
    def update_projection(self, mode="none", lam0=2.5, lamT=0.25, hard_k_frac=0.25):
        if mode == "none":
            self.P_left.copy_(torch.eye(self.out_features, device=DEVICE))
            return

        s0_norm = self.S0 / (self.S0.median() + 1e-8)
        w0_ds = (lam0 ** 2) / (s0_norm ** 2 + lam0 ** 2)
        P0 = (self.U0 * w0_ds.unsqueeze(0)) @ self.U0.T

        has_task = self.C_task.abs().sum().item() > 1e-10
        if has_task:
            evals, Q = torch.linalg.eigh(self.C_task)
            evals = torch.clamp(evals, min=0.0)
            max_e = evals.max().item() + 1e-12
            e_norm = evals / max_e
            wT_ds = (lamT ** 2) / (e_norm + lamT ** 2)
            PT = (Q * wT_ds.unsqueeze(0)) @ Q.T
        else:
            PT = torch.eye(self.out_features, device=DEVICE)

        if mode == "ds_lora":
            self.P_left.copy_(PT @ P0)
        elif mode == "hard_orth":
            k = max(1, int(len(self.S0) * hard_k_frac))
            w = torch.ones_like(self.S0)
            w[:k] = 0.0
            self.P_left.copy_((self.U0 * w.unsqueeze(0)) @ self.U0.T)
        elif mode == "uniform_matched":
            P_ds = PT @ P0
            target_fro = torch.linalg.norm(P_ds, ord="fro").item()
            c = target_fro / math.sqrt(self.out_features)
            self.P_left.copy_(torch.eye(self.out_features, device=DEVICE) * c)


def attach_lora(model, target_layers=(18, 19, 20, 21, 22, 23), r=8, alpha=16.0):
    lora_modules = []
    for li in target_layers:
        layer = model.model.layers[li]
        for mod_parent, attr in [(layer.self_attn, "o_proj"), (layer.mlp, "down_proj")]:
            orig = getattr(mod_parent, attr)
            wrapped = DualSpectralLoRALinear(orig, r=r, alpha=alpha)
            setattr(mod_parent, attr, wrapped)
            lora_modules.append(wrapped)
    return lora_modules


def make_batch_tensors(tok, batch):
    pad_id = tok.pad_token_id
    seqs, labels_list = [], []
    for prompt, label in batch:
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        l_ids = tok(label, add_special_tokens=False).input_ids
        f_ids = p_ids + l_ids
        lbl = [-100] * len(p_ids) + l_ids
        seqs.append(f_ids); labels_list.append(lbl)
    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=DEVICE)
    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=DEVICE)
    labels = torch.full((len(seqs), max_len), -100, dtype=torch.long, device=DEVICE)
    for i, (s, l) in enumerate(zip(seqs, labels_list)):
        input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
        attn_mask[i, :len(s)] = 1
        labels[i, :len(l)] = torch.tensor(l, dtype=torch.long, device=DEVICE)
    return input_ids, attn_mask, labels


@torch.no_grad()
def eval_task_acc(model, tok, items, batch_size=16):
    model.eval()
    correct = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        p_list = [tok(p, add_special_tokens=False).input_ids for p, _ in chunk]
        l_list = [tok(l, add_special_tokens=False).input_ids[0] for _, l in chunk]
        max_len = max(len(x) for x in p_list)
        pad_id = tok.pad_token_id
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=DEVICE)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=DEVICE)
        for j, ids in enumerate(p_list):
            inp[j, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long, device=DEVICE)
            mask[j, max_len - len(ids):] = 1
        logits = model(input_ids=inp, attention_mask=mask).logits
        preds = logits[:, -1, :].argmax(dim=-1).tolist()
        for pr, gd in zip(preds, l_list):
            if pr == gd:
                correct += 1
    return correct / len(items)


@torch.no_grad()
def eval_ppl(model, tok, texts):
    model.eval()
    total_nll, total_toks = 0.0, 0
    for txt in texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(DEVICE)
        if ids.shape[1] < 4:
            continue
        out = model(ids, labels=ids)
        n = ids.shape[1] - 1
        total_nll += out.loss.item() * n
        total_toks += n
    return math.exp(total_nll / max(1, total_toks))


MODEL_ID = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def run_exp(method, task_subset=8, seed=42, lam0=2.5, lamT=0.25, epochs=3, lr=3e-4, batch_size=16, ewc_coef=25.0):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    lora_modules = attach_lora(model, target_layers=(18, 19, 20, 21, 22, 23), r=8, alpha=16.0)

    tasks_all, gen_texts = get_8tasks(seed=seed)
    task_names = list(tasks_all.keys())[:task_subset]
    base_ppl = eval_ppl(model, tok, gen_texts)

    acc_matrix = np.zeros((len(task_names), len(task_names)))
    replay_buffer = []
    ewc_fisher, ewc_anchor = [], []

    t0 = time.time()
    for t_idx, t_name in enumerate(task_names):
        proj_mode = {
            "seq_lora": "none", "ewc_lora": "none", "replay_lora": "none",
            "hard_orth_lora": "hard_orth", "ds_lora": "ds_lora", "uniform_matched": "uniform_matched",
        }[method]

        for m in lora_modules:
            m.update_projection(mode=proj_mode, lam0=lam0, lamT=lamT)

        train_items = list(tasks_all[t_name]["train"])
        if method == "replay_lora" and replay_buffer:
            n_rep = max(8, int(0.25 * len(train_items)))
            train_items = train_items + random.sample(replay_buffer, min(n_rep, len(replay_buffer)))

        params = [p for m in lora_modules for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

        model.train()
        for ep in range(epochs):
            random.shuffle(train_items)
            for i in range(0, len(train_items), batch_size):
                input_ids, attn_mask, labels = make_batch_tensors(tok, train_items[i : i + batch_size])
                loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.float()
                if method == "ewc_lora" and ewc_fisher:
                    ewc_pen = sum((f_mat * (p - anch) ** 2).sum() for p, f_mat, anch in zip(params, ewc_fisher, ewc_anchor))
                    loss = loss + ewc_coef * ewc_pen
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

        if method == "ewc_lora":
            cur_f = [torch.zeros_like(p) for p in params]
            for prompt, label in tasks_all[t_name]["train"][:24]:
                input_ids, attn_mask, labels = make_batch_tensors(tok, [(prompt, label)])
                opt.zero_grad()
                model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.float().backward()
                for idx, p in enumerate(params):
                    if p.grad is not None:
                        cur_f[idx] += (p.grad.detach() ** 2) / 24.0
            ewc_fisher = cur_f if not ewc_fisher else [old + new for old, new in zip(ewc_fisher, cur_f)]
            ewc_anchor = [p.detach().clone() for p in params]

        if method != "ewc_lora":
            for m in lora_modules:
                m.merge_and_reset()

        replay_buffer.extend(tasks_all[t_name]["train"][:20])

        for j, eval_name in enumerate(task_names):
            acc_matrix[t_idx, j] = eval_task_acc(model, tok, tasks_all[eval_name]["test"])

    final_ppl = eval_ppl(model, tok, gen_texts)
    wall_s = time.time() - t0
    final_aa = float(acc_matrix[-1, :].mean())
    bwt = float(np.mean([acc_matrix[-1, j] - acc_matrix[j, j] for j in range(len(task_names) - 1)]))
    plasticity = float(np.mean([acc_matrix[j, j] for j in range(len(task_names))]))
    del model
    torch.cuda.empty_cache()
    return {
        "method": method, "tasks": task_subset, "seed": seed, "lam0": lam0, "lamT": lamT,
        "final_aa": final_aa, "bwt": bwt, "plasticity": plasticity,
        "delta_ppl": final_ppl - base_ppl, "wall_s": wall_s, "acc_matrix": acc_matrix.tolist()
    }


print("=== PART A: lambda_0 Calibration (4 tasks, seed 42) ===", flush=True)
calib = []
for l0 in [0.5, 1.0, 2.5, 5.0]:
    r = run_exp("ds_lora", task_subset=4, seed=42, lam0=l0, lamT=0.25)
    calib.append(r)
    print(f"[Calib lam0={l0}] AA={r['final_aa']:.3f} BWT={r['bwt']:+.3f} Plast={r['plasticity']:.3f} dPPL={r['delta_ppl']:+.2f} ({r['wall_s']:.1f}s)", flush=True)

print("\n=== PART B: 8-Task Long-Horizon (seeds 42, 123) ===", flush=True)
long_runs = []
configs = [
    ("seq_lora", 1.0, 0.25),
    ("ewc_lora", 1.0, 0.25),
    ("hard_orth_lora", 1.0, 0.25),
    ("uniform_matched", 2.5, 0.25),
    ("ds_lora", 1.0, 0.25),
    ("ds_lora", 2.5, 0.25),
    ("replay_lora", 1.0, 0.25),
]
for m, l0, lT in configs:
    for s in [42, 123]:
        r = run_exp(m, task_subset=8, seed=s, lam0=l0, lamT=lT)
        r["label"] = f"{m}_l0={l0}" if m == "ds_lora" else m
        long_runs.append(r)
        print(f"[8T | {r['label']} | seed={s}] AA={r['final_aa']:.3f} BWT={r['bwt']:+.3f} Plast={r['plasticity']:.3f} dPPL={r['delta_ppl']:+.2f} ({r['wall_s']:.1f}s)", flush=True)

with open("qwen05b_h3_results.json", "w") as f:
    json.dump({"calib": calib, "long8": long_runs}, f, indent=2)
print("H3 ALL DONE!", flush=True)
