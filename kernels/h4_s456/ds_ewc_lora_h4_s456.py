import os, sys, json, time, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)

sst2 = load_dataset("nyu-mll/glue", "sst2")
ag = load_dataset("fancyzhx/ag_news")
boolq = load_dataset("google/boolq")
sciq = load_dataset("allenai/sciq")
mnli = load_dataset("nyu-mll/glue", "mnli")
qnli = load_dataset("nyu-mll/glue", "qnli")
cola = load_dataset("nyu-mll/glue", "cola")
rotten = load_dataset("cornell-movie-review-data/rotten_tomatoes")
wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

def get_8tasks(seed=456, n_train=128, n_test=64):
    rng = random.Random(seed)
    t1_tr = [(f"Review: {x['sentence'][:200]} | Sentiment:", " positive" if x["label"]==1 else " negative") for x in sst2["train"].shuffle(seed=seed).select(range(n_train))]
    t1_te = [(f"Review: {x['sentence'][:200]} | Sentiment:", " positive" if x["label"]==1 else " negative") for x in sst2["validation"].shuffle(seed=seed).select(range(n_test))]
    ag_map = {0:" World", 1:" Sports", 2:" Business", 3:" Science"}
    t2_tr = [(f"Article: {x['text'][:200]} | Category:", ag_map[x["label"]]) for x in ag["train"].shuffle(seed=seed).select(range(n_train))]
    t2_te = [(f"Article: {x['text'][:200]} | Category:", ag_map[x["label"]]) for x in ag["test"].shuffle(seed=seed).select(range(n_test))]
    t3_tr = [(f"Passage: {x['passage'][:220]} Question: {x['question']}? Answer:", " yes" if x["answer"] else " no") for x in boolq["train"].shuffle(seed=seed).select(range(n_train))]
    t3_te = [(f"Passage: {x['passage'][:220]} Question: {x['question']}? Answer:", " yes" if x["answer"] else " no") for x in boolq["validation"].shuffle(seed=seed).select(range(n_test))]
    t4_tr, t4_te = [], []
    for sp, tgt, n in [("train", t4_tr, n_train), ("validation", t4_te, n_test)]:
        for x in sciq[sp].shuffle(seed=seed).select(range(n)):
            opts = [x["correct_answer"], x["distractor1"], x["distractor2"], x["distractor3"]]
            rng.shuffle(opts)
            ans = [" A", " B", " C", " D"][opts.index(x["correct_answer"])]
            tgt.append((f"Question: {x['question']} (A) {opts[0]} (B) {opts[1]} (C) {opts[2]} (D) {opts[3]} Answer:"[:280], ans))
    mnli_map = {0: " entailment", 1: " neutral", 2: " contradiction"}
    t5_tr = [(f"Premise: {x['premise'][:140]} Hypothesis: {x['hypothesis'][:120]} | Relation:", mnli_map[x["label"]]) for x in mnli["train"].shuffle(seed=seed).select(range(n_train))]
    t5_te = [(f"Premise: {x['premise'][:140]} Hypothesis: {x['hypothesis'][:120]} | Relation:", mnli_map[x["label"]]) for x in mnli["validation_matched"].shuffle(seed=seed).select(range(n_test))]
    t6_tr = [(f"Question: {x['question'][:120]} Sentence: {x['sentence'][:150]} | Entails:", " yes" if x["label"]==0 else " no") for x in qnli["train"].shuffle(seed=seed).select(range(n_train))]
    t6_te = [(f"Question: {x['question'][:120]} Sentence: {x['sentence'][:150]} | Entails:", " yes" if x["label"]==0 else " no") for x in qnli["validation"].shuffle(seed=seed).select(range(n_test))]
    t7_tr = [(f"Movie critic: {x['text'][:200]} | Tone:", " fresh" if x["label"]==1 else " rotten") for x in rotten["train"].shuffle(seed=seed).select(range(n_train))]
    t7_te = [(f"Movie critic: {x['text'][:200]} | Tone:", " fresh" if x["label"]==1 else " rotten") for x in rotten["test"].shuffle(seed=seed).select(range(n_test))]
    t8_tr = [(f"Grammar check: {x['sentence'][:200]} | Acceptable:", " valid" if x["label"]==1 else " invalid") for x in cola["train"].shuffle(seed=seed).select(range(n_train))]
    t8_te = [(f"Grammar check: {x['sentence'][:200]} | Acceptable:", " valid" if x["label"]==1 else " invalid") for x in cola["validation"].shuffle(seed=seed).select(range(n_test))]
    tasks = {
        "T1_SST2": {"train": t1_tr, "test": t1_te}, "T2_AGNews": {"train": t2_tr, "test": t2_te},
        "T3_BoolQ": {"train": t3_tr, "test": t3_te}, "T4_SciQ": {"train": t4_tr, "test": t4_te},
        "T5_MNLI": {"train": t5_tr, "test": t5_te}, "T6_QNLI": {"train": t6_tr, "test": t6_te},
        "T7_Rotten": {"train": t7_tr, "test": t7_te}, "T8_CoLA": {"train": t8_tr, "test": t8_te},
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
        return self.base(x) + F.linear(x, self.delta_w().to(x.dtype))

    @torch.no_grad()
    def merge_and_reset(self):
        dw = self.delta_w().data.float()
        self.base.weight.data += dw.to(self.base.weight.dtype)
        self.C_task += dw @ dw.T
        self.reset_lora()

    @torch.no_grad()
    def update_projection(self, mode="ds_lora", lam0=1.0, lamT=0.25):
        if mode == "none":
            self.P_left.copy_(torch.eye(self.out_features, device=DEVICE))
            return
        s0_norm = self.S0 / (self.S0.median() + 1e-8)
        w0_ds = (lam0 ** 2) / (s0_norm ** 2 + lam0 ** 2)
        P0 = (self.U0 * w0_ds.unsqueeze(0)) @ self.U0.T
        if self.C_task.abs().sum().item() > 1e-10:
            evals, Q = torch.linalg.eigh(self.C_task)
            evals = torch.clamp(evals, min=0.0)
            e_norm = evals / (evals.max().item() + 1e-12)
            wT_ds = (lamT ** 2) / (e_norm + lamT ** 2)
            PT = (Q * wT_ds.unsqueeze(0)) @ Q.T
        else:
            PT = torch.eye(self.out_features, device=DEVICE)
        self.P_left.copy_(PT @ P0)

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
        seqs.append(p_ids + l_ids)
        labels_list.append([-100] * len(p_ids) + l_ids)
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
        inp = torch.full((len(chunk), max_len), tok.pad_token_id, dtype=torch.long, device=DEVICE)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=DEVICE)
        for j, ids in enumerate(p_list):
            inp[j, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long, device=DEVICE)
            mask[j, max_len - len(ids):] = 1
        preds = model(input_ids=inp, attention_mask=mask).logits[:, -1, :].argmax(dim=-1).tolist()
        correct += sum(1 for pr, gd in zip(preds, l_list) if pr == gd)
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

def run_ewc_only(seed=456, ewc_coef=25.0):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    for p in model.parameters(): p.requires_grad_(False)
    lora_modules = attach_lora(model)
    tasks_all, gen_texts = get_8tasks(seed=seed)
    task_names = list(tasks_all.keys())
    base_ppl = eval_ppl(model, tok, gen_texts)
    acc_matrix = np.zeros((8, 8))
    ewc_fisher, ewc_anchor = [], []
    t0 = time.time()
    for t_idx, t_name in enumerate(task_names):
        train_items = list(tasks_all[t_name]["train"])
        params = [p for m in lora_modules for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.0)
        model.train()
        for ep in range(3):
            random.shuffle(train_items)
            for i in range(0, len(train_items), 16):
                input_ids, attn_mask, labels = make_batch_tensors(tok, train_items[i:i+16])
                loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.float()
                if ewc_fisher:
                    loss = loss + ewc_coef * sum((f_mat * (p - anch) ** 2).sum() for p, f_mat, anch in zip(params, ewc_fisher, ewc_anchor))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        cur_f = [torch.zeros_like(p) for p in params]
        for prompt, label in tasks_all[t_name]["train"][:24]:
            input_ids, attn_mask, labels = make_batch_tensors(tok, [(prompt, label)])
            opt.zero_grad(); model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.float().backward()
            for idx, p in enumerate(params):
                if p.grad is not None: cur_f[idx] += (p.grad.detach() ** 2) / 24.0
        ewc_fisher = cur_f if not ewc_fisher else [o + n for o, n in zip(ewc_fisher, cur_f)]
        ewc_anchor = [p.detach().clone() for p in params]
        for j, eval_name in enumerate(task_names):
            acc_matrix[t_idx, j] = eval_task_acc(model, tok, tasks_all[eval_name]["test"])
    final_ppl = eval_ppl(model, tok, gen_texts)
    del model; torch.cuda.empty_cache()
    return {"label": "ewc_only", "seed": seed, "final_aa": float(acc_matrix[-1, :].mean()), "bwt": float(np.mean([acc_matrix[-1, j] - acc_matrix[j, j] for j in range(7)])), "plasticity": float(np.mean([acc_matrix[j, j] for j in range(8)])), "delta_ppl": final_ppl - base_ppl, "wall_s": time.time() - t0}

def run_ds_only(seed=456, lam0=1.0, lamT=0.25):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    for p in model.parameters(): p.requires_grad_(False)
    lora_modules = attach_lora(model)
    tasks_all, gen_texts = get_8tasks(seed=seed)
    task_names = list(tasks_all.keys())
    base_ppl = eval_ppl(model, tok, gen_texts)
    acc_matrix = np.zeros((8, 8))
    t0 = time.time()
    for t_idx, t_name in enumerate(task_names):
        for m in lora_modules: m.update_projection(mode="ds_lora", lam0=lam0, lamT=lamT)
        train_items = list(tasks_all[t_name]["train"])
        params = [p for m in lora_modules for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.0)
        model.train()
        for ep in range(3):
            random.shuffle(train_items)
            for i in range(0, len(train_items), 16):
                input_ids, attn_mask, labels = make_batch_tensors(tok, train_items[i:i+16])
                loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.float()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        for m in lora_modules: m.merge_and_reset()
        for j, eval_name in enumerate(task_names):
            acc_matrix[t_idx, j] = eval_task_acc(model, tok, tasks_all[eval_name]["test"])
    final_ppl = eval_ppl(model, tok, gen_texts)
    del model; torch.cuda.empty_cache()
    return {"label": "ds_lora_lam1", "seed": seed, "final_aa": float(acc_matrix[-1, :].mean()), "bwt": float(np.mean([acc_matrix[-1, j] - acc_matrix[j, j] for j in range(7)])), "plasticity": float(np.mean([acc_matrix[j, j] for j in range(8)])), "delta_ppl": final_ppl - base_ppl, "wall_s": time.time() - t0}

def run_merged_ds_ewc(seed=456, lam0=1.0, lamT=0.25, ewc_coef=250.0):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    for p in model.parameters(): p.requires_grad_(False)
    lora_modules = attach_lora(model)
    tasks_all, gen_texts = get_8tasks(seed=seed)
    task_names = list(tasks_all.keys())
    base_ppl = eval_ppl(model, tok, gen_texts)
    acc_matrix = np.zeros((8, 8))
    ewc_fisher_w = []
    t0 = time.time()
    for t_idx, t_name in enumerate(task_names):
        for m in lora_modules: m.update_projection(mode="ds_lora", lam0=lam0, lamT=lamT)
        train_items = list(tasks_all[t_name]["train"])
        params = [p for m in lora_modules for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.0)
        model.train()
        for ep in range(3):
            random.shuffle(train_items)
            for i in range(0, len(train_items), 16):
                input_ids, attn_mask, labels = make_batch_tensors(tok, train_items[i:i+16])
                loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.float()
                if ewc_fisher_w:
                    loss = loss + ewc_coef * sum((fw * (m.delta_w() ** 2)).sum() for m, fw in zip(lora_modules, ewc_fisher_w))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        for m in lora_modules: m.merge_and_reset()
        for j, eval_name in enumerate(task_names):
            acc_matrix[t_idx, j] = eval_task_acc(model, tok, tasks_all[eval_name]["test"])
        for m in lora_modules: m.base.weight.requires_grad_(True)
        cur_fw = [torch.zeros_like(m.base.weight, dtype=torch.float32) for m in lora_modules]
        for prompt, label in tasks_all[t_name]["train"][:24]:
            input_ids, attn_mask, labels = make_batch_tensors(tok, [(prompt, label)])
            for m in lora_modules:
                if m.base.weight.grad is not None: m.base.weight.grad.zero_()
            model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.float().backward()
            for idx, m in enumerate(lora_modules):
                if m.base.weight.grad is not None: cur_fw[idx] += (m.base.weight.grad.detach().float() ** 2) / 24.0
        for m in lora_modules: m.base.weight.requires_grad_(False)
        ewc_fisher_w = cur_fw if not ewc_fisher_w else [o + n for o, n in zip(ewc_fisher_w, cur_fw)]
    final_ppl = eval_ppl(model, tok, gen_texts)
    del model; torch.cuda.empty_cache()
    return {"label": "merged_ds_ewc_250", "seed": seed, "final_aa": float(acc_matrix[-1, :].mean()), "bwt": float(np.mean([acc_matrix[-1, j] - acc_matrix[j, j] for j in range(7)])), "plasticity": float(np.mean([acc_matrix[j, j] for j in range(8)])), "delta_ppl": final_ppl - base_ppl, "wall_s": time.time() - t0}

res = [run_ewc_only(456), run_ds_only(456), run_merged_ds_ewc(456)]
for r in res:
    print(f"[{r['label']} | seed=456] AA={r['final_aa']:.3f} BWT={r['bwt']:+.3f} Plast={r['plasticity']:.3f} dPPL={r['delta_ppl']:+.2f} ({r['wall_s']:.1f}s)", flush=True)
with open("qwen05b_h4_seed456.json", "w") as f:
    json.dump(res, f, indent=2)
print("H4 SEED 456 DONE!", flush=True)
