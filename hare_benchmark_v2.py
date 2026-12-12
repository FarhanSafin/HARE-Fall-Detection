import argparse
import copy
import csv
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset

CLASSES = ["Fall", "NGD", "NGU", "SIT", "WALK"]
FALL = 0
ALIAS = {"fall": 0, "ngd": 1, "gettingdown": 1, "normalgettingdown": 1, "ngu": 2, "gettingup": 2,
         "normalgettingup": 2, "sit": 3, "sitting": 3, "walk": 4, "walking": 4}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}

MODELS = {

    "videomae":    ("MCG-NJU/videomae-base-finetuned-kinetics",      16, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "timesformer": ("facebook/timesformer-base-finetuned-k400",       8, (0.45, 0.45, 0.45),    (0.225, 0.225, 0.225)),
    "vivit":       ("google/vivit-b-16x2-kinetics400",               32, (0.5, 0.5, 0.5),       (0.5, 0.5, 0.5)),
    "x3d_m":       ("x3d_m",                                         16, (0.45, 0.45, 0.45),    (0.225, 0.225, 0.225)),
}

def norm(s):
    return re.sub(r"[\s_\-]+", "", s.lower())

def list_clips(root):
    items = []
    for d in sorted(Path(root).iterdir()):
        if d.is_dir() and norm(d.name) in ALIAS:
            y = ALIAS[norm(d.name)]
            items += [(str(f), y) for f in sorted(d.rglob("*")) if f.suffix.lower() in VIDEO_EXT]
    if not items:
        raise SystemExit(f"No class folders with videos found in {root}")
    return items

def read_frames(path, idx_fn, size_hw=None):

    try:
        import decord
        kw = dict(num_threads=1)
        if size_hw:
            kw.update(height=size_hw[0], width=size_hw[1])
        vr = decord.VideoReader(path, **kw)
        idx = idx_fn(len(vr))
        return vr.get_batch(idx).asnumpy()
    except ImportError:
        import cv2
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        idx = idx_fn(n)
        frames, want, i = {}, set(idx), 0
        while len(frames) < len(want):
            ok, f = cap.read()
            if not ok:
                break
            if i in want:
                f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                frames[i] = cv2.resize(f, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_AREA) if size_hw else f
            i += 1
        cap.release()
        if not frames:
            raise RuntimeError(f"cannot read {path}")
        last = frames[max(frames)]
        return np.stack([frames.get(j, last) for j in idx])

def sample_idx(n, t, train):

    n = max(n, 1)
    if n < t:
        return (list(range(n)) + [n - 1] * t)[:t]
    edges = np.linspace(0, n, t + 1)
    if train:
        idx = [int(np.random.uniform(a, max(a, b - 1e-6))) for a, b in zip(edges[:-1], edges[1:])]
    else:
        idx = [int((a + b) / 2) for a, b in zip(edges[:-1], edges[1:])]
    return [min(max(i, 0), n - 1) for i in idx]

class Clips(Dataset):
    def __init__(self, items, frames, mean, std, train, size=224):
        self.items, self.t, self.train, self.size = items, frames, train, size
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):

        path, y = self.items[i][0], self.items[i][1]
        gray = len(self.items[i]) > 2 and self.items[i][2] == "gray"
        dec = int(self.size * 1.15)
        try:
            v = read_frames(path, lambda n: sample_idx(n, self.t, self.train), (dec, dec))
        except Exception as e:
            print("WARN", path, e, flush=True)
            v = np.zeros((self.t, dec, dec, 3), np.uint8)
        if self.train:
            top, left = random.randint(0, dec - self.size), random.randint(0, dec - self.size)
        else:
            top = left = (dec - self.size) // 2
        v = v[:, top:top + self.size, left:left + self.size]
        if gray:
            l = (0.299 * v[..., 0] + 0.587 * v[..., 1] + 0.114 * v[..., 2]).astype(np.uint8)
            v = np.repeat(l[..., None], 3, axis=-1)
        x = torch.from_numpy(np.ascontiguousarray(v)).permute(0, 3, 1, 2).float().div_(255.0)
        if self.train and random.random() < 0.5:
            x = x.flip(-1)
        x = (x - self.mean) / self.std
        return x, y, i

def fix_videomae_qkv_bias(model, ckpt):

    from huggingface_hub import hf_hub_download
    try:
        from safetensors.torch import load_file
        sd = load_file(hf_hub_download(ckpt, "model.safetensors"))
    except Exception:
        sd = torch.load(hf_hub_download(ckpt, "pytorch_model.bin"), map_location="cpu")
    params = dict(model.named_parameters())
    copied = 0
    for k, v in sd.items():
        if k.endswith("attention.attention.q_bias") or k.endswith("attention.attention.v_bias"):
            base = k.rsplit(".", 1)[0]
            tgt = base + (".query.bias" if k.endswith("q_bias") else ".value.bias")
            if tgt in params and params[tgt].shape == v.shape:
                with torch.no_grad():
                    params[tgt].copy_(v)
                    kb = params.get(base + ".key.bias")
                    if kb is not None:
                        kb.zero_()
                copied += 1
    if copied:
        print(f"[videomae] restored {copied} pretrained q/v attention biases (key bias = 0, as in the original model)")

class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        ckpt = MODELS[name][0]
        if name == "x3d_m":
            m = torch.hub.load("facebookresearch/pytorchvideo", "x3d_m", pretrained=True)
            m.blocks[-1].proj = nn.Linear(m.blocks[-1].proj.in_features, len(CLASSES))
            m.blocks[-1].activation = nn.Identity()
            self.m = m
        else:
            from transformers import (TimesformerForVideoClassification, VideoMAEForVideoClassification,
                                      VivitForVideoClassification)
            cls = {"videomae": VideoMAEForVideoClassification, "timesformer": TimesformerForVideoClassification,
                   "vivit": VivitForVideoClassification}[name]
            self.m = cls.from_pretrained(ckpt, num_labels=len(CLASSES), ignore_mismatched_sizes=True,
                                         id2label=dict(enumerate(CLASSES)),
                                         label2id={c: i for i, c in enumerate(CLASSES)})
            if name == "videomae":
                fix_videomae_qkv_bias(self.m, ckpt)

    def forward(self, x):
        if self.name == "x3d_m":
            return self.m(x.permute(0, 2, 1, 3, 4))
        return self.m(pixel_values=x).logits

def evaluate(model, loader, device, amp):
    model.eval()
    P, Y, I = [], [], []
    with torch.no_grad():
        for x, y, i in loader:
            with torch.autocast("cuda", enabled=amp):
                logits = model(x.to(device, non_blocking=True))
            P.append(torch.softmax(logits.float(), 1).cpu())
            Y.append(y)
            I.append(i)
    return torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(I).numpy()

def metrics(prob, y):
    pred = prob.argmax(1)
    out = dict(n=int(len(y)), accuracy=accuracy_score(y, pred), balanced_acc=balanced_accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, average="macro", labels=range(5), zero_division=0),
               weighted_f1=f1_score(y, pred, average="weighted", labels=range(5), zero_division=0))
    present = sorted(set(y.tolist()))
    try:
        out["macro_auc"] = roc_auc_score(y, prob[:, present] / prob[:, present].sum(1, keepdims=True),
                                         multi_class="ovr", labels=present) if len(present) > 2 else float("nan")
    except ValueError:
        out["macro_auc"] = float("nan")
    out["per_class_f1"] = dict(zip(CLASSES, f1_score(y, pred, average=None, labels=range(5), zero_division=0).tolist()))
    out["confusion_matrix"] = confusion_matrix(y, pred, labels=range(5)).tolist()

    yb, pb, sb = (y == FALL), (pred == FALL), prob[:, FALL]
    tp, fp = int((yb & pb).sum()), int((~yb & pb).sum())
    fn, tn = int((yb & ~pb).sum()), int((~yb & ~pb).sum())
    out["fall"] = dict(recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                       specificity=tn / max(tn + fp, 1), fpr=fp / max(tn + fp, 1),
                       f1=2 * tp / max(2 * tp + fp + fn, 1), tp=tp, fp=fp, fn=fn, tn=tn,
                       roc_auc=roc_auc_score(yb, sb) if 0 < yb.sum() < len(yb) else float("nan"),
                       pr_auc=average_precision_score(yb, sb) if yb.sum() else float("nan"))
    return out

def save_preds(path, items, idx, prob):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "true", "pred"] + [f"p_{c}" for c in CLASSES])
        for k, p in zip(idx, prob):
            w.writerow([items[k][0], CLASSES[items[k][1]], CLASSES[int(p.argmax())]] + [f"{v:.5f}" for v in p])

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def run_seed(args, seed, data, device, tag):

    set_seed(seed)
    _, frames, mean, std = MODELS[args.model]
    frames = args.frames or frames
    mk = lambda items, train: DataLoader(
        Clips(items, frames, mean, std, train), batch_size=args.bs if train else args.eval_bs, shuffle=train,
        num_workers=args.workers, pin_memory=True, drop_last=train,
        worker_init_fn=lambda w: np.random.seed(seed * 1000 + w), persistent_workers=args.workers > 0)
    train_loader = mk(data["train"], True)
    val_loader = mk(data["val"], False) if data.get("val") else None

    net = Net(args.model).to(device)
    model = nn.DataParallel(net) if (args.multi_gpu and torch.cuda.device_count() > 1) else net
    counts = np.bincount([y for _, y in data["train"]], minlength=5).astype(float)
    weights = torch.tensor(counts.sum() / (5 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    steps = max(1, args.epochs * len(train_loader) // args.accum)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    out = Path(args.out) / args.exp / args.model / tag / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    log, best, best_state, best_ep = [], -1.0, None, args.epochs
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n_ok, n = time.time(), 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for it, (x, y, _) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast("cuda", enabled=args.amp):
                logits = model(x)
                loss = crit(logits.float(), y) / args.accum
            scaler.scale(loss).backward()
            if it % args.accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            tot += loss.item() * args.accum * len(y); n_ok += (logits.argmax(1) == y).sum().item(); n += len(y)
            if it % 200 == 0:
                print(f"  ep{ep} it{it}/{len(train_loader)} loss={tot / n:.3f}", flush=True)
        row = dict(epoch=ep, train_loss=tot / n, train_acc=n_ok / n, val_acc="", val_macro_f1="", minutes=(time.time() - t0) / 60)
        if val_loader is not None:
            pv, yv, _ = evaluate(model, val_loader, device, args.amp)
            mv = metrics(pv, yv)
            row.update(val_acc=mv["accuracy"], val_macro_f1=mv["macro_f1"])
            if mv["macro_f1"] > best:
                best, best_ep = mv["macro_f1"], ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        log.append(row)
        print(f"[{args.exp}/{args.model}/{tag} s{seed}] ep{ep} loss={tot / n:.3f} train_acc={n_ok / n:.3f} "
              f"val_F1={row['val_macro_f1'] if row['val_macro_f1'] == '' else round(row['val_macro_f1'], 3)}", flush=True)

    with open(out / "train_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    if best_state is not None:
        net.load_state_dict(best_state)
    res = dict(exp=args.exp, model=args.model, fold=tag, seed=seed, frames=frames,
               selected_epoch=best_ep, selection="best val macro-F1" if val_loader is not None else "last epoch (no val)",
               n_train=len(data["train"]), tests={})
    evals = dict(data["tests"])
    if data.get("val"):
        evals = {"val": data["val"], **evals}
    for name, items in evals.items():
        if not items:
            continue
        p, y, i = evaluate(model, mk(items, False), device, args.amp)
        res["tests"][name] = metrics(p, y)
        save_preds(out / f"preds_{name}.csv", items, i, p)
        m = res["tests"][name]
        print(f"  {name:10s} n={m['n']:5d} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} "
              f"fall_recall={m['fall']['recall']:.3f} fall_FPR={m['fall']['fpr']:.3f}", flush=True)
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    if args.save_ckpt:
        torch.save(net.state_dict(), out / "model.pt")
    del model, net, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res

KEYS = [("accuracy", lambda m: m["accuracy"]), ("balanced_acc", lambda m: m["balanced_acc"]),
        ("macro_f1", lambda m: m["macro_f1"]), ("weighted_f1", lambda m: m["weighted_f1"]),
        ("macro_auc", lambda m: m["macro_auc"]), ("fall_recall", lambda m: m["fall"]["recall"]),
        ("fall_precision", lambda m: m["fall"]["precision"]), ("fall_fpr", lambda m: m["fall"]["fpr"]),
        ("fall_f1", lambda m: m["fall"]["f1"]), ("fall_pr_auc", lambda m: m["fall"]["pr_auc"])]

def summarize(args, results):

    rows = []
    names = [k for k in dict.fromkeys(n for r in results for n in r["tests"]) if k != "val"]
    seeds = sorted({r["seed"] for r in results})
    for name in names:
        for key, f in KEYS:
            per_seed = [np.nanmean([f(r["tests"][name]) for r in results if r["seed"] == s and name in r["tests"]] or [np.nan])
                        for s in seeds]
            v = np.array(per_seed, float)
            rows.append(dict(exp=args.exp, model=args.model, test=name, metric=key, mean=np.nanmean(v),
                             std=np.nanstd(v, ddof=1) if len(v) > 1 else 0.0, n_seeds=len(v),
                             n_folds=len({r["fold"] for r in results}), values=" ".join(f"{x:.4f}" for x in v)))
    p = Path(args.out) / args.exp / args.model / "summary.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n========== SUMMARY {args.exp} / {args.model} (mean ± std over seeds) ==========")
    for r in rows:
        if r["metric"] in ("accuracy", "macro_f1", "fall_recall", "fall_fpr"):
            print(f"{r['test']:11s} {r['metric']:12s} {100 * r['mean']:6.2f} ± {100 * r['std']:5.2f}")
    print("saved:", p)

def night_index(night_root, night_csv):

    on_disk = {(y, Path(p).name.lower()): p for p, y in list_clips(night_root)}
    folds, person, missing = {}, {}, 0
    with open(night_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            k = int(r["fold"])
            if k == 0:
                continue
            y = ALIAS[norm(r["class"])]
            p = on_disk.get((y, r["file"].lower()))
            if p is None:
                missing += 1
                continue
            folds.setdefault(k, []).append((p, y))
            person[p] = r.get("person") or r.get("participant")
    if missing:
        print(f"WARN: {missing} night clips in {night_csv} not found under {night_root}")
    return folds, person

def day_from_csv(day_root, day_csv):

    on_disk = {(y, Path(p).name.lower()): p for p, y in list_clips(day_root)}
    sets, missing = {"train": [], "val": [], "test": []}, 0
    with open(day_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] not in sets:
                continue
            y = ALIAS[norm(r["class"])]
            p = on_disk.get((y, r["file"].lower()))
            if p is None:
                missing += 1
                continue
            sets[r["split"]].append((p, y))
    print("day split from CSV: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items())
          + (f"  (WARN: {missing} listed clips not found under {day_root})" if missing else ""))
    return lambda s: sets[s]

def unseen(items, person, seen):

    return [it for it in items if it[0] in person and person[it[0]] not in seen]

def build_runs(args):

    if args.day_root:
        day = day_from_csv(args.day_root, args.day_csv)
    elif args.split_root:
        S = Path(args.split_root)
        day = lambda s: list_clips(S / s)
    else:
        day = None
    seen = set(args.seen_in_day_train)
    if args.exp == "day":
        tests = {"day_test": day("test"), "night": list_clips(args.night_root)}
        if args.night_csv and Path(args.night_csv).exists():
            _, person = night_index(args.night_root, args.night_csv)
            tests["night_unseen"] = unseen(tests["night"], person, seen)
        if args.gray_test:
            tests["day_test_gray"] = [(p, y, "gray") for p, y in tests["day_test"]]
        yield "all", dict(train=day("train"), val=day("val"), tests=tests)
        return
    folds, person = night_index(args.night_root, args.night_csv)
    allnight = [it for k in sorted(folds) for it in folds[k]]
    if args.exp == "night2day":
        yield "all", dict(train=allnight, val=None, tests={"day_test": day("test")})
        return
    for k in (args.folds or sorted(folds)):
        rest = [it for j in sorted(folds) if j != k for it in folds[j]]
        if args.exp == "night_cv":
            yield f"fold{k}", dict(train=rest, val=None, tests={"night_fold": folds[k]})
        elif args.exp == "mixed_cv":
            yield f"fold{k}", dict(train=day("train") + rest, val=day("val"),
                                   tests={"day_test": day("test"), "night_fold": folds[k],
                                          "night_fold_unseen": unseen(folds[k], person, seen)})

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--exp", default="day", choices=["day", "night_cv", "night2day", "mixed_cv"],
                    help="day: train day -> test day+night | night_cv: night->night, person folds | "
                         "night2day: train all night -> test day | mixed_cv: train day+night -> test both")
    ap.add_argument("--day_root", help="class-wise DAY folder; used with --day_csv")
    ap.add_argument("--day_csv", default="hare_day_split.csv", help="train/val/test list for the day clips")
    ap.add_argument("--split_root", help="alternative to --day_root: a DAY_SPLIT folder with train/ val/ test/")
    ap.add_argument("--night_root", required=True, help="night folder with class folders")
    ap.add_argument("--night_csv", default="hare_night_split.csv", help="person folds for night (needed except --exp day)")
    ap.add_argument("--folds", type=int, nargs="*", help="which night folds to run (default all)")
    ap.add_argument("--seen_in_day_train", nargs="*", default=["P08"],
                    help="night people who are also in the DAY training set (excluded from *_unseen tests)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation steps (effective batch = bs*accum)")
    ap.add_argument("--eval_bs", type=int, default=4)
    ap.add_argument("--frames", type=int, default=0, help="0 = model default (VideoMAE 16, TimeSformer 8, ViViT 32, X3D-M 16)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--multi_gpu", action="store_true", help="use both GPUs (DataParallel); off by default like the original")
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--gray_test", action="store_true",
                    help="--exp day: also test on Bright-Light test clips converted to greyscale (colour-loss control)")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N clips per set")
    args = ap.parse_args()
    if args.exp != "night_cv" and not (args.day_root or args.split_root):
        ap.error("give --day_root (class-wise day folder + hare_day_split.csv) or --split_root")
    args.amp = (not args.no_amp) and torch.cuda.is_available()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"exp={args.exp} model={args.model} seeds={args.seeds} epochs={args.epochs} device={device} "
          f"gpus={torch.cuda.device_count()} amp={args.amp}")

    lim = (lambda v: random.Random(0).sample(v, min(args.limit, len(v)))) if args.limit else (lambda v: v)
    results = []
    for tag, data in build_runs(args):
        data = dict(train=lim(data["train"]), val=lim(data["val"]) if data.get("val") else None,
                    tests={k: lim(v) for k, v in data["tests"].items()})
        show = {"train": data["train"], **({"val": data["val"]} if data["val"] else {}), **data["tests"]}
        print(f"\n--- {tag} ---")
        for k, v in show.items():
            print(f"{k:11s} {len(v):5d} clips  " + "  ".join(
                f"{c}={n}" for c, n in zip(CLASSES, np.bincount([it[1] for it in v], minlength=5))))
        for s in args.seeds:
            results.append(run_seed(args, s, data, device, tag))
    summarize(args, results)

if __name__ == "__main__":
    main()