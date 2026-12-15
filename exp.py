# exp.py — autonomous experiment runner.
#
# Every training run appends one JSON record to experiments/results.jsonl so runs
# accumulate and stay comparable. Nothing here prompts for input.
#
#   python exp.py run   --dataset ranked_200k.json.gz --backend torch --embed 128 --hidden 512,256
#   python exp.py sweep --dataset ranked_200k.json.gz --evo default,ignore,both --hidden "512,128|1024,256"
#   python exp.py list  --sort top1
#   python exp.py show  <run_id>
#   python exp.py eval  --model models/best.pt --dataset ranked_200k.json.gz
#   python exp.py collect --target 200000 --out ranked_200k.json.gz   # -> collect.py
#   python exp.py datasets | models

import argparse
import itertools
import json
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from config import DATASET_DIR, MODEL_DIR, RESULTS_LOG
from vocab import vocab_hash

Path("experiments").mkdir(exist_ok=True)


# --------------------------------------------------------------------------- #
# results log
# --------------------------------------------------------------------------- #

def log_result(rec):
    with open(RESULTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_results():
    p = Path(RESULTS_LOG)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #

def _parse_layers(s):
    s = str(s).replace("|", ";").split(";")[0]
    return tuple(int(x) for x in s.replace(" ", "").split(",") if x)


def do_run(decks, p, quiet=False):
    from data import deck_split, dedupe, clean
    from eval import full_report
    import models

    decks = clean(decks)
    if p.get("dedupe"):
        decks = dedupe(decks)
    if p.get("sample") and p["sample"] < len(decks):
        import random
        decks = random.Random(p["seed"]).sample(decks, p["sample"])

    train, test = deck_split(decks, p["test_frac"], p["seed"])

    t0 = time.time()
    if p["backend"] == "torch":
        model = models.train_torch(
            train, embed_dim=p["embed"], hidden=p["hidden"], dropout=p["dropout"],
            evo_mode=p["evo_mode"], lr=p["lr"], batch=p["batch"],
            max_epochs=p["max_iter"], patience=p["patience"], seed=p["seed"],
            dataset=p["dataset"], log=(lambda *_: None) if quiet else print,
        )
    elif p["backend"] == "transformer":
        model = models.train_transformer(
            train, d_model=p["embed"], nhead=p["heads"], num_layers=p["layers"],
            dropout=p["dropout"], evo_mode=p["evo_mode"], lr=p["lr"], batch=p["batch"],
            max_epochs=p["max_iter"], patience=p["patience"], seed=p["seed"],
            dataset=p["dataset"], log=(lambda *_: None) if quiet else print,
        )
    else:
        model = models.train_sklearn(
            train, hidden=p["hidden"], evo_mode=p["evo_mode"], alpha=p["alpha"],
            lr=p["lr"], batch=p["batch"], max_iter=p["max_iter"],
            patience=p["patience"], seed=p["seed"], dataset=p["dataset"],
        )
    train_time = time.time() - t0

    metrics = full_report(model, test, p["evo_mode"], robustness=p["robustness"])

    model_file = None
    if p.get("save"):
        model_file = str(Path(MODEL_DIR) / p["save"])
        Path(MODEL_DIR).mkdir(exist_ok=True)
        model.save(model_file)

    rec = {
        "id": uuid.uuid4().hex[:8],
        "ts": datetime.now().isoformat(timespec="seconds"),
        "backend": p["backend"],
        "dataset": p["dataset"],
        "vocab_hash": vocab_hash,
        "n_decks": len(decks),
        "n_train": len(train),
        "n_test": len(test),
        "params": {k: p[k] for k in ("hidden", "evo_mode", "lr", "batch", "alpha",
                                     "embed", "heads", "layers", "dropout", "max_iter",
                                     "patience", "seed", "sample", "dedupe")},
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in metrics.items()},
        "train_time_s": round(train_time, 1),
        "stop_reason": model.meta.get("stop_reason"),
        "model_file": model_file,
        "tag": p.get("tag"),
    }
    log_result(rec)
    if not quiet:
        m = rec["metrics"]
        print(f"  [{rec['id']}] top1={m['top1']:.3f} top3={m['top3']:.3f} "
              f"top5={m['top5']:.3f} ece={m.get('ece', 0):.3f}  "
              f"({train_time:.0f}s, {rec['stop_reason']})")
    return rec


# --------------------------------------------------------------------------- #
# param assembly
# --------------------------------------------------------------------------- #

def base_params(a):
    return {
        "backend": a.backend, "dataset": a.dataset,
        "evo_mode": a.evo if isinstance(a.evo, str) and "," not in a.evo else "default",
        "hidden": _parse_layers(a.hidden),
        "lr": float(str(a.lr).split(",")[0]),
        "alpha": float(str(a.alpha).split(",")[0]),
        "batch": int(str(a.batch).split(",")[0]),
        "embed": int(str(a.embed).split(",")[0]),
        "heads": int(str(a.heads).split(",")[0]),
        "layers": int(str(a.layers).split(",")[0]),
        "dropout": float(str(a.dropout).split(",")[0]),
        "max_iter": a.max_iter, "patience": a.patience,
        "test_frac": a.test_frac, "seed": int(str(a.seed).split(",")[0]),
        "sample": a.sample, "dedupe": a.dedupe, "robustness": a.robustness,
        "save": a.save, "tag": a.tag,
    }


def _load(dataset):
    from data import load_dataset
    decks = load_dataset(dataset)
    print(f"Loaded {len(decks):,} decks from {dataset}")
    return decks


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #

def cmd_run(a):
    do_run(_load(a.dataset), base_params(a))


def cmd_sweep(a):
    decks = _load(a.dataset)
    axes = {
        "hidden": [_parse_layers(x) for x in str(a.hidden).replace("|", ";").split(";")],
        "evo_mode": a.evo.split(","),
        "lr": [float(x) for x in str(a.lr).split(",")],
        "alpha": [float(x) for x in str(a.alpha).split(",")],
        "batch": [int(x) for x in str(a.batch).split(",")],
        "embed": [int(x) for x in str(a.embed).split(",")],
        "heads": [int(x) for x in str(a.heads).split(",")],
        "layers": [int(x) for x in str(a.layers).split(",")],
        "dropout": [float(x) for x in str(a.dropout).split(",")],
        "seed": [int(x) for x in str(a.seed).split(",")],
    }
    keys = list(axes)
    combos = list(itertools.product(*(axes[k] for k in keys)))
    print(f"Sweep: {len(combos)} run(s)\n")
    recs = []
    for i, combo in enumerate(combos, 1):
        p = base_params(a)
        p.update(dict(zip(keys, combo)))
        p["save"] = None
        label = ", ".join(f"{k}={p[k]}" for k in keys if len(axes[k]) > 1) or "default"
        print(f"[{i}/{len(combos)}] {label}")
        try:
            recs.append(do_run(decks, p, quiet=False))
        except Exception as e:
            print(f"  FAILED: {e}")
    if recs:
        print("\nRanked by top1:")
        _table(sorted(recs, key=lambda r: -r["metrics"]["top1"]))


def cmd_list(a):
    rows = read_results()
    for f in ("dataset", "backend", "tag"):
        v = getattr(a, f)
        if v:
            rows = [r for r in rows if r.get(f) == v]
    if a.stale_ok is False:
        rows = [r for r in rows if r.get("vocab_hash") == vocab_hash]
    if not rows:
        print("No matching results.")
        return
    rows.sort(key=lambda r: -r["metrics"].get(a.sort, 0))
    _table(rows[: a.limit])


def cmd_show(a):
    for r in read_results():
        if r["id"] == a.id:
            print(json.dumps(r, indent=2))
            return
    print(f"No run with id {a.id}")


def cmd_eval(a):
    from data import load_dataset, deck_split, clean
    from eval import full_report
    from models import load_model
    model = load_model(a.model)
    evo = a.evo if a.evo != "auto" else model.meta.get("evo_mode", "default")
    decks = clean(load_dataset(a.dataset))
    _, test = deck_split(decks, a.test_frac, a.seed)
    rep = full_report(model, test, evo, robustness=True)
    print(f"{a.model}  on {a.dataset}  ({len(test):,} held-out decks, evo={evo})")
    if model.meta.get("vocab_hash") != vocab_hash:
        print(f"  WARNING: model vocab {model.meta.get('vocab_hash')} != current {vocab_hash}")
    for k, v in rep.items():
        print(f"  {k:12} {v:.4f}" if isinstance(v, float) else f"  {k:12} {v}")


def cmd_collect(a):
    import subprocess
    cmd = [sys.executable, "collect.py", "--out", a.out, "--target", str(a.target)]
    if a.seed:
        cmd += ["--seed", a.seed]
    if a.arena:
        cmd += ["--arena", a.arena]
    if a.extend:
        cmd += ["--extend"]
    if a.dedupe:
        cmd += ["--dedupe"]
    subprocess.run(cmd, check=True)


def cmd_datasets(a):
    for p in sorted(Path(DATASET_DIR).glob("*.json.gz")):
        print(f"  {p.name:40} {p.stat().st_size / 1e6:8.1f} MB")


def cmd_models(a):
    for p in sorted(Path(MODEL_DIR).glob("*")):
        if p.suffix in (".pkl", ".pt"):
            meta = p.with_suffix(".meta.json")
            info = ""
            if meta.exists():
                m = json.loads(meta.read_text())
                info = f"  {m.get('kind')}  hidden={m.get('hidden')}  evo={m.get('evo_mode')}"
            print(f"  {p.name}{info}")


# --------------------------------------------------------------------------- #

def _table(records):
    hdr = ["id", "backend", "dataset", "hidden", "evo", "top1", "top3", "top5", "ece", "when"]
    w = [9, 8, 24, 14, 8, 7, 7, 7, 6, 16]
    fmt = "  ".join(f"{{:<{x}}}" for x in w)
    print(fmt.format(*hdr))
    print("-" * (sum(w) + 2 * len(w)))
    for r in records:
        pr, m = r.get("params", {}), r["metrics"]
        if r.get("backend") == "transformer":
            arch = f"d{pr.get('embed')} h{pr.get('heads')} L{pr.get('layers')}"
        else:
            arch = str(pr.get("hidden", ""))
        print(fmt.format(
            r["id"], r["backend"], r["dataset"][:24],
            arch[:14], str(pr.get("evo_mode", ""))[:8],
            f"{m.get('top1', 0):.3f}", f"{m.get('top3', 0):.3f}",
            f"{m.get('top5', 0):.3f}", f"{m.get('ece', 0):.3f}", r.get("ts", "")[:16],
        ))


def _add_common(sp):
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--backend", choices=["sklearn", "torch", "transformer"], default="torch")
    sp.add_argument("--hidden", default="512,256")
    sp.add_argument("--evo", default="default", help="default|ignore|both (sweep: comma list)")
    sp.add_argument("--lr", default="0.001")
    sp.add_argument("--alpha", default="0.0001")
    sp.add_argument("--batch", default="1024")
    sp.add_argument("--embed", default="64", help="MLP embed dim / transformer d_model")
    sp.add_argument("--heads", default="4", help="transformer attention heads")
    sp.add_argument("--layers", default="3", help="transformer encoder layers")
    sp.add_argument("--dropout", default="0.2")
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=60)
    sp.add_argument("--patience", type=int, default=6)
    sp.add_argument("--test-frac", dest="test_frac", type=float, default=0.2)
    sp.add_argument("--seed", default="42")
    sp.add_argument("--sample", type=int, default=None)
    sp.add_argument("--dedupe", action="store_true")
    sp.add_argument("--robustness", action="store_true")
    sp.add_argument("--save", default=None, help="persist model under models/<name>")
    sp.add_argument("--tag", default=None)


def main():
    ap = argparse.ArgumentParser(description="Autonomous experiment runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    from retrieval import cmd_predict
    sp = sub.add_parser("predict", help="Retrieve matches or score a partial deck")
    sp.add_argument("--seen", nargs="+", required=True)
    sp.add_argument("--tower", required=True)
    sp.add_argument("--dataset", help="Optional deck file for exact retrieval")
    sp.add_argument("--model", default="historical", help="Fallback checkpoint or historical")
    sp.add_argument("--top", type=int, default=8)
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("run"); _add_common(sp); sp.set_defaults(func=cmd_run)
    sp = sub.add_parser("sweep"); _add_common(sp); sp.set_defaults(func=cmd_sweep)

    sp = sub.add_parser("list")
    sp.add_argument("--dataset"); sp.add_argument("--backend"); sp.add_argument("--tag")
    sp.add_argument("--sort", default="top1", choices=["top1", "top3", "top5", "ece"])
    sp.add_argument("--limit", type=int, default=30)
    sp.add_argument("--stale-ok", dest="stale_ok", action="store_true",
                    help="include runs from a different vocab_hash")
    sp.set_defaults(func=cmd_list, stale_ok=False)

    sp = sub.add_parser("show"); sp.add_argument("id"); sp.set_defaults(func=cmd_show)

    sp = sub.add_parser("eval")
    sp.add_argument("--model", required=True)
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--evo", default="auto")
    sp.add_argument("--test-frac", dest="test_frac", type=float, default=0.2)
    sp.add_argument("--seed", type=int, default=42)
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("collect")
    sp.add_argument("--out", required=True)
    sp.add_argument("--target", type=int, default=50000)
    sp.add_argument("--seed", default=None)
    sp.add_argument("--arena", default=None)
    sp.add_argument("--extend", action="store_true")
    sp.add_argument("--dedupe", action="store_true")
    sp.set_defaults(func=cmd_collect)

    sub.add_parser("datasets").set_defaults(func=cmd_datasets)
    sub.add_parser("models").set_defaults(func=cmd_models)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
