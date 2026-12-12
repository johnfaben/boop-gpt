"""Train a GPT on Boop move sequences (CPU or GPU, resumable).

    # laptop: 9-hour wall-clock schedule
    .venv/Scripts/python scripts/gpt_train.py --run gpt_r6x256 --train data/random_3m_s1.npz --hours 9
    # GPU: schedule over a token budget, snapshots every 100M tokens
    python scripts/gpt_train.py --run gpt_r8x512 --layers 8 --d 512 --total-tokens 2e9 \
        --tokens 65536 --lr 6e-4 --snap-tokens 1e8 --eval-tokens 5e7

Batches are length-bucketed with a fixed token budget, so padding is small. The learning rate
warms up, then follows cosine decay over --total-tokens if given, else over --hours of
wall-clock time. On CUDA it trains in bf16 autocast. Every --eval-min minutes (or --eval-tokens
tokens) the model is scored on held-out games from each --eval set:
  legal  = how often the top prediction is a legal move (positions before the game ends)
  mass   = probability on legal moves
  occ / pool / end = share of top predictions that are illegal because the cell is occupied,
                     the piece kind's pool is empty, or the model predicts the game is over
  over   = at the final position, how often the top prediction is the correct end token
Writes runs/<run>/{log.csv, eval.csv, latest.pt, snapshots, args.json, final.pt}. Snapshots are
ckpt_XXhYY.pt (time-based) or ckpt_NNNNNM.pt (token-based, NNNNN million tokens).
"""
import argparse
import csv
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from boop import gpt  # noqa: E402


def batches(length, idx, tokens, rng):
    """Shuffle idx, sort in chunks by length, cut into batches of at most about `tokens` tokens."""
    idx = rng.permutation(idx)
    out = []
    for c in range(0, len(idx), 500_000):
        chunk = idx[c:c + 500_000]
        chunk = chunk[np.argsort(length[chunk], kind="stable")]
        L = length[chunk] + 1
        n, start = len(chunk), 0
        while start < n:
            b = max(1, tokens // int(L[start]))
            while b > 1 and b * int(L[min(start + b, n) - 1]) > tokens:
                b = max(1, tokens // int(L[min(start + b, n) - 1]))
            out.append(chunk[start:start + b])
            start += b
    rng.shuffle(out)
    return out


def to_tensors(seqs, length, b, device):
    T = int(length[b].max()) + 1
    x = torch.from_numpy(seqs[b, :T].astype(np.int64)).to(device, non_blocking=True)
    y = torch.from_numpy(seqs[b, 1:T + 1].astype(np.int64)).to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def evaluate(model, seqs, length, masks, device, amp, bs=64):
    model.eval()
    tot = dict(n=0, legal=0, mass=0.0, occ=0, pool=0, end=0, loss=0.0, n_over=0, over=0)
    for i in range(0, len(seqs), bs):
        b = np.arange(i, min(i + bs, len(seqs)))
        x, y = to_tensors(seqs, length, b, device)
        with amp:
            logits = model(x)
        logits, y = logits.float().cpu(), y.cpu()
        logp = F.log_softmax(logits, -1)
        T = x.shape[1]
        m = torch.from_numpy(masks[b, :T])
        L = torch.from_numpy(length[b])
        t = torch.arange(T)
        is_move = t[None, :] < L[:, None]
        is_over = t[None, :] == L[:, None]
        top = logits.argmax(-1)
        top_legal = m.gather(-1, top[..., None])[..., 0]
        tot["n"] += int(is_move.sum())
        tot["legal"] += int((top_legal & is_move).sum())
        tot["mass"] += float((logp.exp() * m).sum(-1)[is_move].sum())
        tot["loss"] += float(-logp.gather(-1, y[..., None])[..., 0][is_move].sum())
        bad = ~top_legal & is_move
        is_end_tok = top >= gpt.WIN
        board = torch.from_numpy(masks[b, :T, 2:38] | masks[b, :T, 38:74])  # cell empty (some kind legal)
        cell = (top - 2) % 36
        cell_empty = board.gather(-1, cell.clamp(0, 35)[..., None])[..., 0]
        tot["end"] += int((bad & is_end_tok).sum())
        tot["occ"] += int((bad & ~is_end_tok & (top >= 2) & ~cell_empty).sum())
        tot["pool"] += int((bad & ~is_end_tok & (top >= 2) & cell_empty).sum())
        tot["n_over"] += int(is_over.sum())
        tot["over"] += int(((top == y) & is_over).sum())
    model.train()
    n = tot["n"]
    return dict(loss=tot["loss"] / n, legal=tot["legal"] / n, mass=tot["mass"] / n,
                occ=tot["occ"] / n, pool=tot["pool"] / n, end=tot["end"] / n,
                over=tot["over"] / tot["n_over"])


def make_opt(model, a):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                              {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95),
                             **({"fused": True} if torch.cuda.is_available() else {}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--train", nargs="+", default=["data/random_3m_s1.npz"])
    ap.add_argument("--eval", nargs="+", default=["random=data/random_1m.npz", "az=data/az_t05_1m.npz"],
                    help="name=path; the last --eval-games games of each file are used")
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--hours", type=float, default=9.0)
    ap.add_argument("--total-tokens", type=float, default=0, help="schedule over tokens instead of hours")
    ap.add_argument("--tokens", type=int, default=4096, help="tokens per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=500, help="steps")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-min", type=float, default=15)
    ap.add_argument("--eval-tokens", type=float, default=0, help="evaluate every N tokens (overrides --eval-min)")
    ap.add_argument("--snap-min", type=float, default=60)
    ap.add_argument("--snap-tokens", type=float, default=0, help="snapshot every N tokens (overrides --snap-min)")
    ap.add_argument("--save-min", type=float, default=10)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None,
                    help="start from this checkpoint's weights (fresh optimizer and schedule); ignored on resume")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    run = Path("runs") / a.run
    run.mkdir(parents=True, exist_ok=True)

    parts = [gpt.load_games(p) for p in a.train]
    width = max(s.shape[1] for s, _ in parts)
    seqs = np.zeros((sum(len(s) for s, _ in parts), width), dtype=np.uint8)
    k = 0
    for s, _ in parts:
        seqs[k:k + len(s), :s.shape[1]] = s
        k += len(s)
    length = np.concatenate([L for _, L in parts])
    del parts
    print(f"train: {len(seqs):,} games, {int((length + 1).sum()):,} tokens; device {device}", flush=True)
    evals = []
    for spec in a.eval:
        name, path = spec.split("=", 1)
        s, L = gpt.load_games(path)
        s, L = np.ascontiguousarray(s[-a.eval_games:]), np.ascontiguousarray(L[-a.eval_games:])
        evals.append((name, s, L, gpt.legal_masks(s, L)))

    model = gpt.GPT(a.layers, a.d, a.heads).to(device)
    opt = make_opt(model, a)
    step, elapsed, tokens_seen = 0, 0.0, 0
    if (run / "latest.pt").exists():
        model, ck = gpt.load(run / "latest.pt", with_extra=True)
        model.to(device).train()
        opt = make_opt(model, a)
        opt.load_state_dict(ck["opt"])
        step, elapsed, tokens_seen = ck["step"], ck["elapsed"], ck["tokens_seen"]
        print(f"resumed at step {step}, {elapsed / 3600:.2f} h, {tokens_seen / 1e6:.0f}M tokens", flush=True)
    else:
        (run / "args.json").write_text(json.dumps(vars(a), indent=1))
        if a.init:
            model.load_state_dict(gpt.load(a.init).state_dict())
            opt = make_opt(model, a)
            print(f"initialised from {a.init}", flush=True)
    model.train()
    print(f"model: {a.layers}L x {a.d}d, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params",
          flush=True)

    total = a.hours * 3600
    def progress():
        return tokens_seen / a.total_tokens if a.total_tokens else elapsed / total

    def lr_at():
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        f = min(progress(), 1.0)
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * f))

    new_log = not (run / "log.csv").exists()
    log = open(run / "log.csv", "a", newline="")
    logw = csv.writer(log)
    if new_log:
        logw.writerow(["step", "hours", "tokens", "lr", "loss", "tok_per_s"])
    new_ev = not (run / "eval.csv").exists()
    evf = open(run / "eval.csv", "a", newline="")
    evw = csv.writer(evf)
    if new_ev:
        evw.writerow(["step", "hours", "tokens", "set", "loss", "legal", "mass", "occ", "pool", "end", "over"])

    def run_eval():
        for name, s, L, m in evals:
            r = evaluate(model, s, L, m, device, amp)
            evw.writerow([step, f"{elapsed / 3600:.3f}", tokens_seen, name] + [f"{r[k]:.5f}" for k in
                         ("loss", "legal", "mass", "occ", "pool", "end", "over")])
            print(f"  eval {name:7s} loss {r['loss']:.4f}  legal {r['legal']:.4f}  mass {r['mass']:.4f}  "
                  f"occ {r['occ']:.4f}  pool {r['pool']:.4f}  end {r['end']:.4f}  over {r['over']:.3f}",
                  flush=True)
        evf.flush()

    def save_latest():
        gpt.save(model, run / "latest.pt", opt=opt.state_dict(), step=step, elapsed=elapsed,
                 tokens_seen=tokens_seen, args=vars(a))

    def due(kind):
        """Whether an eval / snapshot is due, by tokens if configured, else by minutes."""
        every_tok = a.eval_tokens if kind == "eval" else a.snap_tokens
        every_min = a.eval_min if kind == "eval" else a.snap_min
        if every_tok:
            return tokens_seen >= marks[kind] + every_tok or marks[kind] < 0
        return elapsed >= marks[kind] + every_min * 60 or marks[kind] < 0

    def mark(kind):
        every_tok = a.eval_tokens if kind == "eval" else a.snap_tokens
        marks[kind] = (tokens_seen // every_tok) * every_tok if every_tok else elapsed

    rng = np.random.default_rng(a.seed + step)
    idx = np.arange(len(seqs))
    queue = []
    marks = {"eval": -1.0, "snap": -1.0}
    if step:
        mark("eval")
        mark("snap")
    last_save = elapsed
    t_prev = time.perf_counter()
    win_loss, win_n, win_tok, win_t = 0.0, 0, 0, 0.0
    while progress() < 1.0:
        if due("eval"):
            run_eval()
            mark("eval")
            t_prev = time.perf_counter()  # don't count eval time as training time
        if due("snap"):
            if a.snap_tokens:
                name = f"ckpt_{int(round(tokens_seen / 1e6)):05d}M.pt"
            else:
                h = elapsed / 3600
                name = f"ckpt_{int(h):02d}h{int(h * 60) % 60:02d}.pt"
            gpt.save(model, run / name, step=step, tokens_seen=tokens_seen)
            mark("snap")
        if elapsed - last_save >= a.save_min * 60:
            save_latest()
            last_save = elapsed
            t_prev = time.perf_counter()

        if not queue:
            queue = batches(length, idx, a.tokens, rng)
        b = queue.pop()
        x, y = to_tensors(seqs, length, b, device)
        lr = lr_at()
        for g in opt.param_groups:
            g["lr"] = lr
        with amp:
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, gpt.VOCAB), y.reshape(-1), ignore_index=gpt.PAD)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        n_tok = int((length[b] + 1).sum())
        win_loss = win_loss + loss.detach() * n_tok
        step += 1
        tokens_seen += n_tok
        win_n += n_tok
        win_tok += x.numel()
        if step % a.log_every == 0 or progress() >= 1.0:
            win_loss_v = float(win_loss) / win_n  # sync once per log interval
            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            elapsed += dt
            win_t += dt
            logw.writerow([step, f"{elapsed / 3600:.3f}", tokens_seen, f"{lr:.2e}", f"{win_loss_v:.4f}",
                           f"{win_tok / win_t:.0f}"])
            log.flush()
            print(f"step {step:6d}  {elapsed / 3600:5.2f} h  {tokens_seen / 1e6:7.1f}M tok  lr {lr:.2e}  "
                  f"loss {win_loss_v:.4f}  {win_tok / win_t:.0f} tok/s", flush=True)
            win_loss, win_n, win_tok, win_t = 0.0, 0, 0, 0.0
        elif device == "cpu":
            now = time.perf_counter()
            elapsed += now - t_prev
            win_t += now - t_prev
            t_prev = now

    run_eval()
    save_latest()
    gpt.save(model, run / "final.pt", step=step, tokens_seen=tokens_seen)
    print("done", flush=True)


if __name__ == "__main__":
    main()
