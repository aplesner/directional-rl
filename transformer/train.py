"""RL on multi-token addition with a small transformer, using the rolling trust rule."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rolling"))
from rolling import Layer, methods

RULE = methods["rolling"]
ARMS = {name: methods[name] for name in (
    "adam", "rolling", "length", "cap200", "length200", "cap400", "length400",
    "legacy", "short", "current", "stale")}
ARMS["window256"] = replace(RULE, window=256)
SAMPLES = 8          # Completions per prompt. The other seven give the baseline.
DIGITS, ANSWER = 3, 4
PROMPT = 2 * DIGITS + 2  # abc+def=
PLUS, EQUALS, VOCAB = 10, 11, 12


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3*d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4*d, bias=False), nn.Linear(4*d, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class GPT(nn.Module):
    def __init__(self, d, layers):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(PROMPT + ANSWER, d)
        self.blocks = nn.ModuleList(Block(d, d // 64) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 10, bias=False)
        for name, p in self.named_parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=.02 / ((2*layers)**.5 if "out" in name or "down" in name else 1))

    def forward(self, ids):
        x = self.tok(ids) + self.pos.weight[:ids.size(1)]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def digits(x, n):
    return torch.stack([x // 10**i % 10 for i in reversed(range(n))], 1)


def problems(n, rng, heldout=False):
    """Pairs with (1000a + b) % 17 == 0 are only ever used for evaluation."""
    device = rng.device
    code = torch.randint(10**6 // 17 if heldout else 10**6, (n,), generator=rng, device=device)
    if heldout:
        code = code * 17
    else:
        code = torch.where(code % 17 == 0, code + 1, code) % 10**6
        code = torch.where(code % 17 == 0, code + 1, code)
    a, b = code // 1000, code % 1000
    full = lambda v: torch.full((n, 1), v, device=device)
    prompt = torch.cat([digits(a, DIGITS), full(PLUS), digits(b, DIGITS), full(EQUALS)], 1)
    return prompt, digits(a + b, ANSWER)


def logprobs(model, prompt, answer):
    logits = model(torch.cat([prompt, answer[:, :-1]], 1))[:, PROMPT-1:]
    return logits.log_softmax(-1).gather(2, answer[..., None])[..., 0].sum(1)


@torch.no_grad()
def sample(model, prompt, rng):
    ids = prompt
    for _ in range(ANSWER):
        logits = model(ids)[:, -1]
        gumbel = -torch.empty_like(logits).exponential_(generator=rng).log()
        ids = torch.cat([ids, (logits + gumbel).argmax(1, keepdim=True)], 1)
    return ids[:, PROMPT:]


@torch.no_grad()
def reward(model, valid):
    """Exact expected reward: probability of sampling the whole correct answer."""
    return logprobs(model, *valid).exp().mean().item()


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def pretrain(args, seed, path):
    torch.manual_seed(seed)
    model = GPT(args.d, args.layers).to(args.device)
    rng, valid = generator(args.device, seed + 10**6), validation(args.device)
    opt = torch.optim.Adam(model.parameters(), 3e-4)
    for step in range(1, 20001):
        loss = -logprobs(model, *problems(1024, rng)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 10 == 0 and (r := reward(model, valid)) >= args.start:
            break
    else:
        raise RuntimeError("Pretraining did not reach the target reward")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), steps=step, reward=r), path)


def validation(device):
    return problems(4096, generator(device, 99), heldout=True)


def run(args, seed, arm, lr, prompts, saved):
    config = ARMS[arm]
    model = GPT(args.d, args.layers).to(args.device)
    model.load_state_dict(saved["model"])
    rng, valid = generator(args.device, seed + 2 * 10**6), validation(args.device)
    # The trust rule acts on the attention and MLP matrices. The rest use Adam.
    params = [(p, Layer(p.data, config if name.startswith("blocks") and p.ndim == 2 else None))
              for name, p in model.named_parameters()]
    history, stats, block, sampled = [reward(model, valid)], [], [], 0.
    torch.manual_seed(seed)
    start = time.perf_counter()
    for t in range(1, args.steps + 1):
        prompt, answer = problems(prompts, rng)
        prompt = prompt.repeat_interleave(SAMPLES, 0)
        answer = answer.repeat_interleave(SAMPLES, 0)
        chosen = sample(model, prompt, rng)
        r = (chosen == answer).all(1).float().view(prompts, SAMPLES)
        advantage = (r - r.mean(1, keepdim=True)) * SAMPLES / (SAMPLES - 1)
        gain = (logprobs(model, prompt, chosen) * advantage.flatten()).mean()
        grads = torch.autograd.grad(gain, [p for p, _ in params])
        with torch.no_grad():
            for (p, layer), g in zip(params, grads, strict=True):
                step, metrics = layer.update(t, g)
                p.add_(step, alpha=lr)
                if metrics is not None:
                    block.append(metrics)
        if t % 32 == 0:
            history.append(reward(model, valid))
            if block:
                stats.append(torch.stack(block).mean(0).tolist())
                block.clear()
    if args.device == "cuda":
        torch.cuda.synchronize()
    return dict(d=args.d, layers=args.layers, params=sum(p.numel() for p in model.parameters()),
                seed=seed, arm=arm, config=asdict(config) if config else None, lr=lr,
                batch=prompts * SAMPLES, steps=args.steps, pretrain_steps=saved["steps"],
                history=history, stats=stats, seconds=time.perf_counter() - start,
                device=torch.cuda.get_device_name() if args.device == "cuda" else args.device,
                torch=str(torch.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--start", type=float, default=.2)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--rates", type=float, nargs="+", required=True)
    parser.add_argument("--prompts", type=int, nargs="+", default=[8, 64])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", type=Path, default=Path("pretrained"))
    parser.add_argument("--pretrain-only", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Resume at completed-run boundaries.
    done = set()
    if args.output and args.output.exists():
        done = {(r["seed"], r["batch"], r["lr"], r["arm"])
                for r in map(json.loads, args.output.read_text().splitlines())
                if (r["d"], r["layers"], r["steps"]) == (args.d, args.layers, args.steps)}
    for seed in args.seeds:
        path = args.cache / f"{args.d}-{args.layers}-{args.start}-{seed}.pt"
        if args.pretrain_only:
            if not path.exists():
                pretrain(args, seed, path)
            continue
        jobs = [(p, lr, a) for p in args.prompts for lr in args.rates for a in args.arms]
        saved = torch.load(path, map_location=args.device)
        for prompts, lr, arm in jobs[args.part::args.parts]:
            if (seed, prompts * SAMPLES, lr, arm) in done:
                continue
            line = json.dumps(run(args, seed, arm, lr, prompts, saved), allow_nan=False)
            print(line, flush=True)
            if args.output:
                with args.output.open("a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    main()
