"""Train the fixed-window dialogue LM. Run in this directory."""

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn


def reaction(x):
    """Six dramatic beats. Repeating a tactic and breaking a promise have costs."""
    move, trust, voice, stage, last, prev, vow, exposed, proof, haunt, heard, die = x
    if vow == 2 and last != 3:
        return 14
    if haunt >= 2 and die <= 2 and last != 5:
        return 16
    if move == 8 and last != 2 and voice != 3:
        return 13
    if move == 9 and trust < 2 and last != 3:
        return 14
    if move == 10 and proof and last != 4:
        return 15
    if exposed and voice == 3 and last != 1:
        return 12
    if last == 0 and prev == 0:
        return 12
    if trust + heard + (vow == 1) + (move == 7) + proof >= 4:
        return 11
    if stage >= 2 and last != 4:
        return 15
    if voice == 1 and last != 2:
        return 13
    return 12


def teacher(x):
    if x[0] >= 7:
        return reaction(x)
    intent, bond, temper, turn, last, _act, wick, ears, _crystals, trade, heard, die = x
    if intent < 3:
        if intent == 2 and bond < 2:
            return 3
        if intent == 1 and last != 1:
            return 1
        if wick and last != 4 and die < 3:
            return 4
        if ears and last != 5 and die >= 3:
            return 5
        if bond >= 3 and last != 2 and heard:
            return 2
        if temper == 1 and last != 1:
            return 1
        return 0
    leverage = (
        bond
        + (temper == 1)
        + (trade == 2 and intent == 5)
        + (intent == 4) * 2
        + (intent == 5)
        - turn
    )
    if intent == 6:
        leverage -= 1
    if intent == 5 and temper == 3:
        return 10
    if leverage < 0:
        return 10
    if leverage < 2:
        return 6
    if leverage < 4:
        return 7
    if leverage < 6:
        return 8
    return 9


sizes = [7, 5, 4, 4, 12, 6, 3, 3, 4, 3, 2, 6]


def states(n, rng, seen):
    xs, ys = [], []
    while len(xs) < n:
        if len(xs) % 2:
            x = (rng.randrange(7, 11),) + tuple(
                rng.randrange(k) for k in (5, 4, 4, 7, 7, 3, 2, 2, 4, 2, 6)
            )
        else:
            x = tuple(rng.randrange(s) for s in sizes)
        if x in seen:
            continue
        seen.add(x)
        xs.append([16 + 12 * i + v for i, v in enumerate(x)])
        ys.append(teacher(x))
    return torch.tensor(xs), torch.tensor(ys)


def corpus(path):
    if path.is_file():
        return sorted({t.strip() for t in path.read_text().splitlines() if t.strip()})
    lines = []
    for f in sorted(path.glob("*.go")):
        if f.name in (
            "confidants.go",
            "acts_quests.go",
            "towns.go",
            "parley.go",
            "ninth.go",
        ) or f.name.endswith("_tales.go"):
            lines.extend(re.findall(r'"([^"\n]{24,}[.!?])"', f.read_text()))
    return sorted(set(lines))


def tokens(s):
    return re.findall(r"[a-z]+|[^a-z\s]", s.lower())


def examples(lines, vocab):
    data = []
    for line in lines:
        seq = [160] * 12
        for w in tokens(line):
            seq.extend([vocab[w]] if w in vocab else [vocab.get(c, 161) for c in w])
        seq.append(162)
        data.extend(seq[i : i + 13] for i in range(len(seq) - 12))
    data = torch.tensor(data)
    return data[:, :12], data[:, 12]


def export(net):
    with open("storm.bin", "wb") as f:
        f.write(b"ESR2")
        f.write(net[2].out_features.to_bytes(4, "little"))
        for layer in (net[0], net[2], net[4], net[6]):
            w = layer.weight.detach().float().cpu()
            scale = w.abs().amax(1).clamp(min=1e-9) / 127
            q = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
            f.write(scale.numpy().tobytes())
            f.write(q.numpy().tobytes())
            if hasattr(layer, "bias"):
                f.write(layer.bias.detach().float().cpu().numpy().tobytes())
            layer.weight.copy_(q * scale[:, None])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, default=Path("../internal/story"))
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument(
        "--width", type=int, choices=[384, 512, 768, 1024, 2048, 3072], default=1024
    )
    args = p.parse_args()
    h = args.width
    rng = random.Random(101)
    torch.manual_seed(101)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    lines = corpus(args.corpus)
    if len(lines) < 32:
        p.error(
            "Provide at least 32 dialogue lines via --corpus path.txt or a game story directory"
        )
    rng.shuffle(lines)
    cut = int(0.92 * len(lines))
    counts = Counter(t for line in lines[:cut] for t in tokens(line))
    words = list(
        dict.fromkeys(
            list("abcdefghijklmnopqrstuvwxyz") + [k for k, v in counts.most_common()]
        )
    )[:1117]
    vocab = {w: i + 163 for i, w in enumerate(words)}
    Path("vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    seen = set()
    sx, sy = states(100000, rng, seen)
    vx, vy = states(4096, rng, seen)
    testx, testy = states(8192, rng, seen)
    tx, ty = examples(lines[:cut], vocab)
    ux, uy = examples(lines[cut:], vocab)
    net = nn.Sequential(
        nn.Embedding(1280, 128),
        nn.Flatten(),
        nn.Linear(1536, h),
        nn.ReLU(),
        nn.Linear(h, h),
        nn.ReLU(),
        nn.Linear(h, 1280),
    ).to(device)
    print(
        device, sum(p.numel() for p in net.parameters()), len(lines), len(tx), len(ux)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0015, total_steps=args.steps, pct_start=0.08
    )
    loss = nn.CrossEntropyLoss()

    @torch.no_grad()
    def evaluate():
        scores = net(vx.to(device)).cpu()[:, :17]
        correct = scores.argmax(1) == vy
        valid = sum(
            loss(net(x.to(device)), y.to(device)).item() * len(x)
            for x, y in zip(ux.split(512), uy.split(512))
        ) / len(uy)
        return [
            round(correct.float().mean().item(), 5),
            round(correct[vy < 6].float().mean().item(), 5),
            round(correct[(vy >= 6) & (vy < 11)].float().mean().item(), 5),
            round(correct[vy >= 11].float().mean().item(), 5),
            round(valid, 4),
        ]

    best = -1
    start = time.time()
    for step in range(1, args.steps + 1):
        a, b = torch.randint(len(sx), (256,)), torch.randint(len(tx), (256,))
        x = torch.cat((sx[a], tx[b])).to(device)
        y = torch.cat((sy[a], ty[b])).to(device)
        opt.zero_grad(set_to_none=True)
        z = net[1](net[0](x))
        for j in (2, 4):
            z = net[j + 1](net[j](z))
            z = torch.cat([z[:256], nn.functional.dropout(z[256:], 0.35)])
        l = loss(net[6](z), y)
        l.backward()
        opt.step()
        schedule.step()
        if step % 100 == 0 or step == args.steps:
            m = evaluate()
            print(step, round(time.time() - start, 2), round(l.item(), 4), m)
            score = m[0] + m[3] - 0.025 * m[4]
            if score > best:
                best = score
                beststep = step
                snapshot = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(snapshot)
    net.eval()
    with torch.no_grad():
        export(net)
    print("selected", beststep, "int8", evaluate())
    with torch.no_grad():
        vx, vy = testx, testy
        pred = net(vx.to(device)).cpu()[:, :17].argmax(1)
        print("independent test", evaluate())
        Path("validation.bin").write_bytes(
            torch.cat((vx, vy[:, None], pred[:, None]), 1).byte().numpy().tobytes()
        )
