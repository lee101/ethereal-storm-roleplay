"""Zero-dependency C runtime demo. Run make first."""

import argparse
import ctypes as c
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parent
lib = c.CDLL(str(root / "libstorm.so"))
lib.esr_logits.argtypes = [
    c.c_void_p,
    c.c_size_t,
    c.POINTER(c.c_uint16),
    c.POINTER(c.c_float),
    c.c_int,
]
blob = (root / "storm.bin").read_bytes()
actions = [
    "rumor",
    "jest",
    "confidence",
    "refusal",
    "wick",
    "ears",
    "firm",
    "small",
    "fair",
    "generous",
    "offended",
    "confess",
    "evade",
    "wit",
    "accuse",
    "terms",
    "omen",
]


def rank(context, n):
    out = (c.c_float * n)()
    if lib.esr_logits(blob, len(blob), (c.c_uint16 * 12)(*context), out, n):
        raise ValueError("Check model file and token range")
    return sorted(range(n), key=out.__getitem__, reverse=True)


def decisions():
    for verb, i in enumerate(
        ["listen", "joke", "pry", "ask", "barter", "charm", "push"]
    ):
        state = [verb, 2, 3, 0, 11, 1, 0, 0, 1, 0, 1, 2]
        print(
            i,
            "=>",
            actions[rank([16 + 12 * j + x for j, x in enumerate(state)], 11)[0]],
        )


def interview():
    state = [7, 3, 0, 1, 6, 6, 1, 0, 1, 0, 1, 3]
    for vow in (1, 2):
        state[6] = vow
        scores = rank([16 + 12 * j + x for j, x in enumerate(state)], 17)
        print(
            "promise",
            "kept" if vow == 1 else "broken",
            "=>",
            actions[next(i for i in scores if i >= 11)],
        )


def predict(prompt):
    vocab = json.loads((root / "vocab.json").read_text())
    reverse = {v: k for k, v in vocab.items()}
    reverse[162] = "<end>"
    ids = [160] * 12
    for w in re.findall(r"[a-z]+|[^a-z\s]", prompt.lower()):
        ids.extend([vocab[w]] if w in vocab else [vocab.get(ch, 161) for ch in w])
    print(
        "Next tokens:", [reverse[t] for t in rank(ids[-12:], 1280) if t in reverse][:8]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="The captain took my")
    devices = lib.esr_devices()
    print("CUDA", bool(devices & 1), "ROCm", bool(devices & 2), "Inference: CPU")
    decisions()
    interview()
    predict(parser.parse_args().prompt)
