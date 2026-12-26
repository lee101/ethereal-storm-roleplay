---
license: mit
language:
- en
tags:
- games
- roleplay
- int8
- c
- golang
- decision-making
---

# Ethereal Storm Roleplay · 10M

A small offline model that chooses the next move in an RPG conversation. A player offers a merchant a secret. Will the merchant hold firm, make a concession, or take offence? The network scores the responses. The game checks what is legal, picks a line in the keeper's voice and keeps the ledger.

[Source and releases](https://github.com/lee101/ethereal-storm-roleplay) · [Model files](https://huggingface.co/lee101/ethereal-storm-roleplay)

## Run it

The Go binding embeds the weights. Inference requires no server, Python environment or GPU. Go 1.24+ and a C11 compiler are sufficient. The portable build uses Go alone.

```sh
git clone https://github.com/lee101/ethereal-storm-roleplay
cd ethereal-storm-roleplay
go test -v -bench . .
CGO_ENABLED=0 go test -short .
make
python3 demo.py "A knight rode into the"
```

The Python demo uses only ctypes and the standard library. It probes devices, scores seven player moves and shows the top next tokens for the supplied text. On macOS and Linux the Makefile builds a shared object named libstorm.so. The Go package compiles storm.c directly.

```go
import rp "github.com/lee101/ethereal-storm-roleplay"

// A wary keeper, with one previous offer and a secret already shared.
move := rp.Decide(rp.Context{
    Intent: rp.Barter, Bond: 2, Temper: 3, Turn: 1,
    Last: rp.Small, Chapter: 1, Heard: 1, Die: 2,
})
if move == rp.Fair {
    // Show the merchant's counteroffer. Charge only after confirmation.
}
```

## Contract

Each field at index i becomes token 16 + 12*i + value. The binding clamps values to the table ranges. Last is the previous response ID or 11 at the beginning. The caller owns memory across turns.

| i | Field | Values |
|---|---|---|
|0|Intent|0 listen, 1 joke, 2 pry, 3 ask, 4 barter, 5 charm, 6 push|
|1|Bond|0–4, increasing trust|
|2|Temper|0 plain, 1 playful, 2 reserved, 3 resistant to magic|
|3|Turn|0–3, previous attempts|
|4|Last|0–11|
|5|Chapter|0–5|
|6, 7|Wick, Ears|0 unresolved, 1 or 2 for each investigation's outcome|
|8|Crystals|0–3|
|9|Trade|0 armour, 1 shadow, 2 summoning|
|10|Heard|0 or 1 for prior testimony|
|11|Die|0–5, caller-supplied variation|

Dialogue outputs are 0 rumor, 1 jest, 2 confidence, 3 refusal, 4 Wick callback and 5 Ears callback. Shop outputs are 6 firm, 7 small, 8 fair, 9 generous and 10 offended. Decide masks the other domain and unavailable callbacks. The teacher treats chapter and crystal count as distractors. The host game enforces chapter changes, item ownership, prices, spell limits and quest gates. An invalid response must never transfer currency or grant a quest.

## Native library

Include storm.h and compile storm.c with -O3 and -lm, plus -ldl on Linux. Read the trusted storm.bin into memory once. Call esr_logits(weights, bytes, tokens, out, count) with 12 uint16 IDs and storage for count floats. Return values are 0 for success and -1 for invalid size, header, token range or pointers. The caller owns all buffers. Functions are reentrant. Pass 11 to skip unused output rows or 1280 for the complete language distribution. esr_devices() probes usable devices via CUDA and HIP driver calls on Linux and Windows. Call it off the frame path. Bit 0 means CUDA and bit 1 means ROCm. The CPU kernels use ARM NEON with dot product where available, SSE2 on x86, or scalar C. GPU inference kernels are outside this release. Device probes and x86 kernels were not hardware-tested on the Apple training machine.

The ESR1 file contains a four-byte magic followed by an embedding [1280,128] and three dense matrices [2048,1536], [2048,2048], [1280,2048]. Each stores float32 row scales, row-major signed int8 weights, then float32 biases for dense layers only. All multi-byte values are little endian. Only load trusted models matching SHA256SUMS. Input activations are quantized per layer at runtime. Hidden layers use ReLU. This is a fixed-window feed-forward neural language model with 10,130,688 parameters and a 10,173,444-byte export. It was initialized from scratch. It contains no Gemma weights or teacher outputs.

## Training and evidence

Training used Python 3.12, PyTorch 2.16.0 and NumPy 2.5.5 on Apple M4 MPS. The trainer also selects CUDA, ROCm via PyTorch's CUDA API, or CPU. From a scratch directory run the following with your own UTF-8 text, one line per utterance. Output files replace any existing weights, vocabulary and fixtures in the working directory.

```sh
python3 -m pip install torch numpy
python3 /path/to/train.py --corpus /path/to/dialogue.txt --steps 1400
```

The trainer also accepts an Ethereal Storm story directory. The original 1,843 distinct game lines are excluded from the public package. The scripts support retraining on new writing. Reproducing these exact weights requires the same source text and environment. A seeded 92/8 line split yielded 41,769 training and 3,900 validation next-token examples. Lowercased frequent words and individual fallback characters share a vocabulary, with 160 for left padding, 161 unknown and 162 end. IDs 163–1279 are in vocab.json. Unmarked character boundaries and the short context limit prose quality. Use authored lines for visible dialogue.

Each step mixes 128 decisions sampled from 100,000 unique synthetic states with 256 text examples. AdamW, one-cycle learning rate up to 0.0015, seed 101. The decision teacher lives in train.py. Every 100 steps we maximize validation accuracy minus 0.025 times text cross-entropy using 4,096 disjoint decision states. Text-only dropout of 0.35 improved the selected validation loss from 4.4054 to 3.9028 nats per token after weight quantization. Step 400 won. The full trace in training.log records step, elapsed seconds, minibatch loss and [overall accuracy, chat accuracy, trade accuracy, validation text loss].

The C runtime matched the scripted teacher on 8,192/8,192 independently sampled test states. Each 14-byte validation.bin record holds 12 token IDs, teacher label and quantized PyTorch prediction. These tests measure imitation of a small deterministic rule set. They do not establish human preference, general reasoning or free-form dialogue quality. A direct rules implementation is cheaper for this particular policy. The learned version lets writers retrain with different examples without changing the runtime.

On one Apple M4, BenchmarkTurn averaged 210 microseconds per decision with 0 Go allocations. Results vary by compiler and hardware. Run inference on input events, outside the render loop.

MIT license for this package and its weights. Game assets and source are separate.
