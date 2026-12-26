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

# Ethereal Storm Roleplay · 4.1M · v0.2.0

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

## The Ninth Place

A kitchen worker vanished during a flood. Six witnesses know pieces of her story. Talking to them in a different order changes what they have heard about you. A promise matters even when the person who received it is absent. The model chooses how a witness reacts. The game records the exact words, evidence and consequences so resuming an interview cannot reroll it.

```go
m := rp.Memory{Trust: 3, Heard: 1, Vow: 1}
first := rp.React(m) // Confess
m.Vow = 2
second := rp.React(m) // Accuse
m.Previous, m.Last = first, second
```

React returns a beat numbered 1–6 in this order: Confess, Evade, Wit, Accuse, Terms, Omen. For the C API use logits 11–16 and subtract 10 from the winning index. The twelve fields below use the same positional encoding as Decide. Values in this table are the raw values before adding the positional offset.

| Field | Token value |
|---|---|
| Move | 7 listen, 8 joke, 9 press, 10 offer. The Go caller supplies 0–3. |
| Trust | 0–4 |
| Voice | 0 plain, 1 playful, 2 reserved, 3 guarded |
| Stage | 0–3 completed accounts, capped |
| Last, Previous | Two separate slots, newest first. Beat minus one or 6 for absent. Go uses 0 for absent. |
| Vow | 0 none, 1 kept, 2 broken |
| Exposed | 1 if a name has been made public |
| Proof | 1 if evidence is available |
| Haunt | 0–3 supernatural pressure |
| Heard | 1 if this witness previously confided in you |
| Die | 0–5, supplied by the caller |

The game owns the story, ending and economy. Neither training nor inference uses Gemma weights, an external service or player transcripts. The public distribution contains the decision model and library. Narrative scenes, art and the game client are separate.

## Native library

Include storm.h and compile storm.c with -O3 and -lm, plus -ldl on Linux. Read the trusted storm.bin into memory once. Call esr_logits(weights, bytes, tokens, out, count) with 12 uint16 IDs and storage for count floats. Return values are 0 for success and -1 for invalid size, header, token range or pointers. The caller owns all buffers. Functions are reentrant. Pass 11 to skip unused output rows or 1280 for the complete language distribution. esr_devices() probes usable devices via CUDA and HIP driver calls on Linux and Windows. Call it off the frame path. Bit 0 means CUDA and bit 1 means ROCm. The CPU kernels use ARM NEON with dot product where available, SSE2 on x86, or scalar C. GPU inference kernels are outside this release. Device probes and x86 kernels were not hardware-tested on the Apple training machine.

ESR2 starts with four ASCII magic bytes followed by a little-endian uint32 hidden width H. The embedding is [1280,128]. The dense matrices are [H,1536], [H,H] and [1280,H]. Each stores float32 row scales, row-major signed int8 weights and, for dense layers, float32 biases. The runtime checks file length and requires a multiple of 16 up to 3072. Use a little-endian host and verify SHA256SUMS before loading weights. Activations are quantized per layer. Hidden layers use ReLU. The released fixed-window feed-forward language model has H=1024, 4,099,328 parameters and a 4,127,752-byte export. ESR1 weights require the older runtime.

## Training and evidence

Training used Python 3.12, PyTorch 2.16.0 and NumPy 2.5.5 on Apple M4 MPS. The trainer also selects CUDA, ROCm via PyTorch's CUDA API, or CPU. From a scratch directory run the following with your own UTF-8 text, one line per utterance. Output files replace any existing weights, vocabulary and fixtures in the working directory.

```sh
python3 -m pip install torch numpy
python3 /path/to/train.py --corpus /path/to/dialogue.txt --width 1024 --steps 1200
```

The training snapshot has 1,982 distinct game lines, including six witnesses and ordinary tavern conversations. The original writing is excluded from the public distribution. The trainer accepts a text file or the game's story directory. Exact reproduction requires the original snapshot and environment. A seeded 92/8 line split yielded 45,701 training and 4,275 validation next-token examples. Lowercased frequent words and fallback characters share the vocabulary. Tokens 160, 161 and 162 mean left padding, unknown and end. IDs 163–1279 are in vocab.json. Character boundaries and the short context limit prose quality. Use authored lines for visible dialogue.

Each step mixes 256 decisions sampled from 100,000 unique synthetic states with 256 text examples. Half the policy states are dramatic reactions. AdamW, one-cycle learning rate up to 0.0015, text-only dropout 0.35 and seed 101. The teacher is in train.py. Every 100 steps we maximize overall accuracy plus reaction accuracy minus 0.025 times text validation loss on the development split. The training.log columns show step, elapsed seconds, minibatch loss and [overall, chat, trade, reaction, text loss]. The last value is nats per token on the validation lines throughout.

### Size comparison

| Hidden width | Parameters | Training steps | Selected step | Decision agreement | Text loss |
|---|---:|---:|---:|---:|---:|
| 384 | 1,394,688 | 2000 | 1100 | 99.963% | 3.7276 |
| 512 | 1,870,080 | 1200 | 1200 | 99.976% | 3.6981 |
| 512 | 1,870,080 | 2000 | 1000 | 99.976% | 3.7834 |
| 768 | 2,919,168 | 2000 | 800 | 99.988% | 3.8110 |
| 1024 | 4,099,328 | 1200 | 600 | 100.000% | 3.7654 |
| 2048 | 10,130,688 | 1200 | 600 | 99.988% | 3.8444 |
| 3072 | 18,259,200 | 1200 | 500 | 99.976% | 3.8908 |

The 1,024-wide network matched every decision in the 8,192-state comparison and kept inference well below a millisecond. A smaller network achieved lower text loss. We prioritized decisions because these drive the game. Larger widths did not improve the result. This comparison does not establish an optimal size for other games.

The C runtime matched 8,192/8,192 teacher labels and the quantized PyTorch predictions. Each 14-byte validation.bin record holds 12 token IDs, teacher label and exported prediction. These examples were excluded from fitting but used in model selection. After selection, a separate seeded replay matched all 6,144 turns across 1,024 six-turn interviews. Run `make && python3 replay.py` with PyTorch installed. The replay feeds model decisions back into subsequent prompts and compares whole sequences against a parallel scripted teacher. These are synthetic checks of rule imitation. Human-written reactions and narrative coherence still need playtesting. A hand-coded policy is cheaper for fixed rules.

On one Apple M4, Go benchmarks averaged 70 microseconds per chat or trade decision and 71 microseconds per reaction, with zero Go allocations. v0.1.0 averaged 210 microseconds for chat or trade on the same machine. Results vary by compiler and hardware. Call inference on input events, outside the render loop.

MIT license for this package and its weights. Game assets and source are separate.
