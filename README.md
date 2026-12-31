# q4e — Qwen4-35B-A3B on 3×Tesla P100, 8 slots × 256K (2M aggregate)

Standalone repository for the **3-GPU q4e engine** for **Qwen4-35B-A3B (Unsloth UD-Q4_K_XL)**.
It contains the engine source, its build helpers, the validated 3-card profile template and the
default draft vocabulary. Model weights and the Strata HTTP server are not included.

## Validated configuration (31 Dec 2026, 125 W/card)

Test rig: 3× Tesla P100-PCIE-16GB, 125 GiB host RAM, CUDA 12.x (`sm_60`).

- **8 conversation slots × 262,144 positions = 2,097,152 aggregate positions**
  - Host-tiered K/V in mapped RAM with on-card caches:
    - slot 0 cache: 26,416 positions
    - extra slots: 10,032 positions each
    - 11 K/V layers per card, one live KV-head group per card
  - Startup: ~112 s; ~1,323 MB free per card while serving
  - Host RAM in use: ~111 GB (~94 GB shared mapped K/V)
- **Exact concurrency:** 8 simultaneous HumanEval coding requests (1,251 predicted tokens)
  matched sequential single-slot output token for token with MTP drafts/fold.
  - Summed per-request decode speed: **278.5 tok/s**
  - Wall time from concurrent start through prompt reads: 6.43 s (194.6 tok/s)
  - 8-slot windows with 12 rows: ~39 ms (~307 tok/s while every draft stands)
- **Single-slot coding:** **332.5 tok/s median**, 351.8 top, 328.9 mean;
  **5/5 outputs identical** to the validated baseline.
- **Single-slot 786,432 context:** loads in 68 s, 293,472-position card cache,
  1,001 MB free/card serving, HumanEval/0 output identical.

See [docs/VALIDATION.md](docs/VALIDATION.md) for details.

## 3-card design

- Every layer and tensor is sharded across all three cards.
- **Selective KV group:** each card holds only the live KV-head group for its query heads;
  the dead second KV group is not loaded or allocated. This halves per-token K/V storage.
- **Compact GDN heads:** live key/value heads are placed first in the packed head layout;
  the multi-conversation GDN kernel skips/zeros dead slots and pairs live value heads with
  their key head correctly.
- **Bit-exact partial exchanges:** per-card partial sums are exchanged over P2P and reduced
  in card order, preserving validated outputs.
- **Multi-slot windows:** up to 16 rows per decode window across up to 8 slots; each row reads
  its slot/position from an on-card layout table. Stateful kernels (GDN, PLE, QSA, attention,
  MTP) use each slot's own state and K/V.
- **Host-tiered K/V:** long contexts live in mapped host RAM with a block cache on each card;
  the 8×256K profile fits in 125 GiB host RAM.

## Requirements

- 3× NVIDIA Tesla P100 16 GB (CUDA capability 6.0), 125 GiB host RAM recommended for 8×256K
- CUDA 12.x toolkit (`nvcc`), compatible host C++ compiler, Python 3 for optional `sassfix`
- Qwen4-35B-A3B **UD-Q4_K_XL** GGUF (both shards) + tokenizer (for the Strata server)
- Optional Strata v0.2.9 server for OpenAI/Anthropic APIs and web UI

## Build

From the repository root:

```bash
ARCH=sm_60 bash engine-q4e/build.sh
```

Output: `engine-q4e/build/q4e`. The build takes roughly 12–13 minutes on one core.
`build.sh` uses the bundled `scripts/toolchain.sh` and `engine-mg/tools/sassfix.py`.
To build without the sassfix pass: `Q4E_SASSFIX=0 ARCH=sm_60 bash engine-q4e/build.sh`.

Strict environment pins are required at runtime:

```bash
export Q4E_PF_G3=0 Q4E_PF_EH5=0 Q4E_PICK_TOP=0
```

## Run with Strata

Generate a runtime config from the validated template:

```bash
python3 profile/fill_profile.py \
  --model qwen4_35b --engine q4e \
  --template profile/qwen4-35b-q4e-3card-2m.template.json \
  --models /path/to/qwen4-35b/models \
  --mtp /path/to/qwen4-35b/models \
  --tokenizer /path/to/qwen4-35b/prep/tokenizer \
  --logs /path/to/logs \
  --out profile-3card.json
```

Start Strata's server with that config (Strata v0.2.9 or compatible, not bundled):

```bash
cd /path/to/strata-v0.2.9
.venv/bin/python serve/server.py --engine strata \
  --config /path/to/profile-3card.json --port 8080 --host 127.0.0.1
```

The engine itself speaks Strata's line protocol (`engine-q4e/src/q4e_serve.*`); protocol tests
and a mock build live in `engine-q4e/serve/`.

## Repository layout

- `engine-q4e/src/` — CUDA/C++ engine source (single large CUDA translation unit + headers)
- `engine-q4e/build.sh` — build script
- `engine-q4e/bench/`, `engine-q4e/tools/`, `engine-q4e/serve/` — benchmarks, tools, protocol tests
- `engine-q4e/DEPTH.md` — long-context window/attention design notes
- `engine/data/draft_vocab_sl.bin` — default draft vocabulary
- `profile/` — validated 8-slot × 256K template and profile filler
- `scripts/toolchain.sh`, `engine-mg/tools/sassfix*.py` — build helpers required by `build.sh`

## Notes / limitations

- The 8×256K capacity is a fixed per-slot partition (all 8 slots allocated simultaneously);
  it is not dynamically reallocated between slots.
- The full 8×256K allocation and concurrent decode are validated; filling every slot to 256K
  simultaneously has not been stress-tested end to end.
- Vision/image input is not part of this validated engine configuration.
