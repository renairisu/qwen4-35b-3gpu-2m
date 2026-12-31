# Validation record — 3-card q4e, 8 × 256K

## Hardware and limits

- 3× Tesla P100-PCIE-16GB, power limit 125 W per card
- 125 GiB host RAM, CUDA 12.x, `sm_60` build
- Binary built from this source tree with `ARCH=sm_60 bash engine-q4e/build.sh`

## 8-slot / 2M-context configuration

Profile: `profile/qwen4-35b-q4e-3card-2m.template.json`

- `--max-context 262144 --batch 8`
- `Q4E_SLOT_CTX=262144`
- `Q4E_KV_KEEP_TIER_MIB=3200`
- `Q4E_KV_MIN_CACHE=20480`
- `Q4E_ON=qhead,rec,att1,joint,gdns,leap,leapflow@1-5,mix5,moez,solo,ehw,khead,dhead,kdense,kple,i2f@2-8,routerw,ehtwo,couple`
- `Q4E_PF_G3=0`, `Q4E_PF_EH5=0`, `Q4E_PICK_TOP=0`

Startup log summary:

- `K/V: 6.18 GB free on the cards, 0.18 GB pooled keys, 8 slots (2.34 GB the extra ones beside slot 0), 3.36 GB kept`
- `K/V for 262144 positions (11 layers): in host memory, a cache of 26416 on the cards`
- `slot 1..7: 262144 positions, host K/V (cache 10032)`
- `8 conversation slots ... 2.05 GB left on card 1`
- `1323 MB free on the cards when serving`
- `loaded in 111.9 s, spec 7, lookup 7, max context 262144`
- Host memory: 111 GB used, 94 GB shared (mapped K/V)

## Exactness and throughput

8 concurrent HumanEval coding requests (1251 predicted tokens total):

```
same True
wall 6.43 s
aggregate_wall 194.6 tok/s
sum_req_speeds 278.5 tok/s
```

Every one of the 8 outputs matched its sequential single-slot baseline token for token, including MTP
drafts and fold. During the 8-slot run windows with 12 rows took ~39 ms; when windows carried 8-13
rows the measured per-request decode sum was 278.5 tok/s.

Single-slot coding benchmark (5 HumanEval tasks, 125 W/card):

- `316, 306, 339, 352, 332` tok/s (reported rounded)
- **median 332.5 tok/s**, top 351.8, mean 328.9
- 5/5 contents identical to `base2_5.json` and `port9.json` validation baselines

Single-slot 786,432 context:

- `K/V for 786432 positions (11 layers): in host memory, a cache of 293472 on the cards`
- `1001 MB free on the cards when serving`
- `loaded in 68.2 s, spec 7, lookup 7, max context 786432`
- HumanEval/0 output identical to baseline

## Fixes that made 3-card multi-slot exact

1. **Skip dead KV group** — `load_layer` only creates the second KV group (`L.kv2`) when the card
   has live query heads in it; `setup_slots` only rejects multi-slot when a live second group exists.
2. **Compact GDN layout** — the 3-card loader packs live key/value heads first; `k_w_gdn` and
   `k_w_gdn_core` in `q4e_win.cuh` were fixed to use `nk = L.gdn_nk` for pairing and to zero dead
   value-head outputs.
3. **Joint launch in multi windows** — `joint_on()` remains enabled for multi-slot windows, as the
   joint mixer/exchange kernels are layout independent; multi-slot exactness depends on the GDN fix.

## Known gaps

- All 8 slots are allocated at 256K, but a stress test filling all 8 slots to near 256K at once was
  not run; deep individual slot position streaming uses the host K/V tier.
- The capacity is a fixed per-slot partition, not a dynamically reallocated shared pool.
- Vision/image input is not wired in this validated profile.
