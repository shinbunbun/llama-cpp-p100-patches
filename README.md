# llama-cpp-p100-patches

55 performance patches for [llama.cpp](https://github.com/ggml-org/llama.cpp),
developed and measured on a **Tesla P100 (GP100, sm_60)**, and one that is not
about speed: a fix (75) for an upstream kernel that fails to launch on this card.

日本語版: [README.ja.md](README.ja.md)

```console
$ nix build github:shinbunbun/llama-cpp-p100-patches#llama-cpp-sm60
```

GP100 is the reason this exists. Alone among Pascal chips it has no DP4A and
has full-rate HFMA2 — so llama.cpp's quantized matmul paths fall back to
emulation and cuBLAS, while the one instruction the card is genuinely good at
goes unused. The patches named `sm60` exploit that asymmetry.

**But only 11 of the 55 performance patches are gated to Pascal-era hardware.** One more changes an
unconditional constant that every GPU sees. The remaining 43 are not
hardware-scoped at all — kernel fusions, index-arithmetic fixes, two host-side
sampler paths, five scheduler patches, two `top_k` paths that avoid sorting a
whole row, gather kernels whose launch geometry matches the work, and two lookup
tables staged in shared memory — though two of those only fire on gated
delta-net models and four need a specific model architecture; that breakdown
leaves out the ones added last (54–74), which are described below.

Patches 32–47 come from one workload: a 48-layer sparse-attention MoE with its
routed experts in host memory, at a 262,144-token context. Most of them are
**off by default** behind an environment variable, because what they are worth
depends on how much of the model is offloaded. On that model, measured on
`v0.4.0` for 32–46 (47 came later), and with both arms built from this
repository, they are worth **−58.8% on a fresh 40k prefill**
(431 → 177 s) and **−52% on decode at 40k** (about 101 → 49 ms/token) against the
31-patch set — the arms differ in server options too, which is the point of them;
see [docs/patches.md](docs/patches.md).

Patches 54–62 come from decode on Qwen4-35B-A3B, the same architecture at 40
layers, with `--n-cpu-moe 40` and the expert cache (46). The round was measured
as 51–62 on `v1.1.0`: six ports of upstream pull
requests (51–53 are upstream since `v1.2.0`) and six patches of this repository's own: fusions around the
hyper-connections, the MoE tail, the gated delta-net and `top_k`, and two
opt-in paths. They were measured only together, on top of the rest of the set:
GPU time per decoded token **26.65 → 22.53 ms at 40k** and **29.86 → 23.14 ms
at 210k**, 2,528 → 1,722 kernel launches per token, and repeated generation
37.8 → 43.3 t/s at 40k and 33.4 → 38.7 t/s at 210k, with VRAM unchanged
(13,843 → 13,845 MiB). These figures are with 57 switched on
(`LLAMA_QSA_POOL_VIEW=1`) and 62 left off. Except for 62, greedy output on that model is bit-identical with and
without them. See [docs/patches.md](docs/patches.md#qwen4-35b-a3b-decode-5462).

Patches 63–74 are a second round on that model, now with an MTP draft of one token:
four quantized matvec paths for sm_60, a cheaper sparse-attention indexer and two
delta-net fusions for the two-token verify batch, one MTP graph per pass instead of
two, and cheaper handling of the experts that miss the cache. **All of them are off by
default**, each behind an environment variable. With all of them on, and four
server settings changed as well, a draft-verify pass takes **32.2 → 26.2 ms at 40k** and
**35.2 → 27.8 ms at 210k** (no MTP: 23.0 → 20.4 and 24.3 → 21.1 ms per token), at
14,608 → 15,310 MiB. Nine of those twelve keep output bit-identical; 70, 71 and 74 do
not. See [docs/patches.md](docs/patches.md#qwen4-35b-a3b-decode-6374).

Every row in the table below carries a scope tag, and
[docs/patches.md](docs/patches.md) is grouped by it.

Every patch has a measurement behind it, and the measurements — including the
alternatives that were tried and rejected — are in the comments the patches add
to the source, except for 32–47 and 54–75, whose measurements are in
[docs/patches.md](docs/patches.md) instead.

## What the set is worth

Against stock on the same card — rows 1 and 2 against `b10133` at the same
server options as the patched arm, row 3 against `v0.4.0` (see below for why its
options differ):

| Model | Stock | Patched | |
|---|---:|---:|---:|
| Qwen3.5 9B dense (Q4_1, MTP head Q4_1) | 76.99 t/s | **136.11 t/s** | **+76.8%** |
| Qwen3.6 35B-A3B MoE (Q2_K_XL, dense layers Q5_1) | 67.01 t/s | **120.57 t/s** | **+79.9%** |
| Qwen3.8-Flash-Next MoE (UD-IQ3_XXS, q4_0 KV, ctx 262,144, 40k deep) | 8.63 t/s | **20.47 t/s** | **+137%** |

End-to-end decode throughput from `llama-server`, geometric mean over three
prompts, MTP speculative decoding (n-max 4, p-min 0.75) and a realistic sampler
(temperature 0.7, top-p 0.8, top-k 20). Arms interleaved, order reversed for the
second half, GPU cooled to ≤58 °C before each arm: six rounds for the dense model
(SD 0.19% stock / 0.08% patched), four for the MoE (0.16% / 0.12%).

The third row is measured differently and is the newest: that model has no MTP
head, so it is plain greedy decode with no speculation, 64 tokens at a 40k-token
depth, best of five reps, two rounds. Both arms run at ctx 262,144 with a q4_0 KV
cache; stock runs the options stock can run (`--n-cpu-moe 44`, ubatch 1024) and
the patched arm runs the ones the patches make reachable (`--n-cpu-moe 48`,
ubatch 6144 and the environment variables in
[docs/patches.md](docs/patches.md), which since `v0.5.0` must include
`LLAMA_QWEN4EXP_HC_FOLD=1` and `GGML_SCHED_SPLIT_INPUTS_CAP=1`) — on this model that *is* the win, since the
configuration is what the code buys. Prefill moves with it: a fresh 40k prompt
takes 413 s stock against **177.5 s** patched (97.6 → **227.4 t/s**, +133%). Of the
decode gain, patches 01–31 account for 8.63 → 9.87 t/s and 32–46 for the rest.
Stock is three rounds there, the patched arm two; the stock prefill spread
(423 / 413 / 403 s) is the host page cache warming to 41 GB of weights.

Both runs predate patches 29 and 30. The dense model is all Q4_1/Q5_1, so it is
unaffected; the MoE model carries 31.7% of its bytes in IQ3_XXS and 47.9% in
IQ2_XS, and picks up about 1% from patch 29 and 1.5% from patch 30 in separate
two-round A/Bs, so its figure is a slight underestimate.

**The table also predates the `v0.2.0` rebase**, and stock-vs-patched has not
been re-taken on `v0.2.0`. What was measured for the rebase is the upgrade
itself — the patched `b10133` build against the patched `v0.2.0` one, on the same
card with `llama-bench` (`-ngl 56 -fa 1`, arms interleaved, first round discarded,
three rounds each): 9B dense pp512 +1.15% / tg64 +0.15%, MoE pp512 −0.03% /
tg64 +0.47%. That bounds the rebase as a non-regression; it does not restate what
the set is worth against stock `v0.2.0`.

**The `v0.4.0`, `v0.5.0`, `v0.6.0`, `v1.1.0` and `v1.2.0` rebases add a further gap**: neither the
stock-vs-patched table above nor the `v0.2.0` non-regression check has been
re-taken against the tree that now ships, so both numbers are five unmeasured
rebases removed from what actually runs. The `v0.5.0`, `v0.6.0`, `v1.1.0` and `v1.2.0`
rebases were measured against the previous set instead, below.

**The `v0.5.0` rebase was measured against the `v0.4.0` set** on the rows 1 and 2
models (`llama-bench -ngl 99 -fa 1 -p 512 -n 64 -r 3`, four rounds, order
reversed every other round, ≤56 °C): 9B pp512 607.4 → 628.1 t/s (+3.4%) and
tg64 73.70 → 73.72 (±0.0%); 35B-A3B pp512 467.8 → 475.0 (+1.5%) and tg64
80.56 → 81.34 (+1.0%). The prompt-processing gain is upstream's (stock `v0.4.0`
→ `v0.5.0` moved it by the same amount). Decode would have lost 1.0% and 1.5%:
upstream stopped using `l2_norm` on gated delta-net models, so 18's L2-norm
fusion no longer fires, and 48 takes its place (with 48 off, tg64 is 72.93 and
79.39). With MTP (n-max 4, p-min 0.75) the 35B-A3B costs 23.86 → 23.80 ms per
draft-verify step. Perplexity on a fixed 80-chunk text is unchanged by the set
on both tags (9B 4.3850 / 4.3850 on `v0.4.0`, 4.3847 / 4.3851 on `v0.5.0`;
35B-A3B 4.0819 / 4.0818 and 4.0808 / 4.0809).

**The `v0.6.0` rebase was measured against the `v0.5.0` set** on one P100. Wikitext
perplexity is identical for the `v0.5.0` set, the `v0.6.0` set and stock `v0.6.0`:
9B 4.3776, 35B-A3B 4.0752, 27B 3.6095. With MTP, greedy output on the 9B and the
35B-A3B is bit-identical between the two sets; the 27B fully on the GPU is
bit-identical too (tg 22.06 → 22.2 t/s). The 27B with CPU offload is already
run-to-run nondeterministic on `v0.5.0`, and its decode is within noise (tg64
median about −1.6%, below that configuration's ±12% run-to-run noise). On the
sparse-attention MoE in a production-style configuration (ctx 262,144): at 40k
depth decode 18.26 → 19.19 t/s (+5.1%), prefill about 270 → 278 t/s, peak VRAM
14,975 → 14,439 MiB; at 210k depth prefill 224.5 → 257.3 t/s (+15%), decode
10.23 → 11.75 t/s, peak VRAM 14,971 → 14,393 MiB. The long-context recall
benchmark (26 questions × 3 haystacks of 40k, 130k and 210k tokens) went 61/78 →
63/78, McNemar exact p = 0.625, i.e. no difference. Greedy output on this model is
not bit-identical to the `v0.5.0` set (2 of 3 prompts diverge after about 30
tokens), because upstream's k-pool replaces 44.

**The `v1.1.0` rebase was measured against the `v0.6.0` set** on one P100.
Wikitext perplexity (80 chunks of 512, a different text from the one
above) is identical for the `v1.1.0` set and stock `v1.1.0`: 9B 7.9876, 35B-A3B
6.9541, 27B 6.8231 (the `v0.6.0` set: 8.0158, 6.9540, 6.8311). `llama-bench -p 512
-n 64 -r 3`, four rounds with the order rotated and a second `v0.6.0` arm as the
noise floor: 9B pp512 628.1 → 664.3 t/s (+5.8%), tg64 73.09 → 72.78 (−0.4%, the
second arm also −0.4%); 35B-A3B pp512 476.3 → 748.1 (+57%), tg64 80.00 → 79.49
(−0.6%, second arm +0.1%); the 27B with CPU offload pp512 101.4 → 102.6, tg64
16.49 → 16.74 (+1.6%). Greedy output is run-to-run bit-identical on all three
models, and the 27B fully on the GPU is bit-identical to stock `v1.1.0` (tg 22.2
vs 13.5 t/s). With MTP (n-max 4, draft count fixed, no logprobs requested) a
draft-verify step costs 31.73 → 32.75 ms on the 9B and 33.61 → 34.67 ms on the
35B-A3B (+3.2%; stock `v1.1.0` 47.5 and 54.1 ms). Upstream replaced gated
delta-net rollback with replay (ggml-org/llama.cpp#31669): the snapshot path that
24, 26 and 27 had made nearly free is gone, and no patch covers the replay path's
per-layer gathers yet. On the sparse-attention MoE in a production-style
configuration (ctx 262,144): at 40k depth decode 17.56 → 18.45 t/s (+5.1%),
prefill 264.7 → 275.9 t/s; at 210k depth decode 18.23 → 18.18 t/s, prefill 265.0 →
270.9 t/s; peak VRAM 14,141 → 14,207 MiB. Long-context recall 63/78 → 59/78,
McNemar exact p = 0.125; all four discordant questions favour the `v0.6.0` set,
and two runs of the `v1.1.0` set agree on all 78. Greedy output on this model
diverges from the `v0.6.0` set after 36–49 tokens with the same
`LLAMA_QWEN4EXP_HC_FOLD`, and the fold changes it on both tags, since prefill
through the folded weights is not bit-identical (see 42).

**The `v1.2.0` rebase was measured against the `v1.1.0` set** (65 patches against
56) on one P100. `llama-bench -ngl 99 -fa 1 -p 512 -n 64 -r 3`, four rounds with the
order reversed every other round, medians: 9B pp512 641.0 → 644.7 t/s (+0.6%),
tg64 66.6 → 67.6 (+1.5%); 35B-A3B pp512 755.3 → 761.6 (+0.8%), tg64 74.2 → 74.0
(−0.3%). Other work was running on the machine, so these do not compare with the
absolute figures above. With MTP (n-max 4, p-min 0.75) greedy output on three
prompts is bit-identical on both models, and the mean over the prompts of the
time per draft-verify step changes by −1.2% on the 9B and −1.1% on the 35B-A3B.
Perplexity (80 chunks of 512, a different text from the ones above) is the same
for the `v1.1.0` set, the `v1.2.0` set and stock `v1.2.0`: 9B 4.3423, 35B-A3B 4.0202.
Besides the six that are upstream now, 23, 24, 25 and 27 are not carried: the
v1.2.0 set without them is, on those two gated delta-net models, no slower than
the `v1.1.0` set with them, and MTP greedy output matches. The four were not
switched one at a time. On the sparse-attention MoE (ctx 262,144) decode at 40k is
not slower: the runs without contention on the host are about equal (46.5 and
45.8 ms/token), with the same 14,207 MiB peak VRAM. On Qwen4-35B-A3B with MTP and
the opt-in variables set (ctx 262,144) a pass takes 26.5 → 25.6 ms at 40k (−3.3%)
and 28.3 → 27.2 ms at 210k (−3.6%), and peak VRAM goes 15,310 → 14,714 MiB; the
generated text and the accept counts differ between the two sets there.
The long-context recall benchmark (26 questions × 3 haystacks of 40k, 130k and 210k
tokens) went 61/78 → 62/78 on Qwen4-35B-A3B and 59/78 → 58/78 on the sparse-attention
MoE with thinking off, McNemar exact p = 1.000 for both, i.e. no difference.

**Rows 1 and 2 also predate patches 32–46**, which were developed on the model in
row 3. Nine of the thirteen are off by default (41 with the exception given in its row). Of the four that are not, two fire
only on that one model architecture (42, 45), one changes an MMQ tile for
IQ4_NL on no-DP4A cards (40), and one is a host-side change that does nothing
until the expert cache uses it (34) — so on the models in rows 1 and 2 the set
should behave as it did before. Of the two added at `v0.5.0`, 47 is off by default;
48 was on by default and fired on those models' gated delta-net layers (it is in the
`v0.5.0` measurement above), and was deleted at `v0.6.0`. Rows 1 and 2 also predate
51–62, which were measured only on Qwen4-35B-A3B. Ten of those were on by default (51–53 are
upstream since `v1.2.0`), and several of the rest reach other models: 54 gated delta-net layers such as those of the models in rows 1 and 2, and
55 and 56 the `TOP_K` rows they take. 63–74 came later still, and do nothing
until their variables are set.

That was measured rather than assumed, on a dense 27B model this card still has
locally (IQ3_XXS/IQ4_XS, all layers on the GPU, `llama-bench -fa 1 -ctk q4_0
-ctv q4_0`, six rounds with the arm order rotated): against the published
31-patch set, pp512 138.23 → 138.48 t/s and tg64 22.84 → 22.84 t/s, dropping each
arm's first round, where a cold start costs 0.4–2.0% depending on the arm. A third
arm with 43's fusions disabled (on `v0.4.0`, before 43 was deleted) landed in the
same place — that arm bounds the matcher's overhead, not the fusions themselves,
since a model without hyper-connections never matches them. An earlier four-round run that always
measured the arms in the same order had put the patched arm 0.4% behind on tg64;
rotating the order removed it, which is why the rotation is in the protocol.

This is the whole set against no patches. It is **not** the sum of the per-patch
numbers below, which were each measured against the stack as it stood at the
time and do not compose.

## Status

- All 56 patches are generated against llama.cpp **`v1.2.0`**, where they
  apply at **zero fuzz and zero offset** (`nix flake check` verifies both, and
  that the file list matches the ordered list in `nix/patches.nix`). The
  `v0.5.0` rebase deleted 43 `fuse-hc-combine`, which upstream's own
  hyper-connection ops made redundant, and the `v0.6.0` rebase deleted 44
  `qwen4exp-qsa-block-key-cache` (upstream now ships its own k-pool for this
  architecture) and 48 `fuse-rms-norm-scale` (upstream fuses `RMS_NORM` + `SCALE`
  itself), and the `v1.1.0` rebase deleted 08 `mmvq-mmid-batch-sm60` (upstream
  keeps a quantized `MUL_MAT_ID` on MMVQ for sm_60 itself), 17
  `norm-register-cache` (upstream's `rms_norm` keeps `x` in registers itself),
  and 18 `fuse-sibling-nodes` and 26 `cpy-fused-rows` (the runs of `CPY` nodes
  they worked on are gone from the graph). The `v1.2.0` rebase deleted 04, 49, 50,
  51, 52 and 53, which are upstream now, and 23, 24, 25 and 27 (see above), and
  added 75; see [docs/patches.md](docs/patches.md). The kill switches of 23, 24,
  27 and 51 are gone and setting them does nothing.
  Coming from the `v0.4.0` set, two defaults changed: 42's weight fold now needs
  `LLAMA_QWEN4EXP_HC_FOLD=1`, and on `v0.5.0` the offloaded sparse-attention MoE
  at ctx 262,144 / ubatch 6144 needed `GGML_SCHED_SPLIT_INPUTS_CAP=1` (47) to fit
  on a 16 GiB card. On `v0.6.0` it fit either way; 47 still
  took its compute buffer from 3,402 to 1,976 MiB.
- Not submitted upstream. Two are straightforward candidates — 11
  `penalties-direct` and 21 `sched-reset-lazy` are architecture-independent,
  bit-identical, and fall back to the original path on any input they do not
  handle. 28 `top-k-partial` is CUDA-only instead: its `__shfl_xor_sync` call
  takes cub's 3-argument form, which the HIP vendor header maps to a
  4-argument macro, and its kernels assume a 32-lane warp throughout, so the
  whole block is guarded off with `#if !defined(GGML_USE_HIP)` and HIP builds
  keep using upstream's own dispatch untouched (see [docs/patches.md](docs/patches.md)).
  Nothing but time has kept any of them out.
- `test-backend-ops` on a P100 on `v1.2.0`: 14 `MUL_MAT` cases fail in stock
  `v1.2.0` too (q4_K, q5_K, q6_K and nvfp4 non-contiguous views with 9 columns or
  more, on a missing `convert_func` in `mm.cu`). With them excluded by
  `-p '^(?!type_a=(?!f32|f16|bf16|f8_e4m3|q8_0|q4_0|q4_1|q5_0|q5_1|q1_0|q2_0).*,n=(9|[1-9][0-9]+),.*(k_v=[1-9]|m_v=[1-9]))'`,
  stock, patched, and patched with the opt-in variables set each pass
  **23,740/23,740**.
- `test-backend-ops` on a P100 with the full set applied on `v0.6.0`: the full
  suite aborts in both the stock and the patched build on an upstream assertion
  (`convert_func`) in strided (`k_v` ≥ 1) `MUL_MAT` cases of quantized types other
  than q4_0 and q8_0, so that whole family was excluded
  (`-p '^(?!type_a=(?!f32|f16|bf16|q4_0|q8_0)[^,]*,.*k_v=[1-9])'`); its 12 cases at
  `n` ≤ 8, the MMVQ path, pass in both builds. Without the family:
  patched **17,661/17,661**, stock 17,661/17,661, and patched with the
  sparse-attention MoE's runtime environment variables 17,661/17,661;
  `-o FLASH_ATTN_EXT` with `GGML_CUDA_FA_F16_KV_CHUNK=256` 3,991/3,991. On `v0.5.0`
  the full set scored 16,204/16,204 and the unpatched build all of its 16,168;
  there, with the environment variables the sparse-attention MoE runs with, and
  separately with 19/20 opted in, one case failed per full run — an n=1 `MUL_MAT`
  (`q5_1`, `q4_1`) that the unpatched build also failed intermittently (2 of 140
  isolated runs, against 0 of 140 patched). On `v0.4.0` the set scored 14,744 tests with
  two clean runs of three, and an earlier 13,352-test run on `v0.2.0` matched
  its unpatched build.
  Read those counts as *no reproducible failures* rather than *never a red line*:
  the suite draws fresh random inputs every run, and
  `ADD(type=f16,ne=[10,5,4,3],nr=[2,1,1,1],nf=2)` fails intermittently on the
  **unpatched `v0.4.0` build as well** — 5 of 15 runs of the ADD subset there,
  2 of 15 with 31 patches, 1 of 15 with all 44 — so the single red line is a
  tolerance-borderline case, not something the patches introduce.
  `TOPK_MOE(ne=[288,22,1,1],n_expert_used=8,with_norm=0)` behaves the same way at
  a lower rate. Most of 32–47 additionally have per-patch evidence against the
  model they were written for (bit-identity checks, perplexity, a long-context
  benchmark), and the set as a whole has a non-regression A/B on a dense 27B
  model, in [docs/patches.md](docs/patches.md). One does not: 34 has no effect on
  its own, which its entry says. 54–62 postdate the `v0.6.0` and earlier runs, and the tests that come with them are left out of the patches. 63–74 postdate them too; their
  tests are left out as well, and only the operators they touch were run, with their
  variables set and unset.
- Unless a patch says otherwise, its output is **bit-identical** to the
  unpatched build. A few do change output (09 where K needs three of the four
  warps, 12 at the widths it takes, 15 by design, 28 in the order of the indices it returns (upstream's radix top-k, which it runs ahead of since `v0.7.0`, has no fixed order), 55 likewise when `k == ncols`, 56 likewise on the rows it takes, 31 once the KV cache is
  longer than its chunk length, 35 where a MUL_MAT_ID moves from MMQ to MMVQ,
  36 where a speculative verify batch stops going through cuBLAS, 39 by
  reduction order, 41 because its permutation is index-ascending where the sort
  it replaced was value-descending (and upstream's radix top-k, which it now also runs ahead of, is unordered), 45 because gathered attention accumulates in top-k order (and again when the padded flash-attention kernel is taken), 46 because an
  expert moves between the CPU and the GPU, 62 because a wider ubatch takes the
  expert cache, 70 and 74 because they change what the expert cache holds, 71 because other drafts are accepted) and say so with the evidence. Of
  those, 09, 12, 28, 31, 45, 55 and 56 are **on by default**, and 15, 35, 36, 39,
  46, 62, 70, 71 and 74 are not. 41 is on by default only where it stands in for upstream's
  radix top-k on pre-Turing cards. 22 is the one whose bit-identity is **measured rather than
  argued**: its `n_tokens <= 4` default comes from a dense and an MoE model
  staying identical there, not from a proof that a different compute-buffer
  layout cannot change a fusion decision. 47, off by default, caps the inputs
  of a split when enabled, which moves split boundaries and can move that
  layout too, so it makes no bit-identity claim. 19 and 20 are **off by default** and
  excluded from that default build: enabled, they are bit-identical on a dense
  model but produce non-deterministic MoE decode output (see docs/patches.md).
- **This repository is expected to shrink.** Anything upstream fixes should be
  deleted here rather than carried forward; the value is in the measurements as
  much as in the code.

## What's in it

Percentages are end-to-end throughput on the setup described below. Cells
giving µs, launch counts or ratios are **kernel-level only** — those patches
were individually at or below the end-to-end noise floor, and their entries in
[docs/patches.md](docs/patches.md) say so. The numbers are **not additive**:
each was measured against the stack as it stood at the time.

| # | Patch | Scope | Effect |
|---:|---|---|---|
| 01 | `vmad-dp4a-sm60` | sm_60 | +6.5–6.8% decode |
| 02 | `mmvq-rows-per-block-sm60` | no DP4A | +23.0% (llama-bench tg32, Q4_0) |
| 05 | `mmvf-f32-pascal` | pre-Turing | +3.7–4.3% |
| 07 | `mmvq-moe-rows-sm60` | all archs | +1.9% decode |
| 09 | `mmvq-nwarps-small-k-sm60` | no DP4A | +1.29% MoE decode |
| 10 | `mmvq-q8-1-activation-cache` | CUDA | +1.17% / +0.88%, ~0.5% less in this form |
| 11 | `penalties-direct` | host | +5.3% |
| 12 | `mmvq-f16-sm60` | sm_60 | +9.5% decode |
| 13 | `sampler-prefilter` | host | removes 2.2% of decode from the critical path |
| 14 | `getrows-narrow-rows` | CUDA | 278 µs → negligible |
| 15 | `mtp-draft-vocab` | model | +8.3% to −17.4%, set by coverage |
| 16 | `cpy-fastdiv` | CUDA | −56% kernel, +0.82% |
| 19 | `fuse-pre-add-rms-norm` | CUDA | +0.70%, **off by default** (`GGML_CUDA_FUSE_PRE_ADD=1`, see docs) |
| 20 | `fuse-add-unary-mul` | CUDA (delta-net) | +0.72%, **off by default** (`GGML_CUDA_FUSE_ADD_UNARY_MUL=1`, see docs) |
| 21 | `sched-reset-lazy` | host | +0.94% |
| 22 | `decode-sched-slots` | host | +0.97% (4 slots) |
| 28 | `top-k-partial` | CUDA | 7.6× kernel, ~1.1% of decode (against the full sort, before `v0.7.0`) |
| 29 | `mmvq-iq3xxs-grid-smem` | CUDA | +3.1–7.6% decode (dense), bit-identical |
| 30 | `mmvq-ksigns-smem` | CUDA | +0.2–1.8% decode, −9.3% IQ3_XXS kernel, bit-identical |
| 31 | `fattn-f16-kv-chunk` | pre-Turing | −960 MiB compute buffer at ctx 262,144 (1,152 → 192), decode unchanged; measured before `v1.2.0` on q4_0 KV, which upstream now reads without the F16 copy |
| 32 | `sched-split-prefetch` | host | −9.5–10.5% decode with offloaded MoE experts, **off by default** (`LLAMA_SCHED_PREFETCH=1`) |
| 33 | `sched-weight-prefetch` | host | −4.6–6.6% prefill, −1,222 MiB peak at ctx 262,144, **off by default** (`LLAMA_SCHED_WPF=<MiB>`) |
| 34 | `mul-mat-id-negative-ids` | host | enables 46; no effect on its own |
| 35 | `mmvq-mmid-batch-cap` | CUDA | −4–11% per ubatch with a resident expert cache, **off by default** (`LLAMA_MMVQ_MMID_MAX=<n>`) |
| 36 | `mmvq-chunk-large-batch` | CUDA | −1,166 MiB pool after a speculative batch, **off by default** (`GGML_CUDA_MMVQ_CHUNK_MIN_MIB=<MiB>`) |
| 37 | `getrows-narrow-batched` | CUDA | −9.4% prefill, bit-identical, **off by default** (`GGML_CUDA_GETROWS_FLAT_MAX=<n>`) |
| 38 | `getrows-q4-0-block` | CUDA | −10.1% prefill, bit-identical, **off by default** (`GGML_CUDA_GETROWS_Q4_0_BLK=1`) |
| 39 | `gdn-lanes-per-column` | CUDA (delta-net) | −4.3% prefill (16 lanes against a full warp, before `v0.7.0`; not re-measured against upstream's 8), decode untouched (needs ≥32 tokens), **off by default** (`GGML_GDN_LPC=16`) |
| 40 | `mmq-iq4-nl-threads` | no DP4A | +3–4% on an IQ4_NL MoE down projection, bit-identical |
| 41 | `top-k-radix-select` | CUDA | 133 → 74.8 µs at k = 2,051, −2.3% decode (before `v0.6.0`), **off by default** (`GGML_CUDA_TOP_K_SELECT=1`) except on pre-Turing cards in place of upstream's radix top-k, whose output order varies from run to run |
| 42 | `qwen4exp-hc-exact` | model | bit-identical by default; the original three-change patch was worth −1% decode, not re-measured since; the weight fold is **off by default** (`LLAMA_QWEN4EXP_HC_FOLD=1`) and bit-identical on the decode path |
| 45 | `qwen4exp-qsa-sparse-gather` | model | compute buffer 12,910 → 1,976 MiB at ctx 262,144 / ubatch 6144 with 47 (dense does not fit on 16 GB); −7.0% prefill with `LLAMA_QSA_PAD=1` (on `v0.5.0`); output changes |
| 46 | `qwen4exp-moe-expert-cache` | model | decode 51.0 ms/token at 40k on 60 slots (55.2 on 48), **off by default** (`LLAMA_MOE_CACHE=<slots>`) |
| 47 | `sched-split-inputs-cap` | host | compute buffer at ctx 262,144 / ubatch 6144 3,402 → 1,976 MiB, **off by default** (`GGML_SCHED_SPLIT_INPUTS_CAP=1`) |
| 54 | `fuse-gdn-conv-state-prologue` | CUDA (delta-net) | what upstream's version of #33868 lacks: a 32-token limit on the prologue fusion before Turing, and two kill switches; 54–62 were measured together with 51–53 (on `v1.1.0`): decode GPU time 26.65 → 22.53 ms/token at 40k, 29.86 → 23.14 at 210k (see docs) |
| 55 | `top-k-iota-single-row` | CUDA | port of upstream #33819 (not merged yet); measured in the 51–62 round |
| 56 | `top-k-warp` | CUDA | port of upstream #33986 (not merged yet); measured in the 51–62 round |
| 57 | `qwen4exp-qsa-pool-view` | model | removes the pooled-key gather, which grows by 2.7 ms from 40k to 210k, bit-identical, **off by default** (`LLAMA_QSA_POOL_VIEW=1`) |
| 58 | `qwen4exp-moe-ids-no-cont` | model | measured in the 51–62 round; only with 46 |
| 59 | `qwen4exp-hc-mix-scale-silu` | model | measured in the 51–62 round |
| 60 | `qwen4exp-moe-ffn-tail` | model | measured in the 51–62 round |
| 61 | `fuse-hc-post-rms-norm` | CUDA | measured in the 51–62 round |
| 62 | `qwen4exp-moe-cache-batch-max` | model | appending about 190 tokens to a conversation 1.56–2.20 → 0.71–1.08 s, output changes, **off by default** (`LLAMA_MOE_CACHE_BATCH_MAX=<n>`) |
| 63 | `mmvq-q8-staged-sm60` | sm_60 | LM head 1,318 → 909 µs, bit-identical, **off by default** (`GGML_CUDA_Q8_STAGED_LONG=1`); 63–74 were measured together: −19% / −21% per MTP pass at 40k / 210k with four server settings changed as well (see docs) |
| 64 | `mmvq-q8-staged-short-sm60` | sm_60 | K = 256 at two columns 11.6 → 8.0 µs, bit-identical, **off by default** (`GGML_CUDA_Q8_STAGED_SHORT=1`) |
| 65 | `fuse-scale-silu-q8-1-sm60` | sm_60 | −80 launches per graph, bit-identical, **off by default** (`GGML_CUDA_FUSE_SILU_Q8_1=1`) |
| 66 | `mmvq-q5k-staged-sm60` | sm_60 | Q5_K 2048 × 12288 at two columns 81 → 53 µs, bit-identical, **off by default** (`GGML_CUDA_Q5K_STAGED=1`) |
| 67 | `lightning-indexer-share-keys` | CUDA | two tokens against 52,000 keys 198 → 56 µs, bit-identical, **off by default** (`GGML_CUDA_INDEXER_SHARE_KEYS=1`) |
| 68 | `fuse-unary-mul-slices` | CUDA | fuses the strided output gate of a recurrent layer, bit-identical, **off by default** (`GGML_CUDA_FUSE_UNARY_MUL_SLICES=1`) |
| 69 | `fuse-gdn-pending-rows` | CUDA (delta-net) | −90 launches per graph, bit-identical, **off by default** (`GGML_CUDA_FUSE_GDN_PENDING_ROWS=1`) |
| 70 | `mtp-merge-catchup` | host | one MTP graph per pass instead of two, output changes with 46, **off by default** (`LLAMA_MTP_MERGE_CATCHUP=1`) |
| 71 | `qwen4exp-mtp-draft-vocab` | model | 15 on the `qwen4exp` MTP graph: draft 2.32 → 1.48 ms of GPU time with 80,000 tokens, **off by default** (`LLAMA_MTP_DRAFT_VOCAB`) |
| 72 | `cpu-fuse-moe-miss` | host | a layer without a cache miss 65 → 4 µs, with one 126 → 80, bit-identical, **off by default** (`GGML_CPU_FUSE_MOE_MISS=1`) |
| 73 | `moe-cache-upload-threads` | model | expert upload 0.29 → 0.19 ms with 4 threads, bit-identical, **off by default** (`LLAMA_MOE_CACHE_UPLOAD_THREADS=<n>`) |
| 74 | `moe-cache-cold-refresh` | model | first 256 tokens after a start 64–75 → 45–46 ms per pass, output changes, **off by default** (`LLAMA_MOE_CACHE_COLD=<n>`) |
| 75 | `rms-norm-launch-bounds-sm60` | pre-Volta | not a performance patch: upstream's `RMS_NORM` kernel that also writes q8_1 rows asks for more registers than a 1024-thread block has on sm_60, and a Q8_0 model failed to start |

Patches 19 and 20 are off by default. Their per-patch figures above were
measured individually on a dense model; enabling both together is worth
**+2.36% decode on a 35B-A3B MoE** (same build, toggled only by the two
environment variables: 80.82 → 82.73 t/s, prompt processing unchanged).
That is the upper bound on what leaving them off costs, but it is measured
on exactly the configuration `docs/patches.md` reports as non-deterministic
on MoE graphs, so read the hazard note there before treating it as
throughput you can ship.

Scope tags, details, kill switches and the rejected alternatives:
**[docs/patches.md](docs/patches.md)**.

## Use it

### Nix

```nix
{
  inputs.llama-cpp-p100-patches.url = "github:shinbunbun/llama-cpp-p100-patches";
}
```

Either take the ordered patch list and apply it to your own build:

```nix
llama-cpp-patched = pkgs.llama-cpp.overrideAttrs (old: {
  patches = (old.patches or [ ]) ++ inputs.llama-cpp-p100-patches.lib.patches;
});
```

or use the overlay — apply it **last**, and assume it needs a pristine `v1.2.0`
tree, because zero-fuzz patches reject against anything that has already
rewritten the same lines:

```nix
nixpkgs.overlays = [ inputs.llama-cpp-p100-patches.overlays.default ];
```

`#llama-cpp-sm60` builds it for Pascal directly. There is no binary cache, so
that is a from-source CUDA build — hours, not minutes.

nixpkgs' default `cudaCapabilities` starts at 7.5, which leaves no sm_60 code in
the binary and fails at runtime with *"named symbol not found"*. Pascal builds
need `cudaCapabilities = [ "6.0" ]` and **CUDA 12.x** — CUDA 13 dropped Pascal
code generation, so the flake pins `cudaPackages_12`.

### Without Nix

```console
$ git clone --branch v1.2.0 https://github.com/ggml-org/llama.cpp
$ cd llama.cpp
$ for p in ../llama-cpp-p100-patches/patches/*.patch; do
    patch -p1 -F0 < "$p" || { echo "FAILED: $p"; break; }
  done
```

Apply in numeric order and **keep `-F0`**. Fuzzy application is the dangerous
failure mode here: it succeeds while silently landing a hunk in the wrong place.
Stop at the first failure rather than patching onto a half-patched tree.

The set is not all-or-nothing, but you cannot pick freely either — several
patches touch the same lines and later ones build on earlier ones. Dropping one
from the middle generally means rebasing the rest.

### Rebasing onto a newer llama.cpp

1. Bump `llamaCppTag` in `nix/patches.nix` **and** the `llama-cpp-src` input
   in `flake.nix` — they are separate literals and must be changed together.
2. `nix flake check`. It fails on exactly the patches that no longer apply.
3. For each failure decide which it is: **fixed upstream** — delete the patch,
   remove its row here and its entry in `docs/patches.md`, and say so; or
   **moved** — regenerate it against the new tree.
4. Re-run `test-backend-ops` and re-measure. A patch that still applies is not
   the same as a patch that is still worth having: several of these exist only
   because of a value upstream tuned for other hardware, and upstream may have
   retuned it.
5. Land the consumers in the same change. `lib.llamaCppTag` and
   `lib.upstreamTag` are the API: a consumer that reconstructs the tag from
   `llama-cpp.version` breaks silently the moment upstream changes its version
   scheme, which is what happened at `v0.2.0`. `lib.upstreamTag` returns `null`
   for a llama-cpp fetched by `rev`, so handle that rather than interpolating it.

## Where the numbers come from

- Tesla P100-PCIE-16GB (GP100, sm_60), CUDA 12.9, driver 580.x
- Qwen3.5 9B dense and Qwen3.6 35B-A3B (256 experts, 8 active, 41 layers), Q4_1 /
  Q5_1 / IQ-series weights
- Speculative decoding via MTP, so the hot path is a width-5 verify batch
- End-to-end throughput from `llama-server` over a fixed three-prompt set, with
  a realistic sampler (temperature 0.7, top-p 0.8, top-k 20) — sampler settings
  change conclusions here by several points, see the benchmarking notes
- `llama-batched-bench -npl 5` instead, for changes that alter the output, where
  a fixed prompt set is no longer comparable
- Later measurements report a two-prompt geometric mean: one of the three
  prompts turned out to be bimodal and to carry ~90% of the variance. Entries
  that predate that change say "three prompts"

The measurement discipline this needed — thermal control, resolving effects
below the noise floor, why isolated microbenchmarks mispredicted twice, and the
fusion traps — is written up in
**[docs/benchmarking.md](docs/benchmarking.md)**. That document is probably more
reusable than the patches.

## Caveats

- Tuned for **decode**, specifically single-stream decode with a speculative
  verify batch of 2–5. Large-batch serving was not a target.
- Patches scoped to `sm_60` or `pre-Turing` change values upstream
  tuned for newer hardware, and `pre-Turing` includes Volta, which was not
  measured. Patch 07 is not gated at all. Measure before using any of them on
  Turing and later.
- `CUDA (delta-net)` patches only fire on models with a gated delta-net block
  (Qwen3-Next, Qwen3.5). Elsewhere they never fire; the only cost is the
  per-graph pattern match.
- Everything was measured on a single card, and no patch has been measured
  across several GPUs. Under `-sm tensor` patch 22 turns its decode slots off,
  since they abort the meta backend (reproduced with a meta device over one
  card). Only the default configuration has been run under `-sm tensor`; the
  opt-in patches have not been tried there.
- `nix flake check` proves that the patches apply, that nixpkgs still carries the
  tag they were generated against, and that the patched tree compiles without
  CUDA. It does not compile the CUDA sources, run llama.cpp's tests, or measure
  anything — those need the card.

## Contributing

Issues and PRs welcome. The most useful contribution is a measurement on
hardware I do not have — P40, GTX 10xx, Maxwell, or anything Turing and later —
since every non-`sm_60` scope tag here is an inference from a single GP100.

## License

MIT, matching llama.cpp. See [LICENSE](LICENSE).
Unofficial, and unaffiliated with the llama.cpp project.
