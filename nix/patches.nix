# The patch set, in application order.
#
# Order matters: several patches touch the same files, and later ones build on
# earlier ones (for example 09 reinterprets a value that 02 introduced).
#
# `llamaCppTag` is the upstream tag the patches are generated against.  They
# apply at zero fuzz and zero offset on that tag; `nix flake check` verifies
# that, and that this list matches the contents of patches/.
{
  # Keep in sync with inputs.llama-cpp-src.url in flake.nix -- flake inputs must
  # be literals, so the tag cannot be shared between the two.
  llamaCppTag = "v1.1.0";

  patches = [
    ../patches/01-vmad-dp4a-sm60.patch
    ../patches/02-mmvq-rows-per-block-sm60.patch
    ../patches/04-concat-non-cont-flat.patch
    ../patches/05-mmvf-f32-pascal.patch
    ../patches/07-mmvq-moe-rows-sm60.patch
    ../patches/09-mmvq-nwarps-small-k-sm60.patch
    ../patches/10-mmvq-q8-1-activation-cache.patch
    ../patches/11-penalties-direct.patch
    ../patches/12-mmvq-f16-sm60.patch
    ../patches/13-sampler-prefilter.patch
    ../patches/14-getrows-narrow-rows.patch
    ../patches/15-mtp-draft-vocab.patch
    ../patches/16-cpy-fastdiv.patch
    ../patches/19-fuse-pre-add-rms-norm.patch
    ../patches/20-fuse-add-unary-mul.patch
    ../patches/21-sched-reset-lazy.patch
    ../patches/22-decode-sched-slots.patch
    ../patches/23-fuse-gdn-beta-sigmoid.patch
    ../patches/24-fuse-gdn-state-gather.patch
    ../patches/25-gdn-gather-single-snapshot.patch
    ../patches/27-fuse-concat-gather.patch
    ../patches/28-top-k-partial.patch
    ../patches/29-mmvq-iq3xxs-grid-smem.patch
    ../patches/30-mmvq-ksigns-smem.patch
    ../patches/31-fattn-f16-kv-chunk.patch
    ../patches/32-sched-split-prefetch.patch
    ../patches/33-sched-weight-prefetch.patch
    ../patches/34-mul-mat-id-negative-ids.patch
    ../patches/35-mmvq-mmid-batch-cap.patch
    ../patches/36-mmvq-chunk-large-batch.patch
    ../patches/37-getrows-narrow-batched.patch
    ../patches/38-getrows-q4-0-block.patch
    ../patches/39-gdn-lanes-per-column.patch
    ../patches/40-mmq-iq4-nl-threads.patch
    ../patches/41-top-k-radix-select.patch
    ../patches/42-qwen4exp-hc-exact.patch
    ../patches/45-qwen4exp-qsa-sparse-gather.patch
    ../patches/46-qwen4exp-moe-expert-cache.patch
    ../patches/47-sched-split-inputs-cap.patch
    ../patches/49-qwen4-35b-a3b-backport.patch
    ../patches/50-qwen3-coder-empty-string-arg.patch
    ../patches/51-fuse-hc-post-sigmoid.patch
    ../patches/52-topk-moe-norm-bias.patch
    ../patches/53-rs-read-in-place.patch
    ../patches/54-fuse-gdn-conv-state-prologue.patch
    ../patches/55-top-k-iota-single-row.patch
    ../patches/56-top-k-warp.patch
    ../patches/57-qwen4exp-qsa-pool-view.patch
    ../patches/58-qwen4exp-moe-ids-no-cont.patch
    ../patches/59-qwen4exp-hc-mix-scale-silu.patch
    ../patches/60-qwen4exp-moe-ffn-tail.patch
    ../patches/61-fuse-hc-post-rms-norm.patch
    ../patches/62-qwen4exp-moe-cache-batch-max.patch
    ../patches/63-mmvq-q8-staged-sm60.patch
    ../patches/64-mmvq-q8-staged-short-sm60.patch
    ../patches/65-fuse-scale-silu-q8-1-sm60.patch
    ../patches/66-mmvq-q5k-staged-sm60.patch
    ../patches/67-lightning-indexer-share-keys.patch
    ../patches/68-fuse-unary-mul-slices.patch
    ../patches/69-fuse-gdn-pending-rows.patch
    ../patches/70-mtp-merge-catchup.patch
    ../patches/71-qwen4exp-mtp-draft-vocab.patch
    ../patches/72-cpu-fuse-moe-miss.patch
    ../patches/73-moe-cache-upload-threads.patch
    ../patches/74-moe-cache-cold-refresh.patch
  ];
}
