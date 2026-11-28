# Proving a greedy Qwen reply

For a public prompt, model release, decoding policy and prediction window, the claim is that the supplied token IDs are the unique greedy continuation under the release's lowest-ID tie rule. If another reply first differed at prediction j, both replies would have the same prefix there. Causal decoding would produce the same hidden state and the same greedy winner. The vocabulary check rules out that first difference. The client also enforces the first stop token or the requested reply-length limit.

The saved request uses 42 leaves. Its prepared receipts pass the client checks. The experimental [two-layer guest](#losslessly-packed-decoder-pairs) would reduce this to 24 leaves. Its first GPU proof exhausted the memory planner, so the coordinator continues to schedule one decoder per leaf.

## What the verifier checks

| Stage | Saved request | Evidence |
|---|---:|---|
| Embedding | 1 leaf | The request and the proposed continuation determine the teacher-forced input positions. The authenticated embeddings produce the first activation root. |
| Decoder | 36 leaves | Each layer authenticates its weights, starts from the preceding activation root, and commits its output root. Seven projections can independently use the exact kernel or verified integer products with a rounding bound and exact fallback. |
| Vocabulary | 5 leaves | Every range starts from the same last-layer root and the same proposed winner IDs and scores. The range containing a winner checks its exact score. Every competing row is either ruled out by a conservative bound or compared exactly, including ties. |
| Final check | 1 aggregate | The client checks coverage, range order, prediction window, seen masks and activation links. The role-bound recurser commits the ordered leaf digests. The client reloads the final proof under the independently enrolled key. |

For the 39-position request there are 12 predictions and 151,936 vocabulary entries. Four ranges contain 32,768 entries each and the fifth contains 20,864. This layout saves 70 leaf proofs relative to the 75-shard head. Every vocabulary row is still covered. Decoder certificates currently use one signed 22-bit integer product matrix per selected projection and two Goldilocks random-vector checks. This is the signed-product experiment, distinct from the earlier four-matrix reference. An inconclusive rounding bound uses the pinned dot for that output. Unsupported batch operands reject the packet; it can be repacked in exact mode.

### Why keep the decoder split?

Ruling out competitors reduces work at the head. It still requires the hidden state computed from the prompt and prefix. The saved request uses about 193 MiB per decoder input against a 256 MiB emulator input limit. Combining two layers with their full weight records exceeds that limit. A single head input would also require about 742 MiB of BF16 rows alone. The five-range layout keeps the largest head payload under 161 MiB. Workers can prove all prepared leaves independently because the client verifies the activation links at the join.

## Running the harness

Build the Rust coordinator, decoder packer and winner packer from the repository root.

```sh
cargo build --locked --release --manifest-path harness/full-reply/Cargo.toml
cargo build --locked --release --manifest-path harness/negation-decoder/Cargo.toml --bin pack
cargo build --locked --release --manifest-path harness/winner-range/Cargo.toml --bin pack-winner
export DECODER_PACK="$PWD/harness/negation-decoder/target/release/pack"
export WINNER_PACK="$PWD/harness/winner-range/target/release/pack-winner"
runner="$PWD/harness/full-reply/target/release/qproof-reply"
```

Use the frozen request directory with its request.json, wide run manifest, embedding input, decoder records and head shards. Supply three matching ELFs named embed, layer and head. Use the existing embedding ELF, the Instruct layer-negation ELF and the qwen-winner-range ELF. Build the latter two against the pinned dot_f8-enabled toolchain and linker script. The client build and release enrollment are described in [the client instructions](../client/WINNER-RANGES.md).

```sh
"$runner" prepare "$CASE" "$WORK" "$RELEASE" "$ELFS" ebeeeee 15
"$runner" check "$WORK" "$RELEASE" "$CASE/request.json"
"$runner" emulate "$WORK" head-00000
```

Use an absolute PCI_CLIENT path. ZISKEMU selects the emulator. The seven letters select exact (e) or batch (b) for Q, K, V, O, gate, up and down. This example batches K. The packer checks each decoder receipt against the saved native result. If the frozen run contains an embedding proof, preparation verifies its release role and digest and reuses it on success. Preparing once lets workers share the same packet files. For an already checked packet cache, set PREPARED_LAYERS to the folder with layerNN.stdin and layerNN.json, and pass prepared in place of the seven letters. New packer sidecars include the SHA-256 of the framed input. Preparation checks that hash before publishing a cached packet. For older sidecars it uses DECODER_PACK to replay the packet and compare its receipt. Keep hardlinked source inputs immutable.

On the proving host, set PROVE_CHILD to the absolute path of harness/f8-guests/prove-child.sh. Configure PROVER, PROVING_KEY, ZISK_HOME and AGGREGATE_HOST for the same backend. Set PCI_RECURSION_CIRCUITS to the absolute path of harness/client/recursion/circuits. Use program-setup to enroll the exact three program keys. Generate the winner recurser key independently before running workers:

```sh
PCI_WINNER_RANGE=1 "$AGGREGATE_HOST" "$ELFS/embed" "$ELFS/layer" "$ELFS/head" --setup-only -- "$KEYDIR"
```

Check the three program-setup keys against their respective release roles and derive the recurser from exactly those ELFs in embedding, layer, head order. Enroll that recurser key in the trusted release and use the same release for each worker. For one host, run the complete pipeline:

```sh
"$runner" prove "$WORK" "$RELEASE" "$CASE/request.json" "$KEYDIR/recurser.verkey.json"
```

For multiple workers, assign distinct names from WORK/roster to the leaf command on shared storage. All leaf packets are ready before proving starts. Finish after the workers publish their verified proofs:

```sh
"$runner" leaf "$WORK" "$RELEASE" "$CASE/request.json" "$LEAF"
"$runner" finish "$WORK" "$RELEASE" "$CASE/request.json" "$KEYDIR/recurser.verkey.json"
```

A release with empty winner keys can check prepared receipts. GPU acceptance requires the new leaf keys, the role-bound recurser key, verified child proofs and a reloaded aggregate. Job count alone does not predict wall time or peak memory.

## Frozen request validation

The 39-position, 12-prediction request produced all 42 expected receipt digests. All 36 decoder digests matched the archived layer records in native execution with K batched and the other projections exact. A separate native run checked all seven batched projections across all 36 layers. ZisK emulator execution matched the embedding and all five winner-range public outputs. The package reused the independently verified saved embedding proof.

| Winner range | ZisK emulator steps | Emulator cost |
|---:|---:|---:|
| 0 | 2,833,222,305 | 338,508,019,937 |
| 1 | 2,481,908,816 | 306,180,225,371 |
| 2 | 2,400,358,658 | 298,661,556,932 |
| 3 | 2,325,357,254 | 291,723,361,817 |
| 4 | 1,461,267,724 | 184,371,700,996 |

The packer derives candidate scores from the saved native head results. An incorrect candidate fails guest verification. The GPU proof time, planner capacity and final recursive proof for this layout have yet to be measured.

## Experimental decoder groups

The `decoder-group` guest checks either two or nine consecutive layers of the same prepared request. It authenticates each layer through the existing decoder checker, requires an aligned first index and checks each output root against the next input root. Its public output is SHA-256 of the ASCII tag `qproof/decoder-group/v1`, the width as one byte, and the ordered 32-byte layer receipt digests. A client accepting group proofs must independently derive each expected digest from its checked layer roster and enroll the group program and corresponding recurser. The production coordinator still schedules 36 decoder leaves.

| Layers per guest | Decoder leaves | All leaves including embedding and five head ranges | Input per decoder guest at 39 positions, K batched |
|---:|---:|---:|---:|
| 1 | 36 | 42 | 193.20 MiB |
| 2 | 18 | 24 | 386.39 MiB |
| 9 | 4 | 10 | 1,738.76 MiB |

On the frozen 39-position request, native execution matched all 18 expected pair digests and all four expected nine-layer group digests. Skipping a layer or starting at a misaligned index rejected. The grouped guest compiled for ZisK, and its native entry point matched the independently computed first pair digest. Grouped GPU proofs and the grouped client/recursion path remain open.

The packet sizes come from the prepared inputs. In the pinned ZisK fork, the input window is 2 GiB and the guest RAM region is 512 MiB. The guest reads input frames directly from that window. Temporary buffers use guest RAM and the default bump allocator retains their space. The prover also needs memory-tracking slots. Each limit needs its own measurement.

To reproduce the native cross-check on both partitions, run from the repository root:

```sh
QPROOF_WORK="$WORK" cargo test --locked --release \
  --manifest-path harness/negation-decoder/Cargo.toml --test groups -- --ignored --nocapture
```

Build the grouped ELF with the same toolchain, linker script and negation feature as layer-negation, using `--bin decoder-group`. Its input begins with one normal framed byte (2 or 9), followed by that many existing framed packets. To assemble the first two-layer input, use Bash:

```sh
{ printf '\001\000\000\000\000\000\000\000\002\000\000\000\000\000\000\000'
  cat "$WORK"/inputs/layer{00,01}.stdin
} > pair.stdin
```

The group experiment retains the per-layer weight checks, intermediate activation commitments and projection arithmetic. It targets the repeated cost of starting and finishing leaf proofs. Compare two single-layer proofs with one paired proof on the same backend before adopting wider groups. Record verified wall time, peak guest heap and the busiest memory-counter worker's slot usage.

### CPU planner capacity at the pinned revision

The frozen record contains 201,861,632 bytes of contiguous BF16 weights per layer across eleven tensors. Each is hashed in full. In ZisK revision `03acd848`, the CPU planner allocates a 128-byte block on the first access to each distinct aligned eight-byte address. Address bits 3 and 4 divide consecutive words evenly among four workers. The configured 6 GiB pool has 12,582,911 usable blocks per worker. Sources in the pinned ZisK tree are `state-machines/mem-cpp/cpp/mem_counter.cpp` (incr_counter) and `mem_config.hpp` (ADDR_MASK, MAX_SLOT_GB and ADDR_SLOTS).

| Layers in guest | Minimum blocks per worker for weights | Minimum slot storage for weights across workers |
|---:|---:|---:|
| 1 | 6,308,176 | 3.01 GiB |
| 2 | 12,616,352 | 6.02 GiB |
| 9 | 56,773,584 | 27.07 GiB |

These lower bounds follow from distinct addresses in the concatenated frames, before activations, code or addresses tracked across multiple chunks. **Two- and nine-layer inputs exceed the default CPU planner's capacity.** A larger input limit alone cannot resolve that. A higher-capacity planner or the GPU planner needs its own measurements. A different experiment could stream authenticated weights in tiles through reused guest addresses. That would require proving how the input enters memory and measuring how many additional blocks repeated touches across chunks consume.

A separate full-decoder native survey of the 39-position request found that batch certificates settled 85.94B of 141.70B projection FMAs by weight (60.65%). Only 730,542 of 3,594,240 down-projection outputs certified. Selective batching and exact down projection are candidates for reducing the work *within* a group. Certificate verification consumes guest steps itself. This coverage does not measure a proof speedup.

### Can a polynomial or a winner margin reduce decoder work?

Native experiments on the saved 39-position request gave three results.

* A polynomial sum-check represented the 39,936 encoded integer dot products of layer 0's K projection in 12 quadratic rounds. The honest calculation passed and changing one sum by one failed. The diagnostic uses a fixed challenge tape and reads the inputs to check the terminal evaluations. A deployed protocol would need binding commitments, authenticated openings and verifier challenges. Ordered FP32 accumulation is a separate obligation. For example, one lane accumulating the three products 16,777,216, 1 and −16,777,216 rounds to zero, while their integer sum is one.
* Across all seven projections in all 36 layers, exact fallback covered 12,858,878 of 43,130,880 output pairs. The union of rows touched by those pairs contained 7,104,575,488 of 7,266,631,680 projection weight bytes. The percentages use different denominators. The row count measures the footprint of the existing replay algorithm.
* With the recorded input to the final layer, the native winner-margin diagnostic bounded the last down projection, residual, final normalization and vocabulary comparison. Refining 16 down-projection coordinates at prediction nine left one unresolved rival. Refining 32 cleared every rival across all 12 predictions. Substituting the archived wrong token at prediction nine with the same budget left 552 rivals unresolved. This diagnostic still reads the weights and assumes the upstream activations. A full proof must authenticate both and link the preceding computation.

![Measured replay footprint by decoder layer and unresolved rivals at each tested refinement budget](decoder-curves.png)

To replay the first two experiments, point PCI_RECORD_DIR at the archived projection captures and QPROOF_WORK at the prepared request package, then run
`cargo test --release --manifest-path harness/negation-decoder/Cargo.toml --lib -- --ignored --nocapture`
with both variables exported. The two test names are `matrix_sumcheck::layer_zero_key_projection` and `fallback_rows::frozen_request`. The final-layer experiment uses the native decoder-tail diagnostic with arguments `RUN_DIR batch22 all 32 8`.

### Losslessly packed decoder pairs

The experimental `decoder-pair` guest runs two consecutive layers with the pinned exact kernel. Its public digest uses the same two ordered layer receipts as the raw grouped guest. The scheduled 42-leaf roster still uses the single-layer program. Using paired proofs in an aggregate requires enrolling the pair program and recurser and checking the complete 18-pair roster.

`pack-pair` accepts two prepared decoder packets or two framed v1 layer records. It retains the first input activation and passes the first output directly into the second layer. For each projection it encodes the 15 most frequent BF16 exponents in four bits, with a literal escape. The guest decodes 16 rows at a time into a reused 304 KiB buffer and hashes the original BF16 bytes as it computes. Each tensor hash contributes to the original per-layer weight root.

```sh
cargo run --release --locked --manifest-path harness/negation-decoder/Cargo.toml --bin pack-pair -- \
  "$WORK/inputs/layer00.stdin" "$WORK/inputs/layer01.stdin" pair.stdin
```

Run the full-size parity and mutation test with `cargo test --release --locked --manifest-path harness/negation-decoder/Cargo.toml --test paired -- --ignored`. The smaller block-decoder regression runs in the default suite.

Packing alone skips inference. Add `--check` for a standalone comparison against the raw pair. If a checked request package already supplies both receipt digests, derive the expected public digest from those receipts as described above and compare the guest output with it.

Native replay of all 18 packed pairs matched the receipt digests for all 36 layers on the frozen request.

For layers 0 and 1 of the frozen 39-position request, the packed input is 303,288,056 bytes (289.24 MiB). The existing K-batched raw pair is 405,161,392 bytes (386.39 MiB). The packed and raw guests can have different execution costs because the packed guest computes all seven projections exactly. Both input formats exceed a 256 MiB input setting.

On the first pair, raw and packed ASM execution both returned `7498e880fb9648e8db56906325d6118a72e956b4d194a51bddb2ed564c3b1504`, derived independently from the two frozen layer digests. The raw K-batched guest took 347.73 seconds and the packed exact guest took 350.31 seconds on the same host, one run each. A native counting allocator recorded 48,002,289 bytes of cumulative allocations inside the packed pair with the software dot backend, excluding the input packet. This measures allocation requests, not prover memory or memory-planner slots.

On Omarchy's RTX 4080 Laptop, the packed GPU proof attempt was killed at the benchmark's 12 GiB host-memory cap during ASM service startup, after prover warm-up. The run produced no proof or measured planner peak. This cap is a property of the benchmark host. It does not establish the memory requirement of a verified pair.

The November 28 RunPod L40S trial of the pair implementation at `f558e0c` used the same packed input and a 116 GiB host-memory limit. GPU warm-up and ASM service startup completed. During minimal-trace generation the GPU planner exceeded its 16,384-chunk limit and routed later chunks to the CPU. The run ended when CPU memory-counter worker 3 exhausted its slots. The 58 GiB shared-memory filesystem was also full, and the host recorded zero OOM kills. This trial produced zero verified decoder pairs. The 24-leaf layout remains experimental.
