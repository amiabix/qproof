# Proving a greedy Qwen reply

For a public prompt, model release, decoding policy and prediction window, the claim is that the supplied token IDs are the unique greedy continuation under the release's lowest-ID tie rule. If another reply first differed at prediction j, both replies would have the same prefix there. Causal decoding would produce the same hidden state and the same greedy winner. The vocabulary check rules out that first difference. The client also enforces the first stop token or the requested reply-length limit.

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

Use an absolute PCI_CLIENT path. ZISKEMU selects the emulator. The seven letters select exact (e) or batch (b) for Q, K, V, O, gate, up and down. This example batches K. The packer checks each decoder receipt against the saved native result. If the frozen run contains an embedding proof, preparation verifies its release role and digest and reuses it on success. Preparing once lets workers share the same packet files. For an already checked packet cache, set PREPARED_LAYERS to the folder with layerNN.stdin and layerNN.json, and pass prepared in place of the seven letters. Keep hardlinked source inputs immutable.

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
