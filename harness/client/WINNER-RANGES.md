# Winner-range client and exact decoder inputs

For the saved Instruct-2507 request, build the Rust client against the release setup's generated verifier using `python3 harness/client/build-tools.py client BACKEND OUT --instruct-2507` (Cargo feature `pci-layer/instruct-2507`). The 5,000,000 RoPE profile affects the model ID and request ID. Keep the saved release's `--shard-log2 11` for all existing layer records. Set `--winner-log2 15` for five head ranges (supported range widths are log2 4 through 15). The client chooses the receipt roster from its independently held release.

Use the normal `pci-client release` flags with `--winner-vkey WINNER.verkey.bin` and, for compact verification, `--winner-recurser-vk RECURSER.json`. Enroll the actual layer guest under `--layer-vkey`. A release with only `--winner-log2` can preflight receipts before the keys exist. Production bundle verification requires an approved leaf program for each role.

Pass `--winner-scores scores.json` to `pci-client prepare`. The file contains one unsigned FP32 bit pattern per reply token (1 through 32). Each must represent a finite BF16 value. The saved request has 12 scores. The client writes `head-00000.stdin` and subsequent ranges with a ZisK frame containing `QWING001`, the ordered little-endian (token ID, score bits) pairs and the head record. The guest checks each in-range row against the common score, including the lowest-token-ID tie rule. The client checks the entire vocabulary partition, each range's exact seen mask, the common scores and reply IDs, and the link to the final layer output.

Use `assemble`, `check-prepared`, and `verify` as for the original bundle. Use `proof --kind winner-range` for one leaf. For compact proofs, set `PCI_WINNER_RANGE=1` when running `pci-aggregate-host EMBED.elf LAYER.elf WINNER.elf --work WORK OUT`. Enroll the recurser key independently from this exact setup with the ordered programs embed (0), layer (1), winner (2). The winner normalization circuit hashes the selected program index with the eight digest words. Supply that pinned key with `verify-compact --recurser-vk`.

## Decoder packer

From the repository root, build the packer with `cargo build --locked --release --manifest-path harness/negation-decoder/Cargo.toml --bin pack`. For a saved request, use its `inputs/layerNN.v1.stdin` files.

```sh
pack "$CASE/inputs/layer00.v1.stdin" "$OUT/layer00.stdin" ebeeeee --check
pack "$CASE/inputs/layer01.v1.stdin" "$OUT/layer01.stdin" exact --check
```

The seven positions select Q, K, V, O, gate, up and down. The first example requests batching for K. The second creates a hardlink on the same filesystem. Both require a new output path. For exact-only runs, the guest can also read the original framed file directly. ZisK strips its outer frame, leaving the bare PCILAYR1 record for the exact callback. The archived hinted decoder uses a different payload and ELF.

With `--check`, the packer executes the guest's certificate checker with the native `pci_layer::project_batch_bf16` exact callback and compares its receipt digest with the exact layer outcome before writing the packet. Successful stdout JSON includes `digest` as lowercase hex and `checked: true`. Compare it with the saved `layerNN.digest` to check the model profile and record against the archived execution. Use `--check-soft` for a slower replay of the guest's dot-f8 kernel using the software syscall backend. The guest uses the same kernel with the ZisK syscall backend.

Build the guest using the pinned ZisK toolchain and the linker script from the f8-guests manifest's ZisK revision:

```sh
RUSTFLAGS="-C link-arg=-T$ZISK_LINKER_SCRIPT" cargo +zisk build --locked --release \
  --manifest-path harness/f8-guests/Cargo.toml --features negation \
  --target riscv64ima-zisk-zkvm-elf --bin layer-negation
```

Derive the program verification key from this ELF using the enrolled proving setup. The ELF SHA-256 identifies the binary and the program verification key authenticates its proof. Native checked packing and emulator digest comparisons exercise the arithmetic before proving. Proof acceptance requires the leaf proofs or the pinned winner aggregate.
