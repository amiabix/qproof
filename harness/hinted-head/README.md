# Frozen shard 0 head benchmark

On frozen shard 0 (39 positions, 12 predictions, 2,048 rows, 2,560 columns), the production checked hints reduced emulator TOTAL by **17.16%** and steps by **19.98%** against the deployed head. The same-ELF all-zero control isolates a **17.18%** cost reduction from the hint values. All three runs executed 24,576 dot_f8 calls. The hinted stdin grew by 49,160 bytes, including count and padding.

| Receipt guest | Steps | ziskemu -X TOTAL |
|---|---:|---:|
| Deployed head-batched | 2,877,485,023 | 265,740,135,877 |
| Hinted ELF with all-zero hints | 2,877,804,677 | 265,776,900,148 |
| Hinted ELF with layer encoder hints | 2,302,487,239 | 220,129,504,321 |

The Rust encoder emitted 21,110 nonzero hints and 3,466 zero hints. All 24,576 native logit bit patterns matched individually. The deployed and candidate guest diagnostics matched on SHA-256 of the complete logit array, `20efe7aa64607497440860ea233db250f4b977274fa21d69e223f89d0d3b2d13`. The receipt outputs matched across all 256 ABI bytes, with digest `6da821cdd383db540fbd5b4b9b5f757a8c7f8726fb152ebe6fe3c1045cc25a6c`. A well-framed input with one missing hint trapped before projection. Both production encoder unit tests passed. Measurements cover CPU emulation only.

The Rust guest reads the same hint envelope as the layer guest. A little-endian u32 count precedes the u16 hints and the original head record. There is one hint per (weight row, prediction) in that order. The guest reverses the hints for the production kernel's stack and checks exact consumption. The original head stage authenticates the matrix and computes the receipt. The production kernel calls `certified_bf16` for nonzero hints and replays the ordered lane accumulation when certification fails or the hint is zero.

The Rust preparer uses the layer encoder's private hint function at compile time. It computes the normalized activations and reference logits through the head stage, then decodes the envelope and compares each native hinted logit by its FP32 bits. It also checks the receipt before writing the framed stdin. The production source is a read-only path dependency. This isolated checkout expects the existing `qwen-bf16-rmsnorm/Qproof` tree at the relative paths in Cargo.toml.

## Reproduction

Run from the worktree root with the frozen deployed ELF and stdin in `target/head-bench/production.elf` and `target/head-bench/shard0.stdin`. The local benchmark used Apple M4 Pro, rustc +zisk 1.94.0-dev, ziskemu 1.4.0-alpha (5f02b3f), and cost report version 2. The guest uses the same ZisK syscall crate revision as the production guest, 03acd848.

```sh
set -eu
d="$PWD/target/head-bench"
manifest=harness/hinted-head/Cargo.toml
export CARGO_TARGET_DIR="$d/checked-build"
cargo run --release --locked --manifest-path "$manifest" --bin prepare-head -- "$d/shard0.stdin" "$d/checked.stdin"
cargo test --locked --manifest-path "$manifest" --bin prepare-head

export CARGO_TARGET_DIR="$d/checked-guest"
export RUSTFLAGS="-C link-arg=-T$HOME/.cargo/git/checkouts/zisk-b0058c1806497442/03acd84/ziskbuild/zisk_linker_script.ld"
target=riscv64ima-zisk-zkvm-elf
cargo +zisk build --release --locked --manifest-path "$manifest" --target "$target" --bin head-hinted
cp "$CARGO_TARGET_DIR/$target/release/head-hinted" "$d/checked.elf"
cargo +zisk build --release --locked --manifest-path "$manifest" --target "$target" --bin head-hinted --features logit-parity
cp "$CARGO_TARGET_DIR/$target/release/head-hinted" "$d/checked-logits.elf"

emu="$HOME/Work/worktrees/zisk-dot-f8-sm/target/release/ziskemu"
for arm in production checked checked-logits; do
    input=checked
    if [ "$arm" = production ]; then input=shard0; fi
    "$emu" -e "$d/$arm.elf" -i "$d/$input.stdin" -o "$d/$arm.out" --max-input-mem 32000000 -n 10000000000 -X > "$d/$arm.log"
done
cmp "$d/production.out" "$d/checked.out"
cmp "$d/production-logits.out" "$d/checked-logits.out"
```

The deployed receipt ELF commits only the receipt. For an independent check of every output bit, the scratch diagnostic `target/head-bench/production_logits.py` verifies the deployed ELF hash, then instruments its success path after head execution to hash the complete returned logit vector. It hashes the 98,304 bytes in position-major order. The diagnostic ELF and its output are retained beside the unmodified deployed ELF. Only the normal receipt-committing binaries contribute to the cost comparison.

## Artifact hashes

| File or read-only input | SHA-256 |
|---|---|
| Frozen shard-0 stdin | `74862ed900169c354a159f3a493791cf18d73d4582e9ed038dcbd99953ec10f0` |
| Hinted stdin | `70cc32f84e4f6a48ef2331793e6c6ae2340dae7d75d9557ef9abe1ce6a5804e5` |
| Deployed head ELF | `4c9fa81fb0a1ce9ad92a68f56350b53bdf8ed91cb7134f8bb44b49849a303849` |
| Hinted head ELF | `b64c88bfdbdbb242649b2bcd5b183c1dbcdf96bcee45f016049c21650699cc9b` |
| Production dotf8 source | `f840de4d75047f9345486a12ca2d3ade53f7e8900ca75a109197b612106c1985` |
| Production Rust encoder source | `83fe7e43b9f15cda1711b18a94044e8b43eeae2fd431dc70758f27620cc94d14` |
