//! Lossless decoder pair: two consecutive layers in one guest, every projection exact.
//! The BF16 projection weights arrive losslessly packed and are decoded [`BLOCK_ROWS`]
//! rows at a time into one reused scratch block, hashed there and projected from there;
//! no matrix is reassembled. Tensor digests cover the decoded BF16 bytes, so each layer's
//! receipt equals the legacy one and the public output is the width-2
//! [`execute_group`](crate::execute_group) digest.
//!
//! Input frames (ZisK framing): [`PAIR_MAGIC`], then per layer: the record's first
//! `pci_layer::FIXED` bytes; the input activation (first layer only: the second layer
//! reads the first one's output); the four norm tensors raw in `pci_layer::NORMS` order,
//! concatenated; the seven projections packed, in q, k, v, o, gate, up, down order.
//!
//! Packed tensor of n BF16 weights `w`: 16 bytes holding the exponents of codes 0..14
//! and a zero byte; n low bytes `(w >> 8 & 0x80) | (w & 0x7f)`; n / 2 code bytes (the
//! even column in the low nibble), where code 15 takes the next exception byte as the
//! exponent; the exception bytes, all of them consumed.
use super::{Boundary, Result, boundary, group};
use pci_dotf8::{DotF8, Kernel, Prepared};
use pci_layer::{FIXED, NORMS, PROJECTIONS, Sha, TENSOR_LEN};
use qwen_common::bf16_value;

pub const PAIR_MAGIC: &[u8; 8] = b"PCIPAIR1";
/// The paired guest commits exactly two layer receipts.
const WIDTH: u8 = 2;
/// Divides every projection's row count.
const BLOCK_ROWS: usize = 16;
const MAX_COLS: usize = 9728;
const SHA256_INIT: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// SHA-256 compression of whole 64-byte blocks, 8-byte aligned, into the state.
pub type Compress = fn(&mut [u32; 8], &[u8]);

/// [`Compress`] in software.
pub fn compress_soft(state: &mut [u32; 8], blocks: &[u8]) {
    for b in blocks.chunks_exact(64) {
        sha2::compress256(state, &[<[u8; 64]>::try_from(b).unwrap().into()]);
    }
}

/// Check one aligned decoder pair from `next` frames; returns the group digest.
pub fn execute_pair<B: AsRef<[u8]>, D: DotF8>(
    mut next: impl FnMut() -> B,
    sha: Sha,
    compress: Compress,
    kernel: &mut Kernel<D>,
) -> Result<[u8; 32]> {
    if next().as_ref() != PAIR_MAGIC {
        return Err("pair magic");
    }
    // The only weight buffer; u64 words keep it aligned for `compress`.
    let mut scratch = vec![0u64; BLOCK_ROWS * MAX_COLS / 4];
    let mut previous: Option<Vec<u8>> = None;
    group(
        WIDTH,
        || -> Result<Boundary> {
            let fixed = next();
            let frame_is_first = previous.is_none();
            let (owned, frame);
            let x: &[u8] = match previous.take() {
                Some(v) => {
                    owned = v;
                    &owned
                }
                None => {
                    frame = next();
                    frame.as_ref()
                }
            };
            let norms_frame = next();
            let mut rest = norms_frame.as_ref();
            let mut norms = [&rest[..0]; 4];
            for (n, k) in norms.iter_mut().zip(NORMS) {
                *n = super::take(&mut rest, 2 * TENSOR_LEN[k])?;
            }
            if !rest.is_empty() {
                return Err("norm frame");
            }
            let fixed = fixed.as_ref();
            let outcome = pci_layer::execute_streamed(
                fixed,
                x,
                norms,
                sha,
                &mut |members, x, cols, outs, digests| {
                    let xb: Vec<u32> = x.iter().map(|&v| bf16_value(f32::from_bits(v)).to_bits()).collect();
                    let x = Prepared::bf16(&xb, cols);
                    for ((&m, out), d) in members.iter().zip(outs.iter_mut()).zip(digests) {
                        let rows = PROJECTIONS[m].1;
                        *d = project_packed(next().as_ref(), rows, &x, out, &mut scratch, compress, kernel)?;
                    }
                    Ok(())
                },
            )?;
            if frame_is_first {
                previous = Some(outcome.output.iter().flat_map(|v| v.to_le_bytes()).collect());
            }
            Ok(boundary(fixed, outcome))
        },
        sha,
    )
}

/// Decode a packed `rows x x.cols()` matrix block by block into `scratch`, project each
/// block into its rows of `out` (`positions x rows`); returns SHA-256 of the decoded bytes.
fn project_packed<D: DotF8>(
    packed: &[u8],
    rows: usize,
    x: &Prepared,
    out: &mut [f32],
    scratch: &mut [u64],
    compress: Compress,
    kernel: &mut Kernel<D>,
) -> Result<[u8; 32]> {
    let n = rows * x.cols();
    let mut src = packed;
    let table = super::take(&mut src, 16)?;
    let low = super::take(&mut src, n)?;
    let codes = super::take(&mut src, n / 2)?;
    let mut exceptions = src;
    if table[15] != 0 {
        return Err("packed tensor");
    }
    let block_len = BLOCK_ROWS * x.cols();
    assert!(4 * scratch.len() >= block_len && (2 * x.cols()) % 64 == 0, "scratch");
    // SAFETY: u64 to bytes reinterpretation of the same memory.
    let bytes = unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<u8>(), 2 * block_len) };
    let mut state = SHA256_INIT;
    for (b, (low, codes)) in low.chunks(block_len).zip(codes.chunks(block_len / 2)).enumerate() {
        let block = &mut bytes[..2 * low.len()];
        for ((&c, l), o) in codes.iter().zip(low.chunks_exact(2)).zip(block.chunks_exact_mut(4)) {
            for (j, (&l, o)) in l.iter().zip(o.chunks_exact_mut(2)).enumerate() {
                let e = match (c >> (4 * j)) & 15 {
                    15 => {
                        let (&e, rest) = exceptions.split_first().ok_or("packed tensor")?;
                        exceptions = rest;
                        e
                    }
                    code => table[code as usize],
                };
                let w = u16::from(l & 0x80) << 8 | u16::from(e) << 7 | u16::from(l & 0x7f);
                o.copy_from_slice(&w.to_le_bytes());
            }
        }
        compress(&mut state, block);
        kernel.project_rows_bf16(x, block, &mut out[b * BLOCK_ROWS..], rows);
    }
    if !exceptions.is_empty() {
        return Err("packed tensor");
    }
    // The length is a whole number of blocks: the padding is one block.
    let mut pad = [0u64; 8];
    pad[0] = 0x80u64.to_le();
    pad[7] = (8 * 2 * n as u64).to_be();
    // SAFETY: as above.
    compress(&mut state, unsafe { std::slice::from_raw_parts(pad.as_ptr().cast::<u8>(), 64) });
    let mut digest = [0; 32];
    for (d, s) in digest.chunks_exact_mut(4).zip(state) {
        d.copy_from_slice(&s.to_be_bytes());
    }
    Ok(digest)
}

/// Append one ZisK input frame.
fn frame(out: &mut Vec<u8>, data: &[u8]) {
    out.extend((data.len() as u64).to_le_bytes());
    out.extend(data);
    out.resize(out.len().next_multiple_of(8), 0);
}

/// One ZisK input frame from the front of `src`, zero padding checked.
pub fn next_frame<'a>(src: &mut &'a [u8]) -> Result<&'a [u8]> {
    let len = u64::from_le_bytes(super::take(src, 8)?.try_into().unwrap());
    let len = usize::try_from(len).map_err(|_| "frame length")?;
    let data = super::take(src, len)?;
    if super::take(src, (8 - len % 8) % 8)?.iter().any(|&b| b != 0) {
        return Err("frame padding");
    }
    Ok(data)
}

fn pack_tensor(out: &mut Vec<u8>, bf16: &[u8]) {
    // BF16 exponents straddle the two bytes. Scan the input in place so packing
    // the down projection does not allocate another matrix or one code per weight.
    let words = bf16.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let exponent = |w: u16| usize::from((w >> 7) & 255);
    let mut counts = [0usize; 256];
    for w in words.clone() {
        counts[exponent(w)] += 1;
    }
    let mut table: Vec<u8> = (0..=255).collect();
    table.sort_by_key(|&e| std::cmp::Reverse(counts[usize::from(e)]));
    let mut code = [15u8; 256];
    for (i, &e) in table[..15].iter().enumerate() {
        code[usize::from(e)] = i as u8;
    }
    let exceptions: usize = table[15..].iter().map(|&e| counts[usize::from(e)]).sum();
    let len = 16 + words.len() + words.len() / 2 + exceptions;
    out.reserve(8 + len.next_multiple_of(8));
    out.extend((len as u64).to_le_bytes());
    out.extend_from_slice(&table[..15]);
    out.push(0);
    out.extend(words.clone().map(|w| (w >> 8 & 0x80) as u8 | (w & 0x7f) as u8));
    for pair in bf16.chunks_exact(4) {
        let lo = u16::from_le_bytes([pair[0], pair[1]]);
        let hi = u16::from_le_bytes([pair[2], pair[3]]);
        out.push(code[exponent(lo)] | (code[exponent(hi)] << 4));
    }
    out.extend(words.map(exponent).filter(|&e| code[e] == 15).map(|e| e as u8));
    out.resize(out.len().next_multiple_of(8), 0);
}

/// [`execute_pair`] input for two consecutive v1 records.
pub fn pack_pair(records: [&[u8]; 2]) -> Result<Vec<u8>> {
    let (first, positions, _) = pci_layer::check_fixed(records[0])?;
    let (second, _, _) = pci_layer::check_fixed(records[1])?;
    if first % 2 != 0 || second != first + 1 {
        return Err("misaligned decoder pair");
    }
    if records[0][..104] != records[1][..104] || records[0][108..FIXED] != records[1][108..FIXED] {
        return Err("decoder pair headers differ");
    }
    let mut out = Vec::new();
    frame(&mut out, PAIR_MAGIC);
    for (i, r) in records.into_iter().enumerate() {
        // input_layernorm holds one weight per hidden unit.
        let act = 4 * TENSOR_LEN[NORMS[0]] * positions as usize;
        if r.len() != FIXED + act + TENSOR_LEN.iter().map(|n| 2 * n).sum::<usize>() {
            return Err("record length");
        }
        let tensor = |slot: usize| {
            let at = FIXED + act + TENSOR_LEN[..slot].iter().map(|n| 2 * n).sum::<usize>();
            &r[at..at + 2 * TENSOR_LEN[slot]]
        };
        frame(&mut out, &r[..FIXED]);
        if i == 0 {
            frame(&mut out, &r[FIXED..FIXED + act]);
        }
        frame(&mut out, &NORMS.map(tensor).concat());
        for (slot, _, _) in PROJECTIONS {
            pack_tensor(&mut out, tensor(slot));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pci_dotf8::SoftDotF8;
    use sha2::{Digest, Sha256};

    #[test]
    fn packed_blocks_hash_and_project_like_the_raw_matrix() {
        // 40 rows: two whole blocks and a partial one. 20 exponents: exceptions.
        let (rows, cols, positions) = (40, 64, 3);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let raw: Vec<u8> = (0..rows * cols)
            .flat_map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let e = if i % 7 == 0 { 0 } else { 110 + (s >> 20) % 20 };
                ((s & 0x80ff) as u16 | (e as u16) << 7).to_le_bytes()
            })
            .collect();
        let x: Vec<u32> = (0..positions * cols).map(|i| ((i % 17) as f32 / 8. - 1.).to_bits()).collect();
        let mut want = vec![0.; positions * rows];
        pci_layer::project_batch_bf16(&x, cols, &[&raw], &mut [&mut want]);

        let mut framed = Vec::new();
        pack_tensor(&mut framed, &raw);
        let packed = next_frame(&mut framed.as_slice()).unwrap().to_vec();
        assert!(packed.len() > 16 + 3 * rows * cols / 2, "no exceptions");
        let xb: Vec<u32> = x.iter().map(|&v| bf16_value(f32::from_bits(v)).to_bits()).collect();
        let p = Prepared::bf16(&xb, cols);
        let mut scratch = vec![0; BLOCK_ROWS * cols / 4];
        let mut kernel = Kernel::new(SoftDotF8);
        let mut run = |packed: &[u8]| {
            let mut out = vec![0.; positions * rows];
            let d = project_packed(packed, rows, &p, &mut out, &mut scratch, compress_soft, &mut kernel)?;
            Ok::<_, &str>((d, out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()))
        };
        let digest: [u8; 32] = Sha256::digest(&raw).into();
        assert_eq!(run(&packed), Ok((digest, want.iter().map(|v| v.to_bits()).collect())));

        let mut bad = packed.clone();
        bad[16] ^= 1;
        assert_ne!(run(&bad).unwrap().0, digest);
        bad.clone_from(&packed);
        bad[15] = 1;
        assert_eq!(run(&bad), Err("packed tensor"));
        bad.clone_from(&packed);
        bad.push(0);
        assert_eq!(run(&bad), Err("packed tensor"));
        assert_eq!(run(&packed[..packed.len() - 1]), Err("packed tensor"));
        assert!(run(&packed[..16 + rows * cols]).is_err());
    }
}
