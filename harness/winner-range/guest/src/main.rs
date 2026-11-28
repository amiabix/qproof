//! Global-winner check of one aligned vocabulary range for R <= 32 predictions.
//!
//! Input: "QWING001" | R x (winner ID u32, score bits u32) | a head record
//! (`pci_stages::head` v1 layout) whose shard fields name the range.
//! Public output: SHA-256 of the `qwen/winner-range/v1` receipt binding the
//! model, suite, request, boundary-36 activation root, head weights, row
//! range, prediction window, mask of winners verified here and the claims.
#![no_main]
mod kernel;
use kernel::K;
use pci_f8_guests::sha;
use pci_stages::{Hash, LAYERS, ROW_BYTES, VOCAB, head, rows};
ziskos::entrypoint!(main);
fn word(p: &[u8]) -> u32 {
    u32::from_le_bytes(p[..4].try_into().unwrap())
}

fn normalize(acts: &[u8], norm: &[u8], n: usize) -> Vec<u32> {
    let header = head::header(n as u32, n as u32, 1).to_bytes();
    let mut words: Vec<_> = header.chunks_exact(4).map(word).collect();
    words.extend(acts[acts.len() - n * K * 4..].chunks_exact(4).map(word));
    for b in norm.chunks_exact(2) {
        let v = u16::from_le_bytes(b.try_into().unwrap());
        assert_ne!(v & 0x7f80, 0x7f80);
        words.push(u32::from(v) << 16);
    }
    // The segment reader expects an aligned header and little-endian FP32 words.
    let seg = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), 4 * words.len()) };
    let mut x = Vec::with_capacity(n * K);
    qwen_common::run_with(
        seg,
        qwen_common::dot_soft,
        |_, _, _, _, _| unreachable!(),
        &mut |_, v| {
            x.extend(v.iter().map(|a| {
                assert!(a.is_finite());
                a.to_bits()
            }))
        },
        Some(&mut |_, _| {}),
    );
    x
}
fn main() {
    let data = ziskos::io::read_slice();
    assert_eq!(&data[..8], b"QWING001");
    // The record starts after the claims. A claimed ID is below VOCAB, so its
    // word can never spell "PCIH" and the first match is the only one.
    let n = (1..=32).find(|n| data.get(8 + 8 * n..16 + 8 * n) == Some(&head::MAGIC[..])).unwrap();
    let claims = &data[8..8 + 8 * n];
    let wins: Vec<_> = claims
        .chunks_exact(8)
        .map(|p| {
            let (id, v) = (word(p), word(&p[4..]));
            assert!(id < VOCAB && v & 65535 == 0 && f32::from_bits(v).is_finite());
            (id, v)
        })
        .collect();
    let rec = &data[8 + 8 * n..];
    let model: Hash = rec[8..40].try_into().unwrap();
    let request: Hash = rec[72..104].try_into().unwrap();
    let (log2, shard, positions, num) =
        (word(&rec[104..]), word(&rec[108..]), word(&rec[112..]), word(&rec[116..]));
    assert!((head::MIN_LOG2..=15).contains(&log2));
    assert!(shard < head::shard_count(log2));
    assert_eq!(num, n as u32);
    assert!(num <= positions);
    let count = head::shard_rows(log2, shard);
    let a = head::FIXED;
    let b = a + positions as usize * K * 4;
    let c = b + ROW_BYTES;
    let d = c + count as usize * ROW_BYTES;
    assert_eq!(rec.len(), d + 32 * (rows::DEPTH - log2) as usize);
    let (acts, norm, matrix) = (&rec[a..b], &rec[b..c], &rec[c..d]);
    assert!(acts.chunks_exact(4).all(|p| f32::from_bits(word(p)).is_finite()));
    let first = shard << log2;
    let mut level: Vec<_> = matrix
        .chunks_exact(ROW_BYTES)
        .enumerate()
        .map(|(i, r)| rows::leaf(sha, first + i as u32, r))
        .collect();
    level.resize(1 << log2, [0; 32]);
    while level.len() > 1 {
        for i in 0..level.len() / 2 {
            level[i] = rows::node(sha, &level[2 * i], &level[2 * i + 1]);
        }
        level.truncate(level.len() / 2);
    }
    let root = rows::climb(sha, level[0], shard, log2, &rec[d..]);
    let weights = pci_stages::head_weights(sha, &sha(norm), &root);
    let mut pre =
        pci_receipts::activation_prefix(model, request, LAYERS as u32, positions).unwrap();
    pre.extend_from_slice(acts);
    let input = sha(&pre);
    let x = normalize(acts, norm, n);
    let seen = kernel::check(&x, matrix, &wins, first);
    let mut receipt = b"qwen/winner-range/v1".to_vec();
    receipt.extend_from_slice(&rec[8..104]);
    receipt.extend(input);
    receipt.extend(weights);
    for v in [first, first + count, positions, positions - num, num, seen] {
        receipt.extend(v.to_le_bytes());
    }
    receipt.extend(claims);
    ziskos::io::commit_slice(&sha(&receipt));
}
