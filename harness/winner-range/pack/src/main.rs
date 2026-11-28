// pack-winner REQUEST_DIR OUT_DIR [LOG2 GROUP]
// Combines the frozen head shard records of REQUEST_DIR/wide into one aligned
// 2^LOG2-row range and writes group.stdin and the independently computed
// expected public digest expected.bin. wide/expected.json is the trusted
// oracle; REQUEST_DIR/reference.json, when present, must agree with it.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path};

const DIM: usize = 2560;
const ROW: usize = 2 * DIM;
const VOCAB: u32 = 151936;
const DEPTH: u32 = 18;
type Hash = [u8; 32];

fn number(v: &Value) -> u32 {
    v.as_u64().and_then(|n| n.try_into().ok()).expect("expected u32")
}

fn pin(v: &Value) -> Hash {
    let mut bytes = [0; 32];
    hex::decode_to_slice(v.as_str().expect("hex string"), &mut bytes).expect("32-byte pin");
    bytes
}

fn tagged(tag: &[u8], parts: &[&[u8]]) -> Hash {
    let mut h = Sha256::new();
    h.update(b"PCI/v1/");
    h.update(tag);
    h.update([0]);
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

/// Global winners from every shard receipt, lowest ID on ties.
fn winners(manifest: &Value, shard_log2: u32, n: u32, positions: u32, weights: Hash) -> Vec<(u32, u32)> {
    let mut best = vec![(u32::MAX, f32::NEG_INFINITY.to_bits()); n as usize];
    let mut seen = vec![false; VOCAB.div_ceil(1 << shard_log2) as usize];
    for child in manifest["children"].as_array().expect("children") {
        let r = &child["receipt"];
        if r["kind"] != "head-shard" {
            continue;
        }
        let shard = number(&r["shard"]);
        assert!(!std::mem::replace(&mut seen[shard as usize], true), "duplicate shard");
        assert_eq!(number(&r["shard_log2"]), shard_log2);
        assert_eq!(number(&r["positions"]), positions);
        assert_eq!(number(&r["first_prediction"]), positions - n);
        assert_eq!(number(&r["predictions"]), n);
        assert_eq!(r["input"], manifest["a36_root"]);
        assert_eq!(pin(&r["weights"]), weights);
        let pairs = r["best"].as_array().expect("shard winners");
        assert_eq!(pairs.len(), n as usize);
        for (winner, pair) in best.iter_mut().zip(pairs) {
            let [id, bits]: [u32; 2] = pair
                .as_array()
                .expect("winner pair")
                .iter()
                .map(number)
                .collect::<Vec<_>>()
                .try_into()
                .expect("two words");
            assert!(id < VOCAB && id >> shard_log2 == shard);
            let score = f32::from_bits(bits);
            assert!(score.is_finite());
            let previous = f32::from_bits(winner.1);
            if score > previous || (score == previous && id < winner.0) {
                *winner = (id, bits);
            }
        }
    }
    assert!(seen.into_iter().all(|s| s), "missing shard");
    let ids = serde_json::json!(best.iter().map(|p| p.0).collect::<Vec<_>>());
    assert_eq!(ids, manifest["predicted"]);
    best
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (request_dir, out, log2, group) = match args.as_slice() {
        [req, out] => (req, out, 13u32, 0u32),
        [req, out, log2, group] => (
            req,
            out,
            log2.to_str().ok_or("invalid log2")?.parse()?,
            group.to_str().ok_or("invalid group")?.parse()?,
        ),
        _ => return Err("usage: pack-winner REQUEST_DIR OUTPUT_DIR [LOG2 GROUP]".into()),
    };
    let wide = Path::new(request_dir).join("wide");
    let out = Path::new(out);
    let m: Value = serde_json::from_slice(&fs::read(wide.join("expected.json"))?)?;
    let [model, suite, request, a36] = ["model", "suite", "request", "a36_root"].map(|k| pin(&m[k]));
    let first = &m["children"]
        .as_array()
        .expect("children")
        .iter()
        .find(|c| c["name"] == "head-00000")
        .expect("head-00000")["receipt"];
    let weights = pin(&first["weights"]);
    let shard_log2 = number(&first["shard_log2"]);
    let shard_size = 1u32 << shard_log2;
    assert!((shard_log2..=15).contains(&log2) && group < VOCAB.div_ceil(1 << log2));
    let positions = number(&m["positions"]);
    let n = number(&m["predictions"]);
    assert!((1..=32).contains(&n) && (n..=40960).contains(&positions));
    let best = winners(&m, shard_log2, n, positions, weights);
    if let Ok(bytes) = fs::read(Path::new(request_dir).join("reference.json")) {
        let reference: Value = serde_json::from_slice(&bytes)?;
        assert_eq!(m["predicted"], reference["reference_ids"]);
    }
    let start = group << log2;
    let end = (start + (1 << log2)).min(VOCAB);
    let skip_path = 32 * (log2 - shard_log2) as usize;
    let mut pairs = Vec::new();
    let mut mask = 0u32;
    for (t, (id, bits)) in best.into_iter().enumerate() {
        pairs.extend(id.to_le_bytes());
        pairs.extend(bits.to_le_bytes());
        if (start..end).contains(&id) {
            mask |= 1 << t;
        }
    }

    let mut digest = Sha256::new();
    digest.update(b"qwen/winner-range/v1");
    for pin in [model, suite, request, a36, weights] {
        digest.update(pin);
    }
    for word in [start, end, positions, positions - n, n, mask] {
        digest.update(word.to_le_bytes());
    }
    digest.update(&pairs);

    let mut frame = vec![0; 8];
    frame.extend(b"QWING001");
    frame.extend(pairs);
    let head = frame.len();
    let norm_at = 120 + positions as usize * DIM * 4;
    let rows_at = norm_at + ROW;
    let mut upper_path = Vec::new();
    let mut level = Vec::new();
    for shard in start / shard_size..end.div_ceil(shard_size) {
        let path_at = rows_at + shard_size.min(VOCAB - shard * shard_size) as usize * ROW;
        let size = path_at + 32 * (DEPTH - shard_log2) as usize;
        let file = fs::read(wide.join(format!("head-{shard:05}.stdin")))?;
        assert_eq!(file.len(), 8 + size.next_multiple_of(8));
        assert_eq!(file[..8], (size as u64).to_le_bytes());
        let b = &file[8..8 + size];
        assert!(file[8 + size..].iter().all(|&v| v == 0));
        assert_eq!(&b[..8], b"PCIHEAD1");
        assert_eq!(b[8..104], [model, suite, request].concat());
        for (word, expected) in b[104..120].chunks_exact(4).zip([shard_log2, shard, positions, n]) {
            assert_eq!(word, expected.to_le_bytes());
        }
        if shard == start / shard_size {
            frame.extend(&b[..rows_at]);
            frame[head + 104..head + 108].copy_from_slice(&log2.to_le_bytes());
            frame[head + 108..head + 112].copy_from_slice(&group.to_le_bytes());
            upper_path.extend_from_slice(&b[path_at + skip_path..]);
            assert_eq!(
                tagged(
                    b"activation",
                    &[
                        &model,
                        &request,
                        &36u32.to_le_bytes(),
                        &positions.to_le_bytes(),
                        &(DIM as u32).to_le_bytes(),
                        &b[120..norm_at]
                    ]
                ),
                a36
            );
        } else {
            assert_eq!(frame[head + 120..head + rows_at], b[120..rows_at]);
            assert_eq!(upper_path, b[path_at + skip_path..]);
        }
        let rows = &b[rows_at..path_at];
        frame.extend(rows);
        for (i, row) in rows.chunks_exact(ROW).enumerate() {
            level.push(tagged(b"row", &[&(shard * shard_size + i as u32).to_le_bytes(), row]));
        }
    }
    level.resize(1 << log2, [0; 32]);
    while level.len() > 1 {
        level = level.chunks_exact(2).map(|p| tagged(b"row-node", &[&p[0], &p[1]])).collect();
    }
    let mut top = level[0];
    for (bit, sibling) in upper_path.chunks_exact(32).enumerate() {
        top = if group & (1 << bit) == 0 {
            tagged(b"row-node", &[&top, sibling])
        } else {
            tagged(b"row-node", &[sibling, &top])
        };
    }
    let root = tagged(
        b"rows-root",
        &[&VOCAB.to_le_bytes(), &(ROW as u32).to_le_bytes(), &DEPTH.to_le_bytes(), &top],
    );
    let norm = Sha256::digest(&frame[head + norm_at..head + rows_at]);
    assert_eq!(tagged(b"head-weights/rows-v1", &[&norm, &root]), weights);
    frame.extend(upper_path);
    let len = (frame.len() - 8) as u64;
    frame[..8].copy_from_slice(&len.to_le_bytes());
    frame.resize(frame.len().next_multiple_of(8), 0);
    let expected = digest.finalize();
    fs::create_dir_all(out)?;
    fs::write(out.join("group.stdin"), frame)?;
    fs::write(out.join("expected.bin"), expected)?;
    println!("payload={len} seen_mask={mask:#x} expected={}", hex::encode(expected));
    Ok(())
}
