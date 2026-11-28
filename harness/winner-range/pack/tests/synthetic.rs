// Builds a synthetic request (release layout: 2,048-row shards) for the
// ranges 0..8192 (LOG2 13, group 0) and 131072..151936 (LOG2 15, group 4, the
// short last range), packs both and leaves them under target/tmp for ziskemu.
// Shard receipts in range come from pci_stages::head::execute; the others are
// fabricated, which only the packer reads. Predictions exercise planted
// winners in each range, a weight row and a position outside the fixed-point
// range, a negative winner, and a winner outside both ranges.
use pci_stages::{DIM, Hash, ROW_BYTES, VOCAB, head, rows};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

const K: usize = DIM as usize;
const SHARD_LOG2: u32 = 11;
const OUTSIDE: usize = 5;
const NEGATIVE: usize = 4;
const WIDE_X: usize = 3;

fn sha(b: &[u8]) -> Hash {
    Sha256::digest(b).into()
}

struct Rng(u64);
impl Rng {
    fn normal(&mut self) -> f32 {
        let mut s = 0.0;
        for _ in 0..12 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            s += (self.0 >> 40) as f32 / (1u64 << 24) as f32;
        }
        s - 6.0
    }
}

fn bf16(v: f32) -> [u8; 2] {
    ((v.to_bits() >> 16) as u16).to_le_bytes()
}

fn planted(r: usize, id: u32) -> Option<usize> {
    let p = (id as usize).checked_sub(if id < 8192 { 100 } else { 136072 })?;
    (p % 37 == 0 && p / 37 < r && ![NEGATIVE, OUTSIDE].contains(&(p / 37)) && (p / 37) % 2 == (id >= 8192) as usize)
        .then_some(p / 37)
}

fn row(id: u32, r: usize, signs: &[Vec<f32>]) -> Vec<u8> {
    let mut rng = Rng(0x9e3779b97f4a7c15 ^ u64::from(id) << 20);
    let mut w: Vec<f32> = (0..K).map(|_| 0.02 * rng.normal()).collect();
    w[2] = -1.0;
    if let Some(p) = planted(r, id) {
        w[0] = 0.0;
        w[1] = 0.0;
        for j in 3..K {
            w[j] = 0.05 * signs[p][j];
        }
    }
    if id == 7 || id == VOCAB - 1 {
        w[0] = 4096.0;
    }
    w.iter().flat_map(|&v| bf16(v)).collect()
}

fn build(dir: &Path, t: usize, r: usize) {
    let mut rng = Rng(42 + t as u64);
    let mut a36 = vec![0f32; t * K];
    for (i, a) in a36.iter_mut().enumerate() {
        let (pos, j) = (i / K, i % K);
        let p = (pos + r).checked_sub(t);
        *a = match j {
            0 => 0.0,
            1 if p == Some(WIDE_X) => 100.0,
            2 if p == Some(NEGATIVE) => 50.0,
            1 | 2 => 0.0,
            _ => rng.normal(),
        };
    }
    let signs: Vec<Vec<f32>> = (0..r).map(|p| a36[(t - r + p) * K..][..K].iter().map(|v| v.signum()).collect()).collect();
    let norm: Vec<u8> = (0..K).flat_map(|j| bf16(if j == 1 { 64.0 } else { 1.0 })).collect();
    let shards: Vec<u32> = (0..4).chain(64..head::shard_count(SHARD_LOG2)).collect();
    let mut matrices = BTreeMap::new();
    let mut leaves: Vec<Hash> = (0..VOCAB).map(|i| sha(&i.to_le_bytes())).collect();
    for &s in &shards {
        let first = s << SHARD_LOG2;
        let m: Vec<u8> = (first..first + head::shard_rows(SHARD_LOG2, s)).flat_map(|i| row(i, r, &signs)).collect();
        for (i, rw) in m.chunks_exact(ROW_BYTES).enumerate() {
            leaves[first as usize + i] = rows::leaf(sha, first + i as u32, rw);
        }
        matrices.insert(s, m);
    }
    let tree = rows::Tree::from_leaves(sha, leaves);
    let (model, suite, request) = (sha(b"model"), sha(b"suite"), sha(b"request"));
    let wide = dir.join("wide");
    fs::create_dir_all(&wide).unwrap();
    let mut receipts = BTreeMap::new();
    for (&s, m) in &matrices {
        let mut rec = head::MAGIC.to_vec();
        for h in [model, suite, request] {
            rec.extend(h);
        }
        for v in [SHARD_LOG2, s, t as u32, r as u32] {
            rec.extend(v.to_le_bytes());
        }
        rec.extend(a36.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        rec.extend(&norm);
        rec.extend(m);
        rec.extend(tree.path(SHARD_LOG2, s));
        receipts.insert(s, head::execute(&rec, sha).unwrap().receipt);
        let mut file = (rec.len() as u64).to_le_bytes().to_vec();
        file.extend(&rec);
        file.resize(file.len().next_multiple_of(8), 0);
        fs::write(wide.join(format!("head-{s:05}.stdin")), file).unwrap();
    }
    let real = &receipts[&0];
    let mut best = vec![(u32::MAX, f32::NEG_INFINITY); r];
    let mut children = vec![];
    for s in 0..head::shard_count(SHARD_LOG2) {
        let pairs: Vec<(u32, u32)> = match receipts.get(&s) {
            Some(rc) => rc.best.clone(),
            None => (0..r).map(|p| (s << SHARD_LOG2, if p == OUTSIDE && s == 40 { 1000f32 } else { -1000f32 }.to_bits())).collect(),
        };
        for (b, &(id, bits)) in best.iter_mut().zip(&pairs) {
            if f32::from_bits(bits) > b.1 {
                *b = (id, f32::from_bits(bits));
            }
        }
        children.push(json!({"name": format!("head-{s:05}"), "receipt": {
            "kind": "head-shard", "shard": s, "shard_log2": SHARD_LOG2, "positions": t,
            "first_prediction": t - r, "predictions": r, "input": hex::encode(real.input),
            "weights": hex::encode(real.weights), "best": pairs.iter().map(|&(i, b)| json!([i, b])).collect::<Vec<_>>()}}));
    }
    let predicted: Vec<u32> = best.iter().map(|b| b.0).collect();
    let manifest = json!({"model": hex::encode(model), "suite": hex::encode(suite), "request": hex::encode(request),
        "a36_root": hex::encode(real.input), "positions": t, "predictions": r, "predicted": predicted, "children": children});
    fs::write(wide.join("expected.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
}

/// Runs the guest natively (ziskos reference dot_f8 and SHA-256) on a framed
/// input; returns its public bytes, or None when it trapped.
fn guest(input: &Path) -> Option<Vec<u8>> {
    let o = Command::new(env!("CARGO"))
        .args(["run", "-q", "--release", "-p", "qwen-winner-range"])
        .env("ZISK_INPUT_FILE", input)
        .output()
        .unwrap();
    o.status.success().then(|| {
        let text = String::from_utf8(o.stdout).unwrap();
        text.lines()
            .flat_map(|l| u32::from_str_radix(l.split(": 0x").nth(1).unwrap(), 16).unwrap().to_le_bytes())
            .collect()
    })
}

fn pack(dir: &Path, log2: u32, group: u32) -> u32 {
    let out = dir.join(format!("{log2}-{group}"));
    let o = Command::new(env!("CARGO_BIN_EXE_pack-winner")).arg(dir).arg(&out).arg(log2.to_string()).arg(group.to_string()).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let input = out.join("group.stdin");
    assert_eq!(guest(&input).unwrap(), fs::read(out.join("expected.bin")).unwrap());
    let text = String::from_utf8(o.stdout).unwrap();
    let mask = text.split("seen_mask=0x").nth(1).unwrap().split(' ').next().unwrap();
    let mask = u32::from_str_radix(mask, 16).unwrap();
    // A raised winner score or a moved winner ID traps; a changed weight byte
    // changes the public digest.
    let p = mask.trailing_zeros() as usize;
    let frame = fs::read(&input).unwrap();
    let tampered = out.join("tampered.stdin");
    for (at, delta) in [(16 + 8 * p + 4, 0x10000u32), (16 + 8 * p, 1)] {
        let mut f = frame.clone();
        let v = u32::from_le_bytes(f[at..at + 4].try_into().unwrap()) + delta;
        f[at..at + 4].copy_from_slice(&v.to_le_bytes());
        fs::write(&tampered, f).unwrap();
        assert_eq!(guest(&tampered), None);
    }
    let mut f = frame;
    let row = f.len() - 4096;
    f[row] ^= 1;
    fs::write(&tampered, f).unwrap();
    assert_ne!(guest(&tampered), Some(fs::read(out.join("expected.bin")).unwrap()));
    mask
}

#[test]
fn synthetic_ranges() {
    for (t, r) in [(14, 12), (32, 32)] {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("winner-{r}"));
        build(&dir, t, r);
        let m: Value = serde_json::from_slice(&fs::read(dir.join("wide/expected.json")).unwrap()).unwrap();
        let (low, high) = (pack(&dir, 13, 0), pack(&dir, 15, 4));
        assert_eq!(low & high, 0);
        assert_eq!(low | high, ((1u64 << r) - 1) as u32 & !(1 << OUTSIDE), "{}", m["predicted"]);
        for p in 0..r {
            if ![NEGATIVE, OUTSIDE, WIDE_X].contains(&p) {
                assert_eq!(high >> p & 1, (p % 2) as u32);
            }
        }
    }
}
