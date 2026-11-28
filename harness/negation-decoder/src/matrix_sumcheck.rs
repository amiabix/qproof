//! Interactive algebra diagnostic. The verifier recomputes the terminal evaluations
//! from the inputs. A deployed succinct verifier needs authenticated openings there.
use super::*;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

const P: u128 = PRIME as u128;
fn add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P) as u64
}
fn sub(a: u64, b: u64) -> u64 {
    ((a as u128 + P - b as u128) % P) as u64
}
fn mul(a: u64, b: u64) -> u64 {
    (a as u128 * b as u128 % P) as u64
}
fn affine(a: u64, b: u64, r: u64) -> u64 {
    add(a, mul(r, sub(b, a)))
}
fn field(n: i128) -> u64 {
    n.rem_euclid(PRIME) as u64
}
fn sha(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}
fn basis(chals: &[u64]) -> Vec<u64> {
    let mut v = vec![1];
    for &r in chals {
        let n = v.len();
        v.resize(2 * n, 0);
        for i in 0..n {
            v[n + i] = mul(v[i], r);
            v[i] = sub(v[i], v[n + i]);
        }
    }
    v
}
fn dot(a: &[u64], b: &[u64]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0, |s, (&x, &y)| add(s, mul(x, y)))
}
// One scalar product claim after mixing the rows and positions. Fixed reproducible
// challenge tape for this test only. No cryptographic soundness claim for the tape.
fn check(wa: &[u64], xa: &[u64], mut claim: u64, rs: &[u64]) -> bool {
    let (mut w, mut x) = (wa.to_vec(), xa.to_vec());
    for &r in rs {
        let mut g = [0; 3];
        for (ww, xx) in w.chunks_exact(2).zip(x.chunks_exact(2)) {
            for (i, acc) in g.iter_mut().enumerate() {
                *acc = add(
                    *acc,
                    mul(
                        affine(ww[0], ww[1], i as u64),
                        affine(xx[0], xx[1], i as u64),
                    ),
                );
            }
        }
        if add(g[0], g[1]) != claim {
            return false;
        }
        // Newton interpolation of a quadratic at 0, 1, 2.
        let second = sub(sub(g[2], g[1]), sub(g[1], g[0]));
        claim = add(
            affine(g[0], g[1], r),
            mul(mul(mul(r, sub(r, 1)), P.div_ceil(2) as u64), second),
        );
        let n = w.len() / 2;
        for i in 0..n {
            w[i] = affine(w[2 * i], w[2 * i + 1], r);
            x[i] = affine(x[2 * i], x[2 * i + 1], r);
        }
        w.truncate(n);
        x.truncate(n);
    }
    let chi = basis(rs);
    claim == mul(dot(wa, &chi), dot(xa, &chi))
}
fn mix(rows: impl IntoIterator<Item = Enc>, coeff: &[u64], k: usize) -> Vec<u64> {
    let mut v = vec![0i128; k.next_power_of_two()];
    for (r, row) in rows.into_iter().enumerate() {
        for (s, q) in v.iter_mut().zip(row.q) {
            *s += i128::from(q) * i128::from(coeff[r]);
        }
    }
    v.into_iter().map(field).collect()
}
#[test]
#[ignore = "requires saved capture and prepared K-batched packet"]
fn layer_zero_key_projection() {
    let dir = PathBuf::from(env::var_os("PCI_RECORD_DIR").unwrap());
    let work = PathBuf::from(env::var_os("QPROOF_WORK").unwrap());
    let cap = fs::read(dir.join("layer00.capture")).unwrap();
    let mut src = cap.as_slice();
    let record = fs::read(dir.join("layer00.v1.stdin")).unwrap();
    let prepared = fs::read(work.join("inputs/layer00.stdin")).unwrap();
    assert_eq!(&prepared[8..16], MAGIC);
    let record_len = u64::from_le_bytes(prepared[16..24].try_into().unwrap()) as usize;
    assert_eq!(&prepared[24..24 + record_len], &record[8..8 + record_len]);
    let modes = &prepared[24 + record_len..];
    assert_eq!(&modes[..2], &[0, 1]);
    for i in 0..2 {
        let h = take(&mut src, 32).unwrap();
        let f = |i: usize| u64::from_le_bytes(h[8 * i..8 * i + 8].try_into().unwrap()) as usize;
        let (off, t, rows, k) = (f(0), f(1), f(2), f(3));
        let xb = take(&mut src, t * k * 4).unwrap();
        take(&mut src, t * rows * 4).unwrap();
        if i == 0 {
            continue;
        }
        assert_eq!((rows, t, k), (1024, 39, 2560));
        let tape: Vec<u64> = challenges(sha(b"qproof-matrix-diagnostic"), 0, 28, sha)
            .into_iter()
            .map(|v| v as u64)
            .collect();
        let (cr, ct) = (basis(&tape[..10]), basis(&tape[10..16]));
        let w = &record[8 + off..8 + off + 2 * k * rows];
        let wa = mix(w.chunks_exact(2 * k).map(|b| encode(row_values(b))), &cr, k);
        let xa = mix(
            xb.chunks_exact(4 * k).map(|b| {
                encode(
                    b.chunks_exact(4)
                        .map(|x| bf16_value(f32::from_le_bytes(x.try_into().unwrap()))),
                )
            }),
            &ct,
            k,
        );
        let mut claim = 0;
        for (r, row) in modes[2..2 + 8 * t * rows].chunks_exact(8 * t).enumerate() {
            for (p, s) in row.chunks_exact(8).enumerate() {
                let val = field(i64::from_le_bytes(s.try_into().unwrap()) as i128);
                claim = add(claim, mul(mul(cr[r], ct[p]), val));
            }
        }
        assert!(check(&wa, &xa, claim, &tape[16..]));
        let delta = mul(cr[0], ct[0]);
        assert_ne!(delta, 0);
        assert!(!check(&wa, &xa, add(claim, delta), &tape[16..]));
        eprintln!(
            "39,936 integer sums; 12 rounds; 36 field words; terminal evaluations recomputed locally; honest pass, changed sum rejected"
        );
    }
}
