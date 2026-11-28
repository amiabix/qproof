//! Measure the raw rows that exact fallback would still need with a committed matrix.
use super::*;
use std::{env, fs, path::PathBuf};

#[test]
#[ignore = "requires archived projection captures and layer packets"]
fn frozen_request() {
    let dir = PathBuf::from(env::var_os("PCI_RECORD_DIR").unwrap());
    let layers = env::var("PCI_LAYER").map_or(0..36, |s| {
        let n = s.parse::<usize>().unwrap();
        n..n + 1
    });
    let mut total = [0u64; 4];
    for layer in layers {
        let capture = fs::read(dir.join(format!("layer{layer:02}.capture"))).unwrap();
        let record = fs::read(dir.join(format!("layer{layer:02}.v1.stdin"))).unwrap();
        let mut src = capture.as_slice();
        for matrix in ["q", "k", "v", "o", "gate", "up", "down"] {
            let header = take(&mut src, 32).unwrap();
            let word = |i: usize| {
                usize::try_from(u64::from_le_bytes(
                    header[i * 8..i * 8 + 8].try_into().unwrap(),
                ))
                .unwrap()
            };
            let (offset, t, rows, k) = (word(0), word(1), word(2), word(3));
            let xs: Option<Vec<_>> = take(&mut src, 4 * t * k)
                .unwrap()
                .chunks_exact(4 * k)
                .map(|row| {
                    let vals = row
                        .chunks_exact(4)
                        .map(|v| bf16_value(f32::from_le_bytes(v.try_into().unwrap())));
                    vals.clone().all(supported).then(|| encode(vals))
                })
                .collect();
            let expected = take(&mut src, 4 * t * rows).unwrap();
            let bytes = &record[8 + offset..8 + offset + 2 * rows * k];
            let (mut pairs, mut opened) = (0u64, 0u64);
            if let Some(xs) = xs.filter(|_| row_values(bytes).all(supported)) {
                for (r, row) in bytes.chunks_exact(2 * k).enumerate() {
                    let w = encode(row_values(row));
                    let mut fallback = false;
                    for (p, x) in xs.iter().enumerate() {
                        let dot: i64 =
                            w.q.iter()
                                .zip(&x.q)
                                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                                .sum();
                        if let Some(y) = certified(&w, x, dot) {
                            let i = 4 * (p * rows + r);
                            assert_eq!(y.to_le_bytes(), expected[i..i + 4]);
                        } else {
                            pairs += 1;
                            fallback = true;
                        }
                    }
                    opened += u64::from(fallback);
                }
            } else {
                opened = rows as u64;
                pairs = (rows * t) as u64;
            }
            let counts = [
                pairs,
                (rows * t) as u64,
                opened * 2 * k as u64,
                bytes.len() as u64,
            ];
            for (a, b) in total.iter_mut().zip(counts) {
                *a += b;
            }
            eprintln!(
                "layer={layer} matrix={matrix} fallback_pairs={pairs}/{} opened_rows={opened}/{rows}",
                rows * t
            );
        }
        assert!(src.is_empty());
    }
    eprintln!(
        "TOTAL fallback_pairs={} outputs={} fallback_row_bytes={} weight_bytes={}",
        total[0], total[1], total[2], total[3]
    );
}
