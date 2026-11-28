//! One PCILAYR1 + seven ordered matrix witnesses. The existing layer executor
//! owns the dimensions, all operands, routing, arithmetic profile and receipt.
use pci_layer::{Outcome, ProjectBatch, Sha};
use qwen_common::{bf16_linear_dot, bf16_value};

const PRIME: i128 = (1i128 << 64) - (1i128 << 32) + 1;
const MAG: i64 = (1 << 22) - 1;
const MAGIC: &[u8; 8] = b"PCINEGD1";
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Default)]
struct Enc {
    q: Vec<i32>,
    unit: f64,
    norm: f64,
    err: f64,
}

// Restrict nonzero BF16 exponents to [-40,40]. Products and partial
// sums then lie on a grid >= 2^-94 and have magnitude < 2^96: no FP32
// overflow or underflow, including cancellation. Zero operands are allowed.
fn supported(x: f32) -> bool {
    let mag = x.to_bits() & 0x7fffffff;
    mag == 0 || (87..=167).contains(&(mag >> 23))
}

fn encode_into(it: impl Iterator<Item = f32> + Clone, enc: &mut Enc) {
    let max = it.clone().map(f32::abs).fold(0., f32::max);
    let exp = if max == 0. {
        0
    } else {
        (max.to_bits() >> 23) as i32 - 127 - 21
    };
    let unit = f64::from_bits(((exp + 1023) as u64) << 52);
    let (mut mass, mut error) = (0., 0.);
    enc.q.clear();
    enc.q.extend(it.map(|v| {
        let v = f64::from(v);
        let i = (v / unit) as i32;
        assert!(i64::from(i).abs() <= MAG);
        let delta = v - f64::from(i) * unit;
        mass += v * v;
        error += delta * delta;
        i
    }));
    // At most 9728 nonnegative FP64 additions (relative error < 2^-39).
    let upper = |sum: f64| sum.sqrt() * (1. + 1e-10);
    enc.unit = unit;
    enc.norm = upper(mass);
    enc.err = upper(error);
}

fn encode(it: impl Iterator<Item = f32> + Clone) -> Enc {
    let mut enc = Enc::default();
    encode_into(it, &mut enc);
    enc
}

fn certified(w: &Enc, x: &Enc, sum: i64) -> Option<f32> {
    // Cauchy-Schwarz bounds truncation; gamma(depth) bounds each product's
    // path through the pinned 32-lane FMA/reduction tree.
    let depth = (w.q.len() / 32 + 5) as f64;
    let gamma = depth / (16777216. - depth);
    let center = sum as f64 * w.unit * x.unit;
    let radius = (w.err * x.norm + w.norm * x.err + gamma * w.norm * x.norm + center.abs() * 1e-15)
        * (1. + 1e-12)
        + 1e-30;
    let lo = bf16_value(((center - radius) as f32).next_down());
    let hi = bf16_value(((center + radius) as f32).next_up());
    (lo.to_bits() == hi.to_bits()).then_some(lo)
}

fn row_values(bytes: &[u8]) -> impl Iterator<Item = f32> + Clone + '_ {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
}

fn challenges(seed: [u8; 32], round: u8, n: usize, sha: Sha) -> Vec<i128> {
    let mut input = [0; 37];
    input[..32].copy_from_slice(&seed);
    input[32] = round;
    let mut result = Vec::with_capacity(n);
    for counter in 0u32.. {
        input[33..].copy_from_slice(&counter.to_le_bytes());
        for b in sha(&input).chunks_exact(8) {
            let v = i128::from(u64::from_le_bytes(b.try_into().unwrap()));
            if v < PRIME {
                result.push(v);
                if result.len() == n {
                    return result;
                }
            }
        }
    }
    unreachable!()
}

fn verify_matrix(
    header: &[u8],
    id: usize,
    xs: &[f32],
    cols: usize,
    matrix: &[u8],
    claims: &[u8],
    out: &mut [f32],
    sha: Sha,
) -> Result<()> {
    let pos = xs.len() / cols;
    let rows = matrix.len() / (2 * cols);
    if !(1..=40960).contains(&pos)
        || cols > 9728
        || claims.len() != 8 * pos * rows
        || !xs.iter().copied().all(supported)
        || !row_values(matrix).all(supported)
    {
        return Err("unsupported batch operands or shape");
    }
    let mut transcript = b"pci-negation-signed-batch22-v1".to_vec();
    transcript.extend(header);
    for v in [id, pos, rows, cols] {
        transcript.extend((v as u64).to_le_bytes());
    }
    transcript.extend(sha(matrix));
    transcript.extend(sha(&xs
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>()));
    transcript.extend(sha(claims));
    let seed = sha(&transcript);
    let inputs: Vec<_> = xs
        .chunks_exact(cols)
        .map(|x| encode(x.iter().copied()))
        .collect();
    let rounds = [0, 1].map(|i| {
        let v = challenges(seed, i, pos, sha);
        let mut mix = vec![0i128; cols];
        for (x, &c) in inputs.iter().zip(&v) {
            for (acc, &q) in mix.iter_mut().zip(&x.q) {
                *acc += i128::from(q) * c;
            }
        }
        for a in &mut mix {
            *a = a.rem_euclid(PRIME);
        }
        (v, mix)
    });

    // Reuse these buffers: the guest bump allocator never frees rows.
    let mut w = Enc::default();
    let mut sums = Vec::with_capacity(pos);
    for (r, row) in matrix.chunks_exact(2 * cols).enumerate() {
        encode_into(row_values(row), &mut w);
        sums.clear();
        sums.extend(
            claims[r * pos * 8..(r + 1) * pos * 8]
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap())),
        );
        // True and claimed signed dots each have magnitude < 2^58. Equality
        // mod PRIME uniquely lifts. 40960 challenge terms fit i128 when each
        // claim product is reduced first; encoded operand products fit directly.
        if sums
            .iter()
            .any(|s| s.unsigned_abs() > (cols as i64 * MAG * MAG) as u64)
        {
            return Err("signed claim range");
        }
        for (v, mix) in &rounds {
            let lhs: i128 = sums
                .iter()
                .zip(v)
                .map(|(&s, &c)| i128::from(s) * c % PRIME)
                .sum();
            let rhs: i128 = w.q.iter().zip(mix).map(|(&q, &m)| i128::from(q) * m).sum();
            if (lhs - rhs).rem_euclid(PRIME) != 0 {
                return Err("signed product mismatch");
            }
        }
        for (t, x) in inputs.iter().enumerate() {
            out[t * rows + r] = certified(&w, x, sums[t]).unwrap_or_else(|| {
                bf16_linear_dot(row_values(row).zip(xs[t * cols..(t + 1) * cols].iter().copied()))
            });
        }
    }
    Ok(())
}

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (bytes, rest) = src.split_at_checked(n).ok_or("truncated decoder input")?;
    *src = rest;
    Ok(bytes)
}

pub fn execute(packet: &[u8], sha: Sha, exact: ProjectBatch) -> Result<[u8; 32]> {
    Ok(run_layer(packet, sha, exact)?.digest)
}

struct Boundary {
    suite: [u8; 32],
    predictions: u32,
    digest: [u8; 32],
    input: [u8; 32],
    output: [u8; 32],
    index: u32,
}

fn boundary(record: &[u8], outcome: Outcome) -> Boundary {
    // Both layer executors validate the fixed header before returning an outcome.
    Boundary {
        suite: record[40..72].try_into().unwrap(),
        predictions: outcome.receipt.predictions,
        digest: pci_layer::digest_of(record, &outcome.receipt),
        input: outcome.receipt.input,
        output: outcome.receipt.output,
        index: u32::from_le_bytes(record[104..108].try_into().unwrap()),
    }
}

fn run_layer(mut packet: &[u8], sha: Sha, exact: ProjectBatch) -> Result<Boundary> {
    if packet.starts_with(pci_layer::MAGIC) {
        let outcome = pci_layer::execute_batched(packet, sha, exact)?;
        return Ok(boundary(packet, outcome));
    }
    if take(&mut packet, 8)? != MAGIC {
        return Err("decoder magic");
    }
    let len = u64::from_le_bytes(take(&mut packet, 8)?.try_into().unwrap());
    let record = take(
        &mut packet,
        usize::try_from(len).map_err(|_| "record length")?,
    )?;
    let mut id = 0;
    let mut result = Ok(());
    let outcome = pci_layer::execute_batched(record, sha, &mut |x, cols, ms, outs| {
        if result.is_err() {
            return;
        }
        let xs: Vec<_> = x.iter().map(|&b| bf16_value(f32::from_bits(b))).collect();
        result = (|| {
            for (&matrix, out) in ms.iter().zip(outs) {
                match take(&mut packet, 1)?[0] {
                    0 => exact(x, cols, &[matrix], &mut [out]),
                    1 => verify_matrix(
                        &record[..pci_layer::FIXED],
                        id,
                        &xs,
                        cols,
                        matrix,
                        take(&mut packet, 8 * out.len())?,
                        out,
                        sha,
                    )?,
                    _ => return Err("matrix mode"),
                }
                id += 1;
            }
            Ok(())
        })();
    });
    result?;
    let outcome = outcome?;
    if id != 7 || !packet.is_empty() {
        return Err("matrix count or trailing data");
    }
    Ok(boundary(record, outcome))
}

/// A verifier must derive this digest from the expected contiguous layer receipts.
/// Read each existing frame in order without concatenating weights on the guest heap.
pub fn execute_group<B: AsRef<[u8]>>(
    width: u8,
    mut next: impl FnMut() -> B,
    sha: Sha,
    exact: ProjectBatch,
) -> Result<[u8; 32]> {
    if !matches!(width, 2 | 9) {
        return Err("unsupported decoder group width");
    }
    group(width, || run_layer(next().as_ref(), sha, exact), sha)
}

/// The group checks and public digest of [`execute_group`] over `width` layers from `layer`.
fn group(width: u8, mut layer: impl FnMut() -> Result<Boundary>, sha: Sha) -> Result<[u8; 32]> {
    let mut public = b"qproof/decoder-group/v1".to_vec();
    public.push(width);
    let mut previous: Option<Boundary> = None;
    for _ in 0..width {
        let layer = layer()?;
        if let Some(prev) = &previous {
            // The activation root binds the model, request, positions and layer index.
            if layer.index != prev.index + 1
                || layer.input != prev.output
                || layer.suite != prev.suite
                || layer.predictions != prev.predictions
            {
                return Err("disconnected decoder group");
            }
        } else if layer.index % u32::from(width) != 0 {
            return Err("misaligned decoder group");
        }
        public.extend(layer.digest);
        previous = Some(layer);
    }
    Ok(sha(&public))
}

/// Replay the actual layer so o, gate/up and down see their derived operands.
/// Unsupported exponent ranges select exact execution for that matrix.
pub fn build(record: &[u8], batch: [bool; 7], sha: Sha) -> Result<(Vec<u8>, Outcome)> {
    let mut packet = MAGIC.to_vec();
    packet.extend((record.len() as u64).to_le_bytes());
    packet.extend(record);
    let mut id = 0;
    let result = pci_layer::execute_batched(record, sha, &mut |x, cols, ms, outs| {
        let xs: Vec<_> = x.iter().map(|&b| bf16_value(f32::from_bits(b))).collect();
        let inputs: Vec<_> =
            if batch[id..id + ms.len()].contains(&true) && xs.iter().copied().all(supported) {
                xs.chunks_exact(cols)
                    .map(|x| encode(x.iter().copied()))
                    .collect()
            } else {
                Vec::new()
            };
        for (&matrix, out) in ms.iter().zip(outs) {
            let enabled = batch[id] && !inputs.is_empty() && row_values(matrix).all(supported);
            packet.push(u8::from(enabled));
            if enabled {
                for row in matrix.chunks_exact(2 * cols) {
                    let w = encode(row_values(row));
                    for x in &inputs {
                        let dot: i64 =
                            w.q.iter()
                                .zip(&x.q)
                                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                                .sum();
                        packet.extend(dot.to_le_bytes());
                    }
                }
            }
            pci_layer::project_batch_bf16(x, cols, &[matrix], &mut [out]);
            id += 1;
        }
    })?;
    if id != 7 {
        return Err("matrix count");
    }
    Ok((packet, result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn sha(b: &[u8]) -> [u8; 32] {
        Sha256::digest(b).into()
    }

    #[test]
    fn signed_batch_checks_each_row_and_position() {
        let cols = 64;
        let xs: Vec<_> = (0..cols * 3).map(|i| (i % 13) as f32 - 6.).collect();
        let weights: Vec<_> = (0..cols * 2)
            .flat_map(|i| {
                let w = ((i % 5) as f32 - 2.).to_bits();
                ((w >> 16) as u16).to_le_bytes()
            })
            .collect();
        let mut claims = Vec::new();
        let mut expected = [0.; 6];
        for (r, row) in weights.chunks_exact(cols * 2).enumerate() {
            let w = encode(row_values(row));
            for (t, x) in xs.chunks_exact(cols).enumerate() {
                let a = encode(x.iter().copied());
                let s: i64 =
                    w.q.iter()
                        .zip(a.q)
                        .map(|(&q, b)| i64::from(q) * i64::from(b))
                        .sum();
                claims.extend(s.to_le_bytes());
                expected[t * 2 + r] = bf16_linear_dot(row_values(row).zip(x.iter().copied()));
            }
        }
        let check = |claims: &[u8], xs: &[f32]| {
            let mut out = [0.; 6];
            verify_matrix(b"header", 3, xs, cols, &weights, claims, &mut out, sha)?;
            Ok(out.map(f32::to_bits))
        };
        assert_eq!(check(&claims, &xs), Ok(expected.map(f32::to_bits)));
        for at in (0..claims.len()).step_by(8) {
            claims[at] ^= 1;
            assert_eq!(check(&claims, &xs), Err("signed product mismatch"));
            claims[at] ^= 1;
        }
        assert!(check(&claims[1..], &xs).is_err());
        let mut unsupported = xs.clone();
        unsupported[0] = f32::INFINITY;
        assert!(check(&claims, &unsupported).is_err());
        claims[..8].copy_from_slice(&i64::MIN.to_le_bytes());
        assert_eq!(check(&claims, &xs), Err("signed claim range"));
    }

    #[test]
    fn conservative_decisions_include_exact_fallback() {
        // Two BF16 values straddle an RNE tie at 1 + 1/256.
        let mut w = [0.; 32];
        w[0] = 1.;
        w[1] = 1. / 256.;
        let w = encode(w.into_iter());
        let x = encode([1.; 32].into_iter());
        let dot = |w: &Enc, x: &Enc| {
            w.q.iter()
                .zip(&x.q)
                .map(|(&q, &b)| i64::from(q) * i64::from(b))
                .sum()
        };
        assert_eq!(certified(&w, &x, dot(&w, &x)), None);
        assert_eq!(certified(&x, &x, dot(&x, &x)), Some(32.));
        for b in [0., -0., 2f32.powi(-40), -2f32.powi(40)] {
            assert!(supported(b));
        }
        for b in [
            2f32.powi(-41),
            2f32.powi(41),
            f32::from_bits(1 << 16),
            f32::NAN,
        ] {
            assert!(!supported(b));
        }
    }

    #[test]
    fn envelope_rejects_invalid_lengths() {
        let mut packet = MAGIC.to_vec();
        packet.extend(u64::MAX.to_le_bytes());
        for n in 0..=packet.len() {
            assert!(execute(&packet[..n], sha, &mut pci_layer::project_batch_bf16).is_err());
        }
    }
}

pub mod paired;
#[cfg(test)]
mod fallback_rows;
#[cfg(test)]
mod matrix_sumcheck;
