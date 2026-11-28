//! Global-winner check of one vocabulary range. A packed INT8 dot plus a
//! conservative error bound eliminates a row when the bound is strictly below
//! the midpoint between the claimed winner and its BF16 predecessor; every
//! other row, and every input outside the filter's range, uses the pinned
//! 32-lane BF16 kernel.
pub const K: usize = 2560;
const ONE: i128 = 1 << 40;
/// Largest BF16 exponent the 2^-40 fixed-point encoding admits.
const MAX_EXP: u16 = 137;

fn exponent(b: u16) -> u16 {
    (b >> 7) & 255
}
fn fixed(b: u16) -> i64 {
    let e = exponent(b);
    assert!(e <= MAX_EXP);
    if e == 0 {
        return 0;
    }
    let m = i64::from(128 + (b & 127));
    let shift = i32::from(e) - 134 + 40;
    let v = if shift >= 0 {
        m.checked_shl(shift as u32).unwrap()
    } else {
        let k = (-shift) as u32;
        if k >= 8 { 0 } else { m >> k }
    };
    if b >> 15 == 0 { v } else { -v }
}
fn bf(b: u32) -> u16 {
    ((b.wrapping_add(32767 + ((b >> 16) & 1))) >> 16) as u16
}
/// Elimination threshold for a winner score, or None when only exact replay applies.
fn midpoint(b: u32) -> Option<i128> {
    let y = (b >> 16) as u16;
    (y > 1 && y >> 15 == 0 && exponent(y) <= MAX_EXP)
        .then(|| i128::from(fixed(y) + fixed(y - 1)) * ONE / 2)
}
struct Enc {
    q: Vec<i8>,
    step: i64,
    max: i64,
    l1: i64,
    err: i64,
    err1: i64,
    qmax: i64,
    q1: i64,
}
/// Position encoding, or None when a coordinate is outside the fixed-point range.
fn enc(x: &[u32]) -> Option<Enc> {
    let b: Vec<u16> = x.iter().map(|v| bf(*v)).collect();
    if b.iter().any(|&v| exponent(v) > MAX_EXP) {
        return None;
    }
    let x: Vec<i64> = b.into_iter().map(fixed).collect();
    let max = x.iter().map(|v| v.abs()).max().unwrap();
    let mut step = 1;
    while 127 * step < max {
        step *= 2
    }
    let q: Vec<_> = x.iter().map(|v| ((v.abs() + step / 2) / step * v.signum()) as i8).collect();
    let errors = x.iter().zip(&q).map(|(&v, &a)| (v - i64::from(a) * step).abs());
    Some(Enc {
        max: max + 1,
        l1: x.iter().map(|v| v.abs()).sum::<i64>() + K as i64,
        err: errors.clone().max().unwrap() + 1,
        err1: errors.sum::<i64>() + K as i64,
        qmax: q.iter().map(|v| i64::from(v.abs()) * step).max().unwrap(),
        q1: q.iter().map(|v| i64::from(v.abs()) * step).sum(),
        q,
        step,
    })
}
// BF16 magnitudes sort as unsigned integers. A scale's conversion table is
// shared by all rows that use it, and built only through the largest value seen.
// Returns false, leaving `enc` stale, when the row is outside the fixed-point range.
fn encode_weight(row: &[u8], tables: &mut [Vec<u8>], enc: &mut Enc) -> bool {
    let magnitude = |p: &[u8]| u16::from_le_bytes([p[0], p[1]]) & 0x7fff;
    let peak = row.chunks_exact(2).map(magnitude).max().unwrap();
    if exponent(peak) > MAX_EXP {
        return false;
    }
    let max = fixed(peak);
    let mut shift = 0;
    while (127i64 << shift) < max {
        shift += 1;
    }
    let step = 1i64 << shift;
    let table = &mut tables[shift];
    for bits in table.len()..=usize::from(peak) {
        table.push(((fixed(bits as u16) + step / 2) >> shift) as u8);
    }
    let mut sum = 0i64;
    for (dst, p) in enc.q.iter_mut().zip(row.chunks_exact(2)) {
        let b = u16::from_le_bytes([p[0], p[1]]);
        let mag = table[usize::from(b & 0x7fff)] as i8;
        *dst = if b >> 15 == 0 { mag } else { -mag };
        sum += i64::from(mag);
    }
    enc.step = step;
    enc.max = max + 1;
    enc.qmax = i64::from(table[usize::from(peak)]) * step;
    enc.q1 = sum * step;
    // Half a quantization step plus one fixed-point unit bounds each residual.
    enc.err = step / 2 + 1;
    enc.err1 = K as i64 * enc.err;
    enc.l1 = (enc.q1 + enc.err1).min(K as i64 * enc.max);
    true
}
/// Upper bound, in units of 2^-80, on the ordered FP32 dot of the original operands.
fn upper(w: &Enc, xs: &Enc) -> i128 {
    use ziskos::syscalls::{DOT_F8_I8, SyscallDotF8Params, dot_f8_formats, syscall_dot_f8};
    let mul = |a: i64, b: i64| i128::from(a) * i128::from(b);
    let abs = mul(w.max, xs.l1).min(mul(w.l1, xs.max));
    assert!(abs < 1i128 << 120);
    let d = 85;
    let round = (abs * d + (1 << 24) - d - 1) / ((1 << 24) - d) + 1;
    let err = mul(w.err, xs.l1).min(mul(w.err1, xs.max)) + mul(w.qmax, xs.err1).min(mul(w.q1, xs.err));
    let p = SyscallDotF8Params {
        x: w.q.as_ptr().cast(),
        y: xs.q.as_ptr().cast(),
        n: K as u64,
        formats: dot_f8_formats(DOT_F8_I8, DOT_F8_I8),
        block: 0,
        out: core::ptr::null_mut(),
    };
    assert_eq!((p.x as usize | p.y as usize) & 7, 0);
    // SAFETY: both operands are K aligned INT8 values; one scalar is returned.
    let z = unsafe { syscall_dot_f8(&p) };
    i128::from(z) * mul(w.step, xs.step) + round + err
}
/// Checks that no row of `w` (first ID `first`) beats any claimed winner and
/// returns the mask of claimed winners found and verified in this range.
pub fn check(x: &[u32], w: &[u8], wins: &[(u32, u32)], first: u32) -> u32 {
    let n = wins.len();
    assert!((1..=32).contains(&n));
    assert_eq!(x.len(), n * K);
    assert_eq!(w.len() % (2 * K), 0);
    let mut kernel = pci_dotf8::Kernel::new(pci_f8_guests::Syscall);
    let mut seen = 0u32;
    let filters: Vec<_> = x
        .chunks_exact(K)
        .zip(wins)
        .map(|(v, &(_, bits))| Some((enc(v)?, midpoint(bits)?)))
        .collect();
    let mut fx = Vec::with_capacity(n * K);
    let mut positions = Vec::with_capacity(n);
    let mut out = vec![0.; n];
    let mut tables: Vec<Vec<u8>> = (0..64).map(|_| Vec::new()).collect();
    let mut wenc = Enc { q: vec![0; K], step: 0, max: 0, l1: 0, err: 0, err1: 0, qmax: 0, q1: 0 };
    for (r, row) in w.chunks_exact(2 * K).enumerate() {
        let id = first + r as u32;
        let encoded = encode_weight(row, &mut tables, &mut wenc);
        fx.clear();
        positions.clear();
        for (pos, filter) in filters.iter().enumerate() {
            let exact = match filter {
                Some((xs, mid)) if encoded && wins[pos].0 != id => upper(&wenc, xs) >= *mid,
                _ => true,
            };
            if exact {
                positions.push(pos);
                fx.extend_from_slice(&x[pos * K..(pos + 1) * K]);
            }
        }
        if positions.is_empty() {
            continue;
        }
        let m = positions.len();
        kernel.project_group_bf16(&fx, K, &[row], &mut [&mut out[..m]]);
        for (&pos, &f) in positions.iter().zip(&out) {
            assert!(f.is_finite());
            let (win, bits) = wins[pos];
            if id == win {
                assert_eq!(f.to_bits(), bits);
                seen |= 1 << pos;
            } else {
                let y = f32::from_bits(bits);
                assert!(f < y || f == y && id > win);
            }
        }
    }
    seen
}
