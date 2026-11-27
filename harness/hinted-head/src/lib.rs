//! Layer-compatible envelope: hint count, row-major u16 hints, original record.
pub fn split(data: &[u8]) -> (&[u8], Vec<u16>) {
    let count = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
    let (hints, record) = data[4..].split_at(2 * count);
    let stack = hints
        .chunks_exact(2)
        .rev()
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect();
    (record, stack)
}
