//! Prepare and verify the complete hint stream against the native reference.
use pci_stages::{DIM, ROW_BYTES, head};
use sha2::{Digest, Sha256};
use std::{env, error::Error, fs};

head_encoder::layer_encoder!();

fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("expected INPUT.stdin OUTPUT.stdin".into());
    };
    let raw = fs::read(input)?;
    let prefix = raw.get(..8).ok_or("missing size")?;
    let record = &raw[8..];
    if u64::from_le_bytes(prefix.try_into()?) != record.len() as u64 {
        return Err("invalid size".into());
    }

    let mut hints = Vec::new();
    let reference = head::execute_with(record, sha, &mut |x, matrix, out| {
        head::reference_kernel(x, matrix, out);
        let activations: Vec<_> = x
            .iter()
            .map(|&bits| (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16)
            .collect();
        let rows = matrix.len() / ROW_BYTES;
        for (r, row) in matrix.chunks_exact(ROW_BYTES).enumerate() {
            let weights: Vec<_> = row
                .chunks_exact(2)
                .map(|p| u16::from_le_bytes([p[0], p[1]]))
                .collect();
            for (t, a) in activations.chunks_exact(DIM as usize).enumerate() {
                hints.push(layer::encode(&weights, a, out[t * rows + r].to_bits()));
            }
        }
    })?;
    let mut data = Vec::new();
    data.extend_from_slice(&u32::try_from(hints.len())?.to_le_bytes());
    for h in &hints {
        data.extend_from_slice(&h.to_le_bytes());
    }
    data.extend_from_slice(record);

    let (decoded, stack) = hinted_head_bench::split(&data);
    let mut k = pci_dotf8::Kernel::new(pci_dotf8::SoftDotF8);
    k.hints = stack;
    let candidate = head::execute_with(decoded, sha, &mut |x, w, out| {
        assert_eq!(k.hints.len(), out.len());
        k.project_group_bf16(x, DIM as usize, &[w], &mut [out]);
        assert!(k.hints.is_empty());
    })?;
    assert_eq!(reference.logits.len(), candidate.logits.len());
    let mut hash = Sha256::new();
    for (i, (a, b)) in reference.logits.iter().zip(&candidate.logits).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "logit {i}");
        hash.update(b.to_le_bytes());
    }
    assert_eq!(reference.digest, candidate.digest);
    let mut framed = Vec::with_capacity(8 + data.len());
    framed.extend_from_slice(&(data.len() as u64).to_le_bytes());
    framed.extend_from_slice(&data);
    framed.resize(framed.len().next_multiple_of(8), 0);
    fs::write(output, framed)?;
    println!(
        "nonzero hints {}/{}; all logits matched; SHA256 {:x}",
        hints.iter().filter(|&&h| h != 0).count(),
        hints.len(),
        hash.finalize()
    );
    println!(
        "receipt {}",
        candidate
            .digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    Ok(())
}
