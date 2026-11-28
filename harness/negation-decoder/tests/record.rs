//! Use --release --ignored with PCI_RECORD_DIR pointing at framed V1 inputs
//! and their independent 32-byte .digest files. PCI_LAYER selects one index.
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

#[test]
#[ignore = "requires saved decoder records"]
fn saved_layer_digests() {
    let dir = PathBuf::from(env::var_os("PCI_RECORD_DIR").unwrap());
    let layers = match env::var("PCI_LAYER") {
        Ok(s) => {
            let i: usize = s.parse().unwrap();
            i..i + 1
        }
        Err(_) => 0..36,
    };
    for i in layers {
        let name = format!("layer{i:02}");
        let input = fs::read(dir.join(format!("{name}.v1.stdin"))).unwrap();
        let (prefix, record) = input.split_at(8);
        assert_eq!(
            u64::from_le_bytes(prefix.try_into().unwrap()),
            record.len() as u64
        );
        assert_eq!(
            u32::from_le_bytes(record[104..108].try_into().unwrap()) as usize,
            i
        );
        let expected = fs::read(dir.join(format!("{name}.digest"))).unwrap();
        let sha = |b: &[u8]| Sha256::digest(b).into();
        let (mut packet, exact) = pci_negation_decoder::build(record, [true; 7], sha).unwrap();
        assert_eq!(
            pci_layer::digest_of(record, &exact.receipt).as_slice(),
            expected,
            "{name}"
        );
        let witness_at = 16 + record.len();
        drop(input);
        assert_eq!(
            pci_negation_decoder::execute(&packet, sha, &mut pci_layer::project_batch_bf16)
                .unwrap()
                .as_slice(),
            expected,
            "{name}"
        );
        if i == 0 {
            let verify = |p: &[u8]| {
                pci_negation_decoder::execute(p, sha, &mut pci_layer::project_batch_bf16)
            };
            packet.push(0);
            assert_eq!(verify(&packet), Err("matrix count or trailing data"));
            packet.pop();
            assert!(verify(&packet[..packet.len() - 1]).is_err());
            packet[witness_at] = 2;
            assert_eq!(verify(&packet), Err("matrix mode"));
        }
        eprintln!("{name} matched");
    }
}
