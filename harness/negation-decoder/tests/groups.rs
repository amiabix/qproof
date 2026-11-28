//! QPROOF_WORK points to a prepared full-reply package.
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn sha(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

fn packet(work: &Path, index: usize) -> Vec<u8> {
    let frame = fs::read(work.join(format!("inputs/layer{index:02}.stdin"))).unwrap();
    let len = usize::try_from(u64::from_le_bytes(frame[..8].try_into().unwrap())).unwrap();
    assert_eq!(frame.len(), 8 + len.next_multiple_of(8));
    frame[8..8 + len].to_vec()
}

#[test]
#[ignore = "requires prepared decoder packets"]
fn all_groups() {
    let work = std::env::var_os("QPROOF_WORK").unwrap();
    let work = Path::new(&work);
    let digests = fs::read_to_string(work.join("digests")).unwrap();
    let digests: Vec<_> = digests.lines().collect();
    for width in [2u8, 9] {
        let n = usize::from(width);
        for i in (0..36).step_by(n) {
            let mut indices = i..i + n;
            let run = |indices: &mut dyn Iterator<Item = usize>| {
                pci_negation_decoder::execute_group(
                    width,
                    || packet(work, indices.next().unwrap()),
                    sha,
                    &mut pci_layer::project_batch_bf16,
                )
            };
            let result = run(&mut indices).unwrap();
            let mut expected = b"qproof/decoder-group/v1".to_vec();
            expected.push(width);
            for d in &digests[1 + i..1 + i + n] {
                for pair in d.as_bytes().chunks_exact(2) {
                    expected
                        .push(u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap());
                }
            }
            assert_eq!(result, sha(&expected));
            if i == 0 {
                assert_eq!(
                    run(&mut [0, 2].into_iter()),
                    Err("disconnected decoder group")
                );
                assert_eq!(run(&mut [1].into_iter()), Err("misaligned decoder group"));
            }
            eprintln!("matched {width}-layer group {i}–{}", i + n - 1);
        }
    }
}
