//! Full-size synthetic layers: the lossless pair equals the legacy width-2 group and
//! rejects malformed packets. Run with --release.
use pci_dotf8::{Kernel, SoftDotF8};
use pci_layer::{TENSOR_LEN, encode, execute_batched, project_batch_bf16};
use pci_negation_decoder::{execute_group, paired::*};
use sha2::{Digest, Sha256};
use std::ops::Range;

fn sha(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

fn tensors(mut s: u64) -> Vec<Vec<u8>> {
    TENSOR_LEN
        .iter()
        .enumerate()
        .map(|(slot, &n)| {
            let norm = [0, 4, 5, 8].contains(&slot);
            (0..n)
                .flat_map(|i| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let exp = match () {
                        _ if norm => 127,
                        _ if i % 997 == 0 => 0,
                        _ if i % 251 == 0 => 90 + (s >> 9) % 30,
                        _ => 117 + (s >> 9) % 4,
                    };
                    ((s & 0x807f) as u16 | (exp as u16) << 7).to_le_bytes()
                })
                .collect()
        })
        .collect()
}

fn run(packet: &[u8]) -> Result<[u8; 32], &'static str> {
    let mut src = packet;
    let mut kernel = Kernel::new(SoftDotF8);
    execute_pair(|| next_frame(&mut src).unwrap_or(&[]), sha, compress_soft, &mut kernel)
}

fn frames(packet: &[u8]) -> Vec<Range<usize>> {
    let mut src = packet;
    let mut out = vec![];
    while !src.is_empty() {
        let f = next_frame(&mut src).unwrap();
        let at = f.as_ptr() as usize - packet.as_ptr() as usize;
        out.push(at..at + f.len());
    }
    out
}

#[test]
#[ignore = "two full 4B-model layer packets; run explicitly in release mode"]
fn synthetic_pair_matches_legacy_group() {
    let t = 2;
    let x: Vec<f32> = (0..t * 2560).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
    let id = |i| [i; 32];
    let r0 = encode(id(1), id(2), id(3), 0, 1, &x, &tensors(1));
    let out0 = execute_batched(&r0, sha, &mut project_batch_bf16).unwrap().output;
    let r1 = encode(id(1), id(2), id(3), 1, 1, &out0, &tensors(2));
    assert_eq!(pack_pair([&r0, &r0]), Err("misaligned decoder pair"));
    let mut wrong_header = r1[..pci_layer::FIXED].to_vec();
    wrong_header[72] ^= 1;
    assert_eq!(pack_pair([&r0, &wrong_header]), Err("decoder pair headers differ"));
    let mut legacy = [&r0, &r1].into_iter();
    let want = execute_group(2, || legacy.next().unwrap(), sha, &mut project_batch_bf16).unwrap();
    drop(legacy);
    let packet = pack_pair([&r0, &r1]).unwrap();
    drop((r0, r1));
    assert_eq!(run(&packet), Ok(want));

    // magic, layer 0 fixed, x, norms, q..down, layer 1 fixed, norms, q..down.
    let f = frames(&packet);
    assert_eq!(f.len(), 20);
    let q0 = f[4].start;
    let codes = q0 + 16 + 4096 * 2560;
    let code = (codes..f[4].end).find(|&i| packet[i] & 15 != 15).unwrap();
    let cases: [(&str, Box<dyn Fn(&mut Vec<u8>)>, Result<(), &str>); 11] = [
        ("magic", Box::new(|p| p[f[0].start] ^= 1), Err("pair magic")),
        ("q weight", Box::new(|p| p[q0 + 16] ^= 1), Ok(())),
        ("q exponent", Box::new(|p| p[q0] ^= 1), Ok(())),
        ("layer 1 down weight", Box::new(|p| p[f[19].start + 16] ^= 1), Ok(())),
        ("table padding", Box::new(|p| p[q0 + 15] = 1), Err("packed tensor")),
        ("extra exception code", Box::new(|p| p[code] |= 15), Err("packed tensor")),
        ("missing last frame", Box::new(|p| p.truncate(f[19].start - 8)), Err("truncated decoder input")),
        ("other suite", Box::new(|p| p[f[11].start + 40] ^= 1), Err("disconnected decoder group")),
        ("other prediction window", Box::new(|p| p[f[11].start + 156] = 2), Err("disconnected decoder group")),
        ("other request", Box::new(|p| p[f[11].start + 72] ^= 1), Err("disconnected decoder group")),
        (
            "misaligned",
            Box::new(|p| {
                p[f[1].start + 104] = 1;
                p[f[11].start + 104] = 2;
            }),
            Err("misaligned decoder group"),
        ),
    ];
    let mut bad = packet.clone();
    for (name, mutate, verdict) in &cases {
        bad.clone_from(&packet);
        mutate(&mut bad);
        let got = run(&bad);
        match verdict {
            Ok(()) => assert!(got.is_ok_and(|d| d != want), "{name}: {got:?}"),
            Err(e) => assert_eq!(got, Err(*e), "{name}"),
        }
    }
}
