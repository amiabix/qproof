use sha2::{Digest, Sha256};
use std::{env, fs, io::Write};

fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn unframe(input: &[u8]) -> Result<&[u8], &'static str> {
    let (prefix, body) = input.split_at_checked(8).ok_or("missing length")?;
    let len =
        usize::try_from(u64::from_le_bytes(prefix.try_into().unwrap())).map_err(|_| "length")?;
    let (record, pad) = body.split_at_checked(len).ok_or("truncated v1 stdin")?;
    if pad.len() != (8 - len % 8) % 8 || pad.iter().any(|&b| b != 0) {
        return Err("bad v1 stdin padding");
    }
    Ok(record)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    if let [cmd, path] = args.as_slice() {
        if cmd == "--check-packet" {
            let bytes = fs::read(path)?;
            let digest = pci_negation_decoder::execute(
                unframe(&bytes)?,
                sha,
                &mut pci_layer::project_batch_bf16,
            )?;
            println!("{}", digest.map(|b| format!("{b:02x}")).concat());
            return Ok(());
        }
    }
    let check_soft = args.last().is_some_and(|s| s == "--check-soft");
    let check = check_soft || args.last().is_some_and(|s| s == "--check");
    if check {
        args.pop();
    }
    if !(2..=3).contains(&args.len()) {
        return Err(
            "usage: pack V1.stdin OUTPUT.stdin [exact|bbbbbbb] [--check|--check-soft]".into(),
        );
    }
    let modes = args
        .get(2)
        .map(|s| s.to_str().ok_or("non-UTF8 modes"))
        .transpose()?
        .unwrap_or("bbbbbbb");
    let input = fs::read(&args[0])?;
    let record = unframe(&input)?;
    let (packet, outcome) = if modes == "exact" {
        (
            None,
            pci_layer::execute_batched(record, sha, &mut pci_layer::project_batch_bf16)?,
        )
    } else {
        if modes.len() != 7 || !modes.bytes().all(|m| matches!(m, b'b' | b'e')) {
            return Err("expected exact or seven b/e modes in q,k,v,o,gate,up,down order".into());
        }
        let (packet, outcome) = pci_negation_decoder::build(
            record,
            std::array::from_fn(|i| modes.as_bytes()[i] == b'b'),
            sha,
        )?;
        (Some(packet), outcome)
    };
    let r = outcome.receipt;
    let hex = |h: [u8; 32]| h.map(|b| format!("{b:02x}")).concat();
    let digest = pci_layer::digest_of(record, &r);
    if check {
        let payload = packet.as_deref().unwrap_or(record);
        let actual = if check_soft {
            let mut kernel = pci_dotf8::Kernel::new(pci_dotf8::SoftDotF8);
            pci_negation_decoder::execute(payload, sha, &mut |x, cols, m, o| {
                kernel.project_group_bf16(x, cols, m, o)
            })?
        } else {
            pci_negation_decoder::execute(payload, sha, &mut pci_layer::project_batch_bf16)?
        };
        if actual != digest {
            return Err("decoder receipt differs from native exact outcome".into());
        }
    }
    let packet_hash: [u8; 32] = if let Some(packet) = packet {
        let mut output = fs::File::create_new(&args[1])?;
        let mut hasher = Sha256::new();
        let length = (packet.len() as u64).to_le_bytes();
        for bytes in [&length[..], &packet, &[0; 7][..(8 - packet.len() % 8) % 8]] {
            output.write_all(bytes)?;
            hasher.update(bytes);
        }
        output.flush()?;
        hasher.finalize().into()
    } else {
        fs::hard_link(&args[0], &args[1])?;
        sha(&input)
    };
    println!(
        r#"{{"kind":"layer","index":{},"positions":{},"first_prediction":{},"predictions":{},"input":"{}","output":"{}","weights":"{}","digest":"{}","stdin_sha256":"{}","checked":{}}}"#,
        u32::from_le_bytes(record[104..108].try_into()?),
        r.positions,
        r.first_prediction,
        r.predictions,
        hex(r.input),
        hex(r.output),
        hex(r.weights),
        hex(digest),
        hex(packet_hash),
        check
    );
    Ok(())
}

#[test]
fn reads_only_one_padded_frame() {
    let mut frame = 3u64.to_le_bytes().to_vec();
    frame.extend([1, 2, 3, 0, 0, 0, 0, 0]);
    assert_eq!(unframe(&frame), Ok(&[1, 2, 3][..]));
    assert!(unframe(&frame[..15]).is_err());
    frame[15] = 1;
    assert!(unframe(&frame).is_err());
}
