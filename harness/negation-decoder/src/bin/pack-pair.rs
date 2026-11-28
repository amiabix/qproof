//! Pack two consecutive decoder layers for the decoder-pair guest. Inputs are framed v1
//! records or decoder packets. Only --check replays the raw and packed guests for parity.
use pci_negation_decoder::paired::{compress_soft, execute_pair, next_frame, pack_pair};
use sha2::{Digest, Sha256};
use std::{env, fs, io::Write};

fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn record(input: &[u8]) -> Result<&[u8], &'static str> {
    let mut src = input;
    let frame = next_frame(&mut src)?;
    if !src.is_empty() {
        return Err("trailing input");
    }
    let Some(packet) = frame.strip_prefix(b"PCINEGD1") else {
        return Ok(frame);
    };
    let len = u64::from_le_bytes(packet.get(..8).ok_or("packet length")?.try_into().unwrap());
    packet.get(8..).and_then(|r| r.get(..usize::try_from(len).ok()?)).ok_or("packet length")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    let check = args.last().is_some_and(|s| s == "--check");
    if check {
        args.pop();
    }
    if args.len() != 3 {
        return Err("usage: pack-pair LAYER_A.stdin LAYER_B.stdin OUTPUT.stdin [--check]".into());
    }
    let inputs = [fs::read(&args[0])?, fs::read(&args[1])?];
    let records = [record(&inputs[0])?, record(&inputs[1])?];
    let packet = pack_pair(records)?;
    let first = u32::from_le_bytes(records[0][104..108].try_into()?);
    let expected = if check {
        let mut legacy = records.into_iter();
        Some(pci_negation_decoder::execute_group(
            2, || legacy.next().unwrap(), sha, &mut pci_layer::project_batch_bf16,
        )?)
    } else {
        None
    };
    drop(inputs);
    if let Some(digest) = expected {
        let mut src = packet.as_slice();
        let mut kernel = pci_dotf8::Kernel::new(pci_dotf8::SoftDotF8);
        let actual =
            execute_pair(|| next_frame(&mut src).unwrap_or(&[]), sha, compress_soft, &mut kernel)?;
        if actual != digest || !src.is_empty() {
            return Err("pair digest differs from the legacy exact group".into());
        }
    }
    let digest = expected.map_or_else(|| "null".to_owned(), |bytes| {
        format!("\"{}\"", bytes.map(|b| format!("{b:02x}")).concat())
    });
    let mut output = fs::File::create_new(&args[2])?;
    output.write_all(&packet)?;
    output.flush()?;
    println!(
        r#"{{"kind":"decoder-pair","first":{},"bytes":{},"digest":{},"checked":{}}}"#,
        first,
        packet.len(),
        digest,
        check
    );
    Ok(())
}
