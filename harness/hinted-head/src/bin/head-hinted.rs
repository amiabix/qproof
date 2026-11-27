#![no_main]
ziskos::entrypoint!(main);

fn main() {
    let input = ziskos::io::read_slice();
    let (record, hints) = hinted_head_bench::split(&input);
    let mut k = pci_dotf8::Kernel::new(pci_f8_guests::Syscall);
    k.hints = hints;
    let result = pci_stages::head::execute_with(record, pci_f8_guests::sha, &mut |x, w, out| {
        assert_eq!(k.hints.len(), out.len(), "one hint per logit");
        k.project_group_bf16(x, pci_stages::DIM as usize, &[w], &mut [out]);
        assert!(k.hints.is_empty());
    })
    .expect("head shard rejected");
    #[cfg(feature = "logit-parity")]
    {
        let bytes: Vec<_> = result.logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        ziskos::io::commit_slice(&pci_f8_guests::sha(&bytes));
    }
    #[cfg(not(feature = "logit-parity"))]
    ziskos::io::commit_slice(&result.digest);
}
