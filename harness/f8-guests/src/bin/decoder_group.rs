//! First frame: one byte (group width). Then one existing stdin frame per layer.
#![no_main]
ziskos::entrypoint!(main);

fn main() {
    let header = ziskos::io::read_slice();
    let [width] = header.as_ref() else {
        panic!("invalid group header")
    };
    let mut kernel = pci_dotf8::Kernel::new(pci_f8_guests::Syscall);
    let digest = pci_negation_decoder::execute_group(
        *width,
        ziskos::io::read_slice,
        pci_f8_guests::sha,
        &mut |x, cols, matrices, out| kernel.project_group_bf16(x, cols, matrices, out),
    )
    .expect("invalid decoder group");
    ziskos::io::commit_slice(&digest);
}
