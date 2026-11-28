#![no_main]
ziskos::entrypoint!(main);

fn main() {
    let packet = ziskos::io::read_slice();
    let mut kernel = pci_dotf8::Kernel::new(pci_f8_guests::Syscall);
    let digest =
        pci_negation_decoder::execute(&packet, pci_f8_guests::sha, &mut |x, cols, m, o| {
            kernel.project_group_bf16(x, cols, m, o)
        })
        .expect("decoder witness rejected");
    ziskos::io::commit_slice(&digest);
}
