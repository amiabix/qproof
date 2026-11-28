//! Lossless decoder pair (pci_negation_decoder::paired): input from pack-pair.
#![no_main]
ziskos::entrypoint!(main);

fn compress(state: &mut [u32; 8], blocks: &[u8]) {
    // SAFETY: the decoder passes whole 64-byte blocks from 8-byte aligned u64 buffers.
    unsafe { ziskos::zisklib::sha256f_compress_c(state.as_mut_ptr(), blocks.as_ptr(), blocks.len() / 64) }
}

fn main() {
    let mut kernel = pci_dotf8::Kernel::new(pci_f8_guests::Syscall);
    let digest = pci_negation_decoder::paired::execute_pair(
        ziskos::io::read_slice,
        pci_f8_guests::sha,
        compress,
        &mut kernel,
    )
    .expect("invalid decoder pair");
    ziskos::io::commit_slice(&digest);
}
