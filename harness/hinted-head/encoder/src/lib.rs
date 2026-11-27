//! Expose the layer executable's private hint function in this experiment.
//! Expand the read-only source as a module so its inner documentation stays valid.
use proc_macro::TokenStream;

#[proc_macro]
pub fn layer_encoder(_: TokenStream) -> TokenStream {
    let source = include_str!(
        "../../../../../../qwen-bf16-rmsnorm/Qproof/harness/layer-host/src/bin/encode-hints.rs"
    );
    format!("#[allow(dead_code)] mod layer {{ {source} pub(super) fn encode(w: &[u16], x: &[u16], bits: u32) -> u16 {{ hint(w, x, bits).expect(\"layer hint disagrees with reference\") }} }}")
        .parse().unwrap()
}
