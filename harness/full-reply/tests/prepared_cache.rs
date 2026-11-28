use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};

fn write(path: &Path, value: &Value) -> std::io::Result<()> {
    fs::write(path, value.to_string())
}

#[test]
fn prepare_rejects_a_stale_cached_packet_before_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    for dir in ["inputs", "wide", "elf"] {
        fs::create_dir(root.join(dir)).unwrap();
    }
    let digest = "12".repeat(32);
    write(
        &root.join("wide/expected.json"),
        &json!({
            "reply": [1], "positions": 1, "children": [
                {"name":"embed","digest":digest,"receipt":{}}, {"name":"head-00000"}
            ]
        }),
    )
    .unwrap();
    for path in [
        "elf/embed",
        "elf/layer",
        "elf/head",
        "wide/embed.stdin",
        "request.json",
        "release.json",
    ] {
        fs::write(root.join(path), "{}").unwrap();
    }
    write(
        &root.join("inputs/layer00.json"),
        &json!({"digest":digest,"receipt":{}}),
    )
    .unwrap();
    write(
        &root.join("layer00.json"),
        &json!({
            "digest":digest,"checked":true,"stdin_sha256":format!("{:x}", Sha256::digest(b"{}"))
        }),
    )
    .unwrap();
    fs::write(root.join("layer00.stdin"), b"different bytes").unwrap();
    let cmd = Command::new(env!("CARGO_BIN_EXE_qproof-reply"))
        .arg("prepare")
        .arg(root)
        .arg(root.join("work"))
        .arg(root.join("release.json"))
        .arg(root.join("elf"))
        .args(["prepared", "15"])
        .env("PREPARED_LAYERS", root)
        .output()
        .unwrap();
    assert!(!cmd.status.success());
    assert!(
        String::from_utf8_lossy(&cmd.stderr).contains("cached packet checksum differs for layer00")
    );
    assert!(!root.join("work").exists());
}
