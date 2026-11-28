//! Assemble and check a whole greedy-reply claim using the existing proof toolchain.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env,
    error::Error,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    process::Command,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
fn write(path: &Path, v: &Value) -> Result<()> {
    Ok(fs::write(path, serde_json::to_vec_pretty(v)?)?)
}
fn tool(var: &str, default: &str) -> Command {
    Command::new(env::var_os(var).unwrap_or_else(|| default.into()))
}
fn run(c: &mut Command) -> Result<()> {
    let status = c.status()?;
    if !status.success() {
        return Err(format!("{c:?} failed ({status})").into());
    }
    Ok(())
}
fn place(src: &Path, dst: &Path) -> Result<()> {
    if !src.is_file() {
        return Err(format!("missing {}", src.display()).into());
    }
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst)?;
    }
    Ok(())
}
fn hash(path: &Path) -> Result<String> {
    let mut sha = Sha256::new();
    io::copy(&mut fs::File::open(path)?, &mut sha)?;
    Ok(hex::encode(sha.finalize()))
}
fn role(n: &str) -> &'static str {
    if n == "embed" {
        "embed"
    } else if n.starts_with("layer") {
        "layer"
    } else {
        "head"
    }
}
fn roster(groups: usize) -> Vec<String> {
    std::iter::once("embed".into())
        .chain((0..36).map(|i| format!("layer{i:02}")))
        .chain((0..groups).map(|i| format!("head-{i:05}")))
        .collect()
}
fn names(work: &Path) -> Result<Vec<String>> {
    let raw = fs::read_to_string(work.join("roster"))?;
    for log in 13..=15 {
        let ns = roster(151936usize.div_ceil(1 << log));
        if ns.iter().map(String::as_str).eq(raw.lines()) {
            return Ok(ns);
        }
    }
    Err("unexpected number or order of jobs".into())
}
fn preflight(work: &Path, release: &Path, request: &Path) -> Result<()> {
    let ns = names(work)?;
    let expected = fs::read_to_string(work.join("digests"))?;
    if expected.lines().count() != ns.len() {
        return Err("roster and receipt counts differ".into());
    }
    let padding = "00".repeat(224);
    for (name, digest) in ns.iter().zip(expected.lines()) {
        if fs::read_to_string(work.join(format!("receipts/{name}")))?.trim()
            != format!("{digest}{padding}")
        {
            return Err(format!("expected public output differs for {name}").into());
        }
    }
    run(tool("PCI_CLIENT", "pci-client")
        .arg("check-prepared")
        .arg("--release")
        .arg(release)
        .arg("--request")
        .arg(request)
        .arg("--bundle")
        .arg(work.join("prepared"))
        .arg("--digests")
        .arg(work.join("digests")))
}
fn pair_claims(input: &Path, n: usize) -> Result<Vec<[u32; 2]>> {
    let mut f = fs::File::open(input)?;
    let mut h = [0; 16];
    f.read_exact(&mut h)?;
    if &h[8..] != b"QWING001" {
        return Err("head packer magic".into());
    }
    let mut claims = Vec::new();
    for _ in 0..n {
        let mut b = [0u8; 8];
        f.read_exact(&mut b)?;
        claims.push([
            u32::from_le_bytes(b[..4].try_into()?),
            u32::from_le_bytes(b[4..].try_into()?),
        ]);
    }
    Ok(claims)
}
fn prepare(
    source: &Path,
    out: &Path,
    release: &Path,
    elf: &Path,
    mode: &str,
    log: u32,
) -> Result<()> {
    if !(13..=15).contains(&log) {
        return Err("range width must be 13, 14 or 15".into());
    }
    if out.exists() {
        return Err("choose a new package directory; an existing package can be reused".into());
    }
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::Builder::new()
        .prefix(".reply-")
        .tempdir_in(parent)?;
    let w = tmp.path();
    for sub in [
        "prepared", "elf", "inputs", "receipts", "pins", "proofs", "logs",
    ] {
        fs::create_dir(w.join(sub))?;
    }
    let manifest = read(&source.join("wide/expected.json"))?;
    let reply = manifest["reply"].as_array().ok_or("reply")?;
    if reply.is_empty() || reply.len() > 32 {
        return Err("winner receipt v1 supports 1..32 predictions".into());
    }
    let pos = manifest["positions"].as_u64().ok_or("positions")?;
    let n = reply.len();
    if !(n as u64..=512).contains(&pos) {
        return Err("unsupported window".into());
    }
    let stages = manifest["children"].as_array().ok_or("stages")?;
    let shard = stages
        .iter()
        .find(|s| s["name"] == "head-00000")
        .ok_or("head weights")?;
    let ns = roster(151936usize.div_ceil(1 << log));
    let mut children = Vec::new();
    let mut digests = String::new();
    for name in ["embed", "layer", "head"] {
        place(&elf.join(name), &w.join("elf").join(name))?;
    }
    let pins = read(release)?;
    write(&w.join("setup.json"), &pins["setup_vk"])?;
    place(release, &w.join("release.json"))?;
    place(&source.join("request.json"), &w.join("request.json"))?;
    for (i, name) in ns.iter().enumerate() {
        let input = w.join(format!("inputs/{name}.stdin"));
        let mut checked_input_hash = None;
        let (receipt, digest) = if i == 0 {
            place(&source.join("wide/embed.stdin"), &input)?;
            let e = stages
                .iter()
                .find(|s| s["name"] == "embed")
                .ok_or("embedding receipt")?;
            (
                e["receipt"].clone(),
                e["digest"].as_str().ok_or("embedding digest")?.to_owned(),
            )
        } else if i <= 36 {
            let raw = source.join(format!("inputs/{name}.v1.stdin"));
            let e = read(&source.join(format!("inputs/{name}.json")))?;
            if mode == "prepared" {
                let dir = PathBuf::from(
                    env::var_os("PREPARED_LAYERS")
                        .ok_or("prepared mode requires PREPARED_LAYERS")?,
                );
                let cached = read(&dir.join(format!("{name}.json")))?;
                if cached["checked"] != true || cached["digest"] != e["digest"] {
                    return Err(format!("wrong cached receipt for {name}").into());
                }
                place(&dir.join(format!("{name}.stdin")), &input)?;
                if let Some(hash) = cached.get("stdin_sha256") {
                    checked_input_hash =
                        Some(hash.as_str().ok_or("invalid cached input hash")?.to_owned());
                } else {
                    // Older sidecars only identify the receipt. Replay the actual cached packet.
                    let replay = tool("DECODER_PACK", "pack")
                        .arg("--check-packet")
                        .arg(&input)
                        .output()?;
                    if !replay.status.success()
                        || Some(std::str::from_utf8(&replay.stdout)?.trim()) != e["digest"].as_str()
                    {
                        return Err(format!("cached packet replay disagrees for {name}").into());
                    }
                }
            } else {
                let packed = tool("DECODER_PACK", "pack")
                    .arg(&raw)
                    .arg(&input)
                    .arg(mode)
                    .arg("--check")
                    .output()?;
                if !packed.status.success() {
                    return Err(format!(
                        "packing {name}: {}",
                        String::from_utf8_lossy(&packed.stderr)
                    )
                    .into());
                }
                let checked: Value = serde_json::from_slice(&packed.stdout)?;
                if checked["checked"] != true || checked["digest"] != e["digest"] {
                    return Err(format!("native replay disagrees for {name}").into());
                }
            }
            let mut rc = e["receipt"].clone();
            let obj = rc.as_object_mut().ok_or("layer receipt")?;
            obj.remove("evidence");
            obj.insert("kind".into(), json!("layer"));
            (rc, e["digest"].as_str().ok_or("layer digest")?.to_owned())
        } else {
            let group = i - 37;
            let h = w.join("packing");
            fs::create_dir(&h)?;
            run(tool("WINNER_PACK", "pack-winner")
                .arg(source)
                .arg(&h)
                .arg(log.to_string())
                .arg(group.to_string()))?;
            fs::rename(h.join("group.stdin"), &input)?;
            let digest = hex::encode(fs::read(h.join("expected.bin"))?);
            fs::remove_dir_all(&h)?;
            let pairs = pair_claims(&input, n)?;
            let start = group << log;
            let end = (start + (1 << log)).min(151936);
            let seen = pairs.iter().enumerate().fold(0u32, |mask, (p, pair)| {
                mask | (u32::from((start..end).contains(&(pair[0] as usize))) << p)
            });
            let rc = json!({"kind":"winner-range","first":start,"end":end,"positions":pos,"first_prediction":pos-n as u64,"predictions":n,"input":manifest["a36_root"],"weights":shard["receipt"]["weights"],"seen":seen,"winners":pairs});
            (rc, digest)
        };
        if hex::decode(&digest)?.len() != 32 {
            return Err("invalid result digest".into());
        }
        digests.push_str(&digest);
        digests.push('\n');
        children.push(json!({"receipt":receipt,"proof":null}));
        fs::write(
            w.join(format!("receipts/{name}")),
            format!("{digest}{}\n", "00".repeat(224)),
        )?;
        let mut pins = String::new();
        for path in [
            format!("elf/{}", role(name)),
            format!("inputs/{name}.stdin"),
            format!("receipts/{name}"),
            "setup.json".into(),
        ] {
            let actual = hash(&w.join(&path))?;
            if path.starts_with("inputs/")
                && checked_input_hash.as_ref().is_some_and(|h| h != &actual)
            {
                return Err(format!("cached packet checksum differs for {name}").into());
            }
            pins += &format!("{actual}  {path}\n");
        }
        fs::write(w.join(format!("pins/{name}.sha256")), pins)?;
    }
    write(
        &w.join("prepared/bundle.json"),
        &json!({"format":"pci-proof-bundle/v1","reply":reply,"children":children}),
    )?;
    fs::write(w.join("roster"), ns.join("\n") + "\n")?;
    fs::write(w.join("digests"), &digests)?;
    preflight(w, release, &source.join("request.json"))?;
    let embed = source.join("proofs/embed.proof.bin");
    if embed.is_file() {
        let verified = tool("PCI_CLIENT", "pci-client")
            .arg("proof")
            .arg("--release")
            .arg(release)
            .arg("--kind")
            .arg("embed")
            .arg("--digest")
            .arg(digests.lines().next().ok_or("missing embedding digest")?)
            .arg("--proof")
            .arg(&embed)
            .status()?;
        if verified.success() {
            place(&embed, &w.join("proofs/embed.proof.bin"))?;
        }
    }
    fs::rename(tmp.path(), out)?;
    Ok(())
}
fn verify_bundle(work: &Path, release: &Path, request: &Path) -> Result<()> {
    let ns = names(work)?;
    let mut b = read(&work.join("prepared/bundle.json"))?;
    let rows = b["children"].as_array_mut().ok_or("children")?;
    if rows.len() != ns.len() {
        return Err("wrong bundle size".into());
    }
    for (row, name) in rows.iter_mut().zip(ns) {
        row["proof"] = json!(format!("{name}.proof.bin"));
    }
    let path = work.join("proofs");
    let mut tmp = tempfile::NamedTempFile::new_in(&path)?;
    serde_json::to_writer(&mut tmp, &b)?;
    tmp.persist(path.join("bundle.json"))?;
    run(tool("PCI_CLIENT", "pci-client")
        .arg("verify")
        .arg("--release")
        .arg(release)
        .arg("--request")
        .arg(request)
        .arg("--bundle")
        .arg(path))
}
fn enrolled(release: &Path, recurser: &Path) -> Result<()> {
    let pins = read(release)?;
    let winner = &pins["programs"]["winner-range"];
    let key: [u64; 4] = serde_json::from_value(read(recurser)?)?;
    if winner["programs"].as_array().is_none_or(Vec::is_empty)
        || winner["recurser_vk"] != json!(key)
    {
        return Err(
            "winner programs and matching recurser key must be enrolled before proving".into(),
        );
    }
    Ok(())
}
fn prove(work: &Path, release: &Path, request: &Path, recurser: &Path) -> Result<()> {
    let work = work.canonicalize()?;
    let release = release.canonicalize()?;
    let request = request.canonicalize()?;
    preflight(&work, &release, &request)?;
    enrolled(&release, recurser)?;
    for name in names(&work)? {
        prove_leaf(&work, &release, &name)?;
    }
    finish(&work, &release, &request, recurser)
}
fn prove_leaf(work: &Path, release: &Path, name: &str) -> Result<()> {
    if !names(work)?.iter().any(|n| n == name) {
        return Err("unknown leaf".into());
    }
    let script = env::var_os("PROVE_CHILD")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../f8-guests/prove-child.sh")
        });
    run(Command::new(script)
        .arg(&work)
        .arg(name)
        .env("CLIENT_RELEASE", &release)
        .env("PCI_HEAD_KIND", "winner-range")
        .env(
            "PCI_CLIENT",
            env::var_os("PCI_CLIENT").unwrap_or_else(|| "pci-client".into()),
        ))?;
    Ok(())
}
fn finish(work: &Path, release: &Path, request: &Path, recurser: &Path) -> Result<()> {
    preflight(work, release, request)?;
    enrolled(release, recurser)?;
    verify_bundle(work, release, request)?;
    let aggregate = work.join("aggregate");
    let verify = |path: &Path| {
        run(tool("PCI_CLIENT", "pci-client")
            .arg("verify-compact")
            .arg("--release")
            .arg(&release)
            .arg("--request")
            .arg(&request)
            .arg("--bundle")
            .arg(work.join("prepared"))
            .arg("--recurser-vk")
            .arg(recurser)
            .arg("--aggregate")
            .arg(path.join("aggregate.proof.bin")))
    };
    if aggregate.exists() {
        return verify(&aggregate);
    }
    let tmp = tempfile::tempdir_in(&work)?;
    run(tool("AGGREGATE_HOST", "pci-aggregate-host")
        .env("PCI_WINNER_RANGE", "1")
        .arg(work.join("elf/embed"))
        .arg(work.join("elf/layer"))
        .arg(work.join("elf/head"))
        .arg("--work")
        .arg(&work)
        .arg(tmp.path()))?;
    verify(tmp.path())?;
    fs::rename(tmp.path(), aggregate)?;
    Ok(())
}
fn emulate(work: &Path, selected: &str) -> Result<()> {
    let names = names(work)?;
    if selected != "all" && !names.iter().any(|n| n == selected) {
        return Err("unknown leaf".into());
    }
    for name in names.iter().filter(|n| selected == "all" || *n == selected) {
        let public = tempfile::NamedTempFile::new_in(work.join("logs"))?;
        let log = fs::File::create(work.join(format!("logs/{name}.emulator")))?;
        run(tool("ZISKEMU", "ziskemu")
            .arg("-e")
            .arg(work.join("elf").join(role(name)))
            .arg("-i")
            .arg(work.join(format!("inputs/{name}.stdin")))
            .arg("-o")
            .arg(public.path())
            .args(["-X", "--max-input-mem", "268435456", "-n", "1099511627776"])
            .stdout(log.try_clone()?)
            .stderr(log))?;
        let expected = fs::read_to_string(work.join(format!("receipts/{name}")))?;
        if fs::read(public.path())? != hex::decode(expected.trim())? {
            return Err(format!("{name} public output differs").into());
        }
        let report = fs::read_to_string(work.join(format!("logs/{name}.emulator")))?;
        println!("{name}: matched emulator public output");
        for line in report
            .lines()
            .filter(|l| l.starts_with("STEPS ") || l.starts_with("TOTAL "))
        {
            println!("{line}");
        }
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let usage = "qproof-reply prepare REQUEST_DIR NEW_WORK RELEASE ELF_DIR MATRIX_MODE RANGE_LOG2
  check WORK RELEASE REQUEST
  emulate WORK LEAF|all
  leaf WORK RELEASE REQUEST LEAF
  finish|prove WORK RELEASE REQUEST TRUSTED_RECURSER_VK";
    match args.as_slice() {
        [cmd, src, out, release, elf, mode, log] if cmd == "prepare" => prepare(
            src.as_ref(),
            out.as_ref(),
            release.as_ref(),
            elf.as_ref(),
            mode,
            log.parse()?,
        ),
        [cmd, work, release, request] if cmd == "check" => {
            preflight(work.as_ref(), release.as_ref(), request.as_ref())
        }
        [cmd, work, name] if cmd == "emulate" => emulate(work.as_ref(), name),
        [cmd, work, release, request, name] if cmd == "leaf" => {
            preflight(work.as_ref(), release.as_ref(), request.as_ref())?;
            prove_leaf(work.as_ref(), &Path::new(release).canonicalize()?, name)
        }
        [cmd, work, release, request, key] if cmd == "finish" => finish(
            work.as_ref(),
            release.as_ref(),
            request.as_ref(),
            key.as_ref(),
        ),
        [cmd, work, release, request, key] if cmd == "prove" => prove(
            work.as_ref(),
            release.as_ref(),
            request.as_ref(),
            key.as_ref(),
        ),
        _ => Err(usage.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn saved_roster_requires_all_ranges_in_order() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("roster");
        let mut jobs = roster(5);
        fs::write(&file, jobs.join("\n")).unwrap();
        assert_eq!(names(tmp.path()).unwrap().len(), 42);
        jobs[41] = jobs[40].clone();
        fs::write(&file, jobs.join("\n")).unwrap();
        assert!(names(tmp.path()).is_err());
    }
}
