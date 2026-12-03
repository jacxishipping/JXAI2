use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn output(program: &str, args: &[&str], directory: &Path) -> Option<String> {
    let out = Command::new(program)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args(args)
        .current_dir(directory)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}
fn emit(name: &str, value: &str) {
    println!(
        "cargo:rustc-env={name}={}",
        value.replace('\n', "\\n").replace('\r', "\\r")
    );
}
fn sources(path: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(path).expect("read source directory") {
        let path = entry.expect("read source entry").path();
        if path.is_dir() {
            sources(&path, files);
        } else if matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("rs" | "toml")
        ) {
            files.push(path);
        }
    }
}
fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("../..").canonicalize().unwrap();
    let mut files = Vec::new();
    sources(&root.join("crates"), &mut files);
    for name in [
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        ".cargo/config.toml",
        ".cargo/config",
    ] {
        let path = root.join(name);
        println!("cargo:rerun-if-changed={}", path.display());
        if path.is_file() {
            files.push(path);
        }
    }
    println!("cargo:rerun-if-changed={}", root.join("crates").display());
    println!("cargo:rerun-if-changed={}", root.join(".git").display());
    files.sort();
    let mut digest = Sha256::new();
    for path in files {
        let name = path
            .strip_prefix(&root)
            .unwrap()
            .to_str()
            .unwrap()
            .as_bytes();
        let bytes = fs::read(&path).expect("read source file");
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name);
        digest.update((bytes.len() as u64).to_le_bytes());
        digest.update(bytes);
    }
    emit("RCI_SOURCE_SHA256", &format!("{:x}", digest.finalize()));
    emit(
        "RCI_GIT_COMMIT",
        &output("git", &["rev-parse", "HEAD"], &root).unwrap_or_else(|| "unknown".into()),
    );
    emit(
        "RCI_GIT_DIRTY",
        &output(
            "git",
            &["status", "--porcelain", "--untracked-files=normal"],
            &root,
        )
        .map(|s| (!s.is_empty()).to_string())
        .unwrap_or_else(|| "unknown".into()),
    );
    emit(
        "RCI_RUSTC",
        &output(&env::var("RUSTC").unwrap(), &["-Vv"], &root).unwrap_or_else(|| "unknown".into()),
    );
    let mut overrides: Vec<_> = env::vars()
        .filter(|(k, _)| k.starts_with("CARGO_PROFILE_"))
        .collect();
    overrides.sort();
    for (key, _) in &overrides {
        println!("cargo:rerun-if-env-changed={key}");
    }
    emit(
        "RCI_PROFILE_OVERRIDES",
        &overrides
            .into_iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("\u{1f}"),
    );
    for (key, variable) in [
        ("RCI_TARGET", "TARGET"),
        ("RCI_PROFILE", "PROFILE"),
        ("RCI_OPT_LEVEL", "OPT_LEVEL"),
        ("RCI_DEBUG_INFO", "DEBUG"),
        ("RCI_RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"),
    ] {
        emit(key, &env::var(variable).unwrap_or_default());
    }
}
