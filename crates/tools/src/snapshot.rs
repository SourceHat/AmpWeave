use ampweave_core::{model::Snapshot, sha256_file};
use ampweave_replay::receipt::create_json;
use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use reqwest::{Client, Url};
use serde::Deserialize;
use serde_json::json;
use sha1::{Digest, Sha1};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Component, Path, PathBuf},
    time::Duration,
};

#[derive(Args)]
#[command(about = "Check local model files against the pinned Hub revision and seal them")]
pub struct Seal {
    #[arg(value_enum)]
    pack: Pack,
    #[arg(long)]
    dir: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    download: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Pack {
    Awq14,
    Awq4,
    Exl3,
}

#[derive(Deserialize)]
pub struct Pin {
    pub repo: String,
    pub revision: String,
}

pub const PINS: &str = include_str!("../../../configs/pins.json");

#[derive(Deserialize)]
struct HubObject {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    size: u64,
    oid: String,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

fn local_name(path: &str) -> bool {
    let mut parts = Path::new(path).components();
    matches!(parts.next(), Some(Component::Normal(name)) if name == path) && parts.next().is_none()
}

pub async fn seal(args: &Seal) -> Result<()> {
    #[derive(Deserialize)]
    struct Pins {
        models: BTreeMap<String, Pin>,
    }
    let pins: Pins = serde_json::from_str(PINS)?;
    let pack = match args.pack {
        Pack::Awq14 => "awq14",
        Pack::Awq4 => "awq4",
        Pack::Exl3 => "exl3",
    };
    let pin = pins.models.get(pack).context("missing model pin")?;
    if args.download {
        fs::create_dir_all(&args.dir)?;
    }
    let dir = args.dir.canonicalize().context("open model snapshot")?;
    ensure!(!args.out.exists(), "snapshot seal already exists");
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()?;
    let tree = client
        .get(format!(
            "https://huggingface.co/api/models/{}/tree/{}",
            pin.repo, pin.revision
        ))
        .send()
        .await?
        .error_for_status()?;
    ensure!(
        !tree.headers().contains_key(reqwest::header::LINK),
        "the pinned snapshot tree is paginated; refusing an incomplete seal"
    );
    let objects: Vec<HubObject> = tree.json().await?;
    let mut files = BTreeMap::new();
    for object in objects {
        ensure!(
            object.kind == "file" && local_name(&object.path),
            "expected a flat pinned snapshot; got {}",
            object.path
        );
        let path = dir.join(&object.path);
        let digest = match fs::symlink_metadata(&path) {
            Ok(_) => digest(&path, &object)?,
            Err(e) if args.download && e.kind() == io::ErrorKind::NotFound => {
                let base = format!(
                    "https://huggingface.co/{}/resolve/{}/",
                    pin.repo, pin.revision
                );
                let mut uri = Url::parse(&base)?;
                uri.path_segments_mut()
                    .map_err(|_| anyhow::anyhow!("invalid Hub URL"))?
                    .pop_if_empty()
                    .push(&object.path);
                let mut response = client.get(uri).send().await?.error_for_status()?;
                let mut temp = tempfile::NamedTempFile::new_in(&dir)?;
                let mut bytes = 0;
                while let Some(chunk) = response.chunk().await? {
                    bytes += chunk.len() as u64;
                    ensure!(
                        bytes <= object.size,
                        "download exceeds expected size: {}",
                        object.path
                    );
                    temp.write_all(&chunk)?;
                }
                let hash = digest(temp.path(), &object)?;
                temp.persist_noclobber(&path)?;
                hash
            }
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        };
        // Git attributes are verified but have never been part of a runtime seal.
        if !object.path.starts_with('.') {
            ensure!(
                files.insert(object.path, digest).is_none(),
                "duplicate snapshot member"
            );
        }
    }
    for file in Snapshot::open(&dir, None)?.files {
        ensure!(
            files.contains_key(&file),
            "unverified runtime snapshot file: {file}"
        );
    }
    if let Some(parent) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    create_json(
        &args.out,
        &json!({
            "repo": pin.repo,
            "revision": pin.revision,
            "schema": 1,
            "sha256": files,
        }),
    )?;
    println!("sealed {} files at {}", files.len(), pin.revision);
    Ok(())
}

fn digest(path: &Path, object: &HubObject) -> Result<String> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file() && metadata.len() == object.size,
        "not a regular file of the pinned size: {}",
        object.path
    );
    let hash = if let Some(lfs) = &object.lfs {
        let hash = sha256_file(path)?;
        ensure!(
            lfs.size == metadata.len() && hash == lfs.oid,
            "Hub LFS checksum mismatch: {}",
            object.path
        );
        hash
    } else {
        let mut git = Sha1::new();
        git.update(format!("blob {}\0", object.size));
        io::copy(&mut fs::File::open(path)?, &mut git)?;
        ensure!(
            hex::encode(git.finalize()) == object.oid,
            "Hub Git checksum mismatch: {}",
            object.path
        );
        sha256_file(path)?
    };
    Ok(hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_same_size_edit_cannot_be_sealed_as_the_pinned_blob() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("weights.json");
        let object = HubObject {
            kind: "file".into(),
            path: "weights.json".into(),
            size: 6,
            oid: "ce013625030ba8dba906f756967f9e9ca394464a".into(),
            lfs: None,
        };
        fs::write(&path, b"hello\n")?;
        assert_eq!(digest(&path, &object)?, ampweave_core::sha256(b"hello\n"));
        fs::write(&path, b"HELLO\n")?;
        assert!(digest(&path, &object).is_err());
        Ok(())
    }
}
