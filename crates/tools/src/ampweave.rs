use ampweave_core::{
    ampweave::{FORMAT, Inkling, MAX_WEIGHT_BYTES, Manifest, check_layer, pack_layer, write_shard},
    model::{Dtype, SnapshotSeal, WeightArchive},
    sha256_file,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io,
    path::{Path, PathBuf},
};

#[derive(Args)]
#[command(about = "Convert a sealed Inkling source and routed calibration to AmpWeave")]
pub struct Pack {
    #[arg(long)]
    source: PathBuf,
    #[arg(long)]
    source_lock: PathBuf,
    #[arg(long)]
    calibration: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Write only the routed expert block for this physical layer.
    #[arg(long)]
    layer: Option<usize>,
}

#[derive(Deserialize)]
struct CalibrationReceipt {
    format: String,
    sha256: String,
    visits: BTreeMap<usize, usize>,
}

fn copy_metadata(src: &Path, dst: &Path, source: &SnapshotSeal, name: &str) -> Result<()> {
    ensure!(
        source.sha256.contains_key(name),
        "unsealed source metadata: {name}"
    );
    fs::copy(src.join(name), dst.join(name))?;
    Ok(())
}

pub fn pack(args: &Pack) -> Result<()> {
    ensure!(!args.out.exists(), "output already exists");
    let parent = args
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".ampweave-")
        .tempdir_in(parent)?;
    let dir = stage.path();
    let seal = SnapshotSeal::read(&args.source_lock)?;
    seal.verify(&args.source)?;
    ensure!(
        seal.sha256.contains_key("config.json"),
        "unsealed source config"
    );
    let model = Inkling::read(&args.source)?;
    let archive = WeightArchive::open(&args.source)?;
    for name in &archive.files {
        ensure!(
            seal.sha256.contains_key(name),
            "unsealed source archive member {name}"
        );
    }
    let text = &model.text_config;
    let experts = text.experts();
    let layers = match args.layer {
        Some(layer) if layer < text.num_hidden_layers => vec![layer],
        Some(_) => anyhow::bail!("layer outside the model"),
        None => (0..text.num_hidden_layers).collect(),
    };

    let recipe = args.calibration.join("calibration.json");
    let calibration: CalibrationReceipt = serde_json::from_reader(File::open(&recipe)?)?;
    ensure!(
        calibration.format == "ampweave-routed-moments-v1",
        "unknown calibration format"
    );
    let calibration_hash = sha256_file(&recipe)?;
    ensure!(
        sha256_file(&args.calibration.join("model.safetensors"))? == calibration.sha256,
        "calibration payload digest mismatch"
    );
    let moments = WeightArchive::open(&args.calibration)?;
    ensure!(
        moments.files == BTreeSet::from(["model.safetensors".to_owned()]),
        "expected one calibration shard"
    );
    fs::copy(&recipe, dir.join("calibration.json"))?;

    let mut index = BTreeMap::new();
    let mut weight_bytes = 0;
    for &i in &layers {
        let key = format!("layer{i}.moments");
        let visits = text.visits().filter(|&layer| layer == i).count();
        ensure!(
            calibration.visits.get(&i) == Some(&visits),
            "incomplete calibration visits at layer {i}"
        );
        moments.require(&key, Dtype::F32, &[experts.count, experts.hidden])?;
        let activation = moments
            .read(&key)?
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect::<Vec<_>>();
        let tensors = pack_layer(&archive, experts, i, &activation)
            .with_context(|| format!("pack expert layer {i}"))?;
        let shard = format!("ampweave-layer-{i:03}.safetensors");
        let specs = tensors
            .iter()
            .map(|(k, v)| (k.clone(), (v.dtype, v.shape.clone())))
            .collect();
        let bytes = write_shard(&dir.join(&shard), &specs, |name, out| {
            let data = &tensors[name].bytes;
            out.write_all(data)?;
            Ok(data.len() as u64)
        })?;
        ensure!(
            bytes == experts.packed_bytes(),
            "packed weight count mismatch"
        );
        for name in tensors.into_keys() {
            index.insert(name, shard.clone());
        }
        weight_bytes += bytes;
        eprintln!("Packed layer {i}: {bytes} bytes");
    }
    if args.layer.is_none() {
        let shard = "ampweave-core.safetensors";
        let specs: BTreeMap<_, _> = archive
            .tensors
            .iter()
            .filter(|(key, _)| {
                !key.contains(".mlp.experts.") && !key.contains(".mtp.") && !key.starts_with("mtp.")
            })
            .map(|(k, v)| (k.clone(), (v.dtype, v.shape.clone())))
            .collect();
        ensure!(
            specs
                .values()
                .all(|(dtype, _)| matches!(dtype, Dtype::Bf16 | Dtype::F32)),
            "unexpected source nonexpert tensor dtype"
        );
        weight_bytes += write_shard(&dir.join(shard), &specs, |name, out| {
            Ok(io::copy(&mut archive.open_tensor(name)?, out)?)
        })?;
        for name in specs.into_keys() {
            index.insert(name, shard.to_owned());
        }
        let mut config: serde_json::Value =
            serde_json::from_reader(File::open(args.source.join("config.json"))?)?;
        config["quantization_config"] = json!({"quant_method": FORMAT});
        config
            .as_object_mut()
            .context("source config is not an object")?
            .remove("mtp_config");
        serde_json::to_writer_pretty(File::create(dir.join("config.json"))?, &config)?;
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "generation_config.json",
            "processor_config.json",
            "special_tokens_map.json",
        ] {
            copy_metadata(&args.source, dir, &seal, name)?;
        }
    }
    ensure!(
        weight_bytes <= MAX_WEIGHT_BYTES,
        "packed weights exceed the v1 limit"
    );
    serde_json::to_writer_pretty(
        File::create(dir.join("model.safetensors.index.json"))?,
        &json!({ "metadata": { "total_size": weight_bytes }, "weight_map": index }),
    )?;
    let manifest = Manifest {
        format: FORMAT.to_owned(),
        source_repo: seal.repo,
        source_revision: seal.revision,
        calibration_sha256: calibration_hash,
        experts,
        layers,
        weight_bytes,
    };
    serde_json::to_writer_pretty(File::create(dir.join("ampweave.json"))?, &manifest)?;
    let verified = WeightArchive::open(dir)?;
    for &layer in &manifest.layers {
        check_layer(&verified, layer, experts)?;
    }
    let mut hashes = BTreeMap::new();
    for f in fs::read_dir(dir)? {
        let f = f?;
        ensure!(f.file_type()?.is_file(), "unexpected output member");
        let name = f
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("non-UTF-8 output filename"))?;
        hashes.insert(name, sha256_file(&f.path())?);
    }
    serde_json::to_writer_pretty(
        File::create(dir.join("snapshot.lock.json"))?,
        &json!({
            "schema": 1, "repo": manifest.source_repo, "revision": manifest.source_revision, "sha256": hashes,
        }),
    )?;
    // No-replace directory rename, including when another converter wins the race.
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let src = CString::new(dir.as_os_str().as_bytes())?;
    let dst = CString::new(args.out.as_os_str().as_bytes())?;
    if unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    } != 0
    {
        return Err(io::Error::last_os_error()).context("publish converted directory");
    }
    println!("Wrote {} bytes to {}", weight_bytes, args.out.display());
    Ok(())
}
