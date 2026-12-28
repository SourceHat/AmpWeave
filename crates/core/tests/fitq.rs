use ampweave_core::{
    fitq::{Kind, Manifest},
    sha256,
};
use anyhow::Result;
use half::f16;
use serde_json::Value;
use std::{fs, path::Path};

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .collect()
}

#[test]
fn upstream_vectors() -> Result<()> {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fitq");
    let expected: Value = serde_json::from_slice(&fs::read(base.join("expected.json"))?)?;
    for folder in ["single", "sharded"] {
        let a = Manifest::open(&base.join(folder))?;
        let m = a.fitq().unwrap();
        m.verify_shards(&a)?;
        assert_eq!(m.tensors.len(), expected.as_object().unwrap().len());
        for (key, r) in &m.tensors {
            let read = |k: &str| a.read(&r.parts[k]);
            let e = &expected[key];
            if r.kind == Kind::Exact {
                assert_eq!(sha256(&read("data")?), e["raw_sha256"]);
                continue;
            }
            if r.kind == Kind::Signs {
                let w = words(&read("bits")?);
                let b = (0..r.shape[0])
                    .map(|i| ((w[i / 32] >> (i % 32)) & 1) as u8)
                    .collect::<Vec<_>>();
                assert_eq!(sha256(&b), e["neg_sha256"]);
                continue;
            }
            let (n, k) = r.matrix()?;
            let mut data = vec![0u8; n * k];
            let row = matches!(r.kind, Kind::Int8Row | Kind::PackedRow);
            if let Some(code) = r.code {
                let w = words(&read("streams")?);
                if row {
                    for (src, dst) in w
                        .chunks_exact(code.row_words(k)?)
                        .zip(data.chunks_exact_mut(k))
                    {
                        code.decode(src, dst)?;
                    }
                } else {
                    for (j, src) in w.chunks_exact(code.words()).enumerate() {
                        let mut tile = [0u8; 256];
                        code.decode(src, &mut tile)?;
                        for (i, &v) in tile.iter().enumerate() {
                            data[(j % (n / 16) * 16 + i / 16) * k + j / (n / 16) * 16 + i % 16] = v;
                        }
                    }
                }
            } else {
                data = read("u8")?;
            }
            let scales = if row {
                read("scale")?
                    .chunks_exact(2)
                    .map(|b| f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                    .collect::<Vec<_>>()
            } else {
                words(&read("s_row")?)
                    .into_iter()
                    .map(f32::from_bits)
                    .collect()
            };
            let center = r.code.map_or(128., |c| c.centre());
            let v = data
                .iter()
                .enumerate()
                .flat_map(|(i, &q)| {
                    ((q as f32 - center) * r.unit.unwrap_or(1.) * scales[i / k]).to_le_bytes()
                })
                .collect::<Vec<_>>();
            assert_eq!(
                sha256(&v),
                e[if row {
                    "values_f32_sha256"
                } else {
                    "rotated_f32_sha256"
                }],
                "{key}"
            );
        }
    }
    Ok(())
}

#[test]
fn refuses_wrong_parts_and_corrupt_payloads() -> Result<()> {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fitq/single");
    let dir = tempfile::tempdir()?;
    for f in fs::read_dir(base)? {
        let f = f?;
        fs::copy(f.path(), dir.path().join(f.file_name()))?;
    }
    let p = dir.path().join("model.safetensors");
    let mut b = fs::read(&p)?;
    let off = u64::from_le_bytes(b[..8].try_into()?) as usize + 8;
    b[off] ^= 1;
    fs::write(p, b)?;
    let archive = Manifest::open(dir.path())?;
    let err = archive.fitq().unwrap().verify_shards(&archive).unwrap_err();
    assert!(
        err.to_string().contains("FITQ tensor checksum mismatch"),
        "{err:#}"
    );
    let p = dir.path().join("fitq_manifest.json");
    let mut doc: Value = serde_json::from_slice(&fs::read(&p)?)?;
    doc["tensors"]["L0.in.shared_proj"]["parts"]["bits"] = Value::from("other.signs");
    fs::write(&p, serde_json::to_vec(&doc)?)?;
    let err = Manifest::read(dir.path()).unwrap_err();
    assert!(
        err.to_string().contains("manifest signature mismatch"),
        "{err:#}"
    );
    // Also exercise the physical mapping check after the manifest digest passes.
    doc["meta"]["signature"] = Value::from("0".repeat(64));
    let sig = sha256(&serde_json::to_vec(&doc)?);
    doc["meta"]["signature"] = Value::from(sig);
    fs::write(p, serde_json::to_vec(&doc)?)?;
    let err = Manifest::read(dir.path()).unwrap_err();
    assert!(format!("{err:#}").contains("wrong FITQ part"), "{err:#}");
    Ok(())
}
