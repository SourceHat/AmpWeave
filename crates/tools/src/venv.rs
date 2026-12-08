use ampweave_core::sha256;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, io, path::Path};

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Receipt {
    python: String,
    pub packages: BTreeMap<String, Distribution>,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Distribution {
    metadata: BTreeMap<String, String>,
    pub version: String,
}

pub fn inventory(python: &Path) -> Result<Receipt> {
    ensure!(python.is_file(), "comparator interpreter is missing");
    let bin = python
        .parent()
        .context("expected a virtualenv interpreter")?;
    let env = bin.parent().context("expected a virtualenv interpreter")?;
    ensure!(
        bin.ends_with("bin"),
        "expected a virtualenv interpreter under bin/"
    );
    let cfg = fs::read_to_string(env.join("pyvenv.cfg")).context("read comparator pyvenv.cfg")?;
    let settings: BTreeMap<_, _> = cfg
        .lines()
        .filter_map(|line| {
            line.split_once('=')
                .map(|(key, value)| (key.trim(), value.trim()))
        })
        .collect();
    ensure!(
        settings.get("include-system-site-packages") == Some(&"false"),
        "comparator virtualenv must exclude system packages"
    );
    let version = settings
        .get("version_info")
        .or_else(|| settings.get("version"))
        .context("missing interpreter version in pyvenv.cfg")?;
    let pieces: Vec<_> = version.split('.').collect();
    ensure!(
        pieces.len() == 3 && pieces.iter().all(|part| part.parse::<u32>().is_ok()),
        "invalid Python version in pyvenv.cfg"
    );
    let site = env.join(format!(
        "lib/python{}.{}/site-packages",
        pieces[0], pieces[1]
    ));
    let mut packages = BTreeMap::new();
    for item in fs::read_dir(&site).with_context(|| format!("read {}", site.display()))? {
        let path = item?.path();
        ensure!(
            path.extension().is_none_or(|ext| ext != "egg-info"),
            "comparator dependencies must be installed as wheels"
        );
        if path.extension().is_none_or(|ext| ext != "dist-info") {
            continue;
        }
        let source = fs::read_to_string(path.join("METADATA"))?;
        let header = |key: &str| {
            source
                .lines()
                .take_while(|line| !line.is_empty())
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case(key))
                .map(|(_, value)| value.trim())
                .filter(|value| !value.is_empty())
                .with_context(|| format!("missing {key} in {}", path.display()))
        };
        let name = header("Name")?;
        let version = header("Version")?.to_owned();
        let mut metadata = BTreeMap::new();
        for file in ["METADATA", "WHEEL", "RECORD", "direct_url.json"] {
            match fs::read_to_string(path.join(file)) {
                Ok(bytes) => {
                    // The existing receipts hash the decoded text with universal newlines.
                    let normalized = bytes.replace("\r\n", "\n").replace('\r', "\n");
                    metadata.insert(file.to_owned(), sha256(normalized.as_bytes()));
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        ensure!(
            packages
                .insert(name.to_owned(), Distribution { metadata, version })
                .is_none(),
            "duplicate comparator distribution: {name}"
        );
    }
    ensure!(
        !packages.is_empty(),
        "no installed comparator distributions"
    );
    Ok(Receipt {
        python: (*version).into(),
        packages,
    })
}
