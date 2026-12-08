use ampweave_core::model::WeightArchive;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    hint::black_box,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const SHARDS: usize = 12;
const PER_SHARD: usize = 512;
const SIZES: [usize; 4] = [4, 2048, 4608, 65_536];

struct Span {
    path: PathBuf,
    offset: u64,
    len: usize,
    tag: u8,
}

fn fixture(dir: &Path) -> Result<BTreeMap<String, Span>> {
    let mut index = BTreeMap::new();
    let mut spans = BTreeMap::new();
    let mut scratch = vec![0; *SIZES.iter().max().unwrap()];
    for shard in 0..SHARDS {
        let filename = format!("part-{shard:02}.safetensors");
        let path = dir.join(&filename);
        let mut header = BTreeMap::<String, Value>::new();
        let mut rows = Vec::new();
        let mut start = 0;
        for row in 0..PER_SHARD {
            let name = format!("s{shard:02}.w{:04}", PER_SHARD - 1 - row);
            let len = SIZES[row % SIZES.len()];
            header.insert(
                name.clone(),
                json!({"dtype": "U8", "shape": [len], "data_offsets": [start, start + len]}),
            );
            index.insert(name.clone(), filename.clone());
            rows.push((name, start, len, (row + shard * 43) as u8));
            start += len;
        }
        let header = serde_json::to_vec(&header)?;
        let mut file = File::create(&path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        for (name, start, len, tag) in rows {
            let data = &mut scratch[..len];
            data.fill(tag);
            file.write_all(data)?;
            spans.insert(
                name,
                Span {
                    path: path.clone(),
                    offset: (8 + header.len() + start) as u64,
                    len,
                    tag,
                },
            );
        }
    }
    File::create(dir.join("model.safetensors.index.json"))?
        .write_all(&serde_json::to_vec(&json!({"weight_map": index}))?)?;
    Ok(spans)
}

fn median(samples: impl Iterator<Item = f64>) -> f64 {
    let mut samples: Vec<_> = samples.collect();
    samples.sort_unstable_by(f64::total_cmp);
    let middle = samples.len() / 2;
    (samples[(samples.len() - 1) / 2] + samples[middle]) / 2.
}

fn main() -> Result<()> {
    let root = std::env::args_os()
        .nth(1)
        .context("pass a scratch directory")?;
    let dir = tempfile::tempdir_in(root)?;
    let spans = fixture(dir.path())?;
    let archive = WeightArchive::open(dir.path())?;
    ensure!(archive.tensors.len() == spans.len());
    let mut scratch = vec![0; *SIZES.iter().max().unwrap()];

    let mut run = |mode: usize, check: bool| -> Result<f64> {
        let start = Instant::now();
        let mut read = |span: &Span, source: &mut dyn Read| -> Result<()> {
            let data = &mut scratch[..span.len];
            source.read_exact(data)?;
            black_box(&data);
            if check {
                ensure!(data.iter().all(|&b| b == span.tag), "fixture byte mismatch");
            }
            Ok(())
        };
        if mode == 2 {
            archive.visit_in_file_order(|name, tensor, source| {
                let span = &spans[name];
                if check {
                    ensure!(tensor.byte_len() == span.len as u64);
                }
                read(span, source)
            })?;
        } else {
            for (name, span) in &spans {
                if mode == 0 {
                    // The prior per-tensor path checked the file and sought each time.
                    ensure!(fs::symlink_metadata(&span.path)?.is_file());
                    let mut file = File::open(&span.path)?;
                    file.seek(SeekFrom::Start(span.offset))?;
                    read(span, &mut file)?;
                } else {
                    read(span, &mut archive.open_tensor(name)?)?;
                }
            }
        }
        Ok(start.elapsed().as_secs_f64() * 1000.)
    };

    // Check all bytes and warm the page cache before measuring I/O overhead.
    for mode in 0..3 {
        run(mode, true)?;
    }
    let mut samples = Vec::new();
    for _ in 0..6 {
        samples.push([
            run(0, false)?,
            run(1, false)?,
            run(2, false)?,
            run(0, false)?,
        ]);
    }
    let old = median(samples.iter().flat_map(|times| [times[0], times[3]]));
    let cached = median(samples.iter().map(|times| times[1]));
    let ordered = median(samples.iter().map(|times| times[2]));
    let wins = |index: usize| samples.iter().filter(|t| t[index] < t[0].min(t[3])).count();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "warm_synthetic_shards": SHARDS,
            "tensor_count": spans.len(),
            "payload_bytes": spans.values().map(|span| span.len as u64).sum::<u64>(),
            "all_payloads_matched": true,
            "sample_order": ["open_seek", "cached_positional", "file_order", "open_seek"],
            "samples_ms": samples,
            "median_open_seek_ms": old,
            "median_cached_positional_ms": cached,
            "median_file_order_ms": ordered,
            "cached_positional_wins": wins(1),
            "file_order_wins": wins(2),
        }))?
    );
    Ok(())
}
