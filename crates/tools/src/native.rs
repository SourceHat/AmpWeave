use crate::{git, root};
use anyhow::{Context, Result, ensure};
use clap::Args;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Args)]
#[command(about = "Stage reviewed CUDA source and notices from pinned Git objects")]
pub struct Prepare {
    #[arg(long, default_value = ".work/upstream")]
    upstream: PathBuf,
    #[arg(long, default_value = ".work/native-input")]
    out: PathBuf,
}

const PINS: [(&str, &str, &str); 3] = [
    (
        "vllm",
        "vllm-project/vllm",
        "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
    ),
    (
        "flashinfer",
        "flashinfer-ai/flashinfer",
        "61f84d72101563f78f51598dc4d9d82c24197055",
    ),
    (
        "exllamav3",
        "turboderp-org/exllamav3",
        "8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0",
    ),
];

struct Source {
    dir: PathBuf,
    revision: &'static str,
}

impl Source {
    fn open(parent: &Path, name: &str, repo: &str, revision: &'static str) -> Result<Self> {
        let dir = parent.join(name);
        fs::create_dir_all(&dir)?;
        if !dir.join(".git").exists() {
            git(&dir, &["init", "-q"])?;
        }
        if !Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["cat-file", "-e", &format!("{revision}^{{commit}}")])
            .output()?
            .status
            .success()
        {
            git(
                &dir,
                &[
                    "fetch",
                    "--depth=1",
                    &format!("https://github.com/{repo}.git"),
                    revision,
                ],
            )?;
        }
        Ok(Self { dir, revision })
    }

    fn read(&self, path: &str) -> Result<Vec<u8>> {
        git(&self.dir, &["show", &format!("{}:{path}", self.revision)])
    }

    fn text(&self, path: &str) -> Result<String> {
        Ok(String::from_utf8(self.read(path)?)?)
    }
}

fn span<'a>(text: &'a str, start: &str, end: &str, inclusive: bool) -> Result<&'a str> {
    let begin = text
        .find(start)
        .with_context(|| format!("missing {start}"))?;
    let tail = &text[begin..];
    let stop = tail.find(end).with_context(|| format!("missing {end}"))?;
    Ok(&tail[..stop + if inclusive { end.len() } else { 0 }])
}

pub fn prepare(args: &Prepare) -> Result<()> {
    let upstream = if args.upstream == Path::new(".work/upstream") {
        root().join(&args.upstream)
    } else {
        args.upstream.clone()
    };
    let out = std::path::absolute(if args.out == Path::new(".work/native-input") {
        root().join(&args.out)
    } else {
        args.out.clone()
    })?;
    let parent = out
        .parent()
        .context("native output needs a parent directory")?;
    fs::create_dir_all(parent)?;
    let temp = tempfile::Builder::new()
        .prefix(".meshify-native-")
        .tempdir_in(parent)?;
    let mut written = Vec::new();
    let mut write = |path: &str, bytes: &[u8]| -> Result<()> {
        let file = temp.path().join(path);
        fs::create_dir_all(file.parent().context("native source needs a parent")?)?;
        fs::write(file, bytes)?;
        written.push(path.to_owned());
        Ok(())
    };

    let mut sources = Vec::new();
    let mut revisions = String::new();
    for (name, repo, revision) in PINS {
        let src = Source::open(&upstream, name, repo, revision)?;
        write(&format!("licenses/{name}.LICENSE"), &src.read("LICENSE")?)?;
        let entries = git(&src.dir, &["ls-tree", "--name-only", revision])?;
        if entries
            .split(|&byte| byte == b'\n')
            .any(|name| name == b"NOTICE")
        {
            write(&format!("licenses/{name}.NOTICE"), &src.read("NOTICE")?)?;
        }
        sources.push(src);
        revisions.push_str(&format!("{name} {revision}\n"));
    }
    let [vllm, flashinfer, exl3] = sources.as_slice() else {
        unreachable!("native pin list has three sources");
    };

    const MARLIN: &str = "csrc/quantization/marlin/";
    for file in [
        "marlin.cuh",
        "marlin_dtypes.cuh",
        "kernel.h",
        "dequant.h",
        "marlin_mma.h",
        "marlin_template.h",
    ] {
        write(
            &format!("marlin/{file}"),
            &vllm.read(&format!("{MARLIN}{file}"))?,
        )?;
    }
    let header = "#include <torch/headeronly/util/Exception.h>";
    let scalar = vllm.text("csrc/core/scalar_type.hpp")?;
    ensure!(
        scalar.matches(header).count() == 1,
        "unexpected Marlin exception header"
    );
    let scalar = scalar.replace(header, concat!(
        "#include <stdexcept>\n#define STD_TORCH_CHECK(condition, ...) \\\n",
        "  do { if (!(condition)) throw std::runtime_error(\"invalid Marlin scalar type\"); } while (false)",
    ));
    write("marlin/core/scalar_type.hpp", scalar.as_bytes())?;
    let repack = vllm.text(&format!("{MARLIN}awq_marlin_repack.cu"))?;
    write(
        "marlin/repack.cuh",
        format!(
            "// From vLLM awq_marlin_repack.cu (Apache-2.0); host Torch wrapper removed.\n\
         #include \"marlin.cuh\"\n{}}}  // namespace marlin\n",
            span(
                &repack,
                "namespace marlin {",
                "}  // namespace marlin",
                false
            )?
        )
        .as_bytes(),
    )?;

    for file in [
        "attention/cascade.cuh",
        "attention/default_prefill_params.cuh",
        "attention/mask.cuh",
        "attention/prefill.cuh",
        "attention/state.cuh",
        "attention/variant_helper.cuh",
        "attention/variants.cuh",
        "cp_async.cuh",
        "exception.h",
        "fastdiv.cuh",
        "frag_layout_swizzle.cuh",
        "layout.cuh",
        "math.cuh",
        "mma.cuh",
        "page.cuh",
        "permuted_smem.cuh",
        "pos_enc.cuh",
        "utils.cuh",
        "vec_dtypes.cuh",
    ] {
        let path = format!("include/flashinfer/{file}");
        write(&path, &flashinfer.read(&path)?)?;
    }

    const EXL3: &str = "exllamav3/exllamav3_ext/";
    for file in [
        "arch.cuh",
        "compat.cuh",
        "ptx.cuh",
        "ptx_portable.cuh",
        "quant/exl3_dq.cuh",
        "quant/exl3_gemv_kernel.cuh",
        "quant/exl3_kernel_map.cuh",
        "quant/codebook.cuh",
        "quant/hadamard_inner.cuh",
    ] {
        write(
            &format!("exl3/{file}"),
            &exl3.read(&format!("{EXL3}{file}"))?,
        )?;
    }
    let util = exl3.text(&format!("{EXL3}util.cuh"))?;
    let reconstruct = exl3.text(&format!("{EXL3}quant/reconstruct.cu"))?;
    write(
        "exl3/quant/reconstruct.cuh",
        format!(
            "// From ExLlamaV3 reconstruct.cu/util.cuh (MIT); host Torch wrappers removed.\n\
         #include <cuda_fp16.h>\n#include \"../ptx.cuh\"\n{}\n{}\n\
         #include \"exl3_dq.cuh\"\n#include \"hadamard_inner.cuh\"\n{}{}",
            span(&util, "typedef struct __align__(8) half4", "half4;", true)?,
            span(
                &util,
                "union half2_uint32",
                "// Raise (with a Python stack trace",
                false
            )?,
            span(
                &reconstruct,
                "template <int K, int cb",
                "// Batched variant",
                false
            )?,
            span(
                &reconstruct,
                "// Fused reconstruct",
                "// Batched variant: blockIdx.z selects the matrix from per-matrix",
                false
            )?,
        )
        .as_bytes(),
    )?;
    write("revisions.txt", revisions.as_bytes())?;

    if out.exists() {
        for path in &written {
            ensure!(
                fs::read(out.join(path)).ok().as_ref() == Some(&fs::read(temp.path().join(path))?),
                "staged native input differs: {} (use a fresh --out directory)",
                out.join(path).display()
            );
        }
    } else {
        fs::rename(temp.path(), &out).with_context(|| format!("stage {}", out.display()))?;
    }
    println!(
        "verified {} pinned files in {}",
        written.len(),
        out.display()
    );
    Ok(())
}
