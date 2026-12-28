use super::{Projection, parse_exl3_resident_mib};
use clap::Args;

#[cfg(feature = "native")]
pub(super) fn read_end_tokens(dir: &std::path::Path, vocab: usize) -> anyhow::Result<Vec<u32>> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Tokens {
        One(u32),
        Many(Vec<u32>),
    }
    #[derive(serde::Deserialize)]
    struct Generation {
        eos_token_id: Tokens,
    }
    let config: Generation =
        serde_json::from_reader(std::fs::File::open(dir.join("generation_config.json"))?)?;
    let end = match config.eos_token_id {
        Tokens::One(id) => vec![id],
        Tokens::Many(ids) => ids,
    };
    anyhow::ensure!(
        !end.is_empty() && end.iter().all(|&id| (id as usize) < vocab),
        "invalid end tokens"
    );
    Ok(end)
}

#[derive(Args, Default)]
pub(crate) struct ServeOptions {
    #[arg(
        long,
        help = "Idle prefill rows (default: 512; 1024 for the CMP EXL3 profile)"
    )]
    pub idle_chunk: Option<usize>,
    #[arg(
        long,
        value_enum,
        help = "Projection (default: eager; exl3-multi-row for the CMP EXL3 profile)"
    )]
    pub projection: Option<Projection>,
    #[arg(long, value_parser = clap::value_parser!(u32).range(..=4096),
          help = "Resident BF16 MLP MiB on 14B AWQ eager (0 disables; CMP profile defaults to 4096)")]
    pub awq_resident_mib: Option<u32>,
    #[arg(long, value_parser = parse_exl3_resident_mib,
          help = "Net resident FP16 MLP MiB on 14B EXL3 multi-row (0, 3072 or 4096; CMP profile defaults to 4096)")]
    pub exl3_resident_mib: Option<u32>,
    #[arg(
        long,
        help = "Use device greedy selection (enabled by the CMP residency profiles)"
    )]
    pub gpu_greedy: bool,
    /// Opt in to wider EXL3 prefill tiles for the validated mixed batch.
    #[arg(long)]
    pub exl3_wide_prefill: bool,
}

#[cfg(any(feature = "native", test))]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ResolvedServe {
    pub idle_chunk: usize,
    pub projection: Projection,
    pub awq_resident_mib: u32,
    pub exl3_resident_mib: u32,
    pub gpu_greedy: bool,
}

pub(crate) fn full_geometry(context: usize, slots: usize, pool: usize, mixed: usize) -> bool {
    (context, slots, pool, mixed) == (32_768, 4, 49_152, 256)
}

#[cfg(any(feature = "native", test))]
pub(crate) fn supports_board(device: &ampweave_cuda::DeviceInfo) -> bool {
    device.name == "NVIDIA CMP 170HX" && device.memory_mib == 65_536 && device.compute == "8.0"
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::Parser;

    const AWQ: &str = "Qwen/Qwen3-14B-AWQ";
    const EXL3: &str = "async0x42/Qwen3-14B-exl3_4.0bpw";

    fn options(flags: &[&str]) -> ServeOptions {
        let cli = Cli::try_parse_from(
            [
                "ampweave",
                "serve",
                "--model-dir",
                "pack",
                "--snapshot-lock",
                "lock",
                "--device",
                "GPU-checked",
                "--max-context",
                "32768",
                "--max-running",
                "4",
                "--kv-tokens",
                "49152",
            ]
            .into_iter()
            .chain(flags.iter().copied()),
        )
        .unwrap();
        match cli.command {
            Command::Serve { options, .. } => options,
            _ => unreachable!(),
        }
    }

    #[test]
    fn qualified_cmp_selects_both_tested_recipes() {
        let defaults = options(&[]);
        assert_eq!(
            defaults.resolve(AWQ, true),
            ResolvedServe {
                idle_chunk: 512,
                projection: Projection::Eager,
                awq_resident_mib: 4096,
                exl3_resident_mib: 0,
                gpu_greedy: true,
            }
        );
        assert_eq!(
            defaults.resolve(EXL3, true),
            ResolvedServe {
                idle_chunk: 1024,
                projection: Projection::Exl3MultiRow,
                awq_resident_mib: 0,
                exl3_resident_mib: 4096,
                gpu_greedy: true,
            }
        );
    }

    #[test]
    fn profiles_keep_the_reference_on_other_boards_or_geometries() {
        let mut device = ampweave_cuda::DeviceInfo {
            uuid: "GPU-checked".into(),
            name: "NVIDIA CMP 170HX".into(),
            driver: String::new(),
            memory_mib: 65_536,
            power_limit_w: 250.,
            compute: "8.0".into(),
            occupied: false,
        };
        assert!(supports_board(&device));
        device.memory_mib = 49_152;
        assert!(!supports_board(&device));
        device.memory_mib = 65_536;
        device.compute = "12.0".into();
        assert!(!supports_board(&device));
        assert!(full_geometry(32_768, 4, 49_152, 256));
        for (ctxt, slots, pool, mixed) in [
            (8_192, 4, 49_152, 256),
            (32_768, 2, 49_152, 256),
            (32_768, 4, 40_960, 256),
            (32_768, 4, 49_152, 128),
        ] {
            assert!(!full_geometry(ctxt, slots, pool, mixed));
        }
        let defaults = options(&[]);
        for (repo, cmp) in [(AWQ, false), (EXL3, false), ("Qwen/Qwen3-4B-AWQ", true)] {
            assert_eq!(
                defaults.resolve(repo, cmp),
                ResolvedServe {
                    idle_chunk: 512,
                    projection: Projection::Eager,
                    awq_resident_mib: 0,
                    exl3_resident_mib: 0,
                    gpu_greedy: false,
                }
            );
        }
    }

    #[test]
    fn explicit_budgets_preserve_reference_or_manual_settings() {
        let awq = options(&["--awq-resident-mib", "0"]).resolve(AWQ, true);
        assert_eq!(awq.awq_resident_mib, 0);
        assert!(!awq.gpu_greedy);
        let exl3 = options(&["--exl3-resident-mib", "0"]).resolve(EXL3, true);
        assert_eq!(exl3.exl3_resident_mib, 0);
        assert_eq!(exl3.projection, Projection::Eager);
        assert_eq!(exl3.idle_chunk, 512);
        assert!(!exl3.gpu_greedy);
        let manual = options(&["--awq-resident-mib", "3072", "--gpu-greedy"]).resolve(AWQ, true);
        assert_eq!(manual.awq_resident_mib, 3072);
        assert!(manual.gpu_greedy);
    }

    #[test]
    fn explicit_projection_or_conflicting_chunk_stays_in_control() {
        let eager = options(&["--projection", "eager"]).resolve(EXL3, true);
        assert_eq!(eager.projection, Projection::Eager);
        assert_eq!(eager.exl3_resident_mib, 0);
        let smaller = options(&["--idle-chunk", "512"]).resolve(EXL3, true);
        assert_eq!(smaller.idle_chunk, 512);
        assert_eq!(smaller.exl3_resident_mib, 0);
        let marlin = options(&["--projection", "marlin"]).resolve(AWQ, true);
        assert_eq!(marlin.projection, Projection::Marlin);
        assert_eq!(marlin.awq_resident_mib, 0);
        let wide =
            options(&["--projection", "exl3-multi-row", "--exl3-wide-prefill"]).resolve(EXL3, true);
        assert_eq!(wide.projection, Projection::Exl3MultiRow);
        assert_eq!(wide.exl3_resident_mib, 0);
    }

    #[test]
    fn trace_keeps_eager_without_residency() {
        let cli = Cli::try_parse_from([
            "ampweave",
            "trace",
            "--model-dir",
            "pack",
            "--snapshot-lock",
            "lock",
            "--device",
            "GPU-checked",
            "--cases",
            "cases",
            "--out",
            "out",
        ])
        .unwrap();
        match cli.command {
            Command::Trace {
                idle_chunk,
                projection,
                awq_resident_mib,
                exl3_resident_mib,
                gpu_greedy,
                ..
            } => {
                assert_eq!(idle_chunk, 512);
                assert_eq!(projection, Projection::Eager);
                assert_eq!((awq_resident_mib, exl3_resident_mib), (0, 0));
                assert!(!gpu_greedy);
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(any(feature = "native", test))]
impl ServeOptions {
    pub fn resolve(&self, repo: &str, qualified_cmp_profile: bool) -> ResolvedServe {
        // An explicit budget also opts out of the automatic companion settings.
        let automatic = qualified_cmp_profile
            && !self.exl3_wide_prefill
            && self.awq_resident_mib.is_none()
            && self.exl3_resident_mib.is_none();
        let awq = automatic
            && repo == "Qwen/Qwen3-14B-AWQ"
            && matches!(self.projection, None | Some(Projection::Eager))
            && matches!(self.idle_chunk, None | Some(512));
        let exl3 = automatic
            && repo == "async0x42/Qwen3-14B-exl3_4.0bpw"
            && matches!(self.projection, None | Some(Projection::Exl3MultiRow))
            && matches!(self.idle_chunk, None | Some(1024));
        ResolvedServe {
            idle_chunk: self.idle_chunk.unwrap_or(if exl3 { 1024 } else { 512 }),
            projection: self.projection.unwrap_or(if exl3 {
                Projection::Exl3MultiRow
            } else {
                Projection::Eager
            }),
            awq_resident_mib: self.awq_resident_mib.unwrap_or(if awq { 4096 } else { 0 }),
            exl3_resident_mib: self
                .exl3_resident_mib
                .unwrap_or(if exl3 { 4096 } else { 0 }),
            gpu_greedy: self.gpu_greedy || awq || exl3,
        }
    }
}
