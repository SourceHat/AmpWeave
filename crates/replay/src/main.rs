use ampweave_core::chat::ChatTokenizer;
use ampweave_replay::{
    fixtures::{Generate, Manifest, Split, Suite, generate, verify_manifests},
    receipt::ArmLock,
    report,
    run::{ClientConfig, Route, replay},
};
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use std::{
    collections::HashSet,
    fs::File,
    io::{BufWriter, Write},
    num::NonZeroUsize,
    path::PathBuf,
    time::Duration,
};

#[derive(Parser)]
#[command(
    version,
    about = "Versioned AmpWeave workload generator and OpenAI SSE replay"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Copy, Clone, ValueEnum)]
enum Workload {
    DecodeCode,
    DecodeProse,
    Prefill8k,
    Prefill16k,
    Warm,
    Mixed,
    Limits,
    SlotWave,
    Tool,
    Compact,
    CompactWave,
}

impl From<Workload> for Suite {
    fn from(value: Workload) -> Self {
        match value {
            Workload::DecodeCode => Self::DecodeCode,
            Workload::DecodeProse => Self::DecodeProse,
            Workload::Prefill8k => Self::Prefill8k,
            Workload::Prefill16k => Self::Prefill16k,
            Workload::Warm => Self::Warm,
            Workload::Mixed => Self::Mixed,
            Workload::Limits => Self::Limits,
            Workload::SlotWave => Self::SlotWave,
            Workload::Tool => Self::Tool,
            Workload::Compact => Self::Compact,
            Workload::CompactWave => Self::CompactWave,
        }
    }
}

#[derive(Copy, Clone, ValueEnum)]
enum Phase {
    Dev,
    HeldOut,
}

#[derive(Subcommand)]
enum Command {
    Generate {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, value_enum)]
        suite: Workload,
        #[arg(long, value_enum)]
        split: Phase,
        #[arg(long)]
        seed: u64,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        #[arg(long, default_value_t = 1.)]
        rate: f64,
        #[arg(long, default_value_t = 180)]
        window_s: u64,
        #[arg(long, default_value_t = 192)]
        decode_cap: u32,
        #[arg(long)]
        out: PathBuf,
    },
    Verify {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, required = true)]
        manifest: Vec<PathBuf>,
        /// Reject cold prompts sharing this many leading tokens with another prompt.
        #[arg(long)]
        cold_prefix_limit: Option<NonZeroUsize>,
    },
    /// Export the checked input IDs from workload manifests for engine traces.
    TraceCases {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=256))]
        max_steps: Option<u32>,
        #[arg(required = true)]
        manifests: Vec<PathBuf>,
    },
    Replay {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        endpoint: reqwest::Url,
        #[arg(long)]
        model: String,
        #[arg(long, required_unless_present = "smoke", conflicts_with = "smoke")]
        arm_lock: Option<PathBuf>,
        #[arg(long)]
        smoke: bool,
        #[arg(long)]
        rendered: bool,
        #[arg(long, conflicts_with = "rendered")]
        template_kwargs: bool,
        #[arg(long, requires = "smoke", conflicts_with = "rendered")]
        native_tool_check: bool,
        #[arg(long)]
        token_env: Option<String>,
        #[arg(long, default_value_t = 90_000)]
        deadline_ms: u64,
        #[arg(long)]
        out: PathBuf,
    },
    Report {
        run: PathBuf,
    },
    Compare {
        #[arg(required = true, num_args = 4..)]
        runs: Vec<PathBuf>,
    },
    Boundary {
        design: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Generate {
            model_dir,
            suite,
            split,
            seed,
            concurrency,
            rate,
            window_s,
            decode_cap,
            out,
        } => {
            let chat = ChatTokenizer::load(&model_dir)?;
            let manifest = generate(
                &chat,
                &Generate {
                    suite: suite.into(),
                    split: match split {
                        Phase::Dev => Split::Dev,
                        Phase::HeldOut => Split::HeldOut,
                    },
                    seed,
                    concurrency,
                    offered_rps: rate,
                    window_ms: window_s
                        .checked_mul(1000)
                        .context("offer window too long")?,
                    decode_cap,
                },
            )?;
            manifest.verify_prompts(&chat)?;
            manifest.write(&out)?;
            println!(
                "{} requests and {} primers",
                manifest.fixtures.len(),
                manifest.header.primers.len()
            );
        }
        Command::Verify {
            model_dir,
            manifest,
            cold_prefix_limit,
        } => {
            let requests = verify_manifests(
                &ChatTokenizer::load(&model_dir)?,
                &manifest,
                cold_prefix_limit,
            )?;
            println!("verified {requests} requests");
        }
        Command::TraceCases {
            model_dir,
            out,
            max_steps,
            manifests,
        } => {
            let chat = ChatTokenizer::load(&model_dir)?;
            let mut out = BufWriter::new(File::create_new(out)?);
            let mut stems = HashSet::new();
            let mut count = 0;
            for path in &manifests {
                let stem = path
                    .file_stem()
                    .and_then(|name| name.to_str())
                    .context("invalid manifest filename")?;
                ensure!(stems.insert(stem), "duplicate manifest name: {stem}");
                let manifest = Manifest::read(path)?;
                ensure!(
                    chat.tokenizer_sha256 == manifest.header.tokenizer_sha256
                        && chat.template_sha256 == manifest.header.template_sha256,
                    "manifest tokenizer or template differs"
                );
                for request in manifest.fixtures {
                    let (_, ids) = request.prompt.checked_render(&chat)?;
                    let steps =
                        max_steps.map_or(request.output_cap, |cap| cap.min(request.output_cap));
                    ensure!((1..=256).contains(&steps), "trace step cap must be 1-256");
                    serde_json::to_writer(
                        &mut out,
                        &serde_json::json!({
                            "id": format!("{stem}:{}", request.id),
                            "input_ids": ids,
                            "steps": steps,
                        }),
                    )?;
                    writeln!(out)?;
                    count += 1;
                }
            }
            out.flush()?;
            println!("exported {count} trace cases");
        }
        Command::Replay {
            model_dir,
            manifest,
            endpoint,
            model,
            arm_lock,
            smoke: _,
            rendered,
            template_kwargs,
            native_tool_check,
            token_env,
            deadline_ms,
            out,
        } => {
            ensure!(deadline_ms > 0, "deadline must be positive");
            let token = token_env
                .map(|key| {
                    std::env::var(&key)
                        .with_context(|| format!("missing environment variable {key}"))
                })
                .transpose()?;
            let lock = arm_lock.map(|path| ArmLock::load(&path)).transpose()?;
            replay(
                &manifest,
                &model_dir,
                lock,
                ClientConfig {
                    endpoint,
                    model,
                    token,
                    route: if rendered {
                        Route::Rendered
                    } else {
                        Route::Chat
                    },
                    chat_template_kwargs: template_kwargs,
                    native_tool_check,
                    deadline: Duration::from_millis(deadline_ms),
                },
                &out,
            )
            .await?;
        }
        Command::Report { run } => {
            let (receipt, rows) = report::load(&run)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report::summarize(&receipt, &rows))?
            );
        }
        Command::Compare { runs } => println!(
            "{}",
            serde_json::to_string_pretty(&report::matched(&runs)?)?
        ),
        Command::Boundary { design } => println!(
            "{}",
            serde_json::to_string_pretty(&ampweave_replay::boundary::evaluate(&design)?)?
        ),
    }
    Ok(())
}
