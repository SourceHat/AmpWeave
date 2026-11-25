use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use meshify_core::chat::ChatTokenizer;
use meshify_replay::{
    fixtures::{Generate, Manifest, Split, Suite, generate},
    receipt::ArmLock,
    report,
    run::{ClientConfig, Route, replay},
};
use std::{path::PathBuf, time::Duration};

#[derive(Parser)]
#[command(
    version,
    about = "Versioned Meshify workload generator and OpenAI SSE replay"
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
        #[arg(long)]
        manifest: PathBuf,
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
        } => {
            let manifest = Manifest::read(&manifest)?;
            manifest.verify_prompts(&ChatTokenizer::load(&model_dir)?)?;
            println!("verified {} requests", manifest.fixtures.len());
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
            serde_json::to_string_pretty(&meshify_replay::boundary::evaluate(&design)?)?
        ),
    }
    Ok(())
}
