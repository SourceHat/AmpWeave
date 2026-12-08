//! A host-staged MiMo pipeline. Each CUDA stream stays on its owner thread.
use super::{
    Checkpoint, Gpu,
    rank::Limits,
    stage::{Stage, Turn, Value, Work, plan_with_vision},
};
use ampweave_core::{
    ampweave::{PAGE, vision::ImageInput},
    glm5::placement::{Budget, Stage as Placement},
    mimo::vision::Layout,
    scheduler::{GenerationRow, ScoreRow},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeSet,
    ops::Range,
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
};

type Reply<T> = mpsc::Sender<Result<T>>;

enum Command {
    Load(
        Arc<Checkpoint>,
        Range<usize>,
        Limits,
        u64,
        Option<Arc<Layout>>,
        Reply<u64>,
    ),
    Forward(Value, Arc<Turn>, Reply<Value>),
    Embed(Vec<u32>, usize, usize, Reply<Vec<u16>>),
    Images(usize, Vec<ImageInput>, Reply<()>),
    ReleaseImages(Vec<usize>, Reply<()>),
    Propose(usize, usize, Vec<u16>, Reply<Option<u32>>),
    Copy(usize, usize, Reply<()>),
}

struct Owner {
    send: Option<mpsc::Sender<Command>>,
    thread: Option<JoinHandle<()>>,
    available: u64,
}

impl Owner {
    fn open(uuid: &str) -> Result<Self> {
        let (send, receive) = mpsc::channel();
        let (opened, ready) = mpsc::channel();
        let name = uuid.to_owned();
        let thread = thread::Builder::new()
            .name("ampweave-mimo-rank".into())
            .spawn(move || {
                let start = || -> Result<_> {
                    let gpu = Gpu::open_ampweave(&name)?;
                    gpu.full_precision_reduction(true)?;
                    Ok((gpu.memory()?.0 as u64, gpu))
                };
                let (available, gpu) = match start() {
                    Ok(ready) => ready,
                    Err(error) => {
                        let _ = opened.send(Err(error));
                        return;
                    }
                };
                if opened.send(Ok(available)).is_err() {
                    return;
                }
                let mut unused = Some(gpu);
                let mut stage = None::<Stage>;
                for command in receive {
                    let result = match command {
                        Command::Load(pack, layers, limits, cap, vision, done) => {
                            let loaded = (|| {
                                let gpu = unused.take().context("MiMo stage already loaded")?;
                                let mut built =
                                    Stage::load(gpu, &pack, layers, limits, vision.as_deref())?;
                                let resident = available.saturating_sub(built.free_bytes()?);
                                ensure!(
                                    resident <= cap,
                                    "MiMo stage resident bytes {resident} exceed budget {cap}"
                                );
                                built.image_budget = (cap - resident).try_into()?;
                                stage = Some(built);
                                Ok(resident)
                            })();
                            done.send(loaded).is_ok()
                        }
                        Command::Forward(value, turn, done) => done
                            .send(
                                stage
                                    .as_mut()
                                    .context("MiMo stage is not loaded")
                                    .and_then(|s| s.forward(value, &turn)),
                            )
                            .is_ok(),
                        Command::Embed(ids, slot, base, done) => done
                            .send(
                                stage
                                    .as_mut()
                                    .context("MiMo stage is not loaded")
                                    .and_then(|s| s.embed(&ids, slot, base)),
                            )
                            .is_ok(),
                        Command::Images(slot, images, done) => done
                            .send(
                                stage
                                    .as_mut()
                                    .context("MiMo input stage is not loaded")
                                    .and_then(|s| s.prepare_images(slot, images)),
                            )
                            .is_ok(),
                        Command::ReleaseImages(slots, done) => done
                            .send(
                                stage
                                    .as_mut()
                                    .context("MiMo input stage is not loaded")
                                    .map(|s| s.release_images(&slots)),
                            )
                            .is_ok(),
                        Command::Propose(slot, base, embedding, done) => done
                            .send(
                                stage
                                    .as_mut()
                                    .context("MiMo stage is not loaded")
                                    .and_then(|s| s.propose(slot, base, &embedding)),
                            )
                            .is_ok(),
                        Command::Copy(from, to, done) => done
                            .send(
                                stage
                                    .as_mut()
                                    .context("MiMo stage is not loaded")
                                    .and_then(|s| s.copy_local_state(from, to)),
                            )
                            .is_ok(),
                    };
                    if !result {
                        break;
                    }
                }
            })?;
        let mut owner = Self {
            send: Some(send),
            thread: Some(thread),
            available: 0,
        };
        owner.available = ready
            .recv()
            .context("MiMo CUDA owner exited during startup")??;
        Ok(owner)
    }

    fn ask<T>(
        &self,
        command: impl FnOnce(Reply<T>) -> Command,
    ) -> Result<mpsc::Receiver<Result<T>>> {
        let (reply, answer) = mpsc::channel();
        self.send
            .as_ref()
            .context("MiMo rank is closed")?
            .send(command(reply))
            .map_err(|_| anyhow::anyhow!("MiMo CUDA owner exited"))?;
        Ok(answer)
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.send.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub struct Runner {
    owners: Vec<Owner>,
    limits: Limits,
    vision: bool,
    pub placement: Vec<Placement>,
    pub resident_bytes: Vec<u64>,
}

impl Runner {
    pub fn load(
        devices: &[String],
        pack: Checkpoint,
        limits: Limits,
        budgets: &[Budget],
    ) -> Result<Self> {
        Self::load_with_vision(devices, pack, limits, budgets, None)
    }

    pub fn load_with_vision(
        devices: &[String],
        pack: Checkpoint,
        limits: Limits,
        budgets: &[Budget],
        vision: Option<Arc<Layout>>,
    ) -> Result<Self> {
        ensure!(
            !devices.is_empty()
                && devices.len() == budgets.len()
                && devices
                    .iter()
                    .all(|d| d.starts_with("GPU-") && !d.contains(','))
                && devices.iter().collect::<BTreeSet<_>>().len() == devices.len(),
            "MiMo placement requires distinct admitted GPU UUIDs and their budgets"
        );
        let owners = devices
            .iter()
            .map(|uuid| Owner::open(uuid))
            .collect::<Result<Vec<_>>>()?;
        let budgets = owners
            .iter()
            .zip(budgets)
            .map(|(owner, budget)| Budget {
                available: owner.available.min(budget.available),
                fixed: budget.fixed,
            })
            .collect::<Vec<_>>();
        let placement = plan_with_vision(&pack, limits, &budgets, vision.as_deref())?;
        let pack = Arc::new(pack);
        let pending = owners
            .iter()
            .zip(&placement)
            .zip(&budgets)
            .map(|((owner, stage), budget)| {
                owner.ask(|done| {
                    Command::Load(
                        pack.clone(),
                        stage.layers.clone(),
                        limits,
                        budget.available,
                        if stage.layers.start == 0 {
                            vision.clone()
                        } else {
                            None
                        },
                        done,
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let resident_bytes = pending
            .into_iter()
            .enumerate()
            .map(|(i, completed)| {
                completed
                    .recv()
                    .context("MiMo owner exited during load")?
                    .with_context(|| format!("MiMo stage {i}"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            owners,
            limits,
            vision: vision.is_some(),
            placement,
            resident_bytes,
        })
    }

    pub fn forward(&self, tokens: &[u32], work: &Work) -> Result<Option<Vec<f32>>> {
        match self.generate(tokens, work, false, false)? {
            Some(GenerationRow::Single(ScoreRow::Logits(row))) => Ok(Some(row)),
            None => Ok(None),
            _ => anyhow::bail!("MiMo emitted an unexpected generation row"),
        }
    }

    pub fn draft_depth(&self) -> usize {
        usize::from(self.limits.draft)
    }

    fn embed(&self, tokens: &[u32], slot: usize, base: usize) -> Result<Vec<u16>> {
        self.owners[0]
            .ask(|done| Command::Embed(tokens.to_vec(), slot, base, done))?
            .recv()
            .context("MiMo embedding owner exited")?
    }

    pub fn prepare_images(&self, slot: usize, images: Vec<ImageInput>) -> Result<()> {
        self.owners[0]
            .ask(|done| Command::Images(slot, images, done))?
            .recv()
            .context("MiMo image owner exited")?
    }

    pub fn release_images(&self, slots: Vec<usize>) -> Result<()> {
        if self.vision && !slots.is_empty() {
            self.owners[0]
                .ask(|done| Command::ReleaseImages(slots, done))?
                .recv()
                .context("MiMo image owner exited")??;
        }
        Ok(())
    }

    pub fn generate(
        &self,
        tokens: &[u32],
        work: &Work,
        greedy: bool,
        verify: bool,
    ) -> Result<Option<GenerationRow>> {
        ensure!(
            tokens.len() == work.rows && (1..=self.limits.rows).contains(&work.rows),
            "invalid MiMo inference row count"
        );
        let mut tokens = tokens.to_vec();
        let mut work = work.clone();
        let proposal = if verify {
            ensure!(
                self.limits.draft
                    && greedy
                    && work.logits
                    && work.rows == 1
                    && self.limits.rows >= 2
                    && work.base > 0
                    && (work.base + 2).div_ceil(PAGE) == work.pages.len(),
                "MiMo proposal exceeds its owned rows or pages"
            );
            let embedding = self.embed(&tokens, work.slot, work.base)?;
            let last = self
                .owners
                .last()
                .context("MiMo target has no output owner")?;
            let token = last
                .ask(|done| Command::Propose(work.slot, work.base, embedding, done))?
                .recv()
                .context("MiMo draft owner exited")??;
            if let Some(token) = token {
                tokens.push(token);
                work.rows += 1;
            }
            token
        } else {
            None
        };
        let embeddings = if self.limits.draft {
            let skip = usize::from(proposal.is_some());
            self.embed(&tokens[skip..], work.slot, work.base + skip)?
        } else {
            Vec::new()
        };
        let wants_scores = work.logits;
        let turn = Arc::new(Turn {
            work,
            greedy,
            proposal,
            embeddings,
        });
        let mut value = Value::Tokens(tokens);
        for owner in &self.owners {
            value = owner
                .ask(|done| Command::Forward(value, turn.clone(), done))?
                .recv()
                .context("MiMo CUDA owner exited during forward")??;
        }
        match value {
            Value::Score(row) if wants_scores => Ok(Some(row)),
            Value::Done if !wants_scores => Ok(None),
            _ => anyhow::bail!("MiMo output stage is missing"),
        }
    }

    pub fn copy_local_state(&self, from: usize, to: usize) -> Result<()> {
        let pending = self
            .owners
            .iter()
            .map(|owner| owner.ask(|done| Command::Copy(from, to, done)))
            .collect::<Result<Vec<_>>>()?;
        for answer in pending {
            answer
                .recv()
                .context("MiMo CUDA owner exited during state copy")??;
        }
        Ok(())
    }
}
