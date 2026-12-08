//! Encode RGB and optional stereo audio over pipes.
use anyhow::{Context, Result, ensure};
use axum::body::Bytes;
use std::{
    io::{self, PipeWriter, Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::process::CommandExt,
    },
    path::Path,
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Sender},
    thread::{self, JoinHandle},
};

pub fn check(codec: &Path) -> Result<()> {
    let version = Command::new(codec)
        .args(["-hide_banner", "-encoders"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .context("execute FFmpeg")?;
    ensure!(
        version.status.success()
            && String::from_utf8_lossy(&version.stdout)
                .lines()
                .any(|line| { line.split_ascii_whitespace().nth(1) == Some("libx264") }),
        "FFmpeg must provide the libx264 encoder"
    );
    Ok(())
}

pub struct Mp4 {
    child: Option<Child>,
    input: Option<ChildStdin>,
    output: Option<JoinHandle<io::Result<Vec<u8>>>>,
    audio: Option<Sender<Vec<f32>>>,
    audio_writer: Option<JoinHandle<io::Result<()>>>,
}

impl Mp4 {
    pub fn new(codec: &Path, width: u32, height: u32, fps: u32) -> Result<Self> {
        Self::open(codec, width, height, fps, None)
    }

    pub fn with_stereo(
        codec: &Path,
        width: u32,
        height: u32,
        fps: u32,
        sample_rate: u32,
    ) -> Result<Self> {
        ensure!(sample_rate > 0, "invalid MP4 audio sample rate");
        Self::open(codec, width, height, fps, Some(sample_rate))
    }

    fn open(
        codec: &Path,
        width: u32,
        height: u32,
        fps: u32,
        sample_rate: Option<u32>,
    ) -> Result<Self> {
        let mut command = Command::new(codec);
        command.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        if sample_rate.is_some() {
            // Both raw formats are known. Probing ahead can wait for a later
            // audio chunk while the caller is still writing this band's RGB.
            command.args([
                "-probesize",
                "32",
                "-analyzeduration",
                "1",
                "-thread_queue_size",
                "4",
            ]);
        }
        command.args([
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &format!("{width}x{height}"),
            "-framerate",
            &fps.to_string(),
            "-i",
            "pipe:0",
        ]);
        let mut audio_read = None;
        let mut audio_write = None;
        if let Some(rate) = sample_rate {
            let (reader, writer) = io::pipe().context("create PCM pipe")?;
            // Keep the source descriptor outside the child's standard streams.
            let source = unsafe { libc::fcntl(reader.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 3) };
            if source < 0 {
                return Err(io::Error::last_os_error()).context("duplicate PCM input");
            }
            audio_read = Some(unsafe { OwnedFd::from_raw_fd(source) });
            audio_write = Some(writer);
            // The child hook uses only descriptor syscalls before exec.
            unsafe {
                command.pre_exec(move || {
                    if libc::fcntl(source, libc::F_SETFD, 0) < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
            command.args([
                "-probesize",
                "32",
                "-analyzeduration",
                "1",
                "-thread_queue_size",
                "32",
                "-f",
                "f32le",
                "-ar",
                &rate.to_string(),
                "-ac",
                "2",
                "-i",
                &format!("pipe:{source}"),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]);
        } else {
            command.arg("-an");
        }
        // Write the stereo edit list after the encoder exposes AAC priming
        // and the reordered video timestamps.
        let movflags = if sample_rate.is_some() {
            "frag_keyframe+empty_moov+delay_moov"
        } else {
            "frag_keyframe+empty_moov"
        };
        let child = command
            .args([
                "-c:v",
                "libx264",
                "-crf",
                "12",
                "-preset",
                "slow",
                "-threads",
                "4",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                movflags,
                "-f",
                "mp4",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("start FFmpeg")?;
        drop(audio_read);
        let mut writer = Self {
            child: Some(child),
            input: None,
            output: None,
            audio: None,
            audio_writer: None,
        };
        let child = writer.child.as_mut().unwrap();
        writer.input = child.stdin.take();
        let mut stdout = child.stdout.take().context("missing FFmpeg output pipe")?;
        // Read concurrently so the encoder never blocks on a full output pipe.
        writer.output = Some(thread::Builder::new().name("ampweave-mp4".into()).spawn(
            move || {
                let mut bytes = Vec::new();
                stdout.read_to_end(&mut bytes)?;
                Ok(bytes)
            },
        )?);
        if let Some(pipe) = audio_write {
            let (tx, rx) = mpsc::channel();
            writer.audio_writer = Some(
                thread::Builder::new()
                    .name("ampweave-pcm".into())
                    .spawn(move || write_pcm(pipe, rx))?,
            );
            writer.audio = Some(tx);
        }
        Ok(writer)
    }

    pub fn write(&mut self, rgb: &[u8]) -> Result<()> {
        self.input
            .as_mut()
            .context("closed FFmpeg input")?
            .write_all(rgb)?;
        Ok(())
    }

    /// Queue a complete chunk before writing its RGB frames.
    pub fn write_stereo(&mut self, interleaved: Vec<f32>) -> Result<()> {
        ensure!(
            !interleaved.is_empty() && interleaved.len().is_multiple_of(2),
            "invalid stereo PCM span"
        );
        self.audio
            .as_ref()
            .context("FFmpeg has no PCM input")?
            .send(interleaved)
            .map_err(|_| anyhow::anyhow!("FFmpeg PCM input closed"))?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Bytes> {
        drop(self.input.take());
        drop(self.audio.take());
        let exit = self.child.as_mut().unwrap().wait()?;
        self.child.take();
        if let Some(audio) = self.audio_writer.take() {
            audio
                .join()
                .map_err(|_| anyhow::anyhow!("FFmpeg PCM writer failed"))??;
        }
        let encoded = self
            .output
            .take()
            .unwrap()
            .join()
            .map_err(|_| anyhow::anyhow!("FFmpeg output reader failed"))??;
        ensure!(
            exit.success() && encoded.get(4..8) == Some(b"ftyp"),
            "FFmpeg did not produce MP4"
        );
        Ok(Bytes::from(encoded))
    }
}

impl Drop for Mp4 {
    fn drop(&mut self) {
        drop(self.input.take());
        drop(self.audio.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(reader) = self.output.take() {
            let _ = reader.join();
        }
        if let Some(audio) = self.audio_writer.take() {
            let _ = audio.join();
        }
    }
}

fn write_pcm(mut pipe: PipeWriter, rx: mpsc::Receiver<Vec<f32>>) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(4096 * 4);
    for samples in rx {
        for part in samples.chunks(4096) {
            bytes.clear();
            bytes.extend(part.iter().flat_map(|sample| sample.to_le_bytes()));
            pipe.write_all(&bytes)?;
        }
    }
    Ok(())
}
