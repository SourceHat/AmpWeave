use super::{
    Attention, Clip, Const, Convolution, Gpu, History, Loader, Ptr, Residual, Scratch, Shape,
    Spatial, VaeCheckpoint, Words, normalize, status,
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::ptr::null;

unsafe extern "C" {
    fn ampweave_wan_vae_rgb_ingress(
        s: Ptr,
        rgb: Const,
        out: Ptr,
        first: i32,
        frames: i32,
        height: i32,
        width: i32,
        crop_height: i32,
        crop_width: i32,
        pad_still: bool,
    ) -> i32;
    fn ampweave_wan_vae_collect_mean(
        s: Ptr,
        moments: Const,
        out: Ptr,
        total: i32,
        first: i32,
        frames: i32,
        channels: i32,
        plane: usize,
    ) -> i32;
}

struct Downsample {
    spatial: Convolution,
    temporal: Option<Convolution>,
}

impl Downsample {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        g: &Gpu,
        x: Clip,
        (first, final_group): (bool, bool),
        deferred: &mut Option<Clip>,
        history: &mut History,
        scratch: &mut Scratch,
    ) -> Result<Option<Clip>> {
        let x = self.spatial.forward(g, x, history, scratch)?;
        let Some(time) = &self.temporal else {
            return Ok(Some(x));
        };
        let x = time.forward(g, x, history, scratch)?;
        // Frame zero passes through unchanged. Later singleton outputs wait
        // for their partner unless the stream is about to end.
        if first {
            return Ok(Some(x));
        }
        let x = match deferred.take() {
            Some(previous) => previous.append(g, &x)?,
            None => x,
        };
        if x.shape.frames == 1 && !final_group {
            *deferred = Some(x);
            Ok(None)
        } else {
            Ok(Some(x))
        }
    }
}

struct Stage {
    residuals: [Residual; 2],
    downsample: Option<Downsample>,
}

pub struct EncodedLatents {
    /// FP32 VAE-space latent means in channel, time, height, width order.
    pub latent: CudaSlice<f32>,
    pub shape: [usize; 3],
}

pub struct VaeEncoder {
    entry: Convolution,
    stages: Vec<Stage>,
    mid: (Residual, Attention, Residual),
    head: (Words, Convolution),
    posterior: Convolution,
    slots: usize,
    base: usize,
}

impl VaeEncoder {
    pub fn load(g: &Gpu, checkpoint: &VaeCheckpoint) -> Result<Self> {
        let base = checkpoint.base;
        let wide = 4 * base;
        let z = VaeCheckpoint::LATENT;
        let mut a = Loader {
            g,
            checkpoint,
            slots: 0,
        };
        let same = Spatial::Same;
        let entry = a.conv("encoder.conv1", VaeCheckpoint::RGB, base, (3, 3), same)?;
        let mut stages = Vec::new();
        let mut input = base;
        for (index, output) in [base, 2 * base, wide, wide].into_iter().enumerate() {
            let root = |layer| format!("encoder.downsamples.{}", 3 * index + layer);
            let residuals = [
                a.residual(&root(0), input, output)?,
                a.residual(&root(1), output, output)?,
            ];
            let downsample = if index < 3 {
                let spatial = a.conv(
                    &format!("{}.resample.1", root(2)),
                    output,
                    output,
                    (1, 3),
                    Spatial::Down,
                )?;
                let temporal = if index > 0 {
                    let mut projection = a.conv(
                        &format!("{}.time_conv", root(2)),
                        output,
                        output,
                        (3, 1),
                        same,
                    )?;
                    projection.time_stride = 2;
                    Some(projection)
                } else {
                    None
                };
                Some(Downsample { spatial, temporal })
            } else {
                None
            };
            stages.push(Stage {
                residuals,
                downsample,
            });
            input = output;
        }
        let mid = (
            a.residual("encoder.middle.0", wide, wide)?,
            a.attention("encoder.middle.1", wide)?,
            a.residual("encoder.middle.2", wide, wide)?,
        );
        let head = (
            a.norm("encoder.head.0", wide, false)?,
            a.conv("encoder.head.2", wide, 2 * z, (3, 3), same)?,
        );
        let posterior = a.conv("conv1", 2 * z, 2 * z, (1, 1), same)?;
        Ok(Self {
            entry,
            stages,
            mid,
            head,
            posterior,
            slots: a.slots,
            base,
        })
    }

    /// Accept RGB FP32 [T,H,W,3] in [0,1]. Match the original center crop
    /// and emit VAE-space means without sampling the posterior variance.
    pub fn encode(
        &self,
        g: &Gpu,
        pixels: &CudaSlice<f32>,
        shape: [usize; 3],
        tile: usize,
    ) -> Result<EncodedLatents> {
        self.encode_input(g, Some(pixels), shape, tile, false)
    }

    /// Encode a first-frame image followed by gray frames, without allocating a full RGB clip.
    pub fn encode_still(
        &self,
        g: &Gpu,
        image: Option<&CudaSlice<f32>>,
        shape: [usize; 3],
        tile: usize,
    ) -> Result<EncodedLatents> {
        self.encode_input(g, image, shape, tile, true)
    }

    fn encode_input(
        &self,
        g: &Gpu,
        pixels: Option<&CudaSlice<f32>>,
        shape: [usize; 3],
        tile: usize,
        pad_still: bool,
    ) -> Result<EncodedLatents> {
        let [frames, height, width] = shape;
        let z = VaeCheckpoint::LATENT;
        let rgb = VaeCheckpoint::RGB;
        let src = Shape {
            frames: if pad_still { 1 } else { frames },
            height,
            width,
            channels: rgb,
        };
        let span = src.words()?;
        ensure!(
            tile > 0 && pixels.is_none_or(|v| v.len() == span),
            "invalid Wan VAE RGB input"
        );
        let out = VaeCheckpoint::encoded_shape(shape)?;
        let [time, h, w] = out;
        let crop = [h * 8, w * 8];
        let usable_frames = 1 + 4 * (time - 1);
        let dst = Shape {
            frames: time,
            height: h,
            width: w,
            channels: z,
        };
        let mut latent = unsafe { g.overwritten(dst.words()?)? };
        let mut history = History::new(self.slots, usable_frames > 1);
        let mut scratch = Scratch::new(g, tile.min(crop[0] * crop[1]), self.base)?;
        let mut deferred: [Option<Clip>; 3] = [None, None, None];
        let mut written = 0;
        'input: for first in std::iter::once(0).chain((1..usable_frames).step_by(2)) {
            let count = if first == 0 { 1 } else { 2 };
            let prefix = first == 0;
            let final_group = first + count == usable_frames;
            let mut x = Shape {
                frames: count,
                height: crop[0],
                width: crop[1],
                channels: rgb,
            }
            .allocate(g)?;
            status(
                unsafe {
                    ampweave_wan_vae_rgb_ingress(
                        g.raw(),
                        pixels.map_or(null(), |v| g.read(v)),
                        g.write(&mut x.words),
                        first.try_into()?,
                        count.try_into()?,
                        height.try_into()?,
                        width.try_into()?,
                        crop[0].try_into()?,
                        crop[1].try_into()?,
                        pad_still,
                    )
                },
                "Wan VAE RGB crop and normalization",
            )?;
            x = self.entry.forward(g, x, &mut history, &mut scratch)?;
            for (index, stage) in self.stages.iter().enumerate() {
                for block in &stage.residuals {
                    x = block.forward(g, x, &mut history, &mut scratch)?;
                }
                if let Some(down) = &stage.downsample {
                    match down.forward(
                        g,
                        x,
                        (prefix, final_group),
                        &mut deferred[index],
                        &mut history,
                        &mut scratch,
                    )? {
                        Some(value) => x = value,
                        None => continue 'input,
                    }
                }
            }
            x = self.mid.0.forward(g, x, &mut history, &mut scratch)?;
            x = self.mid.1.forward(g, x, &mut history, &mut scratch)?;
            x = self.mid.2.forward(g, x, &mut history, &mut scratch)?;
            let n = normalize(g, &x, &self.head.0, true)?;
            drop(x);
            let p = self.head.1.forward(g, n, &mut history, &mut scratch)?;
            let moments = self.posterior.forward(g, p, &mut history, &mut scratch)?;
            let count = moments.shape.frames;
            ensure!(
                moments.shape.height == h && moments.shape.width == w && written + count <= time,
                "unexpected Wan VAE latent extent"
            );
            status(
                unsafe {
                    ampweave_wan_vae_collect_mean(
                        g.raw(),
                        g.read(&moments.words),
                        g.write(&mut latent),
                        time.try_into()?,
                        written.try_into()?,
                        count.try_into()?,
                        z.try_into()?,
                        h * w,
                    )
                },
                "Wan VAE posterior mean",
            )?;
            written += count;
        }
        ensure!(written == time, "incomplete Wan VAE output sequence");
        Ok(EncodedLatents { latent, shape: out })
    }
}
