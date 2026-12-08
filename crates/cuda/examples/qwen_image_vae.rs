//! Run the image codec on synthetic values passed through private pipes.
use ampweave_core::qwen_image::Checkpoint;
use ampweave_cuda::native::{
    Gpu,
    qwen_image::{VaeDecoder, VaeEncoder},
};
use anyhow::{Context, Result, ensure};
use std::{
    io::{self, Read, Write},
    path::PathBuf,
};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).peekable();
    let model = PathBuf::from(args.next().context("missing model directory")?);
    let checkpoint = Checkpoint::open(&model)?;
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    let encode = args.peek().is_some_and(|x| x == "--encode");
    if encode {
        args.next();
    }
    let channels = if encode {
        checkpoint.vae_config.encoder_layout()?.input
    } else {
        checkpoint.vae_config.z_dim
    };
    let encoder = encode
        .then(|| VaeEncoder::load(&gpu, &checkpoint))
        .transpose()?;
    let decoder = (!encode)
        .then(|| VaeDecoder::load(&gpu, &checkpoint))
        .transpose()?;
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for pair in args.collect::<Vec<_>>().chunks(2) {
        ensure!(pair.len() == 2, "expected an input height and width");
        let height: usize = pair[0].to_str().context("bad height")?.parse()?;
        let width: usize = pair[1].to_str().context("bad width")?.parse()?;
        if let Some(encoder) = &encoder {
            encoder.output_shape(height, width)?;
        } else if let Some(decoder) = &decoder {
            decoder.output_shape(height, width)?;
        }
        let size = height * width * channels;
        let mut encoded = vec![0; size * 2];
        input.read_exact(&mut encoded)?;
        let bits = encoded
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect::<Vec<_>>();
        let x = gpu.upload(&bits)?;
        let y = if let Some(encoder) = &encoder {
            encoder.encode(&gpu, &x, height, width)?
        } else {
            decoder
                .as_ref()
                .context("missing decoder")?
                .decode(&gpu, &x, height, width)?
        };
        let output_bits = gpu.download(&y)?;
        // Serialize in blocks so even full-size images stay in bounded pipe buffers.
        let mut buffer = [0_u8; 8192];
        for pixels in output_bits.chunks(buffer.len() / 2) {
            for (dst, word) in buffer.chunks_exact_mut(2).zip(pixels) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            output.write_all(&buffer[..pixels.len() * 2])?;
        }
    }
    output.flush()?;
    Ok(())
}
