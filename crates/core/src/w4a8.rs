//! Packed asymmetric W4A8 ConvRot weights with an INT8 compute domain.
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// The 4-bit storage is row-major, with the even column in the low nibble.
#[derive(Clone, Copy, Serialize)]
pub struct Layout {
    pub rows: usize,
    pub columns: usize,
    pub quant_group: usize,
    pub rotation_group: usize,
}

#[derive(Deserialize)]
struct Metadata {
    format: String,
    convrot: bool,
    convrot_groupsize: usize,
    group_size: usize,
}

pub struct PackedLinear<'a> {
    archive: &'a WeightArchive,
    weight: String,
    relative: String,
    channel: String,
    layout: Layout,
    table: [[i8; 16]; 256],
}

fn e4m3(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1. } else { 1. };
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = code & 7;
    match (exponent, mantissa) {
        (15, 7) => f32::NAN,
        (0, m) => sign * f32::from(m) * (1. / 512.),
        (e, m) => sign * f32::from(8 + m) * 2f32.powi(e - 10),
    }
}

fn read_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len().is_multiple_of(4),
        "invalid W4A8 float byte span"
    );
    let data = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    ensure!(data.iter().all(|x| x.is_finite()), "non-finite W4A8 value");
    Ok(data)
}

impl<'a> PackedLinear<'a> {
    pub fn open(archive: &'a WeightArchive, name: &str) -> Result<Self> {
        let member = |suffix| format!("{name}.{suffix}");
        let metadata = member("comfy_quant");
        let tensor = archive.tensor(&metadata)?;
        ensure!(
            tensor.dtype == Dtype::U8 && tensor.shape.len() == 1 && tensor.byte_len() <= 4096,
            "invalid W4A8 metadata tensor"
        );
        let meta: Metadata = serde_json::from_slice(&archive.read(&metadata)?)?;
        ensure!(
            meta.format == "asym_w4a8_int8" && meta.convrot,
            "unsupported W4A8 storage"
        );
        let (weight, relative, channel) = (
            member("weight"),
            member("weight_s_rel"),
            member("weight_s_channel"),
        );
        let tensor = archive.tensor(&weight)?;
        let &[rows, packed] = tensor.shape.as_slice() else {
            anyhow::bail!("W4A8 weight must be a matrix");
        };
        let columns = packed.checked_mul(2).context("W4A8 width overflow")?;
        ensure!(
            tensor.dtype == Dtype::I8
                && rows > 0
                && columns > 0
                && meta.group_size >= 4
                && meta.group_size.is_multiple_of(2)
                && (16usize.is_multiple_of(meta.group_size) || meta.group_size.is_multiple_of(16))
                && columns.is_multiple_of(meta.group_size)
                && meta.convrot_groupsize >= 4
                && meta.convrot_groupsize.is_power_of_two()
                && columns.is_multiple_of(meta.convrot_groupsize),
            "invalid W4A8 matrix or group shape"
        );
        let require = |member: &str, dtype, shape: &[usize]| -> Result<()> {
            let tensor = archive.tensor(member)?;
            ensure!(
                tensor.dtype == dtype && tensor.shape == shape,
                "invalid W4A8 tensor {member}"
            );
            Ok(())
        };
        require(&relative, Dtype::F8E4M3, &[rows, columns / meta.group_size])?;
        require(&channel, Dtype::F32, &[rows])?;
        ensure!(
            !archive.tensors.contains_key(&member("weight_correction")),
            "W4A8 with an additive correction is unsupported"
        );
        let codebook = member("weight_codebook");
        require(&codebook, Dtype::F32, &[16])?;
        let codebook = read_f32(&archive.read(&codebook)?)?;
        let mut table = [[0; 16]; 256];
        for (encoded, entries) in table.iter_mut().enumerate() {
            let scale = e4m3(encoded as u8);
            if scale.is_finite() {
                for (entry, value) in entries.iter_mut().zip(&codebook) {
                    *entry = (scale * value).round_ties_even().clamp(-127., 127.) as i8;
                }
            }
        }
        Ok(Self {
            archive,
            weight,
            relative,
            channel,
            layout: Layout {
                rows,
                columns,
                quant_group: meta.group_size,
                rotation_group: meta.convrot_groupsize,
            },
            table,
        })
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// A kernel can decode directly from the packed bytes with one lookup per nibble.
    pub fn decode_table(&self) -> &[[i8; 16]; 256] {
        &self.table
    }

    pub fn read_rows(&self, rows: Range<usize>) -> Result<PackedRows<'_>> {
        ensure!(
            rows.start < rows.end && rows.end <= self.layout.rows,
            "invalid W4A8 row range"
        );
        let read = |tensor, stride| {
            self.archive
                .read_slice(tensor, (rows.start * stride) as u64, rows.len() * stride)
        };
        let bytes_per_row = self.layout.columns / 2;
        let groups = self.layout.columns / self.layout.quant_group;
        let relative = read(&self.relative, groups)?;
        ensure!(
            relative.iter().all(|x| x & 127 != 127),
            "NaN W4A8 group scale"
        );
        Ok(PackedRows {
            packed: read(&self.weight, bytes_per_row)?,
            relative,
            channel: read_f32(&read(&self.channel, 4)?)?,
            group: self.layout.quant_group,
            table: &self.table,
        })
    }
}

pub struct PackedRows<'a> {
    packed: Vec<u8>,
    relative: Vec<u8>,
    channel: Vec<f32>,
    group: usize,
    table: &'a [[i8; 16]; 256],
}

impl PackedRows<'_> {
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    pub fn relative_scales(&self) -> &[u8] {
        &self.relative
    }

    pub fn channel_scales(&self) -> &[f32] {
        &self.channel
    }

    /// Expand selected rows to the signed INT8 basis before channel scaling.
    pub fn unpack(&self) -> Vec<i8> {
        let mut codes = Vec::with_capacity(self.packed.len() * 2);
        for (group, &scale) in self.packed.chunks_exact(self.group / 2).zip(&self.relative) {
            let lut = &self.table[scale as usize];
            for &byte in group {
                codes.push(lut[(byte & 15) as usize]);
                codes.push(lut[(byte >> 4) as usize]);
            }
        }
        codes
    }
}
