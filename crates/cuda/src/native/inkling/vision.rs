use super::{Gpu, Weights};
use crate::native::{
    Const, Ptr,
    inkling_ops::{Bf, Ops, Tensor},
    status,
};
use ampweave_core::ampweave::vision::{ImageInput, Vision};
use anyhow::{Result, ensure};

unsafe extern "C" {
    fn ampweave_inkling_vision_embed(
        s: Ptr,
        x: Const,
        pos: Const,
        cls: Const,
        cls_pos: Const,
        coords: Const,
        out: Ptr,
        h: i32,
        rows: i32,
        cols: i32,
        grid: i32,
    ) -> i32;
    fn ampweave_inkling_vision_norm(
        s: Ptr,
        x: Const,
        w: Const,
        bias: Const,
        out: Ptr,
        rows: i32,
        hidden: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_inkling_vision_affine(
        s: Ptr,
        x: Const,
        y: Const,
        w: Const,
        out: Ptr,
        len: i32,
        hidden: i32,
        mode: i32,
    ) -> i32;
    fn ampweave_inkling_vision_attention(
        s: Ptr,
        q: Const,
        k: Const,
        v: Const,
        pos: Const,
        qr: Ptr,
        kr: Ptr,
        y: Ptr,
        rows: i32,
        hidden: i32,
        theta: f32,
    ) -> i32;
}

pub(super) struct Embeds {
    pub first: usize,
    pub tokens: usize,
    pub values: Bf,
}

pub(super) fn encode(g: &Gpu, w: &Weights, cfg: &Vision, image: ImageInput) -> Result<Embeds> {
    if let Some(host) = image.embeddings {
        ensure!(
            image.patches.is_empty() && host.len() == image.tokens * cfg.text_hidden_size,
            "invalid Inkling host embeddings"
        );
        return Ok(Embeds {
            first: image.first_token,
            tokens: image.tokens,
            values: g.upload(&host)?,
        });
    }
    let ops = Ops(g);
    let h = cfg.hidden_size;
    let merge = cfg.adapter_merge_size;
    let width = 3 * cfg.native_patch_size * cfg.native_patch_size;
    let rows = image.patch_rows * image.patch_cols + 1;
    ensure!(
        rows <= cfg.max_patch_rows()
            && image.patches.len() == (rows - 1) * width
            && (rows - 1) == image.tokens * merge * merge,
        "invalid vision patches"
    );
    let p = "model.visual.backbone";
    let patch = g.upload(&image.patches)?.into();
    let patch = ops.project(
        &patch,
        w.get(&format!("{p}.embeddings.patch_embedding.weight"))?,
        (rows - 1, width, h),
        true,
        false,
    )?;
    let mut coords = Vec::<i32>::with_capacity(rows * 2);
    coords.extend([0, 0]);
    for br in 0..image.patch_rows / merge {
        for bc in 0..image.patch_cols / merge {
            for sr in 0..merge {
                for sc in 0..merge {
                    coords.extend([(br * merge + sr) as i32, (bc * merge + sc) as i32]);
                }
            }
        }
    }
    ensure!(coords.len() == rows * 2, "invalid vision grid");
    let coords = g.upload(&coords)?;
    let mut emb = g.zeros::<u16>(rows * h)?;
    let pos = w.get(&format!("{p}.embeddings.position_embedding"))?.bf()?;
    let cls = w.get(&format!("{p}.embeddings.class_embedding"))?.bf()?;
    let cp = w
        .get(&format!("{p}.embeddings.cls_position_embedding"))?
        .bf()?;
    ensure!(
        pos.len() == cfg.posemb_grid_size * cfg.posemb_grid_size * h
            && cls.len() == h
            && cp.len() == h,
        "invalid vision position weights"
    );
    status(
        unsafe {
            ampweave_inkling_vision_embed(
                g.raw(),
                g.read(patch.bf()?),
                g.read(pos),
                g.read(cls),
                g.read(cp),
                g.read(&coords),
                g.write(&mut emb),
                h.try_into()?,
                image.patch_rows.try_into()?,
                image.patch_cols.try_into()?,
                cfg.posemb_grid_size.try_into()?,
            )
        },
        "Inkling vision embedding",
    )?;
    let norm = |x: &Tensor, name: &str| -> Result<Tensor> {
        let mut y = g.zeros::<u16>(x.len())?;
        let weight = w.get(&format!("{name}.weight"))?.bf()?;
        let b = w.get(&format!("{name}.bias"))?.bf()?;
        ensure!(
            weight.len() == h && b.len() == h,
            "invalid vision norm weights"
        );
        status(
            unsafe {
                ampweave_inkling_vision_norm(
                    g.raw(),
                    g.read(x.bf()?),
                    g.read(weight),
                    g.read(b),
                    g.write(&mut y),
                    rows.try_into()?,
                    h.try_into()?,
                    cfg.layer_norm_eps,
                )
            },
            "Inkling vision layer norm",
        )?;
        Ok(y.into())
    };
    let biased = |x: &Tensor, name: &str, cols: usize| -> Result<Tensor> {
        let raw = ops.project(
            x,
            w.get(&format!("{name}.weight"))?,
            (rows, x.len() / rows, cols),
            true,
            true,
        )?;
        let bias = w.get(&format!("{name}.bias"))?.bf()?;
        ensure!(bias.len() == cols, "invalid vision projection bias");
        let mut y = g.zeros::<u16>(rows * cols)?;
        status(
            unsafe {
                ampweave_inkling_vision_affine(
                    g.raw(),
                    g.read(raw.float()?),
                    std::ptr::null(),
                    g.read(bias),
                    g.write(&mut y),
                    raw.len().try_into()?,
                    cols.try_into()?,
                    0,
                )
            },
            "Inkling vision bias",
        )?;
        Ok(y.into())
    };
    let gelu = |x: &Tensor| -> Result<Tensor> {
        let mut y = g.zeros::<u16>(x.len())?;
        status(
            unsafe {
                ampweave_inkling_vision_affine(
                    g.raw(),
                    g.read(x.bf()?),
                    std::ptr::null(),
                    std::ptr::null(),
                    g.write(&mut y),
                    x.len().try_into()?,
                    1,
                    1,
                )
            },
            "Inkling vision GELU",
        )?;
        Ok(y.into())
    };
    let residual = |x: &Tensor, saved: &Tensor, name: &str| -> Result<Tensor> {
        let mut y = g.zeros::<u16>(x.len())?;
        let scale = w.get(name)?.bf()?;
        ensure!(scale.len() == h, "invalid vision layer scale");
        status(
            unsafe {
                ampweave_inkling_vision_affine(
                    g.raw(),
                    g.read(x.bf()?),
                    g.read(saved.bf()?),
                    g.read(scale),
                    g.write(&mut y),
                    x.len().try_into()?,
                    h.try_into()?,
                    2,
                )
            },
            "Inkling vision residual",
        )?;
        Ok(y.into())
    };

    let mut x = norm(&emb.into(), &format!("{p}.ln_pre"))?;
    let mut qr = g.zeros::<u16>(rows * h)?;
    let mut kr = g.zeros::<u16>(rows * h)?;
    for i in 0..cfg.num_hidden_layers {
        let p = format!("{p}.layers.{i}");
        let z = norm(&x, &format!("{p}.ln_1"))?;
        let (q, k, v) = (
            biased(&z, &format!("{p}.self_attn.q_proj"), h)?,
            biased(&z, &format!("{p}.self_attn.k_proj"), h)?,
            biased(&z, &format!("{p}.self_attn.v_proj"), h)?,
        );
        let mut attended = g.zeros::<u16>(rows * h)?;
        status(
            unsafe {
                ampweave_inkling_vision_attention(
                    g.raw(),
                    g.read(q.bf()?),
                    g.read(k.bf()?),
                    g.read(v.bf()?),
                    g.read(&coords),
                    g.write(&mut qr),
                    g.write(&mut kr),
                    g.write(&mut attended),
                    rows.try_into()?,
                    h.try_into()?,
                    10_000.,
                )
            },
            "Inkling vision attention",
        )?;
        let a = biased(&attended.into(), &format!("{p}.self_attn.out_proj"), h)?;
        x = residual(&a, &x, &format!("{p}.ls_1.gamma"))?;
        let z = norm(&x, &format!("{p}.ln_2"))?;
        let intermediate = (cfg.mlp_ratio * h as f32) as usize;
        let z = gelu(&biased(&z, &format!("{p}.mlp.c_fc"), intermediate)?)?;
        let z = biased(&z, &format!("{p}.mlp.c_proj"), h)?;
        x = residual(&z, &x, &format!("{p}.ls_2.gamma"))?;
    }
    let mut merged = g.zeros::<u16>((rows - 1) * h)?;
    g.stream.memcpy_dtod(&x.bf()?.slice(h..), &mut merged)?;
    let z = ops.project(
        &merged.into(),
        w.get("model.visual.proj_in.weight")?,
        (image.tokens, h * merge * merge, cfg.projection_hidden_dim),
        true,
        false,
    )?;
    let z = ops.project(
        &gelu(&z)?,
        w.get("model.visual.proj_out.weight")?,
        (
            image.tokens,
            cfg.projection_hidden_dim,
            cfg.text_hidden_size,
        ),
        true,
        false,
    )?;
    Ok(Embeds {
        first: image.first_token,
        tokens: image.tokens,
        values: z.into_bf()?,
    })
}
