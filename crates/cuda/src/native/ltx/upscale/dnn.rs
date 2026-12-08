//! cuDNN 9 convolution ABI, loaded only when constructing an LTX upscaler.
use super::{Const, Gpu, Ptr};
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::CudaStream;
use libloading::Library;
use std::{
    ffi::{CStr, c_char},
    ptr,
    sync::Arc,
};

const BF16: i32 = 9;
const FLOAT: i32 = 0;
const NCHW: i32 = 0;
const CROSS_CORRELATION: i32 = 1;
const TENSOR_OP_MATH: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Performance {
    algorithm: i32,
    status: i32,
    time_ms: f32,
    bytes: usize,
    determinism: i32,
    math: i32,
    reserved: [i32; 3],
}

type Create = unsafe extern "C" fn(*mut Ptr) -> i32;
type Destroy = unsafe extern "C" fn(Ptr) -> i32;

macro_rules! cudnn_api {
    ($($field:ident: $ty:ty = $symbol:literal;)+) => {
        struct Api {
            $($field: $ty,)+
            _library: Library,
        }

        impl Api {
            fn load() -> Result<Self> {
                let library = unsafe { Library::new("libcudnn.so.9") }
                    .context("LTX latent upscaling requires cuDNN 9 (libcudnn.so.9)")?;
                Ok(Self {
                    $($field: *unsafe { library.get::<$ty>($symbol.as_bytes()) }
                        .with_context(|| format!("missing cuDNN entry point {}", $symbol))?,)+
                    _library: library,
                })
            }
        }
    }
}

cudnn_api! {
    new: Create = "cudnnCreate";
    destroy: Destroy = "cudnnDestroy";
    set_stream: unsafe extern "C" fn(Ptr, Ptr) -> i32 = "cudnnSetStream";
    error: unsafe extern "C" fn(i32) -> *const c_char = "cudnnGetErrorString";
    tensor: Create = "cudnnCreateTensorDescriptor";
    drop_tensor: Destroy = "cudnnDestroyTensorDescriptor";
    tensor_nd: unsafe extern "C" fn(Ptr, i32, i32, *const i32, *const i32) -> i32
        = "cudnnSetTensorNdDescriptor";
    filter: Create = "cudnnCreateFilterDescriptor";
    drop_filter: Destroy = "cudnnDestroyFilterDescriptor";
    filter_nd: unsafe extern "C" fn(Ptr, i32, i32, i32, *const i32) -> i32
        = "cudnnSetFilterNdDescriptor";
    convolution: Create = "cudnnCreateConvolutionDescriptor";
    drop_convolution: Destroy = "cudnnDestroyConvolutionDescriptor";
    convolution_nd: unsafe extern "C" fn(Ptr, i32, *const i32, *const i32, *const i32, i32, i32) -> i32
        = "cudnnSetConvolutionNdDescriptor";
    math_type: unsafe extern "C" fn(Ptr, i32) -> i32 = "cudnnSetConvolutionMathType";
    find_forward: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr, Ptr, i32, *mut i32, *mut Performance) -> i32
        = "cudnnGetConvolutionForwardAlgorithm_v7";
    forward: unsafe extern "C" fn(Ptr, *const f32, Ptr, Const, Ptr, Const, Ptr, i32,
        Ptr, usize, *const f32, Ptr, Ptr) -> i32 = "cudnnConvolutionForward";
}

impl Api {
    fn check(&self, code: i32, operation: &str) -> Result<()> {
        if code != 0 {
            let p = unsafe { (self.error)(code) };
            let reason = if p.is_null() {
                "unknown cuDNN error".into()
            } else {
                unsafe { CStr::from_ptr(p) }.to_string_lossy()
            };
            bail!("{operation}: {reason} ({code})");
        }
        Ok(())
    }
}

pub(super) struct Cudnn {
    api: Api,
    handle: Ptr,
    stream: Arc<CudaStream>,
}

impl Drop for Cudnn {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        unsafe { (self.api.destroy)(self.handle) };
    }
}

struct Descriptor<'a> {
    raw: Ptr,
    destroy: Destroy,
    _api: &'a Api,
}

impl Drop for Descriptor<'_> {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.raw) };
    }
}

pub(super) struct Plan<'a> {
    runtime: &'a Cudnn,
    x: Descriptor<'a>,
    y: Descriptor<'a>,
    weight: Descriptor<'a>,
    conv: Descriptor<'a>,
    algorithm: i32,
    pub workspace: usize,
}

impl Cudnn {
    pub(super) fn open(gpu: &Gpu) -> Result<Self> {
        gpu.ctx.bind_to_thread()?;
        let api = Api::load()?;
        let mut handle = ptr::null_mut();
        api.check(unsafe { (api.new)(&mut handle) }, "open LTX cuDNN")?;
        let dnn = Self {
            api,
            handle,
            stream: gpu.stream.clone(),
        };
        dnn.api.check(
            unsafe { (dnn.api.set_stream)(handle, gpu.raw()) },
            "set LTX cuDNN stream",
        )?;
        Ok(dnn)
    }

    pub(super) fn bind(&self, gpu: &Gpu) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.stream, &gpu.stream),
            "LTX upscaler belongs to a different CUDA stream"
        );
        gpu.ctx.bind_to_thread()?;
        Ok(())
    }

    fn descriptor(&self, create: Create, destroy: Destroy) -> Result<Descriptor<'_>> {
        let mut raw = ptr::null_mut();
        self.api
            .check(unsafe { create(&mut raw) }, "create LTX cuDNN descriptor")?;
        Ok(Descriptor {
            raw,
            destroy,
            _api: &self.api,
        })
    }

    fn tensor(&self, shape: &[i32]) -> Result<Descriptor<'_>> {
        let mut strides = [0; 5];
        let mut n = 1i32;
        for (s, &d) in strides[..shape.len()].iter_mut().zip(shape).rev() {
            *s = n;
            n = n
                .checked_mul(d)
                .context("LTX cuDNN tensor exceeds the descriptor span")?;
        }
        let desc = self.descriptor(self.api.tensor, self.api.drop_tensor)?;
        self.api.check(
            unsafe {
                (self.api.tensor_nd)(
                    desc.raw,
                    BF16,
                    shape.len() as i32,
                    shape.as_ptr(),
                    strides.as_ptr(),
                )
            },
            "describe LTX cuDNN tensor",
        )?;
        Ok(desc)
    }

    pub(super) fn plan(
        &self,
        input: &[i32],
        weight: &[i32],
        output: &[i32],
        available: usize,
    ) -> Result<Plan<'_>> {
        let ndim = input.len() as i32;
        let x = self.tensor(input)?;
        let y = self.tensor(output)?;
        let w = self.descriptor(self.api.filter, self.api.drop_filter)?;
        let conv = self.descriptor(self.api.convolution, self.api.drop_convolution)?;
        let ones = [1; 3];
        let a = &self.api;
        unsafe {
            a.check(
                (a.filter_nd)(w.raw, BF16, NCHW, ndim, weight.as_ptr()),
                "describe LTX cuDNN weights",
            )?;
            a.check(
                (a.convolution_nd)(
                    conv.raw,
                    ndim - 2,
                    ones.as_ptr(),
                    ones.as_ptr(),
                    ones.as_ptr(),
                    CROSS_CORRELATION,
                    FLOAT,
                ),
                "describe LTX cuDNN convolution",
            )?;
            a.check(
                (a.math_type)(conv.raw, TENSOR_OP_MATH),
                "set LTX cuDNN tensor math",
            )?;
        }
        let mut count = 0;
        let mut candidates = [Performance::default(); 8]; // CUDNN_CONVOLUTION_FWD_ALGO_COUNT
        a.check(
            unsafe {
                (a.find_forward)(
                    self.handle,
                    x.raw,
                    w.raw,
                    conv.raw,
                    y.raw,
                    candidates.len() as i32,
                    &mut count,
                    candidates.as_mut_ptr(),
                )
            },
            "plan LTX cuDNN convolution",
        )?;
        let candidates = &candidates[..usize::try_from(count)?.min(candidates.len())];
        if let Some(p) = candidates
            .iter()
            .find(|p| p.status == 0 && p.bytes <= available)
        {
            a.check(
                unsafe { (a.math_type)(conv.raw, p.math) },
                "set LTX cuDNN plan math",
            )?;
            return Ok(Plan {
                runtime: self,
                x,
                y,
                weight: w,
                conv,
                algorithm: p.algorithm,
                workspace: p.bytes,
            });
        }
        if let Some(needed) = candidates
            .iter()
            .filter(|p| p.status == 0)
            .map(|p| p.bytes)
            .min()
        {
            bail!("LTX cuDNN convolution needs {needed} workspace bytes; {available} are free");
        }
        bail!("no cuDNN convolution plan for LTX input {input:?} and weights {weight:?}")
    }
}

impl Plan<'_> {
    pub(super) fn run(
        &self,
        input: Const,
        weight: Const,
        output: Ptr,
        workspace: Ptr,
    ) -> Result<()> {
        let a = &self.runtime.api;
        a.check(
            unsafe {
                (a.forward)(
                    self.runtime.handle,
                    &1.,
                    self.x.raw,
                    input,
                    self.weight.raw,
                    weight,
                    self.conv.raw,
                    self.algorithm,
                    workspace,
                    self.workspace,
                    &0.,
                    self.y.raw,
                    output,
                )
            },
            "run LTX cuDNN convolution",
        )
    }
}
