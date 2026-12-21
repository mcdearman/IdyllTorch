# IdyllTorch

PyTorch for [Idyll](https://github.com/idyll-org/Idyll): tensors, autograd,
optimizers and the GPU, through a small C shim over libtorch.

```idyll
use Torch as T
use Std.Exn (toResult)

main : () -> () ! {Process, Console}
main () =
  let gradient = toResult (\() -> T.run (\() -> T.scope (\() ->
    let x = T.requireGrad (T.fromFloats #[3] #[1.0, 2.0, 3.0]) in
    let u = T.backward (T.sum (T.mul x x)) in
    case T.grad x of
      Just g -> T.toFloats g
      Nothing -> Nil)))
  in
  putStrLn "${gradient:?}"
```

```
Ok(#[2.0, 4.0, 6.0])
```

## AI disclosure

IdyllTorch is written with AI coding agents: Anthropic's Claude, through Claude
Code. Most of the code, the tests, the documentation and the commit messages in
this repository were written by an agent, under the direction of the project's
author, who decides the design and what goes in. Read it, and rely on it, with
that in mind.

## Requirements

- Idyll, installed with its install script
  (`curl -fsSL https://raw.githubusercontent.com/idyll-org/Idyll/master/scripts/install.sh | sh`).
  Calling C is the work of Idyll's runtimes, Glade and Silo, so a program
  runs on those, not on the reference interpreter.
- libtorch 2.x. No Python is needed.
- A C++20 compiler.
- macOS or Linux. It has been tested on x86-64 Linux on the CPU, against the
  libtorch inside a Python install of PyTorch 2.14.1; the shim is written for
  aarch64 macOS (CPU and MPS) and x86-64 Linux with CUDA too.

## Setup

The Idyll code calls a shared library, `libidyll_torch`, which you build once
from a checkout of this repository:

```sh
git clone https://github.com/mcdearman/IdyllTorch && cd IdyllTorch
shim/build.sh install       # builds, then copies to ~/.local/lib
```

`build.sh` finds libtorch through `LIBTORCH` (a directory with `include/` and
`lib/`), or else in `~/.local/libtorch`. On aarch64 macOS it downloads libtorch
there if it is missing; on Linux, download the build for your CUDA version from
pytorch.org and set `LIBTORCH`. `PREFIX` replaces `~/.local` for both.

Then depend on the package:

```toml
[dependencies]
Torch = { git = "https://github.com/mcdearman/IdyllTorch", branch = "main" }
```

The package is named IdyllTorch; the dependency's name, `Torch`, is the
module your code uses (`use Torch as T`).

At run time `T.run` opens the first of: `$IDYLL_TORCH_LIB` if set; otherwise
`shim/build/` under the working directory, then `~/.local/lib`. `idyll run`
and `idyll test` currently start a program in a directory of their own, so
from them `shim/build/` is not found: set `IDYLL_TORCH_LIB`, or install the
shim.

## Things to know

- **What a call does is the row `T.Torch`**, `{TorchLib, Process, Exn
  String}`: it asks `run` for the shim, calls C, and throws what libtorch
  rejects. A function of yours that calls Torch says so, `! T.Torch`, or
  `! {T.Torch, Console}` if it prints too; `T.run` takes `TorchLib` away, and
  `toResult` the `Exn String`.
- **Dtypes are written through the package**: `T.Float32`, `T.UInt8`,
  `T.Bool`. Five of the seven share their names with the prelude's number
  types and `Bool`, so a bare `UInt8` stays the type.
- **Sequences are lists**, `#[2, 3]`; bytes are an `Array UInt8`,
  `#[0; 1; 255]`.
- **Tensors are not garbage collected.** A tensor is a handle to C memory. Do
  the work inside `T.scope`: every tensor made in it is freed when it returns,
  except those passed to `T.keep`, which pass to the enclosing scope. A tensor
  used after its scope has exited, or freed twice, crashes in C.
- **One OS thread.** libtorch's grad mode and the shim's scopes are per OS
  thread, and a green thread can move between workers once a program spawns.
  `Idyll.toml` has no setting for the number of workers yet: a program that
  spawns must run its runtime with a single worker, and must not use Torch
  from two green threads at once. libtorch still uses its own threads for the
  math.
- **Errors throw.** A call libtorch rejects throws its message through
  `Std.Exn`; `toResult` turns it into an `Err`.
- **Calls are unchecked.** `Std.Ffi` does not check a call against the C
  signature, so the shim and `src/Core.idl` must change together.

## What is covered

Creation (`zeros`, `ones`, `full`, `randn`, `randnOn`, `randnWith` and
`randWith` (in any floating dtype), `rand`, `randperm`, `arange`, `scalar`,
`fromFloats`, `fromInts`, `fromBytes`), inspection and reading back (`toFloats`,
`toInts`, `toBytes`), device and dtype conversion over `Float32`, `Float64`,
`Int64`, `Bool`, `UInt8`, `BFloat16` and `Float16`, shape operations (`permute`
among them), broadcasting arithmetic, `clamp`, `maximum`, `floor`, `round`,
`indexPut`, `maskedScatter`, linear solves, reductions (`amax` and `amin` among
them), comparisons (`lt`, `le`, `gt`, `ge` and their `…Scalar` forms) and
`selectWhere`, `isFinite`, `isNan`, `nanToNum`, `rsqrt`, `linear`, `embedding`,
`layerNorm` and `layerNormWith` (any eps, weight and bias optional), `rmsNorm`,
`groupNorm`, `dropout`, `attention` and `attentionMasked`, `silu`, `geluTanh`,
`pad`, `conv2d`, `convTranspose2d`, `avgPool2d`, `maxPool2d`, `interpolate`
(nearest, bilinear and bicubic) and `resizeAntialiased` (as Pillow resizes),
`crossEntropy` (with ignored targets), `mseLoss`, autograd (`backwardWith` too),
activation checkpointing (`checkpointSequential`), `clipGradNorm`, the SGD and
AdamW optimizers with `setLearningRate` for schedules and their state in a
checkpoint (`optimizerState`, `loadOptimizerState`), `lerpInPlace` for a moving
average of weights, `autocast` for mixed precision, `setFloat32MatmulPrecision`
for TensorFloat-32, images (`readImage`, `decodeImage`, `writePng`, `writeJpeg`,
by stb_image in the shim), and `.safetensors` files: reading one (`openWeights`,
`weight`, `storedWeight`) and writing one in each tensor's own dtype
(`saveWeights`). `src/Core.idl` is the reference; `src/Lib.idl` gathers it.

Not yet: training across GPUs, operator overloading on tensors, and
anything else in libtorch that the shim does not expose.

## Developing

```sh
shim/build.sh test          # build the shim and run its C smoke test
export IDYLL_TORCH_LIB=$PWD/shim/build/libidyll_torch.so   # .dylib on macOS
idyll test                  # the tests, on Glade
idyll test --release        # the same on Silo
idyll run examples/Xor      # a two-layer network learns XOR
```

## License

BSD 3-Clause. See [LICENSE](LICENSE).

`shim/third_party/stb/` is stb_image and stb_image_write by Sean Barrett,
under the MIT License or in the public domain; see its
[README](shim/third_party/stb/README.md).
