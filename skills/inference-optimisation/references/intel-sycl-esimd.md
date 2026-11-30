# Intel DPC++, SYCL, ESIMD, oneDNN, and Level Zero

Read this when building, auditing, or tuning C++, SYCL, ESIMD, `ggml-sycl`, or oneDNN engines on Intel Xe and Arc GPUs. Every number below comes from Intel Arc Pro B70 (Xe2 Battlemage G31, 32 GB VRAM, 608 GB/s, 367 TOPS int8 XMX).

## Audit the compiled binary first

Before changing kernel logic, inspect `.ze_info` ELF notes and `ocloc` disassembly across the built binary. Count four things per kernel:

1. Register spill bytes (`spill_mem_size`).
2. GRF mode (`128` vs `256`).
3. Software 64-bit divisions (`f64` / `:df` instructions) and `math.inv` counts.
4. Private memory allocation (`private_mem_size`).

Run `ldd` on every built binary and shared library and verify zero `vulkan`, `torch`, `c10`, or `not found` entries.

## Compiler and GRF flags

- **Put 256-GRF ESIMD kernels in a separate `-doubleGRF` shared library.** DPC++ VC (`-vc-codegen`) ignores per-kernel `grf_size<256>` properties and compiles them to 128 GRFs anyway. On `glm.cpp`, moving `DpasKernel`, `BigGrf`, and `K=4 MR=4` MoE into `libglm_moe_pf.so` built with `-vc-codegen -doubleGRF` cut spills from 1.8 to 6.5 KB/thread down to 0 B and fixed a silent `rel err 0.42` bug on `K=4 MB=40`.
- **Enable `-ze-intel-enable-auto-large-GRF-mode` for SYCL targets.** IGC promotes only high-pressure kernels to `grf=256` while keeping XMX, MoE, and GDN kernels at `grf=128` for full occupancy. On `drama3_batch`, total spill bytes dropped from 801,344 B to 51,904 B (-93.5%) and `flash_attn_tile<128>` dropped to 0 B. On `xpu_music3`, all 5 spilling kernels dropped to 0 B.
- **Drop `-fno-sycl-id-queries-fit-in-int` when grid dimensions fit in 32-bit ints.** Pair that with 2D or 3D `sycl::range` launches and 32-bit index math, keeping `int64_t` only for final element and byte offsets. 64-bit integer division compiles to slow software `f64` sequences on Xe2. Removing it cut `f64` and `math.inv` counts by 60% to 90% across six engines (`xpu_music3` `f64` 1,377 -> 113; `xpu_hunyuan3d --attn8-test` +10% to +62%).
- **Keep SYCL lambda captures small.** Passing a 516-byte struct by value (`RowMap` in `xpu_music3`) forced IGC to spill 17,664 B/thread to private memory. Upload variable maps through a small pinned-plus-device ring buffer instead (private memory -> 0 B).
- **Pass `-fsycl-device-code-split=per_kernel` on `.so` link lines**, not only on `.o` compiles, so kernel compile flags stay isolated per kernel.
- **Compile AOT SYCL binaries at `-O3`**, not `-O2`.

## Level Zero, USM, and host transfers

- **Load weights directly into their final GPU layout.** Allocating unmerged weight tensors and calling `sycl::free()` during an in-place merge strands ~3 GiB inside Intel `compute-runtime` NEO slabs even when `UR_L0_DISABLE_USM_ALLOCATOR=1` is set. On `glm.cpp`, replacing `merge()` with zero-free interleaved loading fixed an OOM at 28.7 GiB and fit the full 30.55 GiB server cleanly.
- **Raise tight scratch pool caps and check `UR_L0_DISABLE_USM_ALLOCATOR`.** Raising `ggml-sycl`'s pool cap from 256 to 1,024 MiB cut transient allocations; check env checks so `=0` is not misread as enabled.
- **Use `sycl::malloc_host` pinned staging and remove mid-step waits.** Pageable H2D/D2H transfers force driver bounce copies and stack-owned vectors risk use-after-free on async `memcpy`. Replacing 10 synchronous `ggml_backend_tensor_set` calls per step in `drama3_batch` with `ggml_backend_tensor_set_async` cut host step overhead 0.30 -> 0.25 ms and lifted generation+decode +7.8%. Removing 3 mid-step `Q().wait()` calls in `xpu_music3` and D2D `.wait()` calls in `concat.cpp` removed idle gaps. Use double-buffered pinned host staging for large `get_tensor` reads.
- **Check `mincore()` before `O_DIRECT`.** Unconditional `O_DIRECT` bypasses the OS page cache even when weights are warm in RAM; check residency first and use buffered reads on cached pages.

## oneDNN SYCL runtime

- **Cache `dnnl::primitive_desc`, `dnnl::primitive`, and `dnnl::memory` handles under POD keys.** Construct `dnnl::memory` with `DNNL_MEMORY_NONE` once per shape and update pointers with `set_data_handle()`. Drop `std::map<std::string>` and `snprintf` keys. This sped up `drama3_batch` reference encoding 2.0x (1.8 -> 0.9 s), `xpu_music3` `conv_run`, `xpu_hunyuan3d`, `xpu_native.hpp`, and `ggml-sycl` `CONV_3D`.
- **Cache reordered weights with buffer-address invalidation** for repeated `CONV_3D` calls so weights reorder once instead of every step.
- **Enable unmasked oneDNN XMX SDPA.** `ggml-sycl/fattn-onednn.cpp` rejected `mask == nullptr`, forcing diffusion, ViT, and VAE attention onto SIMT F32. Allowing unmasked SDPA took Krea2 1024x1024 from 3.69 to 1.32 s/step (2.80x/step).

## Xe2 ESIMD, XMX, and quantization kernels

- **Keep DPAS FlashAttention K/V tiles inside Xe2 L1.** On `xpu_moss_fa.cpp`, `KB=32` with double-buffered `v0+v1` prefetch, 1D `nd_range`, `dpas<8,1>`, and unrolled `pv_quad` hit 171.5 TOPS (234 ms at 37K, 898 ms at 72K). Widening to `KB=64` or `KB=128` overflowed L1 and dropped throughput to 126 and 107 TOPS.
- **Run radix-4 Hadamard transforms in sub-group registers.** Using `select_from_group` for strides 1 and 4 and in-lane butterflies for strides 16 and 64 removes SLM and work-group barriers (`xpu_music3` AR +9.8% to 150.0 song-frames/s; Krea2 single-pass convrot).
- **Keep exact `sycl::exp` before INT8 quantization.** `native::exp2 + native::recip` flips 0.05 to 0.23 int8 buckets per row, compounding across 32 blocks into large error (`xpu_qwen21` `rel RMS` 2.48e-2 vs 8.03e-9 with exact `sycl::exp`).
- **Match kernel structure to tiny shapes.** For short causal caches (`Skv <= 16` in `xpu_music3` depth decoder), replace 40 KB SLM flash attention plus `B` layout-copy launches with a 1-subgroup-per-head online-softmax kernel writing token-major directly (0 SLM, 0 barriers, 0 spills).

## Multimodal and non-LLM VRAM and compute patterns

- **Alias non-overlapping scratch lifetimes and cap dynamic chunks.** On 50,811-row video ControlNet shots (`xpu_h3.cpp`), capping `chunk <= 8192`, aliasing Phase 1/3 scratch onto dead `q`/`v`/`qi_buf`, and scoping ControlNet buffers cut peak scratch from ~6.3 GiB to 4.47 GiB and stopped multi-shot OOMs.
- **Fuse and batch cheap surrounding ops.** Batch multi-view postprocessing (`HY_ESRGAN_BATCH=4`), use 2-pass batched `group_norm`, O(T) `TemporalGroupNorm`, single-frame 2D `CausalConv3d`, and fuse `gelu_tanh(g) * u` into the input Hadamard pass (`HadInGeluKernel`, -0.43 ms/step on Gemma 4).
