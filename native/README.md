# Flight4s CUDA Native Runtime

This directory builds the internal JNI library for three coarse native
operations:

- compile one CUDA C++ source artifact to PTX with NVRTC;
- retain CUDA primary contexts, load PTX modules, resolve functions, and unload
  resources through the CUDA Driver API;
- allocate and free device memory and perform synchronous or explicit-stream
  asynchronous whole-buffer and partial-range host/device copies;
- allocate page-locked host memory, expose an exact JNI direct-buffer view, and
  release the native allocation;
- create, record, query, synchronize, wait on, and destroy CUDA events;
- synchronize CUDA contexts and create, synchronize, and destroy explicit CUDA
  streams;
- validate one typed Flight4s launch request, construct CUDA's `void**` kernel
  parameter table, establish the owning context, and call `cuLaunchKernelEx`.

The launcher restores the caller's previous current context after submission
and does not synchronize the CUDA context or stream. Scala runtime objects own
retained primary contexts, loaded modules, device allocations, and explicit
streams and events. They also own page-locked host allocations surfaced as
internal direct buffers. CUDA requires participating resources to remain alive
until completion. The Scala runtime enforces that lifetime through deferred
native release. Explicit-stream work completes through stream, event, or
context synchronization; default-stream launches complete through context
synchronization. Closing a stream or context drains the tracked work owned by
that completion boundary before native destruction.

Synchronous host-to-device copies guarantee completion on return for pageable
as well as pinned memory. CUDA's `cuMemcpyHtoD` alone may return after pageable
data reaches internal staging but before DMA reaches the device. The native
wrapper therefore waits on `CU_STREAM_LEGACY` after a successful copy and
propagates any wait failure. It does not call `cuCtxSynchronize`; explicitly
asynchronous pinned copies retain their existing stream-ordered behavior.
The legacy stream has CUDA's normal dependencies on blocking streams, but does
not impose an ordering dependency on unrelated nonblocking streams.

Reference: [NVIDIA copy synchronization behavior](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html).

## Requirements

- CMake 3.24 or newer
- a C++20 compiler (GCC 10+, Clang 10+, or Visual Studio 2022+)
- JDK headers
- CUDA Toolkit 12.0 or newer
- an NVIDIA driver compatible with the selected toolkit

## Build And Contract Tests

```shell
cmake -S native -B native/build -DBUILD_TESTING=ON
cmake --build native/build --config Release
ctest --test-dir native/build -C Release --output-on-failure
```

`flight4s_launch_contract` does not require a GPU. It verifies launch geometry,
stable descriptor codes, argument alignment and bounds, and `void**` pointer
construction.

`flight4s_nvrtc_compiler` also does not require a GPU. It verifies successful
CUDA C++ compilation, PTX retrieval, compiler-version metadata, complete
failure logs, and request validation.

## GPU Integration Tests

The optional integration tests compile a small PTX kernel, exercise primary
context/module/function, stream/event, device-memory, and pinned-host-memory
ownership, validate event completion and stream waits, round-trip bytes through
synchronous copies, and execute ordinary and clustered launches through
`cuLaunchKernelEx` while verifying context restoration. They require a CUDA
device with compute capability 9.0 or newer.

The driver test also repeats 32 MiB pageable uploads and queries legacy-stream
completion immediately after each return. This regression failed with
`CUDA_ERROR_NOT_READY` before the explicit completion wait. A JNI test,
`CudaSynchronousUploadJniSuite`, consumes changing uploads immediately from a
nonblocking stream across five sizes and checks 2,916,648 values plus tail
sentinels. No extra context synchronization is inserted between copy and launch.

```shell
cmake -S native -B native/build \
  -DBUILD_TESTING=ON \
  -DFLIGHT4S_BUILD_CUDA_INTEGRATION_TESTS=ON
cmake --build native/build --config Release
ctest --test-dir native/build -C Release --output-on-failure
```

## JNI Smoke Test

Pass the absolute native library path to the runtime test:

```shell
sbt -Dflight4s.cuda.native.path=/absolute/path/to/flight4s_cuda \
  "runtime/testOnly flight4s.runtime.cuda.CudaResourcesJniSuite flight4s.runtime.cuda.NvrtcCompilerSuite flight4s.runtime.cuda.internal.NativeCudaLauncherSuite"
```

Without this property, portable Scala test runs skip the JNI-dependent tests.
Native library packaging and platform classifiers remain future work.

When the property is supplied, runtime tests run in a fresh forked JVM for each
test task, and the property is forwarded explicitly. This permits repeated
`test`, `testOnly`, and `testQuick` invocations in one sbt session without trying
to reload the same DLL into a new sbt classloader. Without the property, runtime
tests keep their existing in-process behavior. This changes test execution only,
not application JNI loading or test selection. See [sbt forking](https://www.scala-sbt.org/1.x/docs/Forking.html).

For a repeated native regression run:

```shell
sbt -Dflight4s.cuda.native.path=/absolute/path/to/flight4s_cuda test test
```

Run all Scala and native-enabled tests with the same property:

```shell
sbt -Dflight4s.cuda.native.path=/absolute/path/to/flight4s_cuda test
```

GPU suites whose kernels use 16-bit or vector types need the CUDA toolkit
headers (`cuda_fp16.h`, `cuda_bf16.h`, `vector_types.h`). The runtime compiler
resolves them itself from `-Dflight4s.cuda.include.path=<include dir>` or from
`CUDA_PATH` (the toolkit root); with neither set, those suites fail with
`FLIGHT4S_TOOLKIT_HEADER_NOT_FOUND`. The half-precision range test still passes
its include directory explicitly, which also remains supported.

## C++ Language Standard

The native runtime and generated CUDA C++ target C++20. Generated artifacts
carry `--std=c++20` explicitly, together with the selected
`--gpu-architecture=compute_xy` target, rather than inheriting compiler
defaults. C++23 is deferred until NVCC and NVRTC support is consistent across
the supported Linux and Windows toolchains.
