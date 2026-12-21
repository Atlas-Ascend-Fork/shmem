# Compilation and Build
## SHMEM Build
### Downloading the SHMEM Source Code

```shell
git clone https://gitcode.com/cann/shmem.git
```

You can choose your desired branch.

### Preparing dependencies for offline builds

With internet access, `scripts/build.sh` automatically downloads any missing dependencies required by your target platform and build options. For offline builds, prepare the dependencies in advance as described below.

Set up CANN and the build tools on the offline machine. On a connected machine, download the archives required for your build options. Keep the original filenames and copy the archives to the SHMEM source root on the offline machine.

| Dependency | Version | Download | Required for | Destination |
| --- | --- | --- | --- | --- |
| GoogleTest | v1.14.0 | [googletest-1.14.0.tar.gz](https://gitcode.com/cann-src-third-party/googletest/releases/download/v1.14.0/googletest-1.14.0.tar.gz) | `-uttests`, `-full` | `3rdparty/googletest` |
| CATLASS | v2.3.0 | [catlass-v2.3.0.tar.gz](https://raw.gitcode.com/cann/catlass/archive/refs/heads/v2.3.0.tar.gz) | `-examples`, `-uttests`, `-python_example`, `-full` | `3rdparty/catlass` |
| nlohmann/json | v3.11.3 | [json-3.11.3.tar.gz](https://gitcode.com/cann-src-third-party/json/releases/download/v3.11.3/json-3.11.3.tar.gz) | `-soc_type Ascend950` or a wheel build that includes the Ascend 950 backend (`-python_extension`, `-package`, `-full`) | `3rdparty/json` |

From the SHMEM source root on the offline machine, run only the commands for the archives you downloaded. If the corresponding dependency directory (`3rdparty/googletest`, `3rdparty/catlass`, or `3rdparty/json`) already exists, back up and move aside only that subdirectory before extraction to avoid mixing versions. Leave the parent `3rdparty` directory in place.

```bash
mkdir -p 3rdparty/googletest && tar -xzf googletest-1.14.0.tar.gz --strip-components=1 -C 3rdparty/googletest
mkdir -p 3rdparty/catlass && tar -xzf catlass-v2.3.0.tar.gz --strip-components=1 -C 3rdparty/catlass
mkdir -p 3rdparty/json && tar -xzf json-3.11.3.tar.gz --strip-components=1 -C 3rdparty/json
```

After extraction, see [Build](#build) for the build command for your target platform.

### Build

Enter the root directory of SHMEM and build the project.

```shell
cd shmem
# Atlas A2 products/Atlas A3 products platform
bash scripts/build.sh
# Ascend 950PR&950DT products platform
bash scripts/build.sh -soc_type Ascend950
```

For more information about the commands, see the `README.md` and `scripts/build.sh` files in the root directory of the SHMEM repository.

### SHMEM Build Description
Run `bash scripts/build.sh` from the SHMEM repository root. The default build mode generates version information and creates an installation package. By default, the RDMA capability, samples, tests, and Python APIs are not built. The following parameters can be added to implement different functions:
- `-use_cxx11_abi1`: enables `C++11 ABI`. This is the default setting.
- `-use_cxx11_abi0`: disables `C++11 ABI`.
- `-cann`: CANN open APIs can be used for build if the CANN version is 8.5 or later.
- `-uttests`: builds all UT cases in the `tests/unittest` directory.
- `-examples`: builds all cases in the `examples` directory.
- `-python_example`: provides the PyTorch access capability for some cases in the `examples` directory.
- `-enable_rdma`: builds and enables RDMA capabilities. The RDMA backend type is configured by default for Atlas A2 products/Atlas A3 products. For Ascend 950PR&950DT products, you need to use `-rdma_backend` to specify the backend type.
- `-rdma_backend`: specifies the RDMA backend type (not supported by Atlas A2 products/Atlas A3 products). The value can be `XSCALE` (Yunsilicon NICs) or `HNS_1825` (1825 NICs). This option must be used together with `-enable_rdma`. Otherwise, an error is returned. The parameter sequence is not limited.
- `-enable_ascendc_dump`: enables the `AscendC_Dump` mode for debugging the operator kernel code.
- `-package`: builds the installation package for delivery, and generates the run package and Python wheel at the same time (including the behavior of `-python_extension`)
    * generates the run package `SHMEM\_{version}\_linux-{arch}.run` in the `{project_root}/package/{arch}/` directory.
    * generates the Python wheel `cann_shmem-*.whl` containing both the 910/950 backends in the `{project_root}/package/{arch}/` directory.
- `-python_extension`: generates the Python wheel `cann_shmem-*.whl` containing both the 910/950 backends in the `{project_root}/dist/` directory.
- `-gendoc`: generates documents.
- `-onlygendoc`: generates documents without building the source code.
- `-debug`: sets the build type to `Debug`.
- `-mssanitizer`: enables the msSanitizer memory detection tool for samples. The script can be executed only after msSanitizer is used to start the task. The AllGather sample running script provides the `tool` option to use the tool. For details about how to use the tool, see [Exception Detection Tool (msSanitizer, MindStudio Sanitizer)](https://www.hiascend.com/document/detail/en/canncommercial/850/devaids/optool/atlasopdev_16_0039.html). Note: If this option is enabled, ensure that the msSanitizer tool is used to start the operator. If other methods are used to start the operator, there may be unknown errors.
- `-soc_type`: If the SoC is Ascend 950, add the `-soc_type Ascend950` parameter. You can run the `npu-smi info` command to view the parameter. For other SoCs, you do not need to add this parameter.
- `-enable_simt`: enables the SIMT programming mode.
- `-enable_relay`: builds and enables the UDMA relay (detour) capability. Relay is built on top of UDMA, which is available only on Ascend 950PR&950DT products, so this option **must be used together with `-soc_type Ascend950`**. It is also allowed in multi-SOC wheel/package builds (`-python_extension` / `-package` / `-full`), where relay is applied only to the 950 backend. For details, see [Relay Parameters](#relay-parameters) below.
- `-multi_link`: supplies automatic multi-link defaults for direct Ascend 950PR&950DT products UDMA. This build option is not recommended; prefer `aclshmemx_set_qp_net_layer`. Atlas A2 products/Atlas A3 products builds warn and ignore it. See [Multi-link Parameters](#multi-link-parameters).
- `-clean`: removes the existing `build` directory before building to prevent CMake cache and previous build artifacts from affecting the current configuration.
- `-full`: compiles the package, Python extension, UT tests, and examples. The SHMEM automatic compilation script automatically downloads the dependency libraries, compiles the project and UT test cases, and packages the libraries.

### Dynamic Metadata Addresses (Experimental)

**Dynamic metadata addresses are experimental and require explicit opt-in.** SHMEM uses a fixed device metadata address by default. Initialization returns an error if allocation at the fixed address fails. In dynamic mode, SHMEM allocates device metadata directly with `aclrtMalloc`. This setting affects only metadata addresses.

#### Building External Operators

Rebuild device operators that access dynamic SHMEM metadata against the same SHMEM SDK. Include `shmem.h` in at least one mixed Host/Device source file linked into each final device image to retain the registration code. Define `ACLSHMEM_DEVICE_META_ROOT` and pass the BiSheng compiler option `-dc` for every target that compiles mixed Host/Device code into that image, including intermediate `OBJECT` and `STATIC` targets. If several operators share one compilation target, configure that target once.

Keep the existing `libshmem.so` link and link `libshmem_device.a` from the same backend once per final device image. Use `--cce-fatobj-link` and the same architecture option used for device compilation. The following example assumes a CMake target that compiles device code and produces the final device image. Set `SHMEM_LIB_DIR` to the SDK's `lib` directory or the wheel's `backends/<backend>` directory for the selected backend.

```cmake
target_include_directories(operator_kernel PRIVATE
    "${SHMEM_SDK_DIR}/include" "${SHMEM_SDK_DIR}/src" "${SHMEM_SDK_DIR}/src/device")
target_compile_definitions(operator_kernel PRIVATE ACLSHMEM_DEVICE_META_ROOT)
target_compile_options(operator_kernel PRIVATE -dc)
target_link_options(operator_kernel PRIVATE --cce-fatobj-link --npu-arch=${NPU_ARCH})
target_link_libraries(operator_kernel PRIVATE "${SHMEM_LIB_DIR}/libshmem_device.a")
```

Set `SHMEM_SDK_DIR` to the SHMEM root of the installed SDK or wheel. Add `src/device_simt` when compiling SIMT operators. `shmem-config --ldflags` provides Host link flags. Configure the device compilation and link flags above for dynamic operators.

#### Initialization

The runtime must provide `aclrtGetSymbolAddress`. In C/C++, load the external operators built as described above before the first SHMEM initialization. In Python, import the extension containing those operators first. Both use the existing initialization API. The installed `libshmem_device.a` requests dynamic mode when the module loads. SHMEM checks this request at the first initialization. Loading only the operators built into SHMEM preserves the fixed default.

The selected mode remains in effect until the last instance is finalized. A dynamic-capable operator loaded during fixed mode continues to use the fixed address until the next initialization. In dynamic mode, every operator in the process that accesses SHMEM device metadata must support dynamic addressing. An operator compiled for fixed addressing continues to access the original address and cannot be used in dynamic mode.

Finalize dynamic-mode instances on the device and in the ACL context used for initialization. Finalizing the last instance synchronizes that device and may wait for other work on it. If cleanup returns an error, SHMEM may retain the metadata allocation. See [Dynamic metadata cleanup and retry](../developer_guide/architecture/init_finalize.md#dynamic-metadata-cleanup-and-retry).

Relink operators built with an earlier experimental archive against the current SDK so that they request dynamic mode when loaded.

Preserve the order of the SDK archive members so that the module registers its device symbol first. When loading an operator during dynamic mode, use the device selected at SHMEM initialization. A registration failure terminates the process. The logs identify the operation and error code.

### CATLASS Build Dependency

When you pass `-examples`, `-uttests`, `-python_example`, or `-full`, the build script uses `3rdparty/catlass` under the repository root. If the directory is missing, the script downloads `v2.3.0` from the CATLASS repository. The build stops if the download fails.

If the directory already exists, the script reuses its sources and preserves the existing version and local changes. For offline builds, extract the `v2.3.0` sources into this directory in advance. Git metadata is optional.

### RDMA Parameters

To use the RDMA function, enable the `-enable_rdma` parameter during build. Then, configure the backend based on the server type and NIC type.

- Atlas A2 products/Atlas A3 products platform
  - Only the `-enable_rdma` parameter is required. No additional parameter is required. The backend uses the default configuration.
- Ascend 950PR&950DT products platform
  - Use the `-enable_rdma` parameter.
  - Explicitly specify `-soc_type Ascend950`.
  - Specify the `-rdma_backend` parameter. Otherwise, the build script will report an error.

**Parameter dependency rules**:
- The `-enable_rdma` parameter must be specified when the `-rdma_backend` parameter is used.
- The `-rdma_backend` parameter is valid only when `-soc_type Ascend950` is used. Otherwise, the build script will report an error.
- If `-rdma_backend` is specified but `-enable_rdma` is not specified, the build will fail, and an error message will be displayed.
- The sequence of the three parameters (`-rdma_backend`, `-enable_rdma`, `-soc_type xxx`) is not limited, but all dependent parameters must be specified.

**Valid command examples**:

```shell
# Enabling RDMA on the Ascend 950PR&950DT products platform and specifying XSCALE as the backend (parameter sequence example 1)
bash scripts/build.sh -soc_type Ascend950 -enable_rdma -rdma_backend XSCALE

# Enabling RDMA on the Ascend 950PR&950DT products platform with an HNS_1825 NIC
bash scripts/build.sh -soc_type Ascend950 -enable_rdma -rdma_backend HNS_1825

# Enabling RDMA on the Ascend 950PR&950DT products platform and specifying XSCALE as the backend (parameter sequence example 2)
bash scripts/build.sh -enable_rdma -soc_type Ascend950 -rdma_backend XSCALE

# Enabling RDMA on the Ascend 950PR&950DT products platform and specifying XSCALE as the backend (parameter sequence example 3)
bash scripts/build.sh -rdma_backend XSCALE -enable_rdma -soc_type Ascend950

# Enabling RDMA on Atlas A2 products/Atlas A3 products (backend not specified)
bash scripts/build.sh -enable_rdma
```

**Invalid command examples**:

```shell
# Error: -rdma_backend is specified but -enable_rdma is not enabled.
bash scripts/build.sh -soc_type Ascend950 -rdma_backend XSCALE
# Error message: "Error: -rdma_backend requires -enable_rdma to be specified."

# Error: -rdma_backend is used on a non-Ascend 950PR&950DT products platform.
bash scripts/build.sh -enable_rdma -rdma_backend XSCALE
# Error message: "Error: -rdma_backend can only be specified when SOC_TYPE is Ascend950."
```

**RDMA backend types**:

The `-rdma_backend` parameter supports the following backend types:
- `XSCALE`: Yunsilicon NIC (supported only by Ascend 950PR&950DT products)
- `HNS_1825`: 1825 NIC (supported only by Ascend 950PR&950DT products)

**⚠️ Important**:

1. **Automatically-generated compilation definitions**:
   - CMake automatically generates the compilation definitions below based on the value of `-rdma_backend`. You do not need to manually set them.
     - When `-rdma_backend` is set to `XSCALE`, `-DACLSHMEMI_RDMA_K_BACKEND_XSCALE=1` is automatically added.
     - When `-rdma_backend` is set to `HNS_1825`, `-DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1` is automatically added.
     - When no backend is specified, neither backend macro is added; the device defaults to `IN_DIE`.
   - Manually defining these macros may cause compilation conflicts or function exceptions.

2. **Internal macros that cannot be manually defined**:
   - Do not manually add the compilation definition named `ACLSHMEMI_K_RDMA_BACKEND`.
   - This is an internal macro used by the device code and is set by the system in `src/device/gm2gm/engine/shmem_device_rdma.hpp` based on the automatically-generated definition.
   - Manually defining this macro may cause compilation errors or runtime function exceptions.

### Relay Parameters

The relay (detour) capability allows communication traffic to be forwarded through other PEs in addition to the direct path, improving bandwidth utilization for specific topologies (for example, the tailcut mode of the `tp_allreduce_udma` sample). Relay is built on top of the UDMA transport, which is available only on Ascend 950PR&950DT products. Therefore, the platform dependency must be satisfied when `-enable_relay` is used.

When `-enable_relay` is enabled, CMake automatically adds the `ACLSHMEM_RELAY_SUPPORT` compilation macro. You do not need to define it manually.

**Parameter dependency rules**:

- For a single-SOC build, `-enable_relay` **must** be used together with `-soc_type Ascend950`. Otherwise, the build script reports an error.
- In multi-SOC wheel/package builds (`-python_extension` / `-package` / `-full`), `-enable_relay` is allowed. In this case, the script enables relay only for the 950 backend, not the 910 backend.
- The sequence of `-enable_relay` and `-soc_type Ascend950` is not limited.

**Valid command examples**:

```shell
# Build examples and enable relay on the Ascend 950PR&950DT products platform
bash scripts/build.sh -examples -soc_type Ascend950 -enable_relay

# The reversed parameter sequence is also valid
bash scripts/build.sh -enable_relay -soc_type Ascend950 -examples

# Multi-SOC wheel build; relay is applied only to the 950 backend
bash scripts/build.sh -python_extension -enable_relay
```

**Invalid command examples**:

```shell
# Error: -enable_relay is used on a non-Ascend 950PR&950DT products platform (-soc_type Ascend950 not specified).
bash scripts/build.sh -examples -enable_relay
# Error message: "Error: -enable_relay requires UDMA support, which is only enabled for Ascend950."
```

> Note: Sample features that depend on relay, such as tailcut, must be compiled with `-enable_relay` enabled. For details, see `examples/tp_allreduce_udma/README.md`.

### Multi-link Parameters

Direct UDMA on Ascend 950PR&950DT products supports selecting network-layer routes for individual QPs. Before initialization,
configure the QP count with `aclshmemx_set_qp_num`, then use `aclshmemx_set_qp_net_layer` to select layers for the
application. Supported layers are 0 (MESH) and 1 (CLOS); available routes depend on runtime rootinfo and topology.
Explicit policies apply to peers in the same layer-0 network instance. Cross-instance peers use reachable CLOS routes.

Unspecified QPs use default routing: prefer MESH, otherwise rotate among available CLOS routes.
`-multi_link` supplies automatic multi-link defaults, rotating these QPs across available same-domain MESH/CLOS
routes. Explicit user policies take precedence. Pass `ACLSHMEM_NET_LAYER_DEFAULT` to clear a QP's explicit entry
and restore default routing.

Prefer configuring application policies through `aclshmemx_set_qp_net_layer` over relying on automatic defaults,
so the same package can serve different application scenarios.

**Dependencies and limitations**:

- `-multi_link` takes effect only on the Ascend 950PR&950DT products backend. The Atlas training series products backend shared by Atlas A2 products/Atlas A3 products warns and ignores this
  option, then continues building. This also applies to the Atlas training series products backend in a multi-SOC wheel; the 950 backends retain
  the requested automatic defaults.
- Explicit layer selection and automatic multi-link defaults require direct Ascend 950PR&950DT products UDMA. On Ascend 950PR&950DT products,
  `-multi_link` **cannot** be used with `-enable_relay`.
- Multi-link does not depend on `-enable_rdma` or `-rdma_backend`; those options configure the RoCE/RDMA backend.
- A multi-link build still requires available UDMA channels and rootinfo/topology at runtime. A successful build does
  not guarantee that every PE or network layer can establish a route.
- Call `aclshmemx_set_qp_num` and `aclshmemx_set_qp_net_layer` before SHMEM initialization. All participating PEs
  must use the same QP count and the same explicit per-QP network-layer policy. These settings return to defaults
  after the last SHMEM instance is finalized.
- Explicit policies apply only to peers in the same layer-0 network instance. Communication across instances ignores
  explicit layer policies and selects reachable CLOS routes. Therefore, the same QP can resolve to different actual
  network layers for different peers.

**Valid command examples**:

```shell
# Recommended: configure layers at runtime without the build flag.
bash scripts/build.sh -examples -soc_type Ascend950
bash examples/udma_qp_demo/run.sh -pes 2 -qp_count 3 -qp_net_layers 0:0,2:1

# Optional, not recommended: supply automatic multi-link defaults for unspecified QPs.
bash scripts/build.sh -examples -soc_type Ascend950 -multi_link

# RDMA backend capability can be built together only on Ascend 950 systems with an XSCALE NIC; multi-link itself does not depend on RDMA
bash scripts/build.sh -examples -soc_type Ascend950 -multi_link -enable_rdma -rdma_backend XSCALE
```

**Invalid command examples**:

```shell
# Error: multi-link requires direct UDMA and cannot be used with relay
bash scripts/build.sh -examples -soc_type Ascend950 -multi_link -enable_relay
# Error message: "ACLSHMEM_MULTI_LINK_SUPPORT currently requires direct UDMA; disable relay support."
```

For runtime QP configuration and multi-link validation, see `examples/udma_qp_demo/README.md`. The sample accepts
`-qp_net_layers qp_idx:netLayer[,qp_idx:netLayer...]` to set QP policies and uses `aclshmemx_get_qp_net_layer` to
query the actual network layer of an established route.

## Key SHMEM Files
### `scripts` Directory
   - `install.sh`: installation script
   - `uninstall.sh`: uninstallation script
   - `build.sh`: build script
   - `release.sh`: automatic build and packaging script
   - `set_env.sh`: SHMEM environment variable settings file
   - `preinstall_check.sh`: environment check script for the chip, version, topology, communication capabilities, and package artifacts
### run.sh Script Usage

UT (unit test) case execution script.

#### Optional Coverage Tools

Installing and using SHMEM does not require `lcov`. After running unit tests, `scripts/run.sh` attempts to
generate host code coverage reports. If no working `lcov` is detected, the script prints a message and skips
coverage generation; the unit tests still run.

To generate coverage reports, install `lcov`, including `genhtml`. For example, on Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install lcov
lcov --version
genhtml --version
gcov --version
```

For other systems, use the appropriate package manager or follow the
[LCOV installation and dependency instructions](https://github.com/linux-test-project/lcov#readme).
Ensure that both `lcov` and `genhtml` are on `PATH`, and that `gcov` matches the GCC version used to compile
the host test code. The report entry point is `build/coverage/result/index.html`.

The warning about slow `JSON::PP` processing only affects coverage processing speed. Install `JSON::XS` or
`Cpanel::JSON::XS` as suggested to improve performance. GoogleTest macro-generated functions may cause
`mismatched end line` warnings. The script tolerates the corresponding error category according to the lcov
version, but still prints warnings. Check unit test results and coverage generation results separately.
Other coverage errors may still make the script exit with a nonzero status. Check tool versions and build
artifacts; passing unit tests alone does not mean that a coverage report was generated.

#### Running Tests

UT case execution script
```sh
bash scripts/run.sh
```
Multiple parameters are provided to support custom case execution.
```sh
-ranks          # Total number of ranks
-frank          # First rank on the server
-ipport         # host:port (the script automatically prepends tcp://)
-fnpu           # First NPU started on each server
-gnpus          # The number of devices used by a single server
-test_filter    # gtest_filter

# Example
bash scripts/run.sh -ranks 4 -fnpu 2 -gnpus 4 -test_filter ScalarP # The test will be performed on devices 2 to 6.

```
### install.sh
Installation/uninstallation script of the generated run package, which provides the installation and uninstallation functions.

- `package-name.run --check`: performs only the environment and package capability check.
- `package-name.run --install --check`: performs the environment check first, and then installs the package.
- `package-name.run --install`: installs the package directly.
- `package-name.run --install-path=/absolute/path`: installs the package to the `shmem` directory under the specified absolute path.

The `WARN` messages output by `--check` indicate capabilities that are not satisfied or require manual confirmation. The current check uses the output content and final summary as the judgment basis. A successful command exit does not mean that all optional communication capabilities pass.

Installation directory
```
${INSTALL_PATH}
    |--shmem
        |--latest
        |--${version}
            |--shmem
                |--include (header file)
                |--lib      (SO library)
            |--scripts      (uninstallation script)
```
Note: `INSTALL_PATH` indicates the user-defined installation directory.
### uninstall.sh
Uninstallation script, which can be used to uninstall the SHMEM library installed in the corresponding path or uninstall the SHMEM library in the default path using the `--uninstall` option of the .run file

### release.sh
Script for generating a package, which is used after compilation. After the compilation products are packaged, other files in the `install` directory are deleted. You are advised to use the `build.sh` script to complete the packaging.


### Build Script `build.sh`
File name: `scripts/build.sh`
SHMEM build file, which generally does not need to be modified.

### Environment Variable Setup Script `set_env.sh`
**File name**: `scripts/set_env.sh`
After SHMEM is installed, the process-level environment variable setting script `set_env.sh` is provided to automatically set environment variables. The environment variables automatically become invalid after the user process ends.
