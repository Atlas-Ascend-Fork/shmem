# 编译与构建

## SHMEM编译

### 下载SHMEM源码

```shell
git clone https://gitcode.com/cann/shmem.git
```

您可自行选择需要的分支。

### 离线准备第三方依赖

在联网环境中，`scripts/build.sh` 会根据目标平台和编译选项自动下载缺失的第三方依赖，无需手动下载。离线编译时，请按以下步骤提前准备依赖。

在离线机器上配置好 CANN 和编译工具。在联网机器上，根据下表中的编译选项下载所需源码包，保留默认文件名，并将源码包复制到离线机器的 SHMEM 源码根目录。

| 依赖 | 版本 | 下载链接 | 使用场景 | 解压目标目录 |
| --- | --- | --- | --- | --- |
| GoogleTest | v1.14.0 | [googletest-1.14.0.tar.gz](https://gitcode.com/cann-src-third-party/googletest/releases/download/v1.14.0/googletest-1.14.0.tar.gz) | `-uttests`、`-full` | `3rdparty/googletest` |
| CATLASS | v2.3.0 | [catlass-v2.3.0.tar.gz](https://raw.gitcode.com/cann/catlass/archive/refs/heads/v2.3.0.tar.gz) | `-examples`、`-uttests`、`-python_example`、`-full` | `3rdparty/catlass` |
| nlohmann/json | v3.11.3 | [json-3.11.3.tar.gz](https://gitcode.com/cann-src-third-party/json/releases/download/v3.11.3/json-3.11.3.tar.gz) | `-soc_type Ascend950` 或构建包含 Ascend 950 后端的 wheel 包 (`-python_extension`、`-package`、`-full`) | `3rdparty/json` |

在离线机器的 SHMEM 源码根目录下，仅执行与已下载源码包对应的解压命令。解压前，若该依赖的目录（`3rdparty/googletest`、`3rdparty/catlass` 或 `3rdparty/json`）已存在，请先备份并移走该子目录，避免混用不同版本。无需移动整个 `3rdparty` 目录。

```bash
mkdir -p 3rdparty/googletest && tar -xzf googletest-1.14.0.tar.gz --strip-components=1 -C 3rdparty/googletest
mkdir -p 3rdparty/catlass && tar -xzf catlass-v2.3.0.tar.gz --strip-components=1 -C 3rdparty/catlass
mkdir -p 3rdparty/json && tar -xzf json-3.11.3.tar.gz --strip-components=1 -C 3rdparty/json
```

解压后，参考下文的[编译](#编译)章节，选择适合目标平台的编译命令。

### 编译

进入shmem的根目录，编译。

```shell
cd shmem
# Atlas A2系列产品/Atlas A3系列产品平台
bash scripts/build.sh
# Ascend 950PR&950DT系列产品平台
bash scripts/build.sh -soc_type Ascend950
```

更多命令介绍可查看shmem仓主目录下的`README.md`和`scripts/build.sh`文件。

### SHMEM编译相关说明

SHMEM的基本编译命令是`bash scripts/build.sh`，默认构建模式下生成版本信息，并创建安装包（默认情况下不会编译RDMA能力、示例、测试、python接口）。后可跟参数，实现不同功能：

- `-use_cxx11_abi1`：启用 `C++11 ABI`，默认
- `-use_cxx11_abi0`：禁用 `C++11 ABI`
- `-cann`：CANN 8.5以上版本可以使用CANN开放接口编译
- `-uttests`：构建`tests/unittest`目录下所有ut用例
- `-examples`：构建examples目录下所有用例
- `-python_example`：对部分examples目录下用例提供torch接入能力
- `-enable_rdma`：构建并启用RDMA相关能力。Atlas A2系列产品/Atlas A3系列产品默认配置 RDMA 后端类型，Ascend 950PR&950DT系列产品需要配合 `-rdma_backend` 来指定后端类型。
- `-rdma_backend`：指定RDMA后端类型（Atlas A2系列产品/Atlas A3系列产品不支持该选项），可选值为 `XSCALE`（使用云脉网卡）或 `HNS_1825`（使用 1825 网卡）。**必须配合 `-enable_rdma` 使用**，否则会报错。参数顺序不限。
- `-enable_ascendc_dump`：启用`AscendC_Dump`模式，用于对算子内核代码进行调测
- `-package`：构建交付安装包，同时生成 run 包和 Python wheel（包含 `-python_extension` 行为）
    * 生成 run 包 `SHMEM_{version}_linux-{arch}.run`，路径为 `{project_root}/package/{arch}/`
    * 生成同时包含 910/950 后端的 Python wheel `cann_shmem-*.whl`，路径为 `{project_root}/package/{arch}/`
- `-python_extension`：生成同时包含 910/950 后端的 Python wheel `cann_shmem-*.whl`，路径为 `{project_root}/dist/`
- `-gendoc`：生成文档
- `-onlygendoc`：生成文档，不构建源码
- `-debug`：设置构建类型为 `Debug` 模式
- `-mssanitizer`：example启用mssanitizer内存检测工具，脚本执行需用mssanitizer拉起任务才能实际生效，allgather样例运行脚本提供了tool选项使用工具。工具使用方法参见[异常检测工具（msSanitizer，MindStudio Sanitizer）](https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/optool/atlasopdev_16_0039.html) 注：如果开启该选项请确保使用mssanitizer工具拉起算子，如使用其他方式拉起算子可能导致未知错误！
- `-soc_type`：如果SOC是Ascend950类别，需要增加`-soc_type Ascend950`参数，可以通过`npu-smi info`命令查看，其他SOC可不加该参数。
- `-enable_simt`：使能simt编程模式接口。
- `-enable_relay`：构建并启用 UDMA relay（绕路/detour）能力。relay 构建在 UDMA 之上，仅 Ascend950 提供 UDMA，因此该选项**必须配合 `-soc_type Ascend950`** 使用；在多 SOC 的 wheel/包构建（`-python_extension` / `-package` / `-full`）中也可使用，此时 relay 仅应用于 950 后端。详见下文[Relay参数使用说明](#relay参数使用说明)。
- `-multi_link`：为 Ascend950 直连 UDMA 提供自动多链路默认配置。不建议依赖此构建参数，推荐使用 `aclshmemx_set_qp_net_layer` 配置；Atlas A2系列产品/Atlas A3系列产品带此参数时仅警告并忽略。详见下文[Multi-link参数使用说明](#multi-link参数使用说明)。
- `-clean`：构建前删除已有 `build` 目录，用于避免 CMake 缓存和历史构建产物影响本次配置。
- `-full`：编译 package + python_extension + uttests + examples。SHMEM自动编译脚本，会自动完成依赖库的下载，工程编译，UT用例编译，库打包。

### 动态元数据地址（实验性）

**动态元数据地址是实验性功能，需显式启用。** SHMEM 默认使用固定的设备元数据地址。固定地址分配失败时，初始化会返回错误。启用动态模式后，SHMEM 直接通过 `aclrtMalloc` 分配设备元数据。该选项只影响元数据地址。

#### 构建外部算子

使用同一套 SHMEM SDK 重新编译需要访问 SHMEM 动态元数据的设备算子。每个最终设备镜像至少有一个 Host/Device 混编源文件包含 `shmem.h`，以保留注册代码。对参与同一设备镜像的所有混编目标定义 `ACLSHMEM_DEVICE_META_ROOT`，并加上毕昇编译器选项 `-dc`，包括中间的 `OBJECT` 和 `STATIC` 目标。多个算子共用一个编译目标时，在该目标上配置一次即可。

在每个最终设备镜像的链接步骤中，保留原有的 `libshmem.so` 链接，并链接一次同一后端的 `libshmem_device.a`。链接时使用 `--cce-fatobj-link` 和与设备编译一致的架构选项。下面以同时编译设备源码并生成最终设备镜像的 CMake 目标为例，其中 `SHMEM_LIB_DIR` 指向 SDK 的 `lib` 目录或 wheel 中所选后端的 `backends/<backend>` 目录。

```cmake
target_include_directories(operator_kernel PRIVATE
    "${SHMEM_SDK_DIR}/include" "${SHMEM_SDK_DIR}/src" "${SHMEM_SDK_DIR}/src/device")
target_compile_definitions(operator_kernel PRIVATE ACLSHMEM_DEVICE_META_ROOT)
target_compile_options(operator_kernel PRIVATE -dc)
target_link_options(operator_kernel PRIVATE --cce-fatobj-link --npu-arch=${NPU_ARCH})
target_link_libraries(operator_kernel PRIVATE "${SHMEM_LIB_DIR}/libshmem_device.a")
```

`SHMEM_SDK_DIR` 指向安装包或 wheel 的 SHMEM 根目录。编译 SIMT 算子时，还需要添加 `src/device_simt` 搜索路径。`shmem-config --ldflags` 提供 Host 链接参数，动态算子须另外配置上述设备编译和链接选项。

#### 初始化

运行环境须提供 `aclrtGetSymbolAddress`。C/C++ 应用应在首次 SHMEM 初始化前加载按上述方式构建的外部算子。Python 应用应先导入包含算子的扩展模块。两者都沿用原有初始化接口。安装包中的 `libshmem_device.a` 会在模块加载时请求动态模式，库在首次初始化时检查该请求。仅加载 SHMEM 库内的算子时，默认使用固定地址。

选定的模式保持到最后一个实例完成反初始化。固定模式运行期间再加载动态算子时，它会继续使用固定地址，直到下一轮初始化。动态模式下，进程中所有访问 SHMEM 设备元数据的算子都必须支持动态寻址；已按固定地址编译的算子仍会访问原地址，无法与动态模式混用。

在初始化所用的设备和 ACL Context 中终止动态模式实例。最后一个实例反初始化时会同步该设备，可能等待设备上的其他任务。若清理返回错误，元数据可能仍被保留。请参见[动态元数据清理与重试](../developer_guide/architecture/init_finalize.md#动态元数据清理与重试)。

使用早期实验版静态库构建的算子需要用当前 SDK 重新链接，才能在加载时发出动态模式请求。

保持 SDK 归档的原有成员顺序，使模块内的设备符号先完成注册。动态模式运行期间加载算子时，应在初始化所用的设备上加载。模块注册失败会终止进程，日志包含失败阶段和错误码。

### CATLASS 构建依赖

使用 `-examples`、`-uttests`、`-python_example` 或 `-full` 时，构建脚本会使用仓库根目录下的 `3rdparty/catlass`。如果该目录不存在，脚本会从 CATLASS 仓库下载 `v2.3.0`，下载失败时构建会终止。

如果目录已存在，脚本会直接复用其中的源码，保留已有版本和本地改动。离线构建时，可以预先将 `v2.3.0` 源码解压到该目录，无需保留 Git 元数据。

### RDMA参数使用说明

若需要使用 RDMA 功能，需要在编译时开启 `-enable_rdma` 参数。之后用户需要根据服务器类型与使用的网卡种类进行参数配置来配置后端。

- Atlas A2系列产品/Atlas A3系列产品平台
  - 仅需要使用 `-enable_rdma` 参数，不需要额外参数，后端使用默认配置
- Ascend 950PR&950DT系列产品平台
  - 使用 `-enable_rdma` 参数
  - 显式指定 `-soc_type Ascend950`
  - 指定 `-rdma_backend` 参数，否则构建脚本将会报错

**参数依赖规则：**

- `-rdma_backend` 参数在使用时**必须**同时指定 `-enable_rdma` 参数
- `-rdma_backend` 参数仅在 `-soc_type Ascend950` 时有效，否则构建脚本将会报错
- 如果指定了 `-rdma_backend` 但未指定 `-enable_rdma`，构建将失败并提示错误信息
- `-rdma_backend`, `-enable_rdma`, `-soc_type xxx` 三个参数顺序不限，但所有依赖参数必须最终都被指定

**有效命令示例：**

```shell
# Ascend 950PR&950DT系列产品平台启用RDMA并指定后端为 XSCALE（参数顺序示例1）
bash scripts/build.sh -soc_type Ascend950 -enable_rdma -rdma_backend XSCALE

# Ascend 950PR&950DT系列产品平台启用RDMA并指定后端为 HNS_1825
bash scripts/build.sh -soc_type Ascend950 -enable_rdma -rdma_backend HNS_1825

# Ascend 950PR&950DT系列产品平台启用RDMA并指定后端为 XSCALE（参数顺序示例2）
bash scripts/build.sh -enable_rdma -soc_type Ascend950 -rdma_backend XSCALE

# Ascend 950PR&950DT系列产品平台启用RDMA并指定后端为 XSCALE（参数顺序示例3）
bash scripts/build.sh -rdma_backend XSCALE -enable_rdma -soc_type Ascend950

# Atlas A2系列产品/Atlas A3系列产品平台启用RDMA（不需要指定backend）
bash scripts/build.sh -enable_rdma
```

**无效命令示例：**

```shell
# 错误：指定了-rdma_backend但未启用-enable_rdma
bash scripts/build.sh -soc_type Ascend950 -rdma_backend XSCALE
# 将报错：Error: -rdma_backend requires -enable_rdma to be specified.

# 错误：在非 Ascend 950PR&950DT系列产品平台使用-rdma_backend
bash scripts/build.sh -enable_rdma -rdma_backend XSCALE
# 将报错：Error: -rdma_backend can only be specified when SOC_TYPE is Ascend950.
```

**RDMA 后端类型说明：**

`-rdma_backend` 参数支持以下后端类型：

- `XSCALE`：云脉网卡后端（仅 Ascend 950PR&950DT系列产品支持）
- `HNS_1825`：1825 网卡后端（仅 Ascend 950PR&950DT系列产品支持）

**⚠️ 重要提示：**

1. **自动生成的编译定义**：
   - CMake 会根据 `-rdma_backend` 的值自动生成以下编译定义，用户不应手动设置：
     - 当 `-rdma_backend XSCALE` 时，自动添加 `-DACLSHMEMI_RDMA_K_BACKEND_XSCALE=1`
     - 当 `-rdma_backend HNS_1825` 时，自动添加 `-DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1`
     - 未指定后端时，不添加上述后端宏，设备侧默认选择 `IN_DIE`
   - 手动定义这些宏可能导致编译冲突或功能异常

2. **禁止手动定义的内部宏**：
   - 用户不应手动添加名为 `ACLSHMEMI_K_RDMA_BACKEND` 的编译定义
   - 这是一个设备端代码使用的内部宏，由系统在 `src/device/gm2gm/engine/shmem_device_rdma.hpp` 中根据上述自动生成的定义进行设置
   - 手动定义此宏会导致编译错误或运行时功能异常

### Relay参数使用说明

relay（绕路/detour）能力允许将通信流量在直发路径之外，经由其他 PE 绕路转发，用于提升特定拓扑下的带宽利用率（例如 `tp_allreduce_udma` 样例的 tailcut 模式）。relay 构建在 UDMA 传输之上，而 UDMA 仅在 Ascend 950PR&950DT系列产品上提供，因此使用 `-enable_relay` 时需满足对应的平台依赖。

启用 `-enable_relay` 后，CMake 会自动添加 `ACLSHMEM_RELAY_SUPPORT` 编译宏，用户无需手动定义。

**参数依赖规则：**

- 单 SOC 构建时，`-enable_relay` **必须**同时指定 `-soc_type Ascend950`，否则构建脚本会报错。
- 在多 SOC 的 wheel/包构建（`-python_extension` / `-package` / `-full`）中允许使用 `-enable_relay`，此时脚本会自动只对 950 后端启用 relay，910后端不启用。
- `-enable_relay` 与 `-soc_type Ascend950` 参数顺序不限。

**有效命令示例：**

```shell
# Ascend 950PR&950DT系列产品平台构建 examples 并启用 relay
bash scripts/build.sh -examples -soc_type Ascend950 -enable_relay

# 参数顺序调换同样有效
bash scripts/build.sh -enable_relay -soc_type Ascend950 -examples

# 多 SOC wheel 构建，relay 仅应用于 950 后端
bash scripts/build.sh -python_extension -enable_relay
```

**无效命令示例：**

```shell
# 错误：在非 Ascend 950PR&950DT系列产品平台（未指定 -soc_type Ascend950）使用 -enable_relay
bash scripts/build.sh -examples -enable_relay
# 将报错：Error: -enable_relay requires UDMA support, which is only enabled for Ascend950.
```

> 说明：tailcut 等依赖 relay 的样例功能，必须在启用 `-enable_relay` 的前提下编译，详见 `examples/tp_allreduce_udma/README.md`。

### Multi-link参数使用说明

Ascend 950PR&950DT系列产品直连 UDMA 支持为不同 QP 指定网络层路由。推荐在初始化前调用 `aclshmemx_set_qp_num`
设置 QP 数量，再通过 `aclshmemx_set_qp_net_layer` 按业务需要配置各 QP 的选层策略。
当前支持 layer 0（MESH）和 layer 1（CLOS），实际可用链路由运行时 rootinfo 和拓扑决定。
显式策略对同一 layer-0 网络实例内的对端生效；跨实例对端使用可达的 CLOS 路由。

未显式配置的 QP 使用默认选路：优先 MESH，否则在可用 CLOS 路由间轮转。
`-multi_link` 可提供自动多链路默认配置，使这些 QP 在同域可用 MESH/CLOS 路由间轮转。
用户显式配置的策略优先生效；传入 `ACLSHMEM_NET_LAYER_DEFAULT` 可清除该 QP 的显式策略，恢复默认选路。

业务选层建议统一通过 `aclshmemx_set_qp_net_layer` 配置，不建议依赖自动默认配置，便于使用同一安装包适配不同业务场景。

**参数依赖与限制：**

- `-multi_link` 仅对 Ascend950 后端生效。构建 Atlas A2系列产品/Atlas A3系列产品共用的 910 后端时，会输出 warning 并忽略该参数，继续构建。
  多 SoC wheel 的 910 后端同样忽略此参数，950 后端按参数启用自动默认配置。
- Ascend950 的显式选层和自动多链路默认配置只支持直连 UDMA；`-multi_link` **不能**与 `-enable_relay` 同时使用。
- multi-link 不依赖 `-enable_rdma` 或 `-rdma_backend`；后两者用于 RoCE/RDMA 后端配置。
- 运行环境仍需提供可用的 UDMA 通道和 rootinfo/拓扑信息；编译成功不表示所有 PE
  或所有网络层均可建立路由。
- 使用 `aclshmemx_set_qp_num` 和 `aclshmemx_set_qp_net_layer` 时，必须在 SHMEM 初始化前调用；所有参与 PE
  必须配置相同的 QP 数和相同的显式 QP 网络层策略。最后一个 SHMEM 实例析构后，这些配置会恢复默认值。
- 显式策略只对同一 layer-0 网络实例内的对端生效；跨实例通信会忽略显式 MESH/layer 策略并选择可达的 CLOS
  路由。因此，同一个 QP 面向不同对端最终使用的网络层可能不同。

**有效命令示例：**

```shell
# 推荐：普通构建，运行时用 setter 配置；示例的 -qp_net_layers 会调用该接口
bash scripts/build.sh -examples -soc_type Ascend950
bash examples/udma_qp_demo/run.sh -pes 2 -qp_count 3 -qp_net_layers 0:0,2:1

# 可选但不推荐：为未配置的 QP 提供自动多链路默认配置
bash scripts/build.sh -examples -soc_type Ascend950 -multi_link

# 可与 RDMA 后端能力一同构建；仅限配备 XSCALE 网卡的 Ascend950 环境，multi-link 本身不依赖 RDMA
bash scripts/build.sh -examples -soc_type Ascend950 -multi_link -enable_rdma -rdma_backend XSCALE
```

**无效命令示例：**

```shell
# 错误：multi-link 要求直连 UDMA，不能与 relay 同时启用
bash scripts/build.sh -examples -soc_type Ascend950 -multi_link -enable_relay
# 将报错：ACLSHMEM_MULTI_LINK_SUPPORT currently requires direct UDMA; disable relay support.
```

运行时 QP 配置和多链路验证示例请参考 `examples/udma_qp_demo/README.md`；该样例支持通过
`-qp_net_layers qp_idx:netLayer[,qp_idx:netLayer...]` 指定 QP 策略，并可使用
`aclshmemx_get_qp_net_layer` 查询已建立路由的实际网络层。

## SHMEM关键文件介绍

### `scripts`目录

   - `install.sh`：安装脚本
   - `uninstall.sh`：卸载脚本
   - `build.sh`：编译脚本
   - `release.sh`：全自动构建与打包脚本
   - `set_env.sh`：SHMEM的环境变量设置文件
   - `preinstall_check.sh`：芯片、版本、拓扑、通信能力和包产物环境检测脚本

### run.sh脚本使用

UT（单元测试）测试用例运行脚本。

#### 可选的覆盖率工具

SHMEM 安装和正常使用不需要 `lcov`。`scripts/run.sh` 会在单元测试结束后尝试生成主机端代码覆盖率报告。
未检测到可用的 `lcov` 时会提示并跳过覆盖率生成，单元测试仍会执行。

需要覆盖率报告时，先安装 `lcov`（包含 `genhtml`）。例如 Ubuntu/Debian 环境可执行：

```bash
sudo apt-get update
sudo apt-get install lcov
lcov --version
genhtml --version
gcov --version
```

其他系统请使用对应的软件包管理器，或参考 [LCOV 安装与依赖说明](https://github.com/linux-test-project/lcov#readme)。
确认 `lcov`、`genhtml` 均在 `PATH` 中，且 `gcov` 与编译测试主机端代码的 GCC 版本配套。
报告入口为 `build/coverage/result/index.html`。

`JSON::PP` 较慢的提示仅影响覆盖率处理速度，可按提示安装 `JSON::XS` 或 `Cpanel::JSON::XS`。
GoogleTest 宏生成的函数可能触发 `mismatched end line` 告警；脚本已按 lcov 版本对相应错误类别做容错，
但仍会打印告警。覆盖率告警不等于单元测试失败；应分别检查测试结果和报告生成结果。
其他覆盖率错误仍可能使脚本返回非零，应检查工具版本和构建产物，不能仅凭测试通过认定报告已生成。

#### 执行测试

```shell
bash scripts/run.sh
```

提供多种参数支持自定义用例执行。

```shell
-ranks          # 总rank数
-frank          # 该服务器第一个rank
-ipport         # host:port（脚本自动拼接 tcp://）
-fnpu           # 每个服务器起的第一个npu
-gnpus          # 单机使用的卡数
-test_filter    # gtest_filter

# 例如
bash scripts/run.sh -ranks 4 -fnpu 2 -gnpus 4 -test_filter ScalarP # 会在2-5卡
bash scripts/run.sh -ranks 8 -ipport 127.0.0.1:8666 -test_filter Init

```

### install.sh

打包生成的run包的安装/卸载脚本，提供安装和卸载的功能。

- `软件包名.run --check`：仅执行环境和包能力检查。
- `软件包名.run --install --check`：先执行环境检查，再安装。
- `软件包名.run --install`：直接安装。
- `软件包名.run --install-path=/absolute/path`：安装到指定绝对路径下的 `shmem` 目录。

`--check` 输出的 `WARN` 用于提示不满足或需要人工确认的能力。当前检测以输出内容和最终汇总为判断依据，命令退出成功不代表所有可选通信能力均通过。

安装目录

```shell
${INSTALL_PATH}
    |--shmem
        |--latest
        |--${version}
            |--shmem
                |--include  (头文件)
                |--lib      (so库)
            |--scripts      (卸载脚本)
```

注：`INSTALL_PATH`表示用户设置的安装目录。

### uninstall.sh

卸载脚本，可以卸载对应路径安装的shmem库或通过run包的--uninstall卸载默认路径下的shmem。

### release.sh

出包脚本，编译后使用。对编译产物打包后会删除install目录下其他文件。推荐使用build.sh完成打包。

### 编译文件`build.sh`

文件名：`scripts/build.sh`
SHMEM编译文件，一般无需更改。

### 环境变量设置文件`set_env.sh`

**文件名**：`scripts/set_env.sh`
SHMEM安装完成后，提供进程级环境变量设置脚本`set_env.sh`，以自动完成环境变量设置，用户进程结束后自动失效。
