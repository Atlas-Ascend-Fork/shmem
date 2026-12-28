# SHMEM Python API Reference

## shmem.core API

异常诊断可通过 ``shmem.core.enable_exception_report(level)`` 和
``shmem.core.report_exception()`` 使用。调用 enable 前，每个进程须先通过
``torch.npu.set_device(device_id)`` 选择该进程使用的 NPU。例如：

```python
import torch
import torch_npu
from shmem import core

torch.npu.set_device(0)
core.enable_exception_report(core.ExceptionReportLevel.INFO)
# 初始化 SHMEM 并执行操作后，在销毁前调用：
core.report_exception()
```

多进程程序应根据各进程使用的 NPU 设置 ``device_id``，例如使用
``torchrun`` 提供的 ``LOCAL_RANK``。可传入 ``ExceptionReportLevel.INFO``
或 ``ExceptionReportLevel.DEBUG`` 选择诊断级别。
上述初始化前开启的示例适用于默认实例；使用非零实例时，请先初始化并激活该实例，
再开启异常记录，并在该实例仍为当前活动实例时上报。各实例的诊断配置独立保存，
Runtime 回调则是进程级的。初始化前开启时，Runtime 回调符号不可用会延迟注册。
上报针对当前活动的 SHMEM 实例。在对应设备、默认流和实例仍有效的安全点调用 report；不得与 finalize 或实例、设备切换并发。
成功返回也可能表示没有待上报记录或 Runtime 不支持异常上报，不能仅凭返回成功断定已输出诊断。
DEBUG 可能同步默认流并读取设备数据。级别类型错误抛出 ``AclshmemInvalid``，原生调用返回非零状态码时抛出包含状态码的 ``AclshmemError``。
开启后会接管进程级 Runtime 异常回调；最后一个实例销毁时，如当前状态表明回调已注册，SHMEM 会将其清除，原回调不会恢复。
当前 Python 接口不接收用户回调。

底层也可通过 ``shmem.aclshmemx_enable_exception_report(level)`` 和
``shmem.aclshmemx_report_exception()`` 调用，成功返回 0，失败返回原生状态码。

### 对外接口

1. **get_version** — 获取当前库版本。返回 ACLSHMEM 库的版本信息。

    ```python
    def get_version() -> str
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|版本信息组成的字符串，格式为 ``"libaclshmem_version=X.Y"``|

2. **get_unique_id** — 生成用于 UID 初始化的唯一 ID。应由单个进程（如 rank 0）调用，并通过广播分发给其他进程。

    ```python
    def get_unique_id(empty: bool=False) -> bytes
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |empty|[in]|预留参数，无实际意义|
    |返回值|[out]|原生唯一 ID 的序列化 ``bytes``，可直接通过对象广播分发；生成失败时引发 ``AclshmemError``|

3. **init** — 使用唯一 ID 初始化 ACLSHMEM 运行时。这是一个集合（collective）操作，所有 PE 必须调用。

    ```python
    def init(device: int=None, uid: Optional[Union[UniqueID, bytes]]=None, rank: int=None, nranks: int=None, mpi_comm=None, initializer_method: str="", mem_size: int=None, instance_id: int=0) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |device|[in]|预留参数，无实际意义|
    |uid|[in]|用于初始化的唯一标识符，必填|
    |rank|[in]|当前进程在 ACLSHMEM 作业中的排名（0-based），必填|
    |nranks|[in]|参与 ACLSHMEM 作业的总进程数，必填|
    |mpi_comm|[in]|预留参数，无实际意义|
    |initializer_method|[in]|调用时必须显式传入 ``initializer_method="uid"``。省略该参数会使用无效的空字符串并抛出 ``AclshmemInvalid``|
    |mem_size|[in]|每个 PE 分配的对称内存大小（字节），必填|
    |instance_id|[in]|实例 ID，必须为 0 到 254 范围内的非 bool 整数，默认 0|
    |返回值|-|无返回值。参数缺失引发 ``AclshmemInvalid``，初始化失败引发 ``AclshmemError``|

4. **init_attr** — 按指定的初始化方式和属性初始化 SHMEM 实例。调用前各 PE 须选择设备，并参与同一次集合初始化。

    ```python
    def init_attr(attributes: InitAttr, bootstrap_flags: InitMode=InitMode.DEFAULT, buffers=None) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |attributes|[in]|初始化属性，详见本页 ``InitAttr`` 类|
    |bootstrap_flags|[in]|初始化方式，支持 ``DEFAULT``、``UNIQUEID`` 和 ``MPI``，默认 ``DEFAULT``|
    |buffers|[in]|默认 ``None``，使用普通对称堆。提供 ``BufferDesc`` 序列时，使用用户缓冲区构建对称堆，要求见 ``aclshmemx_init_attr_with_buffers``|
    |返回值|-|无返回值。属性对象或初始化模式类型错误时引发 ``AclshmemInvalid``，``buffers`` 类型或元素类型错误时引发 ``TypeError``。空缓冲区序列或其他底层初始化失败时引发 ``AclshmemError``，异常消息包含底层状态码|

    各 PE 按初始化方式填写属性：

    - ``DEFAULT``：填写本地 PE 编号、PE 总数和堆容量。单实例场景中，各 PE 使用同一可达的 ``ip_port``（如 ``tcp://host:18761``），或提供有效的 UID 参数。
    - ``UNIQUEID``：由一个 PE 生成 UID 并广播；各 PE 使用同一份 UID 和自己的 PE 编号调用 ``aclshmemx_set_attr_uniqueid_args()``。
    - ``MPI``：用所选通信器的 rank 和 size 填写 ``my_pe`` 和 ``n_pes``，并填写堆容量。自定义通信器见下方 ``aclshmemx_init_attr`` 的 MPI 示例。

    ``InitAttr``、``InitMode``、``BufferDesc`` 和 ``BufferOptionalAttr`` 均可从 ``shmem.core`` 导入。

5. **finalize** — 销毁 ACLSHMEM 运行时，释放所有资源。每个进程在完成所有 ACLSHMEM 操作后应调用一次。

    ```python
    def finalize(instance_id: int=None) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |instance_id|[in]|不传时销毁当前活动实例；传入时按 ID 销毁指定实例，ID 必须为 0 到 254 范围内的非 bool 整数|
    |返回值|-|无返回值。ID 非法时引发 ``AclshmemInvalid``，销毁失败时引发 ``AclshmemError``|

6. **buffer** — 分配一个由 ACLSHMEM 支持的 NPU 缓冲区。这是一个集合（collective）操作，所有 PE 必须同步调用。

    ```python
    def buffer(size, release=False, except_on_del=True, mem_type: MemType=MemType.DEVICE_SIDE) -> Buffer
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |size|[in]|要分配的缓冲区大小（字节）|
    |release|[in]|预留参数，无实际意义|
    |except_on_del|[in]|预留参数，无实际意义|
    |mem_type|[in]|对称堆类型：``MemType.DEVICE_SIDE`` 或 ``MemType.HOST_SIDE``，默认 Device 侧|
    |返回值|[out]|通过地址和字节长度表示的原始内存缓冲区。若分配失败则引发 ``AclshmemError``|

7. **free** — 释放由 ``buffer()`` 分配的缓冲区。这是一个集合（collective）操作。

    ```python
    def free(buf: Buffer) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |buf|[in]|需要释放的缓冲区|
    |返回值|-|无返回值|

8. **get_peer_buffer** — 将本地对称地址换算为指定 PE 上对应的对称地址。返回地址支持的访问方式取决于传输引擎和拓扑。

    ```python
    def get_peer_buffer(buf: Buffer, pe: int) -> Buffer
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |buf|[in]|本地 PE 上的对称地址|
    |pe|[in]|PE 编号|
    |返回值|[out]|指定 PE 上对应的对称地址缓冲区。buf 类型不正确、已释放或所属实例不匹配，以及 pe 非整数、为 bool 或为负值时引发 ``AclshmemInvalid``；无法获取当前实例上下文或原生 peer 地址查询失败时引发 ``AclshmemError``。|

9. **put_signal** — 从本地 PE 复制连续数据到指定 PE 的对称内存地址，并在复制完成后更新远程信号变量。该接口在返回前完成本次操作；所有地址必须在调用期间保持有效。

    ```python
    def put_signal(dst: Buffer, src: Buffer, signal_var: Buffer, signal_val: int, signal_operation: SignalOp, remote_pe: int, stream=None) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|远程 PE 上目标数据的对称地址|
    |src|[in]|本地内存中的源数据地址|
    |signal_var|[in]|远程 PE 上待更新信号字的对称地址；Buffer 至少 4 字节且地址按 4 字节对齐|
    |signal_val|[in]|用于更新信号变量的值|
    |signal_operation|[in]|必须为 ``SignalOp`` 类型，支持：``SignalOp.SIGNAL_SET`` / ``SignalOp.SIGNAL_ADD``|
    |remote_pe|[in]|必填的远程 PE 编号，必须为非 bool 整数且满足 ``0 <= remote_pe < pe_count()``|
    |stream|[in]|预留参数，忽略；该接口不提供显式流顺序|
    |返回值|-|无返回值。目标容量不足、信号字非法或 PE 编号非法时引发 ``AclshmemInvalid``|

10. **put** — 将本地 PE 的连续数据复制到指定 PE 的对称内存地址，并按指定流排序。Host 调用只将操作排入流；调用者须同步该流后才能观测完成。

    ```python
    def put(dst: Buffer, src: Buffer, remote_pe: int, stream: int=None) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|远程 PE 上目标数据的对称地址|
    |src|[in]|本地内存中的源数据地址|
    |remote_pe|[in]|必填的远程 PE 编号，必须为非 bool 整数且满足 ``0 <= remote_pe < pe_count()``|
    |stream|[in]|非 bool 的非负整数 ACL 流地址；传入 ``0`` 或 ``None`` 使用默认流|
    |返回值|-|无返回值。目标容量、PE 编号或 stream 非法时引发 ``AclshmemInvalid``|

11. **get** — 将指定 PE 对称内存中的连续数据复制到本地缓冲区，并按指定流排序。Host 调用只将操作排入流；调用者须同步该流后才能读取结果。

    ```python
    def get(dst: Buffer, src: Buffer, remote_pe: int, stream: int=None) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|本地内存中的目标数据地址|
    |src|[in]|远程 PE 上源数据的对称地址|
    |remote_pe|[in]|必填的远程 PE 编号，必须为非 bool 整数且满足 ``0 <= remote_pe < pe_count()``|
    |stream|[in]|非 bool 的非负整数 ACL 流地址；传入 ``0`` 或 ``None`` 使用默认流|
    |返回值|-|无返回值。目标容量、PE 编号或 stream 非法时引发 ``AclshmemInvalid``|

12. **signal_op** — 在指定 PE 上更新远程信号变量，并按指定流排序。Host 调用只将操作排入流；调用者须同步该流后才能观测完成。

    ```python
    def signal_op(signal_var: Buffer, signal_val: int, signal_operation: SignalOp, remote_pe: int, stream: int=None) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |signal_var|[in]|目标 PE 可访问的信号变量的本地地址；Buffer 至少 4 字节且地址按 4 字节对齐|
    |signal_val|[in]|用于原子操作的值|
    |signal_operation|[in]|必须为 ``SignalOp`` 类型，支持：``SignalOp.SIGNAL_SET`` / ``SignalOp.SIGNAL_ADD``|
    |remote_pe|[in]|必填的目标 PE 编号，必须为非 bool 整数且满足 ``0 <= remote_pe < pe_count()``|
    |stream|[in]|必须为非 bool 的非负整数 ACL 流地址；``0`` 表示默认流，不接受 ``None``|
    |返回值|-|无返回值。信号字、枚举、PE 编号或 stream 非法时引发 ``AclshmemInvalid``|

13. **signal_wait** — 等待对称信号变量满足指定比较条件。等待操作在给定流上执行，Host 调用立即返回；同步该流后，条件 ``signal_var`` ``cmp`` ``signal_val`` 保证为真。

    ```python
    def signal_wait(signal_var: Buffer, signal_val: int, signal_operation: ComparisonType, stream: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |signal_var|[in]|源信号变量的本地地址；Buffer 至少 4 字节且地址按 4 字节对齐|
    |signal_val|[in]|与 signal_var 所指向值进行比较的值|
    |signal_operation|[in]|必须为 ``ComparisonType`` 类型，支持：``ComparisonType.CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |stream|[in]|必须为非 bool 的非负整数 ACL 流地址；``0`` 表示默认流，不接受 ``None``|
    |返回值|-|无返回值。信号字、枚举或 stream 非法时引发 ``AclshmemInvalid``|

14. **quiet** — 将完成点排入指定流，使该完成点之前由当前调用上下文发出的对称数据操作先于完成点结束。Host 调用立即返回；调用者须同步该流后才能观测完成。

    ```python
    def quiet(stream: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |stream|[in]|必须为非 bool 的非负整数 ACL 流地址；``0`` 表示默认流，不接受 ``None``|
    |返回值|-|无返回值。stream 非法时引发 ``AclshmemInvalid``|

15. **my_pe** — 获取本地 PE 编号。

    ```python
    def my_pe() -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|本地 PE 编号|

16. **team_my_pe** — 获取当前进程在指定 team 中的 PE 编号。

    ```python
    def team_my_pe(team) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|目标 team 的 ID|
    |返回值|[out]|指定 team 中的 PE 编号，若 team 无效则返回 -1|

17. **n_pes** — 获取程序中运行的 PE 总数（world team 维度）。

    ```python
    def n_pes() -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|PE 总数|

18. **team_n_pes** — 获取指定 team 中的 PE 总数。

    ```python
    def team_n_pes(team) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|目标 team 的 ID|
    |返回值|[out]|指定 team 中的 PE 数目，若 team 无效则返回 -1|

19. **init_status** — 查询共享内存模块的当前初始化状态。

    ```python
    def init_status() -> InitStatus
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|返回初始化状态枚举值：``NOT_INITIALIZED`` / ``SHM_CREATED`` / ``INITIALIZED`` / ``INVALID``|

20. **calloc** — 按元素数量从指定对称堆分配并清零内存。这是一个集合（collective）操作。

    ```python
    def calloc(count: int, size: int, mem_type: MemType=MemType.DEVICE_SIDE) -> Buffer
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |count|[in]|元素个数，必须为正整数|
    |size|[in]|单个元素的字节数，必须为正整数；``count * size`` 不得溢出 ``size_t``|
    |mem_type|[in]|对称堆类型：``MemType.DEVICE_SIDE`` 或 ``MemType.HOST_SIDE``|
    |返回值|[out]|已清零的拥有型 ``Buffer``，长度为 ``count * size``；分配失败时引发 ``AclshmemError``|

21. **align** — 从指定对称堆按 2 的幂对齐分配内存。这是一个集合（collective）操作。

    ```python
    def align(alignment: int, size: int, mem_type: MemType=MemType.DEVICE_SIDE) -> Buffer
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |alignment|[in]|对齐字节数，必须为正的 2 的幂。[PCIe HOST_SIDE](#python-接口约束与限制) 最大支持 4096 字节。|
    |size|[in]|分配字节数，必须为正整数且不超过 ``size_t`` 范围|
    |mem_type|[in]|对称堆类型：``MemType.DEVICE_SIDE`` 或 ``MemType.HOST_SIDE``|
    |返回值|[out]|满足指定对齐的拥有型 ``Buffer``；分配失败时引发 ``AclshmemError``|

22. **barrier** — 阻塞当前 Host 线程，直到指定 team 中所有 PE 到达 barrier。这是一个集合（collective）操作。

    ```python
    def barrier(team: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|0 到 2047 范围内且当前仍存活的 team ID|
    |返回值|-|无返回值；team 未创建、已销毁或超出范围时引发 ``AclshmemInvalid``|

23. **barrier_all** — 阻塞当前 Host 线程，直到 world team 中所有 PE 到达 barrier。这是一个集合（collective）操作。

    ```python
    def barrier_all() -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|-|无返回值；所有 PE 必须按相同顺序调用|

24. **sync** — 同步指定 team 中所有 PE，保证此前 Host store 的完成与可见性。这是一个集合（collective）操作。

    ```python
    def sync(team: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|0 到 2047 范围内且当前仍存活的 team ID|
    |返回值|-|无返回值；team 未创建、已销毁或超出范围时引发 ``AclshmemInvalid``|

25. **sync_all** — 同步 world team 中所有 PE，保证此前 Host store 的完成与可见性。这是一个集合（collective）操作。

    ```python
    def sync_all() -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|-|无返回值；所有 PE 必须按相同顺序调用|

26. **barrier_on_stream** — 将指定 team 的 barrier 操作排入 ACL Stream。该接口不隐式同步流。

    ```python
    def barrier_on_stream(team: int, stream: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|0 到 2047 范围内且当前仍存活的 team ID|
    |stream|[in]|非 bool 的非负整数 ``aclrtStream`` 地址；``0`` 表示默认流|
    |返回值|-|无返回值；team 或 stream 非法时引发 ``AclshmemInvalid``|

27. **barrier_all_on_stream** — 将 world team 的 barrier 操作排入 ACL Stream。该接口不隐式同步流。

    ```python
    def barrier_all_on_stream(stream: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |stream|[in]|非 bool 的非负整数 ``aclrtStream`` 地址；``0`` 表示默认流|
    |返回值|-|无返回值；stream 非法时引发 ``AclshmemInvalid``|

28. **current_instance** — 获取当前活动的 SHMEM 实例 ID。

    ```python
    def current_instance() -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|当前活动实例 ID；未获取到实例上下文时引发 ``AclshmemError``|

29. **set_instance** — 将当前活动上下文切换到指定 SHMEM 实例。

    ```python
    def set_instance(instance_id: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |instance_id|[in]|目标实例 ID，必须为 0 到 254 范围内的非 bool 整数且实例已初始化|
    |返回值|-|无返回值；ID 非法时引发 ``AclshmemInvalid``，切换失败时引发 ``AclshmemError``|

30. **multi_instance** — 在上下文管理器代码块内切换实例，并在退出代码块时恢复原实例。

    ```python
    @contextmanager
    def multi_instance(instance_id: int)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |instance_id|[in]|代码块内使用的实例 ID，必须为 0 到 254 范围内的非 bool 整数且实例已初始化|
    |返回值|[out]|上下文管理器；进入代码块时切换到目标实例，退出时恢复先前实例|

31. **set_mte_config** — 为当前活动实例配置 MTE 工作区和同步标识。应在实例初始化并切换为当前实例后、相关操作发出前调用。

    ```python
    def set_mte_config(offset: int, ub_size: int, sync_id: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |offset|[in]|工作区偏移/地址，单位为字节；必须为 ``[0, 2**64 - 1]`` 范围内的非 bool 整数|
    |ub_size|[in]|工作区大小，单位为字节；必须为 ``[0, 2**32 - 1]`` 范围内的非 bool 整数|
    |sync_id|[in]|同步标识；必须为 ``[0, 2**32 - 1]`` 范围内的非 bool 整数|
    |返回值|-|无返回值；参数非法时引发 ``AclshmemInvalid``，当前实例无法应用配置时引发 ``AclshmemError``|

32. **set_sdma_config** — 为当前活动实例配置 SDMA 工作区和同步标识。应在实例初始化并切换为当前实例后、相关操作发出前调用；可用性取决于当前平台和运行时。

    ```python
    def set_sdma_config(offset: int, ub_size: int, sync_id: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |offset|[in]|工作区偏移/地址，单位为字节；必须为 ``[0, 2**64 - 1]`` 范围内的非 bool 整数|
    |ub_size|[in]|工作区大小，单位为字节；必须为 ``[0, 2**32 - 1]`` 范围内的非 bool 整数|
    |sync_id|[in]|同步标识；必须为 ``[0, 2**32 - 1]`` 范围内的非 bool 整数|
    |返回值|-|无返回值；参数非法时引发 ``AclshmemInvalid``，当前实例无法应用配置时引发 ``AclshmemError``|

33. **set_rdma_config** — 为当前活动实例配置 RDMA 工作区和同步标识。应在实例初始化并切换为当前实例后、相关操作发出前调用；可用性取决于当前平台和运行时。

    ```python
    def set_rdma_config(offset: int, ub_size: int, sync_id: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |offset|[in]|工作区偏移/地址，单位为字节；必须为 ``[0, 2**64 - 1]`` 范围内的非 bool 整数|
    |ub_size|[in]|工作区大小，单位为字节；必须为 ``[128, 2**32 - 1]`` 范围内的非 bool 整数|
    |sync_id|[in]|同步标识；必须为 ``[0, 2**32 - 1]`` 范围内的非 bool 整数|
    |返回值|-|无返回值；参数非法时引发 ``AclshmemInvalid``，当前实例无法应用配置时引发 ``AclshmemError``|

34. **set_udma_config** — 为当前活动实例配置 UDMA 工作区和同步标识。应在实例初始化并切换为当前实例后、相关操作发出前调用；可用性取决于当前平台和运行时。

    ```python
    def set_udma_config(offset: int, ub_size: int, sync_id: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |offset|[in]|工作区偏移/地址，单位为字节；必须为 ``[0, 2**64 - 1]`` 范围内的非 bool 整数|
    |ub_size|[in]|工作区大小，单位为字节；必须为 ``[128, 2**32 - 1]`` 范围内的非 bool 整数|
    |sync_id|[in]|同步标识；必须为 ``[0, 2**32 - 1]`` 范围内的非 bool 整数|
    |返回值|-|无返回值；参数非法时引发 ``AclshmemInvalid``，当前实例无法应用配置时引发 ``AclshmemError``|

35. **handle_wait** — 将 Handle 绑定 team 的操作完成等待和成员会合排入指定流。team 中所有 PE 必须在发出需要覆盖的异步操作后，以匹配顺序参与调用；仅 ``ACLSHMEM_TEAM_WORLD`` 对应的 Handle 要求所有 PE 参与。Host 调用只负责入流，调用者须同步该流后才能观测完成。

    ```python
    def handle_wait(handle: Handle, stream: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |handle|[in]|绑定当前仍存活 team 的 ``Handle``；调用成员范围由该 team 决定|
    |stream|[in]|非 bool 的非负整数 ``aclrtStream`` 地址；``0`` 表示默认流|
    |返回值|-|无返回值；Handle、team 或 stream 非法时引发 ``AclshmemInvalid``。参与成员或调用顺序不匹配可能导致永久等待|

36. **get_prof** — 获取当前实例、当前 PE 的 profiling 数据深拷贝。

    ```python
    def get_prof(verbose: bool=False) -> Optional[ProfData]
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |verbose|[in]|是否同时打印 profiling 数据，默认 ``False``|
    |返回值|[out]|``SHMEM_CYCLE_PROF_PE`` 指定的 PE 返回 ``ProfData``，其他 PE 返回 ``None``；数据按实例隔离|

37. **show_prof** — 打印当前实例的 profiling 数据。

    ```python
    def show_prof() -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|-|无返回值；兼容接口，新代码优先使用 ``get_prof``|

### 类

1. **UniqueId** 类 — 用于 UID 初始化的唯一标识符句柄。

    ```python
    class UniqueId:
        def __init__(self):
    ```

    |属性|方向|含义|
    |-|-|-|
    |version|[out]|版本信息|
    |my_pe|[out]|当前进程的 PE 编号|
    |n_pes|[out]|所有进程的 PE 总数|
    |internal|[out]|UID 的内部信息（字节）|

2. **InitStatus** 枚举类 — 共享内存模块的初始化状态。

    ```python
    class InitStatus(Enum):
        NOT_INITIALIZED
        SHM_CREATED
        INITIALIZED
        INVALID
    ```

    |枚举值|含义|
    |-|-|
    |NOT_INITIALIZED|未初始化|
    |SHM_CREATED|共享内存已创建|
    |INITIALIZED|初始化完成|
    |INVALID|无效状态|

3. **SignalOp** 枚举类 — 信号变量原子操作类型。

    ```python
    class SignalOp(Enum):
        SIGNAL_SET
        SIGNAL_ADD
    ```

    |枚举值|含义|
    |-|-|
    |SIGNAL_SET|原子设置：将给定值写入远程信号|
    |SIGNAL_ADD|原子加：将给定值加到远程信号现有值上|

4. **ComparisonType** 枚举类 — 信号等待比较操作类型。

    ```python
    class ComparisonType(Enum):
        CMP_EQ
        CMP_NE
        CMP_GT
        CMP_GE
        CMP_LT
        CMP_LE
    ```

    |枚举值|含义|
    |-|-|
    |CMP_EQ|等于（==）|
    |CMP_NE|不等于（!=）|
    |CMP_GT|大于（>）|
    |CMP_GE|大于等于（>=）|
    |CMP_LT|小于（<）|
    |CMP_LE|小于等于（<=）|

5. **MemType** 枚举类 — 对称堆类型。

    ```python
    class MemType(Enum):
        HOST_SIDE
        DEVICE_SIDE
    ```

    |枚举值|含义|
    |-|-|
    |HOST_SIDE|Host 侧对称堆；是否可用取决于 CANN 运行时能力|
    |DEVICE_SIDE|Device 侧对称堆，默认值|

6. **Buffer** 类 — 使用地址、长度和对称堆类型描述一段可供 SHMEM 接口使用的内存。

    ```python
    class Buffer:
        def __init__(
            self,
            addr: int,
            length: int,
            mem_type: MemType=MemType.DEVICE_SIDE,
        ) -> None:
    ```

    **属性**

    |属性|方向|含义|
    |-|-|-|
    |addr|[in/out]|内存起始地址|
    |length|[in/out]|内存长度，单位为字节|
    |mem_type|[in/out]|对称堆类型：``MemType.DEVICE_SIDE`` 或 ``MemType.HOST_SIDE``|
    |owned|[out]|只读；表示该对象是否拥有内存释放权|
    |instance_id|[out]|只读；工厂分配的 Buffer 所属实例 ID，外部地址描述对象为 ``None``|
    |release_called|[out]|只读；表示是否已经对该内存发起过释放|

    **功能与约束**

    - 直接构造 ``Buffer(addr, length)`` 用于描述外部地址，不拥有内存，不能传给 ``free``。通过 ``buffer``、``calloc`` 或 ``align`` 创建的 Buffer 拥有内存释放权。
    - ``addr`` 和 ``length`` 必须为非 bool 整数，并分别满足 ``0 < addr <= INTPTR_MAX`` 和 ``0 < length <= SIZE_T_MAX``。
    - 工厂分配的 Buffer 及其 peer 视图只能在所属实例为当前实例时用于 ``free``、peer 地址换算和 RMA/Signal 操作；实例不匹配时引发 ``AclshmemInvalid``。
    - 内存发起释放后，原 Buffer 及其 peer 视图均不可再用于释放、peer 地址换算或 RMA/Signal 操作；重复释放会被拒绝。
    - Buffer 析构时不会自动释放对称内存。释放是集合操作，必须由所有 PE 以相同顺序显式调用 ``free``。

7. **InstanceContext** 类 — 当前活动实例上下文的只读值快照。

    ```python
    class InstanceContext:
        @property
        def id(self) -> int:
    ```

    |属性|方向|含义|
    |-|-|-|
    |id|[out]|只读；实例 ID|

8. **Handle** 类 — team 作用域的异步操作句柄。

    ```python
    class Handle:
        def __init__(self, team_id: int=ACLSHMEM_TEAM_WORLD) -> None:

        @property
        def team_id(self) -> int:
    ```

    |属性/参数|方向|含义|
    |-|-|-|
    |team_id|[in/out]|team ID，默认 ``ACLSHMEM_TEAM_WORLD``；构造和赋值时必须引用 0 到 2047 范围内且当前仍存活的 team|

    ``team_id`` 为 bool、超出范围、未创建或已销毁时引发 ``ValueError``。

9. **ProfData** 类 — 当前 PE 的 profiling 数据深拷贝快照，不依赖 NumPy。

    ```python
    class ProfData:
        @property
        def pe_id(self) -> int:

        @property
        def ccount(self) -> list[list[int]]:

        @property
        def cycles(self) -> list[list[int]]:
    ```

    |属性|方向|含义|
    |-|-|-|
    |pe_id|[out]|只读；profiling 数据所属 PE 编号|
    |ccount|[out]|只读；尺寸为 ``64 x 1024`` 的计数二维整数列表|
    |cycles|[out]|只读；尺寸为 ``64 x 1024`` 的周期二维整数列表|

## shmem._pyshmem API

### 对外接口

以下接口提供与同名 Host 操作一致的 Python 调用。地址和 stream 参数使用非 bool 整数表示；``0`` 表示默认流，非零 stream 必须在调用期间保持有效。包含集合语义的接口会在各自条目中明确参与范围、匹配顺序和完成条件。

1. **aclshmem_init** — 初始化共享内存模块。这是一个集合（collective）操作。

    ```python
    def aclshmem_init(attributes: InitAttr) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |attributes|[in]|初始化属性（`InitAttr` 类型），包含 `my_rank`（本地 PE 索引，满足 `0 <= my_rank < n_ranks`）、`n_ranks`（PE 总数）、`local_mem_size`（每个 PE 分配的内存大小，字节）等字段|
    |返回值|[out]|成功返回 0，失败返回非零错误码。同步超时阈值与存活实例的配置冲突时返回 `ACLSHMEM_NOT_SUPPORTED`（-100）。|

    使用 `if ret != 0` 检查初始化失败。

2. **aclshmem_finalize** — 销毁共享内存模块，释放所有资源。

    ```python
    def aclshmem_finalize() -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |无参数|[in]|-|
    |返回值|[out]|状态码：成功返回 0，失败返回错误码；如需销毁指定实例，请使用 ``aclshmemx_finalize(instance_id)``|

3. **aclshmemx_init_status** — 查询共享内存模块的当前初始化状态。

    ```python
    def aclshmemx_init_status() -> InitStatus
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|返回初始化状态枚举值。返回 ``INITIALIZED`` 表示初始化已完成|

4. **set_conf_store_tls_key**（别名 ``aclshmemx_set_config_store_tls_key``）— 设置 TLS 私钥与密码，并注册解密回调函数。

    ```python
    def set_conf_store_tls_key(tls_pk, tls_pk_pw, py_decrypt_func: Optional[Callable[[str], str]]=None) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |tls_pk|[in]|TLS 私钥内容|
    |tls_pk_pw|[in]|TLS 私钥密码内容|
    |py_decrypt_func|[in]|解密回调函数，接受 ``(str cipher_text)`` 返回 ``(str plain_text)``；默认 ``None``，不注册解密回调|
    |返回值|[out]|成功返回 0，失败返回非零错误码|

5. **set_conf_store_tls**（别名 ``aclshmemx_set_conf_store_tls``）— 设置是否开启 TLS 加密，并可指定 TLS 配置信息。

    ```python
    def set_conf_store_tls(enable, tls_info) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |enable|[in]|是否开启 TLS 加密，``True`` 开启，``False`` 关闭|
    |tls_info|[in]|TLS 配置信息字符串，可为空字符串|
    |返回值|[out]|成功返回 0，失败返回非零错误码|

6. **aclshmem_malloc** — 分配对称内存。这是一个集合（collective）操作，内嵌隐式 barrier。

    ```python
    def aclshmem_malloc(size) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |size|[in]|分配内存大小（字节）|
    |返回值|[out]|成功返回指向已分配内存的指针（int），若 size 为 0 或分配失败返回 0 并引发异常|

7. **aclshmem_calloc** — 分配零初始化的对称内存。集合操作，内嵌隐式 barrier。

    ```python
    def aclshmem_calloc(nmemb, size) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |nmemb|[in]|元素数量|
    |size|[in]|每个元素的大小（字节）|
    |返回值|[out]|成功返回指向已分配内存的指针（int），若 nmemb 或 size 为 0 返回 0 并引发异常|

8. **aclshmem_align** — 分配指定对齐方式的对称内存。集合操作，内嵌隐式 barrier。

    ```python
    def aclshmem_align(alignment, size) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |alignment|[in]|内存对齐要求（必须是 2 的幂）|
    |size|[in]|要分配的字节数|
    |返回值|[out]|成功返回指向已分配内存的指针（int），若分配失败则引发异常|

9. **aclshmem_free** — 释放由对称内存分配函数分配的内存空间。集合操作，内嵌隐式 barrier。

    ```python
    def aclshmem_free(ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |ptr|[in]|要释放的内存指针|
    |返回值|-|无返回值|

10. **aclshmem_ptr** — 将本地对称地址换算为指定 PE 上对应的对称地址。返回地址支持的访问方式取决于传输引擎和拓扑。

    ```python
    def aclshmem_ptr(ptr, peer) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |ptr|[in]|本地 PE 上的对称地址|
    |peer|[in]|PE 编号|
    |返回值|[out]|成功返回指定 PE 上对应的对称地址（int），若输入地址或 PE 非法则返回 0|

11. **aclshmemx_get_heap_base** — 获取本地对称内存堆的起始地址。

    ```python
    def aclshmemx_get_heap_base(mem_type: MemType=None) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |mem_type|[in]|对称内存分配位置：``MemType.HOST_SIDE``（主机侧）/ ``MemType.DEVICE_SIDE``（设备侧，默认）|
    |返回值|[out]|成功返回对称内存堆的起始地址指针（int），未初始化时返回 0|

12. **my_pe** — 获取 PE 编号（world team 维度）。

    ```python
    def my_pe() -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|本地 PE 编号|

13. **team_my_pe** — 获取指定 team 中的 PE 编号。

    ```python
    def team_my_pe(team_id) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team_id|[in]|team 的句柄|
    |返回值|[out]|指定 team 中 PE 的编号，出错返回 -1|

14. **pe_count** — 获取 PE 总数（world team 维度）。

    ```python
    def pe_count() -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|PE 总数|

15. **team_n_pes** — 获取指定 team 中的 PE 数量。

    ```python
    def team_n_pes(team_id) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team_id|[in]|team 的句柄|
    |返回值|[out]|指定 team 中 PE 的数量，出错返回 -1|

16. **team_split_strided** — 从现有父 team 中按步长拆分子 team。这是一个集合（collective）操作。

    ```python
    def team_split_strided(parent, start, stride, size) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |parent|[in]|父 team ID|
    |start|[in]|子 team 的起始 PE 编号|
    |stride|[in]|PE 编号之间的步长|
    |size|[in]|子 team 包含的 PE 数量|
    |返回值|[out]|成功且当前 PE 属于子 team 时返回新 team ID；当前 PE 不属于子 team 时返回 `ACLSHMEM_TEAM_INVALID`；底层返回错误码时引发 `RuntimeError`|

17. **team_split_2d** — 基于二维笛卡尔空间从父 team 中拆分 team。集合操作。

    ```python
    def team_split_2d(parent, x_range) -> tuple
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |parent|[in]|父 team 句柄|
    |x_range|[in]|第一维度的元素数量|
    |返回值|[out]|成功返回 (x_team_id, y_team_id) 元组，失败引发异常|

18. **aclshmem_team_get_config** — 获取创建 team 时传入的 team 配置。

    ```python
    def aclshmem_team_get_config(team) -> TeamConfig
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|team ID|
    |返回值|[out]|成功返回 ``TeamConfig`` 对象，失败引发异常|

19. **aclshmem_putmem** — 将连续数据从本地 PE 复制到指定 PE 的对称地址。同步（blocking）接口。

    ```python
    def aclshmem_putmem(dst, src, elem_size, pe) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |elem_size|[in]|目标地址和源地址中元素的总字节数|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

20. **aclshmem_getmem** — 将对称内存中指定 PE 上的连续数据复制到本地 PE。同步（blocking）接口。

    ```python
    def aclshmem_getmem(dst, src, elem_size, pe) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|本地目标内存的指针|
    |src|[in]|远程 PE 对称地址的指针|
    |elem_size|[in]|目标地址和源地址中元素的总字节数|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

21. **aclshmem_{TYPE}_iput** — 将本地内存中按 sst 步距排列的数据复制到指定 PE 对称内存的 dst 步距位置。同步（blocking）接口。

    ```python
    def aclshmem_{TYPE}_iput(dest, source, dst, sst, nelems, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``double`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |dest|[in]|远程目标数据的对称内存指针|
    |source|[in]|本地源数据的指针|
    |dst|[in]|目标地址中连续元素之间的步长|
    |sst|[in]|源地址中连续元素之间的步长|
    |nelems|[in]|连续元素块的个数|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

22. **aclshmem_{TYPE}_iget** — 将远程 PE 对称内存中按 sst 步距排列的数据复制到本地 dst 步距位置。同步（blocking）接口。

    ```python
    def aclshmem_{TYPE}_iget(dest, source, dst, sst, nelems, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``double`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |dest|[in]|本地目标数据的指针|
    |source|[in]|远程源数据的对称内存指针|
    |dst|[in]|目标地址中连续元素之间的步长|
    |sst|[in]|源地址中连续元素之间的步长|
    |nelems|[in]|连续元素块的个数|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

23. **aclshmem_put{BITS}** — 将连续数据从本地 PE 复制到指定 PE 的对称内存地址。同步（blocking）接口。

    ```python
    def aclshmem_put{BITS}(dst, src, elem_size, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |BITS|-|数据位宽：``8`` / ``16`` / ``32`` / ``64`` / ``128``|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |elem_size|[in]|BITS 位元素的个数；实际传输字节数为 elem_size * (BITS / 8)|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

24. **aclshmem_get{BITS}** — 将对称内存中指定 PE 上的连续数据复制到本地 PE。同步（blocking）接口。

    ```python
    def aclshmem_get{BITS}(dst, src, elem_size, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |BITS|-|数据位宽：``8`` / ``16`` / ``32`` / ``64`` / ``128``|
    |dst|[in]|本地目标内存的指针|
    |src|[in]|远程 PE 对称地址的指针|
    |elem_size|[in]|BITS 位元素的个数；实际传输字节数为 elem_size * (BITS / 8)|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

25. **aclshmem_iput{BITS}** — 将本地内存中按 sst 步距排列的数据复制到指定 PE 的 dst 步距位置（位宽版本）。同步（blocking）接口。

    ```python
    def aclshmem_iput{BITS}(dest, source, dst, sst, nelems, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |BITS|-|数据位宽：``8`` / ``16`` / ``32`` / ``64`` / ``128``|
    |dest|[in]|远程目标数据的对称内存指针|
    |source|[in]|本地源数据的指针|
    |dst|[in]|目标地址中连续元素之间的步长|
    |sst|[in]|源地址中连续元素之间的步长|
    |nelems|[in]|连续元素块的个数|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

26. **aclshmem_iget{BITS}** — 将远程 PE 对称内存中按 sst 步距排列的数据复制到本地 dst 步距位置（位宽版本）。同步（blocking）接口。

    ```python
    def aclshmem_iget{BITS}(dest, source, dst, sst, nelems, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |BITS|-|数据位宽：``8`` / ``16`` / ``32`` / ``64`` / ``128``|
    |dest|[in]|本地目标数据的指针|
    |source|[in]|远程源数据的对称内存指针|
    |dst|[in]|目标地址中连续元素之间的步长|
    |sst|[in]|源地址中连续元素之间的步长|
    |nelems|[in]|连续元素块的个数|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

27. **aclshmem_info_get_version** — 返回库的主版本号和次版本号。

    ```python
    def aclshmem_info_get_version() -> tuple
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|返回 (major, minor) 元组|

28. **aclshmem_info_get_name** — 返回供应商定义的名称字符串。

    ```python
    def aclshmem_info_get_name() -> str
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|供应商定义的名称字符串|

29. **team_translate_pe** — 将一个 team 中的给定 PE 编号转换为另一个 team 中的对应 PE 编号。

    ```python
    def team_translate_pe(src_team, src_pe, dest_team) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |src_team|[in]|源 team ID|
    |src_pe|[in]|源 PE 编号|
    |dest_team|[in]|目标 team ID|
    |返回值|[out]|成功返回目标 team 中对应的 PE 编号，出错返回 -1|

30. **team_destroy** — 销毁一个 team。

    ```python
    def team_destroy(team) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|要销毁的 team ID|
    |返回值|-|无返回值|

31. **get_ffts_config** — 获取运行时 FFTS 配置。

    ```python
    def get_ffts_config() -> str
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|FFTS 配置字符串|

32. **set_log_level** — 设置所有模块的日志级别。

    ```python
    def set_log_level(level) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |level|[in]|日志级别|
    |返回值|[out]|成功返回 0，失败返回非零错误码|

33. **set_extern_logger** — 注册外部日志回调函数，用于接管所有模块的日志输出。

    ```python
    def set_extern_logger(func) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |func|[in]|日志回调函数，签名为 ``func(level: int, msg: str)``|
    |返回值|[out]|成功返回 0，失败返回非零错误码|

34. **aclshmem_putmem_nbi** — 将本地 PE 上的连续数据复制到指定 PE 的对称地址。异步（non-blocking）接口。

    ```python
    def aclshmem_putmem_nbi(dst, src, elem_size, pe) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |elem_size|[in]|目标地址和源地址中元素的总字节数|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

35. **aclshmem_getmem_nbi** — 将对称内存中指定 PE 上的连续数据复制到本地 PE。异步（non-blocking）接口。

    ```python
    def aclshmem_getmem_nbi(dst, src, elem_size, pe) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|本地目标内存的指针|
    |src|[in]|远程 PE 对称地址的指针|
    |elem_size|[in]|目标地址和源地址中元素的总字节数|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

36. **aclshmem_put{BITS}_nbi** — 将连续数据从本地 PE 复制到指定 PE 的对称内存地址（位宽版本）。异步（non-blocking）接口。

    ```python
    def aclshmem_put{BITS}_nbi(dst, src, elem_size, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |BITS|-|数据位宽：``8`` / ``16`` / ``32`` / ``64`` / ``128``|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |elem_size|[in]|BITS 位元素的个数；实际传输字节数为 elem_size * (BITS / 8)|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

37. **aclshmem_get{BITS}_nbi** — 将对称内存中指定 PE 上的连续数据复制到本地 PE（位宽版本）。异步（non-blocking）接口。

    ```python
    def aclshmem_get{BITS}_nbi(dst, src, elem_size, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |BITS|-|数据位宽：``8`` / ``16`` / ``32`` / ``64`` / ``128``|
    |dst|[in]|本地目标内存的指针|
    |src|[in]|远程 PE 对称地址的指针|
    |elem_size|[in]|BITS 位元素的个数；实际传输字节数为 elem_size * (BITS / 8)|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

38. **aclshmemx_putmem_signal_nbi** — 从本地 PE 复制连续数据到指定 PE 的对称地址，并在完成后更新远程信号变量。异步（non-blocking）接口。

    ```python
    def aclshmemx_putmem_signal_nbi(dst, src, elem_size, sig, signal, sig_op, pe) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |elem_size|[in]|目标地址和源地址中元素的总字节数|
    |sig|[in]|待更新信号字的对称地址|
    |signal|[in]|用于更新信号的值|
    |sig_op|[in]|信号更新操作。支持：``SIGNAL_SET`` / ``SIGNAL_ADD``|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

39. **aclshmemx_putmem_signal** — 从本地 PE 复制连续数据到指定 PE 的对称地址，并更新远程信号变量。同步（blocking）接口。

    ```python
    def aclshmemx_putmem_signal(dst, src, elem_size, sig, signal, sig_op, pe) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |elem_size|[in]|目标地址和源地址中元素的总字节数|
    |sig|[in]|待更新信号字的对称地址|
    |signal|[in]|用于更新信号的值|
    |sig_op|[in]|信号更新操作。支持：``SIGNAL_SET`` / ``SIGNAL_ADD``|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

40. **aclshmemx_put{BITS}_signal_nbi** — 从本地 PE 复制连续数据到指定 PE 对称地址并更新远程信号（位宽版本）。异步（non-blocking）接口。

    ```python
    def aclshmemx_put{BITS}_signal_nbi(dst, src, nelems, sig, signal, sig_op, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |BITS|-|数据位宽：``8`` / ``16`` / ``32`` / ``64`` / ``128``|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |nelems|[in]|BITS 位元素的个数；实际传输字节数为 nelems * (BITS / 8)|
    |sig|[in]|待更新信号字的对称地址|
    |signal|[in]|用于更新信号的值|
    |sig_op|[in]|信号更新操作。支持：``SIGNAL_SET`` / ``SIGNAL_ADD``|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

41. **aclshmemx_put{BITS}_signal** — 从本地 PE 复制连续数据到指定 PE 对称地址并更新远程信号（位宽版本）。同步（blocking）接口。

    ```python
    def aclshmemx_put{BITS}_signal(dst, src, nelems, sig, signal, sig_op, pe)
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |BITS|-|数据位宽：``8`` / ``16`` / ``32`` / ``64`` / ``128``|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |nelems|[in]|BITS 位元素的个数；实际传输字节数为 nelems * (BITS / 8)|
    |sig|[in]|待更新信号字的对称地址|
    |signal|[in]|用于更新信号的值|
    |sig_op|[in]|信号更新操作。支持：``SIGNAL_SET`` / ``SIGNAL_ADD``|
    |pe|[in]|远程 PE 编号|
    |返回值|-|无返回值|

42. **aclshmem_global_exit** — 所有 PE 通过广播调用 exit() 退出进程。

    ```python
    def aclshmem_global_exit(status) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |status|[in]|传递给 exit() 的状态值|
    |返回值|-|无返回值|

43. **my_pe** — 获取指定 team 中的 PE 编号。

    ```python
    def my_pe(team) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|team ID|
    |返回值|[out]|指定 team 中 PE 的编号，出错返回 -1|

44. **pe_count** — 获取指定 team 中的 PE 数量。

    ```python
    def pe_count(team) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|team ID|
    |返回值|[out]|指定 team 中 PE 的数目，出错返回 -1|

45. **aclshmem_signal_wait_until** — 等待信号变量满足比较条件（``*sig_addr cmp cmp_val``）时返回。阻塞（blocking）接口。

    ```python
    def aclshmem_signal_wait_until(sig_addr, cmp, cmp_val) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |sig_addr|[in]|源信号变量的本地地址|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_val|[in]|比较值|
    |返回值|[out]|满足条件时 ``sig_addr`` 的值|

46. **aclshmem_{TYPE}_wait_until** — 等待单个元素满足比较条件 ``ivar cmp cmp_val`` 后返回（类型化版本）。阻塞（blocking）接口。

    ```python
    def aclshmem_{TYPE}_wait_until(ivar, cmp, cmp_val) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivar|[in]|对称内存中信号变量的指针|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_val|[in]|比较值|
    |返回值|-|无返回值|

47. **aclshmem_{TYPE}_wait** — 等待信号变量不等于给定值时返回。阻塞（blocking）接口。

    ```python
    def aclshmem_{TYPE}_wait(ivar, cmp_val) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivar|[in]|对称内存中信号变量的指针|
    |cmp_val|[in]|比较值|
    |返回值|-|无返回值|

48. **aclshmem_{TYPE}_wait_until_all** — 等待数组中所有元素均满足比较条件 ``ivars[i] cmp cmp_val`` 后返回。阻塞（blocking）接口。

    ```python
    def aclshmem_{TYPE}_wait_until_all(ivars_ptr, nelems, status_ptr, cmp, cmp_val) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_val|[in]|比较值|
    |返回值|-|无返回值|

49. **aclshmem_{TYPE}_wait_until_any** — 等待数组中至少有一个元素满足比较条件 ``ivars[i] cmp cmp_val`` 后返回。阻塞（blocking）接口。

    ```python
    def aclshmem_{TYPE}_wait_until_any(ivars_ptr, nelems, status_ptr, cmp, cmp_val, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_val|[in]|比较值|
    |res_out_ptr|[out]|接收满足比较条件的元素索引值|
    |返回值|-|无返回值|

50. **aclshmem_{TYPE}_wait_until_some** — 等待数组中至少有一个元素满足比较条件，并返回所有满足条件的元素索引。阻塞（blocking）接口。

    ```python
    def aclshmem_{TYPE}_wait_until_some(ivars_ptr, nelems, indices_ptr, status_ptr, cmp, cmp_val, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |indices_ptr|[out]|接收满足条件元素的索引值数组|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_val|[in]|比较值|
    |res_out_ptr|[out]|接收满足比较条件的元素个数|
    |返回值|-|无返回值|

51. **aclshmem_{TYPE}_wait_until_all_vector** — 等待数组中所有元素均满足向量比较条件 ``ivars[i] cmp cmp_values[i]`` 后返回。阻塞（blocking）接口。

    ```python
    def aclshmem_{TYPE}_wait_until_all_vector(ivars_ptr, nelems, status_ptr, cmp, cmp_values_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_values_ptr|[in]|比较值数组|
    |返回值|-|无返回值|

52. **aclshmem_{TYPE}_wait_until_any_vector** — 等待数组中至少有一个元素满足向量比较条件 ``ivars[i] cmp cmp_values[i]`` 后返回。阻塞（blocking）接口。

    ```python
    def aclshmem_{TYPE}_wait_until_any_vector(ivars_ptr, nelems, status_ptr, cmp, cmp_values_ptr, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_values_ptr|[in]|比较值数组|
    |res_out_ptr|[out]|接收满足比较条件的元素索引值|
    |返回值|-|无返回值|

53. **aclshmem_{TYPE}_wait_until_some_vector** — 等待数组中至少有一个元素满足向量比较条件，并返回所有满足条件的元素索引。阻塞（blocking）接口。

    ```python
    def aclshmem_{TYPE}_wait_until_some_vector(ivars_ptr, nelems, indices_ptr, status_ptr, cmp, cmp_values_ptr, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |indices_ptr|[out]|接收满足条件元素的索引值数组|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_values_ptr|[in]|比较值数组|
    |res_out_ptr|[out]|接收满足比较条件的元素个数|
    |返回值|-|无返回值|

54. **aclshmem_{TYPE}_test** — 检查单个元素是否满足比较条件 ``ivar cmp cmp_value``。非阻塞（non-blocking）查询接口。

    ```python
    def aclshmem_{TYPE}_test(ivar, cmp, cmp_value, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivar|[in]|对称内存中信号变量的指针|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_value|[in]|比较值|
    |res_out_ptr|[out]|满足条件返回 1，否则返回 0|
    |返回值|-|无返回值，结果通过 ``res_out_ptr`` 返回|

55. **aclshmem_{TYPE}_test_any** — 检查数组中是否至少有一个元素满足比较条件 ``ivars[i] cmp cmp_value``。非阻塞（non-blocking）查询接口。

    ```python
    def aclshmem_{TYPE}_test_any(ivars_ptr, nelems, status_ptr, cmp, cmp_value, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_value|[in]|比较值|
    |res_out_ptr|[out]|满足条件的元素索引值；若无元素满足或测试集为空则返回 ``SIZE_MAX``|
    |返回值|-|无返回值，结果通过 ``res_out_ptr`` 返回|

56. **aclshmem_{TYPE}_test_some** — 检查数组中是否至少有一个元素满足比较条件，并返回所有满足条件的元素索引。非阻塞（non-blocking）查询接口。

    ```python
    def aclshmem_{TYPE}_test_some(ivars_ptr, nelems, indices_ptr, status_ptr, cmp, cmp_value, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |indices_ptr|[out]|接收满足条件元素的索引值数组|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_value|[in]|比较值|
    |res_out_ptr|[out]|满足条件的元素个数；若测试集为空则返回 0|
    |返回值|-|无返回值，结果通过 ``res_out_ptr`` 和 ``indices_ptr`` 返回|

57. **aclshmem_{TYPE}_test_all_vector** — 检查数组中所有元素是否均满足向量比较条件 ``ivars[i] cmp cmp_values[i]``。非阻塞（non-blocking）查询接口。

    ```python
    def aclshmem_{TYPE}_test_all_vector(ivars_ptr, nelems, status_ptr, cmp, cmp_values_ptr, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_values_ptr|[in]|比较值数组|
    |res_out_ptr|[out]|全部满足或 nelems 为 0 返回 1，否则返回 0|
    |返回值|-|无返回值，结果通过 ``res_out_ptr`` 返回|

58. **aclshmem_{TYPE}_test_any_vector** — 检查数组中是否至少有一个元素满足向量比较条件 ``ivars[i] cmp cmp_values[i]``。非阻塞（non-blocking）查询接口。

    ```python
    def aclshmem_{TYPE}_test_any_vector(ivars_ptr, nelems, status_ptr, cmp, cmp_values_ptr, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_values_ptr|[in]|比较值数组|
    |res_out_ptr|[out]|满足条件的第一个元素索引值；若无元素满足或测试集为空则返回 ``SIZE_MAX``|
    |返回值|-|无返回值，结果通过 ``res_out_ptr`` 返回|

59. **aclshmem_{TYPE}_test_some_vector** — 检查数组中是否至少有一个元素满足向量比较条件，并返回所有满足条件的元素索引。非阻塞（non-blocking）查询接口。

    ```python
    def aclshmem_{TYPE}_test_some_vector(ivars_ptr, nelems, indices_ptr, status_ptr, cmp, cmp_values_ptr, res_out_ptr) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |TYPE|-|数据类型：``float`` / ``int8`` / ``int16`` / ``int32`` / ``int64`` / ``uint8`` / ``uint16`` / ``uint32`` / ``uint64`` / ``char``|
    |ivars_ptr|[in]|对称内存中长度为 ``nelems`` 的数组|
    |nelems|[in]|数组元素个数|
    |indices_ptr|[out]|接收满足条件元素的索引值数组|
    |status_ptr|[in]|可选本地掩码数组，传入 0 表示不使用|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_values_ptr|[in]|比较值数组|
    |res_out_ptr|[out]|满足条件的元素个数；若测试集为空则返回 0|
    |返回值|-|无返回值，结果通过 ``res_out_ptr`` 和 ``indices_ptr`` 返回|

60. **aclshmemx_putmem_on_stream** — 在指定流上将连续数据从本地 PE 复制到指定 PE 的对称地址。非阻塞（non-blocking）接口。

    ```python
    def aclshmemx_putmem_on_stream(dst, src, elem_size, pe, stream) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|远程 PE 对称地址的指针|
    |src|[in]|本地源数据内存的指针|
    |elem_size|[in]|目标地址和源地址中元素的总字节数|
    |pe|[in]|远程 PE 编号|
    |stream|[in]|ACL 流的整数地址；传入 ``0`` 使用默认流，不接受 ``None``|
    |返回值|-|无返回值|

61. **aclshmemx_getmem_on_stream** — 在指定流上将对称内存中指定 PE 上的连续数据复制到本地 PE。非阻塞（non-blocking）接口。

    ```python
    def aclshmemx_getmem_on_stream(dst, src, elem_size, pe, stream) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |dst|[in]|本地目标内存的指针|
    |src|[in]|远程 PE 对称地址的指针|
    |elem_size|[in]|目标地址和源地址中元素的总字节数|
    |pe|[in]|远程 PE 编号|
    |stream|[in]|ACL 流的整数地址；传入 ``0`` 使用默认流，不接受 ``None``|
    |返回值|-|无返回值|

62. **aclshmemx_signal_op_on_stream** — 将远程信号变量更新操作排入指定流。Host 调用立即返回；调用者须同步该流后才能观测完成。

    ```python
    def aclshmemx_signal_op_on_stream(sig, signal, sig_op, pe, stream) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |sig|[in]|目标 PE 上可访问的信号变量的本地地址|
    |signal|[in]|用于原子操作的值|
    |sig_op|[in]|对远程信号执行的操作。支持：``SIGNAL_SET`` / ``SIGNAL_ADD``|
    |pe|[in]|远程 PE 编号|
    |stream|[in]|ACL 流的整数地址；传入 ``0`` 使用默认流，不接受 ``None``|
    |返回值|-|无返回值|

63. **aclshmemx_signal_wait_until_on_stream** — 将信号条件等待排入指定流。Host 调用立即返回；调用者须同步该流后才能确认条件已满足。

    ```python
    def aclshmemx_signal_wait_until_on_stream(sig, cmp, cmp_val, stream) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |sig|[in]|源信号变量的本地地址|
    |cmp|[in]|比较操作符。支持：``CMP_EQ`` / ``CMP_NE`` / ``CMP_GT`` / ``CMP_GE`` / ``CMP_LT`` / ``CMP_LE``|
    |cmp_val|[in]|与 sig 所指向值进行比较的值|
    |stream|[in]|ACL 流的整数地址。传入 ``0`` 使用默认流，不接受 ``None``|
    |返回值|-|无返回值|

64. **aclshmemx_quiet_on_stream** — 将完成点排入指定流，使该完成点之前由当前调用上下文发出的对称数据操作先于完成点结束。Host 调用立即返回；调用者须同步该流后才能观测完成。

    ```python
    def aclshmemx_quiet_on_stream(stream) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |stream|[in]|执行 quiet 操作的 ACL 流整数地址；传入 ``0`` 使用默认流，不接受 ``None``|
    |返回值|-|无返回值|

65. **aclshmemx_finalize** — 销毁指定 ID 的 SHMEM 实例并释放相关资源。

    ```python
    def aclshmemx_finalize(instance_id: int) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |instance_id|[in]|实例 ID；仅接受 0 到 254 范围内的非 bool 整数|
    |返回值|[out]|成功返回 ``ACLSHMEM_SUCCESS``，失败返回底层错误码|

66. **aclshmemx_set_qp_num** — 在进程中没有已初始化实例时，为单个引擎设置后续初始化使用的默认数量。重复成功调用以最后一次为准；失败不修改预设。

    ```python
    def aclshmemx_set_qp_num(engine: OpEngineType, qp_num: int) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |engine|输入|单个引擎：SDMA、UDMA 或 ROCE。UDMA 数据面要求 Ascend 950PR&950DT系列产品，ROCE 数量配置要求 RDMA v2。|
    |qp_num|输入|SDMA 请求创建 transport 时使用的本地设备流数，范围为 1 至设备向量核数与 72 的较小值。直接 UDMA 和 RDMA v2 请求每个对端的逻辑 QP 索引数，范围为 1 至 56。setter 不立即创建资源。|
    |返回值|输出|成功返回 0；数量可转换为 `uint32_t` 但超出引擎范围时返回 `ACLSHMEM_INVALID_VALUE`；引擎、构建能力或实例状态不支持时返回 `ACLSHMEM_NOT_SUPPORTED`。|

    绑定层接受 0 至 `2**32 - 1` 的数量整数。`-1`、`2**32` 等值会在调用原生 setter 前抛出 `TypeError`。三个 `RuntimeConfig` 数量属性赋值时采用相同转换规则；可表示的值会被保存，其引擎范围在初始化时校验。

    使用数量字段时，请保留 `InitAttr().option_attr.version` 的默认值。120 字节旧布局（含版本值 0）使用进程预设。184 字节的格式 2 保留 `runtime_config`，512 字节的格式 3 还包含 `timeout_config`。未知版本使初始化返回 `ACLSHMEM_INVALID_PARAM`。

    `attributes.runtime_config` 的 `sdma_qp_num`、`udma_qp_num`、`rdma_qp_num` 默认均为 0，继承相应进程预设（初始为 1）。非零值只覆盖本实例，不改变预设，与 setter 调用和属性赋值的先后顺序无关。所有数量字段都参与校验，包括未启用引擎的字段；非 RDMA v2 构建要求 `rdma_qp_num=0`。越界报错，不自动缩减。通过 `option_attr.data_op_engine_type` 单独选择启用的引擎。各 PE 必须使用相同有效数量与引擎掩码。

    任一实例初始化后，通过绑定参数转换的数量 setter 调用均返回 `ACLSHMEM_NOT_SUPPORTED`，包括 0、引擎范围外的数量和同值写入；超出 `uint32_t` 范围的整数仍先抛出 `TypeError`。没有存活实例时，受支持引擎的 setter 不接受 0，只有初始化属性中的 0 表示继承。新实例可通过自己的初始化参数覆盖数量。最后一个实例销毁后，各引擎进程预设恢复为 1。在 UDMA relay 构建中，启用 UDMA 的实例要求有效 UDMA 数量为 1，否则初始化返回 `ACLSHMEM_NOT_SUPPORTED`。

    以下例子要求 Ascend 950PR&950DT系列产品支持 UDMA。假设每个 PE 已选定设备，并已准备好同一实例的已广播 `uid`、本 PE `rank`、PE 总数 `n_pes` 和对称内存字节数 `local_mem_size`；所有 PE 按相同顺序初始化和销毁实例。

    ```python
    import shmem as ash

    # uid 由单个 PE 调用 ash.aclshmemx_get_uniqueid(uid) 生成并广播给所有 PE
    attributes = ash.InitAttr()
    status = ash.aclshmemx_set_attr_uniqueid_args(rank, n_pes, local_mem_size, uid, attributes)
    if status != 0:
        raise RuntimeError(status)
    engine = ash.OpEngineType.UDMA
    attributes.option_attr.data_op_engine_type = engine
    attributes.runtime_config.udma_qp_num = 4
    status = ash.aclshmemx_init_attr(ash.InitMode.UNIQUEID, attributes)
    if status != 0:
        raise RuntimeError(status)
    try:
        result = ash.aclshmemx_get_qp_num(engine)
        if result != (0, 4):
            raise RuntimeError(result)
    finally:
        status = ash.aclshmemx_finalize(attributes.instance_id)
        if status != 0:
            raise RuntimeError(status)
    ```

    `aclshmemx_get_qp_num(engine)` 返回 `(status, Q)`。当前 Host 上下文初始化前，Q 为进程预设；成功初始化后，为当前实例已启用引擎的成功配置数量，包括单 PE。SDMA 返回配置的本地流数，UDMA/ROCE 的逻辑索引范围为 `[0,Q)`。查询不报告特定 peer 的可达性或实际物理资源；单 PE 可以返回非零 Q 而不创建 transport。初始化后修改调用方属性不改变查询值。禁用引擎、MTE 和非 RDMA v2 的 ROCE 查询返回 `ACLSHMEM_NOT_SUPPORTED`；出错时不能使用 Q。

    Host 当前上下文由 `aclshmemx_instance_ctx_set(id)` 选择，且为进程共享。多线程可切换实例时，调用方必须把上下文选择和依赖它的查询作为整体，与其他上下文切换操作共同串行化。新实例的零值字段继承进程预设，与当前查询结果无关。Python 已提供 `shmem.aclshmemx_init_attr_with_buffers` 同名绑定（也可经 `shmem.core.init_attr` 的 `buffers` 参数使用），与 C++ 共用相同的 QP 数量规则和引擎限制（支持 fabric handle 时可用 MTE，Ascend 950 构建还支持 UDMA，不支持 SDMA 和 ROCE；具体见第 70 项）。

    **UDMA 网络层策略：** 适用于 Ascend 950PR&950DT系列产品直连 UDMA，通过 `shmem.aclshmemx_set_qp_net_layer` 和 `shmem.NetLayer` 配置。预设 Q=8、q=7 有策略时，attr Q=4 只裁剪本实例副本，后续 attr=0 仍继承 Q=8 及 q=7 策略。降低进程预设到 4 之前，必须用 `shmem.NetLayer.DEFAULT` 清除所有 q>=4 的显式条目。

    **多实例示例：** 同样要求直接 UDMA。假设每个 PE 已准备好实例 1、实例 2 各自的已广播 `uid_a`、`uid_b`，以及 `rank`、`n_pes` 和 `local_mem_size`；各 PE 对同一实例使用相同有效配置。示例按单线程执行，不包含数据面通信验证。

    ```python
    import shmem as ash

    # uid_a、uid_b 分别由单个 PE 调用 ash.aclshmemx_get_uniqueid(...) 生成并广播给所有 PE
    a = ash.InitAttr()
    b = ash.InitAttr()
    for attr, uid in ((a, uid_a), (b, uid_b)):
        ret = ash.aclshmemx_set_attr_uniqueid_args(rank, n_pes, local_mem_size, uid, attr)
        if ret != 0:
            raise RuntimeError(f"Unexpected API status: {ret}")

    ret = ash.aclshmemx_set_qp_num(ash.OpEngineType.UDMA, 8)
    if ret != 0:
        raise RuntimeError(f"Unexpected API status: {ret}")
    for attr, instance_id, requested in ((a, 1, 4), (b, 2, 0)):
        attr.instance_id = instance_id
        attr.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
        attr.runtime_config.udma_qp_num = requested
        ret = ash.aclshmemx_init_attr(ash.InitMode.UNIQUEID, attr)
        if ret != 0:
            raise RuntimeError(f"Unexpected API status: {ret}")
    for instance_id, expected in ((1, 4), (2, 8), (1, 4)):
        ret = ash.aclshmemx_instance_ctx_set(instance_id)
        if ret != 0:
            raise RuntimeError(f"Unexpected API status: {ret}")
        status, q = ash.aclshmemx_get_qp_num(ash.OpEngineType.UDMA)
        if status != 0:
            raise RuntimeError(status)
        assert q == expected
        status, _ = ash.aclshmemx_get_qp_num(ash.OpEngineType.SDMA)
        assert status != 0  # 当前实例未启用 SDMA
    ret = ash.aclshmemx_finalize(2)
    if ret != 0:
        raise RuntimeError(f"Unexpected API status: {ret}")
    ret = ash.aclshmemx_instance_ctx_set(1)
    if ret != 0:
        raise RuntimeError(f"Unexpected API status: {ret}")
    result = ash.aclshmemx_get_qp_num(ash.OpEngineType.UDMA)
    if result != (0, 4):
        raise RuntimeError(result)
    ret = ash.aclshmemx_set_qp_num(ash.OpEngineType.UDMA, 8)
    if ret == 0:
        raise RuntimeError(f"Unexpected API status: {ret}")
    ret = ash.aclshmemx_finalize(1)
    if ret != 0:
        raise RuntimeError(f"Unexpected API status: {ret}")
    result = ash.aclshmemx_get_qp_num(ash.OpEngineType.UDMA)
    if result != (0, 1):
        raise RuntimeError(result)
    ```

    稀疏建链的初始化参数和示例见第 68 项 `aclshmemx_init_attr`。

67. **aclshmemx_set_attr_uniqueid_args** — 使用唯一 ID 参数填充 ``InitAttr``。

    ```python
    def aclshmemx_set_attr_uniqueid_args(my_pe: int, n_pes: int, local_mem_size: int, uid: UniqueId, attr: InitAttr) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |my_pe|[in]|当前 PE 编号，满足 ``0 <= my_pe < n_pes``|
    |n_pes|[in]|实例中的 PE 总数|
    |local_mem_size|[in]|每个 PE 的本地对称内存大小，单位为字节|
    |uid|[in]|用于实例初始化的 ``UniqueId``；调用成功后，即使删除原 ``uid`` 变量，填充后的 ``attr`` 仍可用于初始化|
    |attr|[in/out]|待填充的 ``InitAttr`` 对象|
    |返回值|[out]|成功返回 ``ACLSHMEM_SUCCESS``，失败返回底层错误码|

68. **aclshmemx_init_attr** — 使用初始化模式和 ``InitAttr`` 初始化 SHMEM 实例。这是一个集合（collective）操作。

    ```python
    def aclshmemx_init_attr(bootstrap_flags: InitMode, attributes: InitAttr) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |bootstrap_flags|[in]|初始化方式。支持 ``InitMode.DEFAULT``、``InitMode.UNIQUEID`` 和 ``InitMode.MPI``|
    |attributes|[in]|包含 PE、内存、实例 ID 和引擎选项的初始化属性|
    |返回值|[out]|成功返回 ``ACLSHMEM_SUCCESS``，失败返回底层错误码|

    使用 MPI 模式需要在构建 SHMEM 时启用 MPI 插件。``comm_args=0`` 选择 ``MPI_COMM_WORLD``；传入自定义通信器时，应传入 ``MPI_Comm`` 的存储地址。
    所有参与进程须使用与 SHMEM MPI 插件相同的 MPI 运行时。以下示例假设各进程已初始化 MPI 并选择设备。

    ```python
    from mpi4py import MPI
    import shmem

    comm = MPI.COMM_WORLD.Dup()
    attr = shmem.InitAttr()
    attr.my_pe = comm.Get_rank()
    attr.n_pes = comm.Get_size()
    attr.local_mem_size = 64 * 1024 * 1024
    attr.set_comm_args(MPI._addressof(comm), comm)
    status = shmem.aclshmemx_init_attr(shmem.InitMode.MPI, attr)
    if status != 0:
        raise RuntimeError(f"SHMEM MPI initialization failed: {status}")
    comm.Free()  # 原生初始化已复制 communicator。
    ```

    调用 ``set_comm_args()`` 可以保留通信器对象。调用者仍须等到初始化返回后再调用 ``comm.Free()``。

    **稀疏建链配置**

    `UdmaQpConfig`、`RdmaQpConfig` 接口分别赋给 `runtime_config.udma_qp_config`、`rdma_qp_config`。
    direct UDMA 和 RDMA v2 支持按 peer 的逻辑 QP 位图稀疏建链。UDMA 的显式请求若不可达，
    所有 PE 在后续 Endpoint 交换前统一返回错误。两端均采用默认计划时，双向均不可达的对端会被跳过，单向可达则导致集体初始化失败。

    稀疏配置按实例保存。`qp_bitmap` 是 `n_pes` 行、每行 `ceil(Q/64)` 个 uint64 的矩阵，
    q 对应第 `q//64` 个 word 的第 `q%64` 位；自身行全零，其他行包含 QP0，尾位清零，
    双端选集必须对称。`Q` 是逻辑编号空间上界；只有当前实例与该 peer 成功建立的 q 才能用于通信。
    例如 Q=8、位图 0x81 只建立 q=0/7。UDMA 层级 getter 查询未建立的槽返回错误，输出仅在成功时有效。

    以下为 RDMA v2 的双 PE 最小示例，需要可用的 RoCE 环境。使用同版本安装包，绑定设备并由两个进程运行；
    `rank` 为 0/1，两个进程使用相同的可达 bootstrap 地址。

    ```python
    import os
    import torch_npu
    import torch
    import shmem as ash

    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    assert ash.set_conf_store_tls(False, "") == 0  # 仅用于可信测试网络
    attr = ash.InitAttr()
    attr.my_rank, attr.n_ranks = rank, 2
    attr.local_mem_size = 1024 * 1024 * 1024
    attr.ip_port = "tcp://127.0.0.1:8669"  # 双进程位于同一主机
    attr.option_attr.data_op_engine_type = ash.OpEngineType.ROCE
    attr.runtime_config.rdma_qp_num = 8
    attr.runtime_config.rdma_qp_config = ash.RdmaQpConfig(
        qp_bitmap=[[0 if peer == rank else 0x81] for peer in range(2)])
    assert ash.aclshmemx_init_attr(ash.InitMode.DEFAULT, attr) == 0
    try:
        status, q = ash.aclshmemx_get_qp_num(ash.OpEngineType.ROCE)
        assert status == 0 and q == 8
        # Device 通信只使用已建立的 q=0/7，并等待完成后再切换实例或释放资源。
    finally:
        assert ash.aclshmem_finalize() == 0
    ```

    以下为独立的 direct UDMA 示例。在同一主机上启动两个进程，分别设置 `RANK=0/1`，并通过 `LOCAL_RANK` 选择支持直连 UDMA 的设备。

    ```python
    import os
    import torch
    import torch_npu
    import shmem as ash

    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    assert ash.set_conf_store_tls(False, "") == 0  # 仅用于可信测试网络
    attr = ash.InitAttr()
    attr.my_rank, attr.n_ranks = rank, 2
    attr.local_mem_size = 1024 * 1024 * 1024
    attr.ip_port = "tcp://127.0.0.1:8669"
    attr.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
    attr.runtime_config.udma_qp_num = 4
    attr.runtime_config.udma_qp_config = ash.UdmaQpConfig(
        qp_bitmap=[[0 if peer == rank else 0b0101] for peer in range(2)])
    assert ash.aclshmemx_init_attr(ash.InitMode.DEFAULT, attr) == 0
    try:
        status, layer = ash.aclshmemx_get_qp_net_layer(ash.OpEngineType.UDMA, 1 - rank, 2)
        assert status == 0  # QP2 已建立，layer 是实际选路层。
        status, _ = ash.aclshmemx_get_qp_net_layer(ash.OpEngineType.UDMA, 1 - rank, 1)
        assert status != 0  # QP1 是未建立的洞位。
    finally:
        assert ash.aclshmem_finalize() == 0
    ```

    示例中，PE0 使用 `[[0], [0b0101]]`，PE1 使用 `[[0b0101], [0]]`。
    两端的 self 行均为零，互相对应的 peer 行均选择 QP0 和 QP2。
    给 `qp_bitmap` 赋值时会复制输入，读取该属性也会返回副本。修改返回的列表不会改变配置。

    `runtime_config.*_qp_config=None` 或空配置对象均不覆盖默认计划；配置对象的
    `qp_bitmap=None` 继承 dense 计划。UDMA `qp_net_layer=None` 继承进程层级预设；
    继承时只应用索引小于实例有效数量 Q 的进程级条目。显式数组须恰有 Q 项，整表覆盖本实例的选层策略，
    `NetLayer.DEFAULT` 表示该 QP 走默认路由。进程级策略保持原值。比如启用 UDMA 后，将
    `attr.runtime_config.udma_qp_num` 设为 3，并将
    `ash.UdmaQpConfig(qp_net_layer=[ash.NetLayer.DEFAULT, ash.NetLayer.DEFAULT, ash.NetLayer.LAYER_1])`
    赋给 `attr.runtime_config.udma_qp_config`，即可为本实例的 QP2 指定层 1。各 PE 的有效数量和选层策略必须一致。
    Ascend950 直连 UDMA 在开启或关闭 `-multi_link` 的构建中均支持显式选层。该选项只改变自动默认路由。
    数组赋值/读取复制数值，runtime 持有配置对象；初始化在释放 GIL 前建立独立快照，init 返回后可修改或释放输入。
    显式位图支持 direct UDMA 和 RDMA v2，relay 和旧 RDMA 返回不支持。

    两个存活的 direct UDMA 或 RDMA v2 实例可使用不同 Q/选集，例如 A=4/{0,2}、B=8/{0,7}。初始化前设置进程预设为 8，
    A 显式覆盖为 4，查询 A 时 getter 返回 4。B 的 Q=0 继承进程预设 8，不能用 A 的 getter 结果作为 B 的预设。
    使用不同 `instance_id` 初始化；非零实例在默认端口选择模式下须将 `ip_port` 的端口设为 0，
    并在所有 PE 设置相同的 `SHMEM_INSTANCE_PORT_RANGE=start:end`，由库分配各实例端点。Host 通过 `aclshmemx_instance_ctx_set(id)`
    选择后查询对应 Q。Device kernel 使用该版本的实例上下文接口选择同一实例，且只能访问该实例的选集。
    完成对应队列提交并等待设备工作完成后再切换；用 `aclshmemx_finalize(id)` 销毁指定实例，其他实例保持有效。
    SDMA/MTE 继续使用各自接口，不使用这两个位图配置块。

    Host 库、Python 扩展及 Device kernel 须使用同一版本的配套头文件与二进制。
    本次 active-QP 私有状态布局发生变化，Device kernel 必须重新编译；不承诺中间版本交叉混用。

69. **aclshmemx_get_uniqueid** — 生成唯一 ID 并填充已有的 ``UniqueId`` 对象。由一个 PE 生成，再将序列化后的 UID 分发给其他 PE。

    ```python
    def aclshmemx_get_uniqueid(uid: UniqueId) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |uid|[out]|用于接收结果的 ``UniqueId`` 对象。成功后可调用 ``uid.to_bytes()`` 序列化|
    |返回值|[out]|成功返回 0，失败返回底层错误码|

    如需直接获取序列化的 ``bytes``，可调用 ``shmem.aclshmem_get_unique_id()``。

70. **aclshmemx_init_attr_with_buffers** — 使用调用者映射的设备缓冲区初始化对称堆。这是一个集合操作。

    ```python
    def aclshmemx_init_attr_with_buffers(bootstrap_flags: InitMode, attributes: InitAttr, buffers: Sequence[BufferDesc]) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |bootstrap_flags|[in]|初始化方式，与 ``aclshmemx_init_attr`` 相同|
    |attributes|[in]|初始化属性。``local_mem_size`` 是用户缓冲区之后的可分配容量，单位为字节，可为 0|
    |buffers|[in]|非空 ``BufferDesc`` 序列。所有 PE 必须提供相同数量的描述符、相同位置的缓冲区大小和相同的 ``local_mem_size``|
    |返回值|[out]|成功返回 0，失败返回底层错误码|

    此接口要求构建具备 CANN fabric handle 能力。用户缓冲区堆支持 MTE，Ascend 950PR&950DT系列产品构建还支持 UDMA，SDMA 和 ROCE 不适用。``local_mem_size`` 须为 2 MiB 的整数倍（含 0），且所有描述符的大小之和加上 ``local_mem_size`` 不得超过 40 GiB。

    描述符顺序决定这些缓冲区在对称堆前部的排列。调用者负责原始映射及外部句柄的生命周期，具体要求见 ``BufferDesc`` 和 ``BufferOptionalAttr``。空序列由底层返回错误。

    以下示例假设每个 PE 已填充 ``attributes``，并通过 Runtime 获得本地设备映射的起始地址 ``mapped_address`` 和大小 ``mapped_size``。

    ```python
    import shmem

    desc = shmem.BufferDesc()
    desc.addr = mapped_address
    desc.size = mapped_size
    status = shmem.aclshmemx_init_attr_with_buffers(shmem.InitMode.DEFAULT, attributes, [desc])
    if status != 0:
        raise RuntimeError(f"SHMEM user-buffer initialization failed: {status}")
    symmetric_address = shmem.aclshmemx_get_buffer_ptr(desc.addr)
    ```

71. **aclshmemx_get_buffer_ptr** — 将本地用户缓冲区内的地址转换为当前实例的本地对称堆地址，保留缓冲区内的字节偏移。

    ```python
    def aclshmemx_get_buffer_ptr(local_ptr: int) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |local_ptr|[in]|初始化时提供的本地缓冲区范围内的整数地址|
    |返回值|[out]|对应的本地对称堆地址。没有活动的用户缓冲区堆实例或地址不匹配时返回 0|

    初始化完成后可并发查询。查询不得与销毁当前实例并发执行。

72. **aclshmemx_instance_ctx_get** — 获取当前实例上下文的值快照。

    ```python
    def aclshmemx_instance_ctx_get() -> Optional[InstanceContext]
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|[out]|返回包含当前实例 ID 的 ``InstanceContext`` 快照；无上下文时返回 ``None``|

73. **aclshmemx_instance_ctx_set** — 将当前运行时上下文切换到指定实例。

    ```python
    def aclshmemx_instance_ctx_set(instance_id: int) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |instance_id|[in]|目标实例 ID；仅接受 0 到 254 范围内的非 bool 整数|
    |返回值|[out]|成功返回 ``ACLSHMEM_SUCCESS``，失败返回底层错误码|

74. **aclshmemx_malloc** — 从指定类型的对称堆分配内存。这是一个集合（collective）操作。

    ```python
    def aclshmemx_malloc(size: int, mem_type: MemType=MemType.DEVICE_SIDE) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |size|[in]|分配字节数|
    |mem_type|[in]|对称堆类型，默认 ``MemType.DEVICE_SIDE``|
    |返回值|[out]|成功返回整数地址，失败返回 0|

75. **aclshmemx_calloc** — 从指定类型的对称堆分配并清零内存。这是一个集合（collective）操作。

    ```python
    def aclshmemx_calloc(count: int, size: int, mem_type: MemType=MemType.DEVICE_SIDE) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |count|[in]|元素个数|
    |size|[in]|单个元素的字节数|
    |mem_type|[in]|对称堆类型，默认 ``MemType.DEVICE_SIDE``|
    |返回值|[out]|成功返回已清零内存的整数地址，失败返回 0|

76. **aclshmemx_align** — 从指定类型的对称堆对齐分配内存。这是一个集合（collective）操作。

    ```python
    def aclshmemx_align(alignment: int, size: int, mem_type: MemType=MemType.DEVICE_SIDE) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |alignment|[in]|对齐字节数，必须为正的 2 的幂。[PCIe HOST_SIDE](#python-接口约束与限制) 最大支持 4096 字节。|
    |size|[in]|分配字节数|
    |mem_type|[in]|对称堆类型，默认 ``MemType.DEVICE_SIDE``|
    |返回值|[out]|成功返回满足对齐要求的整数地址，失败返回 0|

77. **aclshmemx_free** — 释放指定对称堆中的内存。这是一个集合（collective）操作。

    对于 PCIe HOST_SIDE，须先等待相关访问完成，再由所有 PE 使用各自的本地起始地址释放同一笔有效分配，或全部传入空指针（不执行操作）。

    ```python
    def aclshmemx_free(ptr: int, mem_type: MemType=MemType.DEVICE_SIDE) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |ptr|[in]|由对应分配接口返回的整数地址|
    |mem_type|[in]|必须与分配时使用的对称堆类型一致|
    |返回值|-|无返回值|

78. **aclshmemx_set_mte_config** — 设置 MTE 引擎的 UB workspace 与同步 ID。

    ```python
    def aclshmemx_set_mte_config(offset: int, ub_size: int, sync_id: int) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |offset|[in]|UB 偏移|
    |ub_size|[in]|UB 大小|
    |sync_id|[in]|同步 ID|
    |返回值|[out]|成功返回 ``ACLSHMEM_SUCCESS``，失败返回底层错误码|

79. **aclshmemx_set_sdma_config** — 设置 SDMA 引擎的 UB workspace 与同步 ID。

    ```python
    def aclshmemx_set_sdma_config(offset: int, ub_size: int, sync_id: int) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |offset|[in]|UB 偏移|
    |ub_size|[in]|UB 大小|
    |sync_id|[in]|同步 ID|
    |返回值|[out]|成功返回 ``ACLSHMEM_SUCCESS``，失败返回底层错误码|

80. **aclshmemx_set_rdma_config** — 设置 RDMA 引擎的 UB workspace 与同步 ID。

    ```python
    def aclshmemx_set_rdma_config(offset: int, ub_size: int, sync_id: int) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |offset|[in]|UB 偏移|
    |ub_size|[in]|UB 大小，不得小于 128 字节|
    |sync_id|[in]|同步 ID|
    |返回值|[out]|成功返回 ``ACLSHMEM_SUCCESS``，失败返回底层错误码|

81. **aclshmemx_set_udma_config** — 设置 UDMA 引擎的 UB workspace 与同步 ID。

    ```python
    def aclshmemx_set_udma_config(offset: int, ub_size: int, sync_id: int) -> int
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |offset|[in]|UB 偏移|
    |ub_size|[in]|UB 大小，不得小于 128 字节|
    |sync_id|[in]|同步 ID|
    |返回值|[out]|成功返回 ``ACLSHMEM_SUCCESS``，失败返回底层错误码|

82. **aclshmem_barrier** — 阻塞 Host，直到指定 team 中所有 PE 到达 barrier。这是一个集合（collective）操作。

    ```python
    def aclshmem_barrier(team: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|0 到 2047 范围内且当前仍存活的 team ID|
    |返回值|-|无返回值；非法或失效 team 引发 ``ValueError``|

83. **aclshmem_barrier_all** — 阻塞 Host，直到 world team 中所有 PE 到达 barrier。这是一个集合（collective）操作。

    ```python
    def aclshmem_barrier_all() -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|-|无返回值|

84. **aclshmem_sync** — 同步指定 team 中的所有 PE。这是一个集合（collective）操作。

    ```python
    def aclshmem_sync(team: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|0 到 2047 范围内且当前仍存活的 team ID|
    |返回值|-|无返回值；非法或失效 team 引发 ``ValueError``|

85. **aclshmem_sync_all** — 同步 world team 中的所有 PE。这是一个集合（collective）操作。

    ```python
    def aclshmem_sync_all() -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|-|无返回值|

    上述四个阻塞同步和 barrier 接口在执行失败时抛出 `RuntimeError`，包括配置了超时且设备触发超时的情况。

86. **aclshmemx_barrier_on_stream** — 将指定 team 的 barrier 排入 ACL Stream。

    ```python
    def aclshmemx_barrier_on_stream(team: int, stream: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |team|[in]|0 到 2047 范围内且当前仍存活的 team ID|
    |stream|[in]|``aclrtStream`` 的整数地址；``0`` 表示默认流|
    |返回值|-|无返回值；非法或失效 team 引发 ``ValueError``|

87. **aclshmemx_barrier_all_on_stream** — 将 world team 的 barrier 排入 ACL Stream。

    ```python
    def aclshmemx_barrier_all_on_stream(stream: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |stream|[in]|``aclrtStream`` 的整数地址；``0`` 表示默认流|
    |返回值|-|无返回值|

88. **aclshmemx_handle_wait** — 将 Handle 绑定 team 的操作完成等待和成员会合排入指定流。team 中所有 PE 必须在发出需要覆盖的异步操作后，以匹配顺序参与调用；仅 world-team Handle 要求所有 PE 参与。Host 调用只负责入流，调用者须同步该流后才能观测完成。

    ```python
    def aclshmemx_handle_wait(handle: Handle, stream: int) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |handle|[in]|绑定当前仍存活 team 的 ``Handle``；该 team 决定参与的 PE 范围|
    |stream|[in]|``aclrtStream`` 的整数地址；``0`` 表示默认流|
    |返回值|-|无返回值；Handle 中的 team 已失效时引发 ``ValueError``。参与成员或调用顺序不匹配可能导致永久等待|

89. **aclshmemx_get_prof** — 获取当前实例、当前 PE 的 profiling 数据深拷贝。

    ```python
    def aclshmemx_get_prof(verbose: bool=False) -> Optional[ProfData]
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |verbose|[in]|是否同时打印 profiling 数据，默认 ``False``|
    |返回值|[out]|目标 PE 返回 ``ProfData``，无可用数据时返回 ``None``；数据按实例隔离|

90. **aclshmemx_show_prof** — 打印当前实例的 profiling 数据。

    ```python
    def aclshmemx_show_prof() -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |返回值|-|无返回值|

91. **aclshmemx_get_qp_num** — 初始化前查询指定引擎的进程预设，初始化后查询当前实例的有效数量。

    ```python
    def aclshmemx_get_qp_num(engine: OpEngineType) -> tuple[int, int]
    ```

    返回 `(status, qp_num)`，仅在 `status == 0` 时使用数量值。可直接通过 `shmem.aclshmemx_get_qp_num` 调用。
    支持 SDMA、UDMA，以及启用 RDMA v2 后端时的 ROCE。查询 MTE 返回 `ACLSHMEM_NOT_SUPPORTED`。

92. **aclshmemx_set_qp_net_layer** — 为一个逻辑 QP 配置进程级网络层策略。

    ```python
    def aclshmemx_set_qp_net_layer(engine: OpEngineType, qp_idx: int, net_layer: NetLayer) -> int
    ```

    支持 Ascend 950PR&950DT系列产品直连 UDMA。先配置 QP 数量，再在初始化前设置策略；所有 PE 必须使用相同配置。
    `qp_idx` 必须小于进程级 QP 数量预设。显式选层无需 `-multi_link`。layer 0 选择 MESH，layer 1 选择 CLOS；`DEFAULT` 清除该 q 的显式配置。
    未配置的 QP 使用默认选路，显式策略优先于默认分配。策略对同域 peer 生效；跨域 peer 使用可达 CLOS 路由。
    Atlas A2系列产品/Atlas A3系列产品、relay、layer 2/3 返回 `ACLSHMEM_NOT_SUPPORTED`。
    所有参与 PE 的自动默认路由构建设置、有效 QP 数量、显式 QP 索引及对应请求层必须一致。同一个 QP 对不同 peer 可能解析为不同的层。最后一个实例销毁后，显式策略会被清除。
    配置在任一实例存活期间被冻结。

    ```python
    import shmem

    status = shmem.aclshmemx_set_qp_num(shmem.OpEngineType.UDMA, 3)
    if status != 0:
        raise RuntimeError(f"aclshmemx_set_qp_num failed: {status}")
    status = shmem.aclshmemx_set_qp_net_layer(
        shmem.OpEngineType.UDMA, 2, shmem.NetLayer.LAYER_1
    )
    if status != 0:
        raise RuntimeError(f"aclshmemx_set_qp_net_layer failed: {status}")
    # 集合初始化时，各 PE 先交换 setter 结果；仅当所有 PE 均成功后才进入初始化。
    ```

93. **aclshmemx_get_qp_net_layer** — 初始化成功后查询指定 peer/QP 实际使用的网络层。

    ```python
    def aclshmemx_get_qp_net_layer(engine: OpEngineType, peer: int, qp_idx: int) -> tuple[int, NetLayer]
    ```

    返回 `(status, net_layer)`，仅在 `status == 0` 时使用层值。例如初始化后：

    ```python
    status, layer = shmem.aclshmemx_get_qp_net_layer(shmem.OpEngineType.UDMA, peer, 2)
    if status != 0:
        raise RuntimeError(f"aclshmemx_get_qp_net_layer failed: {status}")
    print(layer)
    ```

94. **aclshmemx_get_host_heap_access** — 查询当前实例的 HOST_SIDE 地址访问属性。

    初始化后即可本地查询，无需先分配内存。返回 `(status, access)`，两项均为整数。`status` 为 0 表示成功，非零表示查询失败。成功时 `access` 为 `MemAccess` 位图，`NONE` 表示未启用 HOST_SIDE。

    ```python
    status, access = shmem.aclshmemx_get_host_heap_access()
    if status == 0 and access & int(shmem.MemAccess.HOST):
        print("CPU access supported")
    ```

    `HOST` 表示 CPU 可直接读写，`DEVICE` 表示设备可通过受支持的操作访问。Fabric VMM 返回两者的组合。PCIe 仅返回 `DEVICE`，只支持同一共享池内的显式 AIV MTE，不支持标量 p/g 或 aclrtMemcpy。

95. **aclshmemx_abort** — 无集合同步地释放当前本地实例。

    ```python
    def aclshmemx_abort() -> int
    ```

    先通过 `aclshmemx_instance_ctx_set()` 选择实例，并将实例选择与 abort 同其他依赖当前实例的操作串行化。实例须使用非 MPI Bootstrap。停止应用侧任务和对端对堆的访问，保持设备上下文有效。abort 强制销毁实例默认流，其他实例可以保持活动。

    返回原生状态码，成功返回 0。若 team、堆或后端清理失败，该实例不能使用，且不允许集合 finalize；重新初始化前须选择同一实例重试 abort。Bootstrap 关闭错误也可能在实例上下文已退役后返回。

96. **aclshmemx_resume** — 集体重建当前实例受支持的数据通道。

    ```python
    def aclshmemx_resume(mode: ResumeMode) -> int
    ```

    `ResumeMode` 可从 `shmem` 导入。`RECONNECT`（1）重建数据通道；`KEEP_LINK`（0）为保留值，当前返回 `ACLSHMEM_NOT_SUPPORTED`（-100）。参数必须为 `ResumeMode` 值，不兼容类型抛出 `TypeError`。接口返回原生状态码，未初始化时返回 `ACLSHMEM_NOT_INITED`（-5）。

    所有 PE 须停止新提交、隔离旧计算和通信并保证保留映射有效，以相同顺序选择相同实例、调用相同模式。实例选择与恢复须同其他依赖当前实例的操作串行化。恢复成功后原对称分配和 team 保持有效，业务恢复数据并决定需重放的操作。全部相关实例和通信库恢复成功前须保持停发。失败后继续停发，由所有 PE finalize 受影响的已初始化实例。平台、引擎、堆限制与 Host 接口一致。

    调用示例（各 PE 已初始化同一实例并隔离旧任务）：

    ```python
    import shmem

    # 所有 PE 以相同顺序选择实例并调用恢复。
    if shmem.aclshmemx_instance_ctx_set(instance_id) != 0:
        raise RuntimeError("instance selection failed")
    ret = shmem.aclshmemx_resume(shmem.ResumeMode.RECONNECT)
    if ret != 0:
        shmem.aclshmemx_finalize(instance_id)
        raise RuntimeError(ret)
    # 等待所有实例和通信库成功后，由框架统一放行。
    ```

    本地清理场景下，在确保目标实例不再被应用任务和对端访问后使用 `ret = shmem.aclshmemx_abort()`，并按上述规则处理返回值。

#### 类

1. **OpEngineType** 枚举类 — 数据传输引擎类型。

    ```python
    class OpEngineType(Enum):
        MTE
        SDMA
        ROCE
        UDMA
    ```

    |枚举值|含义|
    |-|-|
    |MTE|Memory Transfer Engine|
    |SDMA|System DMA|
    |ROCE|RDMA over Converged Ethernet|
    |UDMA|Unified DMA|

2. **MemType** 枚举类 — 对称内存分配位置。

    ```python
    class MemType(Enum):
        HOST_SIDE
        DEVICE_SIDE
    ```

    |枚举值|含义|
    |-|-|
    |HOST_SIDE|主机侧内存|
    |DEVICE_SIDE|设备侧内存（默认）|

3. **OptionalAttr** 类 — 初始化可选属性配置。

    ```python
    class OptionalAttr:
        def __init__(self):
    ```

    |属性|方向|含义|
    |-|-|-|
    |version|[in]|配置版本号。替换 ``InitAttr.option_attr`` 时应保留当前原生版本值|
    |data_op_engine_type|[in]|数据传输引擎类型（``OpEngineType`` 枚举值）|
    |shm_init_timeout|[in]|init 操作的超时时间|
    |shm_create_timeout|[in]|create 操作的超时时间|
    |control_operation_timeout|[in]|控制操作的超时时间|
    |sockFd|[in]|socket 文件描述符，默认 -1|

4. **InitAttr** 类 — 初始化属性配置。

    ```python
    class InitAttr:
        def __init__(self): ...
        def set_comm_args(self, address: int, owner=None) -> None: ...
    ```

    |属性|方向|含义|
    |-|-|-|
    |my_pe / my_rank|[in]|当前进程的 PE 编号|
    |n_pes / n_ranks|[in]|PE 总数|
    |ip_port|[in]|通信服务器的 IP 和端口|
    |local_mem_size|[in]|当前 PE 分配的对称内存大小（字节）|
    |comm_args|[in]|引导参数存储的整数地址，默认 0。仅接受地址范围内的非负整数，拒绝 bool|
    |option_attr|[in]|``OptionalAttr`` 可选属性配置|
    |runtime_config|[in]|`RuntimeConfig`：本实例三种数量请求和 UDMA shared-jetty 模式；数量默认 0 表示继承进程预设。|
    |timeout_config|[in]|`TimeoutConfig`，通过 `sync_timeout_us` 设置同步超时阈值，单位为微秒。|
    |instance_id|[in]|多实例 ID，绑定层仅接受 0 到 254 范围内的非 bool 整数，默认 0|

    如需启用**实验性**动态元数据地址，请在首次初始化前导入按动态寻址方式构建的外部算子扩展。构建和运行要求见[动态元数据地址（实验性）](../installation/build.md#动态元数据地址实验性)。
    进程内所有活跃实例必须使用同一模式。

    ``my_pe`` 与 ``my_rank`` 指向同一字段，``n_pes`` 与 ``n_ranks`` 同理。
    ``set_comm_args(address, owner)`` 设置地址并保留可选的 Python owner。直接写入 ``comm_args`` 会清除对象中原先保留的 owner。初始化调用使用进入时的属性副本，并将当时的 owner 保留到调用返回。

    ```python
    attr = InitAttr()
    attr.timeout_config.sync_timeout_us = 5_000_000
    ```

    保留默认布局版本并填写其余初始化属性。阈值范围为 1 到 `2**32 - 1`。0 表示首次初始化时关闭超时检测，后续实例继承进程中的有效阈值。
    有存活实例时，若显式设置的阈值与当前配置冲突，底层 Python 绑定 `aclshmem_init`、`aclshmemx_init_attr` 和 `aclshmemx_init_attr_with_buffers` 返回 `ACLSHMEM_NOT_SUPPORTED`（-100）。高层 `shmem.core.init_attr` 抛出 `AclshmemError`，错误消息包含 `ret=-100`。

5. **TeamConfig** 类 — Team 配置。

    ```python
    class TeamConfig:
    ```

    |属性|方向|含义|
    |-|-|-|
    |num_contexts|[in]|一个 team 中可以同时运行的上下文数量|

6. **UniqueId** 类 — UID 初始化的唯一标识符句柄。

    ```python
    class UniqueId:
        def __init__(self):
    ```

    |属性|方向|含义|
    |-|-|-|
    |version|[out]|版本信息|
    |my_pe|[out]|当前进程的 PE 编号|
    |n_pes|[out]|所有进程的 PE 总数|
    |internal|[out]|UID 的内部信息（字节）|
    |``to_bytes()``|[out]|按原生结构大小序列化 UID|
    |``from_bytes(data)``|[in]|从长度严格匹配的字节串恢复 UID|

7. **InitStatus** 枚举类 — 共享内存模块初始化状态。

    ```python
    class InitStatus(Enum):
        NOT_INITIALIZED
        SHM_CREATED
        INITIALIZED
        INVALID
    ```

    |枚举值|含义|
    |-|-|
    |NOT_INITIALIZED|未初始化|
    |SHM_CREATED|共享内存已创建|
    |INITIALIZED|初始化完成|
    |INVALID|无效状态|

8. **SignalOp** 枚举类 — 信号变量原子操作类型。

    ```python
    class SignalOp(Enum):
        SIGNAL_SET
        SIGNAL_ADD
    ```

    |枚举值|含义|
    |-|-|
    |SIGNAL_SET|原子设置：将给定值写入远程信号|
    |SIGNAL_ADD|原子加：将给定值加到远程信号现有值上|

9. **CmpOp** 枚举类 — 信号比较操作类型。

    ```python
    class CmpOp(Enum):
        CMP_EQ
        CMP_NE
        CMP_GT
        CMP_GE
        CMP_LT
        CMP_LE
    ```

    |枚举值|含义|
    |-|-|
    |CMP_EQ|等于（==）|
    |CMP_NE|不等于（!=）|
    |CMP_GT|大于（>）|
    |CMP_GE|大于等于（>=）|
    |CMP_LT|小于（<）|
    |CMP_LE|小于等于（<=）|

10. **InstanceContext** 类 — 当前活动实例上下文的只读值快照。

    ```python
    class InstanceContext:
        @property
        def id(self) -> int:
    ```

    |属性|方向|含义|
    |-|-|-|
    |id|[out]|只读；实例 ID|

11. **Handle** 类 — 可构造的 team 作用域异步操作句柄。

    ```python
    class Handle:
        def __init__(self, team_id: int=ACLSHMEM_TEAM_WORLD) -> None:

        @property
        def team_id(self) -> int:
    ```

    |属性/参数|方向|含义|
    |-|-|-|
    |team_id|[in/out]|team ID，默认 ``ACLSHMEM_TEAM_WORLD``；构造和赋值时必须引用 0 到 2047 范围内且当前仍存活的 team|

12. **ProfData** 类 — 当前 PE 的 profiling 数据深拷贝快照。

    ```python
    class ProfData:
        @property
        def pe_id(self) -> int:

        @property
        def ccount(self) -> list[list[int]]:

        @property
        def cycles(self) -> list[list[int]]:
    ```

    |属性|方向|含义|
    |-|-|-|
    |pe_id|[out]|只读；profiling 数据所属 PE 编号|
    |ccount|[out]|只读；尺寸为 ``64 x 1024`` 的计数二维整数列表|
    |cycles|[out]|只读；尺寸为 ``64 x 1024`` 的周期二维整数列表|

13. **InitMode** 枚举类 — ``aclshmemx_init_attr`` 使用的初始化方式。

    ```python
    class InitMode(Enum):
        DEFAULT
        MPI
        UNIQUEID
    ```

    |枚举值|含义|
    |-|-|
    |DEFAULT|使用默认初始化方式|
    |MPI|使用 MPI 初始化方式|
    |UNIQUEID|使用唯一 ID 初始化方式；支持多实例初始化|

14. **BufferDesc** 类 — 描述初始化时传入的一段本地设备缓冲区。

    ```python
    class BufferDesc:
        def __init__(self):
    ```

    |属性|方向|含义|
    |-|-|-|
    |addr|[in]|已有本地设备映射的起始地址，以整数表示。映射须保持有效直至初始化返回|
    |size|[in]|映射大小，单位为字节，须非零且满足分配粒度|
    |optional_attr|[in]|``BufferOptionalAttr`` 对象或 ``None``，默认 ``None``。描述符保留对该对象的引用|

    每个描述符使用当前设备上一份独立的 pinned HBM 物理分配（``ACL_HBM_MEM_HUGE`` 或 ``ACL_HBM_MEM_HUGE1G``）。地址区间不得重叠，同一份物理分配不能拆成多个描述符。每段的基址、大小及按顺序累计的堆内偏移，均须按该分配的最小粒度对齐。

    ``BufferDesc`` 用于描述初始化输入。``shmem.core.Buffer`` 表示对称内存缓冲区。

15. **BufferOptionalAttr** 类 — 用户缓冲区的可选内存句柄。

    ```python
    class BufferOptionalAttr:
        def __init__(self):
    ```

    |属性|方向|含义|
    |-|-|-|
    |mem_handle|[in]|物理内存句柄值，以整数表示，默认 0。显式提供的句柄须保持有效直至 SHMEM 销毁完成|
    |fabric_handle|[in]|Runtime fabric 句柄的存储地址，以整数表示，默认 0。该存储须保持有效直至初始化返回|

    每个非零句柄都须标识支撑本描述符整个 ``[addr, addr + size)`` 区间的同一份物理分配。调用者负责核对句柄与地址的对应关系，库不校验该对应关系。

    外部映射和句柄由调用者管理。绑定复制描述符和可选属性，并将原生保留字段置零。

16. **NetLayer** 枚举类 — QP 网络层策略，可通过 `shmem.NetLayer` 使用。

    |枚举值|数值|含义|
    |-|-|-|
    |LAYER_0|0|MESH|
    |LAYER_1|1|CLOS，包括原始拓扑 layer 0 的 CLOS 路由|
    |LAYER_2 / LAYER_3|2 / 3|预留，当前 setter 不支持|
    |DEFAULT|0xFFFFFFFF|清除该 QP 的显式策略，恢复默认选路|

## Python 接口约束与限制

- ``buffer`` / ``calloc`` / ``align`` / ``free``、``barrier`` / ``sync`` 及初始化、销毁均含集合语义；所有参与 PE 必须以相同参数和相同顺序调用。测试应使用 ``torchrun``，并设置外部超时以发现失配或死锁。
- ``barrier`` 只完成 Host 发起的通信操作；若要从 Host 等待 NPU 发起的操作，需要同步相应 ACL Stream，或使用 stream 版本的 barrier。
- stream 接口只将操作排入流，不隐式同步。高层接口拒绝 bool、负数和非整数；``0`` 表示默认流。非零 stream 整数必须指向调用期间仍有效的 ACL stream。
- 公开 ``Buffer`` 拒绝零地址、bool、负值以及超过当前平台地址或长度上限的参数。带实例归属的 Buffer 只能在其分配实例处用于 peer 地址换算、RMA/Signal 和释放；跨实例调用引发 ``AclshmemInvalid``。
- ``handle_wait`` 的参与范围由 Handle 绑定的 team 决定；所有 team 成员必须以匹配顺序参与。该操作只入流，须同步相应 stream 后才能观测完成。
- stream RMA 的具体传输路径由初始化配置、目标 PE 和运行时能力共同决定；调用者不应依赖某次调用选择的具体引擎。``signal_wait`` 等待本地地址，不提供远程等待语义。
- 多实例当前最多 255 个，高层接口及对应低层入口均只接受 0 到 254 范围内的非 bool ``instance_id``；单实例 heap 上限 128GB；非 0 实例仅保留 world team，team split/translate/get_config 等高级 team 操作不支持。
- `HOST_SIDE` 对称堆须使用 `-cann` 构建。所有 PE 在初始化时选择同一后端，首次分配时建堆。若无可用后端，分配时高层接口抛出 `AclshmemError`。
  - **Fabric VMM** 要求平台支持 Host DRAM 映射。两个后端均已构建时，若链路查询全部失败或查询成功的 PE 均为 HCCS 或 UB，则沿用 VMM。
  - **PCIe HostRegister** 仅支持 Ascend 950PR，要求 CANN Toolkit 9.1 及以上、Linux 5.11 及以上，限默认实例和 SHMEM 自管堆。所有 PE 须使用 PCIe 链路、支持 AIV 映射且堆大小一致。
  - **PCIe 集合调用**所有 PE 须按相同顺序调用分配和释放接口，分配大小、元素个数和对齐参数须一致。Debug 构建会跨 PE 核对分配参数和释放偏移。Release 构建中，参数不一致、非法释放或部分 PE 传入空指针可能导致阻塞或破坏堆的对称性。
  - **PCIe 对齐**要求 `alignment` 为正的 2 的幂，最大为 4096 字节。若所有 PE 均传入 8192，`aclshmemx_align` 返回 `0`，`align` 抛出 `AclshmemError`。
  - **PCIe 搬运**仅支持使用返回的设备侧别名在同一共享池内执行显式 AIV MTE 操作。分组和容器配置见[样例部署要求](../../../examples/rma_d2h_demo/README.md#pcie-hostregister)。

## shmem API（Python 顶层封装）

初始化相关的低层接口也可从顶层调用，包括 ``aclshmemx_get_uniqueid``、``aclshmemx_init_attr``、``aclshmemx_init_attr_with_buffers``、``aclshmemx_get_buffer_ptr``、QP 配置和查询接口，以及 TLS 配置接口及其别名。``InitAttr``、``InitMode``、``OptionalAttr``、``UniqueId``、``BufferDesc``、``BufferOptionalAttr`` 和 ``NetLayer`` 也可从顶层导入。用法见本页相应的低层 API 条目。

以下 Tensor 接口由 ``shmem`` 包顶层提供，可直接通过 ``shmem.<接口名>`` 调用。它们负责对称内存中 Tensor 的创建、释放和元信息维护；调用者须遵守各条目说明的集合参与和生命周期约束。

### 对外接口

1. **aclshmem_create_tensor** — 在对称内存上分配指定形状和数据类型的 torch.Tensor。这是一个集合（collective）操作，底层调用 ``aclshmem_malloc``，所有 PE 必须以相同的顺序参与调用，且各 PE 分配的 shape/dtype（即等价的内存大小）必须相同，否则会破坏对称堆布局。

    ```python
    def aclshmem_create_tensor(shape, dtype: torch.dtype=torch.float32, device_id=0) -> torch.Tensor
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |shape|[in]|张量形状，如 ``(2, 3)``|
    |dtype|[in]|张量数据类型（``torch.dtype``），默认 ``torch.float32``|
    |device_id|[in]|NPU 设备编号，默认 0|
    |返回值|[out]|建立在对称内存上的 ``torch.Tensor``，分配失败引发异常|

2. **aclshmem_free_tensor** — 释放由 ``aclshmem_create_tensor`` 分配的张量所对应的对称内存。这是一个集合（collective）操作，底层调用 ``aclshmem_free``，所有 PE 必须以与分配时相同的顺序参与调用；释放完成后不得再访问该张量及其地址。

    ```python
    def aclshmem_free_tensor(tensor: torch.Tensor) -> None
    ```

    |参数/返回值|方向|含义|
    |-|-|-|
    |tensor|[in]|待释放的对称内存张量|
    |返回值|-|无返回值|
