# SHMEM编码规范

[English](../../en/developer_guide/coding_style.md)

本指南供SHMEM贡献者编写和检查代码时使用，覆盖C/C++接口、Python封装、示例、测试和文档。

提交前先检查公共接口和命名要求，再查看与本次改动有关的章节。新增Host公共接口必须同时提供Python支持；新增或修改的文档必须同时更新中英文版本。

所有新增代码应优先满足本指南。修改既有代码时，在不破坏源码兼容性、ABI兼容性和用户迁移路径的前提下逐步对齐。公共API、公共类型、公共宏和公共结构体字段一旦发布，不应随意改名、改变参数含义、改变返回码语义或改变同步完成语义。

> 本指南的约束对象是SHMEM仓（`include/`、`src/`、`examples/`、`tests/`、`tools/`、`scripts/`及对外文档中的代码片段）。文中路径如无特殊说明均相对仓库根目录。

---

## 目标、命名总表与硬性约束

### 目标

本指南的核心目标是明确SHMEM对外接口边界，避免内部实现泄漏到用户可见区域。

对外API前缀规则：

- 标准接口使用`aclshmem_*`。
- 扩展接口使用`aclshmemx_*`。

明确禁止：

- 对外接口中出现`aclshmemi_*`。
- 对外数据结构中出现`aclshmemi_*`。
- 示例代码中调用`aclshmemi_*`。
- 用户文档中将`aclshmemi_*`描述为用户可依赖接口。
- 公共头文件中暴露`ACLSHMEMI_*`公共宏。

`aclshmemi_*`与`ACLSHMEMI_*`只能作为内部实现符号使用，且应限制在`src/`、内部测试或未安装的内部实现文件中。

### 命名规则总表

下表用于快速检查命名，详细说明见[命名规范](#命名规范)。

| 对象 | 规则 | 允许示例 | 禁止或不推荐示例 |
|---|---|---|---|
| 标准公共函数 | `snake_case`，使用`aclshmem_*` | `aclshmem_malloc`, `aclshmem_putmem_nbi` | `aclshmemInit`, `shmem_put` |
| 扩展公共函数 | `snake_case`，使用`aclshmemx_*` | `aclshmemx_barrier_on_stream` | `aclshmemi_barrier_on_stream` |
| 内部函数 | `snake_case`，可使用`aclshmemi_*`，仅限内部实现 | `aclshmemi_prepare_and_post_rma` | 出现在`include/**`或`examples/**`中 |
| 公共类型 | `snake_case` + `_t`，使用`aclshmem_*_t`或`aclshmemx_*_t` | `aclshmem_team_t`, `aclshmemx_init_attr_t` | `aclshmemi_context_t` |
| 公共结构体/联合体 | `snake_case` + `_t`，字段使用`snake_case` | `aclshmem_handle_t` | 字段类型暴露`aclshmemi_*` |
| 枚举类型 | `snake_case` + `_t` | `aclshmem_error_code_t` | `AclshmemErrorCode` |
| 公共枚举值 | 全大写下划线，使用`ACLSHMEM_*`或`ACLSHMEMX_*` | `ACLSHMEM_SUCCESS` | `SHMEM_SUCCESS`, `AclshmemSuccess` |
| 标准公共宏 | `ACLSHMEM_<模块/能力>_<语义名>` | `ACLSHMEM_MAX_TEAMS`, `ACLSHMEM_SYNCBIT_SIZE` | `CANN_SHMEM_TEAM_MAX_SIZE` |
| 扩展公共宏 | `ACLSHMEMX_<模块/能力>_<语义名>` | 新增扩展宏按该模板命名 | `SHMEMX_STREAM_MAX_EVENTS` |
| 内部宏 | `ACLSHMEMI_<模块/能力>_<语义名>`，仅限内部实现 | 内部实现文件中的`ACLSHMEMI_*` | 出现在公共头文件中 |
| 环境变量 | `SHMEM_<模块/能力>_<语义名>` | `SHMEM_LOG_LEVEL`, `SHMEM_UID_SESSION_ID` | `ACLSHMEM_LOG_LEVEL` |
| 局部变量 | `snake_case` | `local_mem_size` | `localMemSize` |
| 布尔变量 | `is_` / `has_` / `can_`前缀 | `is_initialized`, `has_error` | `initialized`, `errorFlag` |
| 文件名 | `snake_case` | `shmem_host_rma.h` | `ShmemHostRma.h` |
| 头文件保护宏 | 全大写下划线，与文件路径对应 | `SHMEM_API_H`, `SHMEM_HOST_RMA_H` | `#pragma once`（不统一） |
| C++命名空间使用 | 公共头文件禁止全局`using namespace` | `std::vector<int>` | `using namespace std;` |
| Device侧防御性检查 | 非必要兜底检查只允许在debug模式 | 使用项目已引入的统一debug check机制 | release热路径中反复`if (ptr == NULL) return;` |

### 硬性约束

#### include目录约束

新增或修改的`include/**`不得引入任何`aclshmemi_*`接口或数据结构。

该规则覆盖以下路径（含未来新增的类似目录）：

- `include/*.h`
- `include/host/**/*.h`
- `include/device/**/*.h`
- `include/host_device/**/*.h`
- `include/internal/**/*.h`
- `include/detail/**/*.h`
- `include/private/**/*.h`

不允许通过新增`include/internal`、`include/detail`、`include/private`等目录规避公共头文件检查。只要位于`include/**`下，就视为用户可见头文件。历史兼容别名应按兼容性策略逐步清理，但不得作为新增代码的依据。

#### 样例约束

新增或修改的`examples/**`只允许使用对外API。

示例代码不得：

- 调用`aclshmemi_*`。
- 声明或依赖`aclshmemi_*`数据结构。
- 使用`ACLSHMEMI_*`宏。
- 包含内部头文件。
- 依赖未文档化环境变量。
- 依赖内部调试入口。
- 依赖内部allocator、内部transport或内部同步实现。

示例代码必须展示推荐用法，包括初始化、错误处理、通信完成和资源释放流程。

#### 宏定义约束

公共头文件中的宏定义使用：

- `ACLSHMEM_<模块/能力>_<语义名>`
- `ACLSHMEMX_<模块/能力>_<语义名>`

内部宏定义使用：

- `ACLSHMEMI_<模块/能力>_<语义名>`

约束：

- `ACLSHMEM_*`用于标准公共能力。
- `ACLSHMEMX_*`用于扩展公共能力。
- `ACLSHMEMI_*`只能用于内部实现。
- `ACLSHMEMI_*`不得作为公共宏出现在`include/**`中。
- `ACLSHMEMI_*`不得出现在`examples/**`推荐用法中。
- `ACLSHMEMI_*`不得作为用户文档中的可依赖宏。

现有公共宏可参考`ACLSHMEM_MAX_TEAMS`、`ACLSHMEM_SYNCBIT_SIZE`等命名形态。新增扩展公共宏使用`ACLSHMEMX_*`模板命名；新增内部宏使用`ACLSHMEMI_*`模板命名，并限制在内部实现文件中。

#### 环境变量约束

SHMEM环境变量使用`SHMEM_*`前缀，不使用`ACLSHMEM_*`。

推荐：

```bash
SHMEM_LOG_LEVEL=INFO
SHMEM_UID_SESSION_ID=127.0.0.1:8899
SHMEM_CYCLE_PROF_PE=0
```

不推荐：

```bash
ACLSHMEM_LOG_LEVEL=INFO
ACLSHMEM_UID_SESSION_ID=127.0.0.1:8899
```

环境变量属于运行时配置，不属于C API符号体系。API、类型、枚举和宏使用`aclshmem_*`、`aclshmemx_*`、`ACLSHMEM_*`、`ACLSHMEMX_*`；环境变量使用`SHMEM_*`。

#### 内存对齐约束

SHMEM通信路径中的内存必须满足对应场景的对齐要求。

涉及以下对象时，必须明确对齐粒度、分配来源、生命周期和失败处理：

- 对称内存。
- Device内存。
- Host锁页内存。
- UB workspace。
- LocalTensor。
- signal、sync、flag、doorbell、notify等同步对象。
- 跨PE访问的共享元数据。
- 通信缓冲区和传输引擎workspace。

不得只写“按cache line对齐”或“按硬件要求对齐”这类泛化描述。

#### 内存检测约束

对于非`aclrt`申请的地址，如果该地址会进入SHMEM通信路径、Device访问路径或跨PE内存访问路径，新增代码必须评估内存检测工具（msSanitizer）的支持范围，并通过插桩编译和工具拉起验证。

重点检查场景包括：

- `malloc` / `calloc` / `realloc`申请的Host地址。
- `new` / `new[]`申请的Host地址。
- `mmap`或其他系统接口申请的地址。
- 项目自定义allocator返回的地址。
- 非`aclrtMalloc`、`aclrtMallocHost`等`aclrt`接口申请，但后续会被通信或Device访问的地址。

要求：

- 非`aclrt`地址进入异步通信、RMA、DMA或Device访问路径的新增逻辑，应纳入msSanitizer验证范围。
- 提交PR前，应使用msSanitizer拉起本地测试，覆盖新增或修改的内存路径。

#### Device侧检查约束

能在Host入口或kernel启动前完成的参数、状态和能力检查，应在那里完成。Device release热路径保留实现功能所需的分支，防御性检查放在debug模式。

新增Device分支时，说明它是否影响功能正确性，以及为何不能提前检查。具体要求见 [Device侧release/debug检查边界](#device侧releasedebug检查边界)。

#### 命名空间约束

公共头文件、样例的公共头文件以及供用户复制的头文件片段，禁止全局`using namespace`。`.cpp`文件也优先使用完整名称或函数内的局部别名，具体示例见[命名空间](#命名空间)。

### 整体规范

1. 对外接口稳定优先。公开头文件中的函数、类型、宏、枚举值和结构体字段会被用户代码直接依赖，新增或修改前必须考虑兼容性。

2. 内部实现不得外露。内部前缀、内部类型、内部文件路径、内部调试入口和实验能力不应出现在公共头文件、示例代码和用户文档中。

3. `include/**`全部按用户可见区域处理。即使目录名包含`internal`、`detail`或`private`，也不得在其中放置`aclshmemi_*`对外接口或数据结构。

4. 示例只展示推荐用法。示例代码应使用正式发布的公共API，不依赖内部符号、内部头文件或未文档化环境变量。

5. Host API与Device API边界清晰。Host侧资源管理、初始化、同步和任务下发，与Device侧远端访存、数据搬运、原子和同步操作，应在命名、注释、头文件路径和执行域说明中保持区分。

6. Device侧release路径保持轻量。能在Host侧完成的参数检查、状态检查、能力检查，不应在Device热路径中重复兜底。Device侧防御性`if-else`检查默认只在debug模式开启。

7. 异步语义必须写清楚。提交成功、入队成功、本地完成、远端可见和通信完成是不同概念，接口注释、示例和测试必须区分。

8. 内存与对齐要求必须具体。涉及对称内存、Device内存、Host锁页内存、UB workspace、cache line或page的代码，必须说明分配来源、对齐粒度、单位、生命周期和失败处理。

9. 非`aclrt`申请且会进入通信或Device访问路径的内存，必须纳入msSanitizer验证范围。

10. 环境变量使用`SHMEM_*`前缀，不使用`ACLSHMEM_*`。

11. 公共头文件不得污染用户命名空间。禁止全局`using namespace`。

12. 最小必要抽象。新增封装应服务于稳定ABI、跨模块复用、清晰边界或可测试性，不为局部代码制造额外层级。

---

## 适用范围

本指南适用于SHMEM仓中的C/C++代码、公共头文件、示例代码、测试代码和对外文档中的代码片段。

重点约束包括：

- 对外API、对外类型、公共宏和公共枚举值的命名。
- `include/`与`src/`的边界。
- Host API与Device API的声明、注释和执行域说明。
- Device侧release/debug检查边界。
- 环境变量命名。
- C++命名空间使用。
- 错误码、日志、资源释放和失败路径处理。
- 异步提交、stream入队、本地完成、远端可见和通信完成语义。
- 对称内存、AscendCL内存、Ascend C LocalTensor/UB、cache line和page对齐。
- msSanitizer内存检测。
- 示例代码和CI风格检查。

Python封装（`src/host/python_wrapper/`、`src/python/`）遵循PEP 8，使用4个空格缩进和120列行宽。接口命名沿用所属模块的现有约定。新增Host接口及公开类型的Python支持要求见[Host接口的Python支持](#host接口的python支持)。

---

## 文件组织

### 目录边界

SHMEM仓目录布局如下：

- `include/`：公共声明，面向用户安装和引用。
- `include/host/`：Host侧公共声明。
- `include/device/`：Device侧公共声明。
- `include/host_device/`：Host与Device共用的公共类型、宏和声明。
- `src/`：实现文件和内部实现细节。
- `examples/`：推荐用法示例，只使用公共API。
- `tests/`：单元测试、系统测试、回归测试和性能测试。
- `docs/`：用户文档、开发文档和说明材料。
- `scripts/`、`tools/`：构建、检查、生成和辅助工具。

`include/**`全部视为用户可见区域。不得将内部接口、内部数据结构或内部宏放入`include/internal`、`include/detail`、`include/private`等目录。

公共入口头文件`include/shmem.h`只聚合稳定头文件，不直接或间接导出内部实现符号。

### 头文件与实现文件

- 公共C/C++声明优先使用`.h`。
- C++实现使用`.cpp`。
- Device侧模板或内联实现可使用`.hpp`，但应放在明确的实现边界内（如`src/**/*.hpp`），不作为用户稳定ABI承诺。
- 头文件应保持自包含：用户包含任一公共头文件时，不应依赖额外的隐式include顺序。
- 新增头文件使用include guard，见[头文件保护宏](#头文件保护宏)。
- 公共头文件不得include `src/`下的文件。
- 示例代码和用户文档中的代码片段不得include内部头文件。
- 公共头文件中不得定义非`inline`的函数实体或非`constexpr`的全局对象，避免ODR和重复定义问题。
- 公共头文件应避免引入不必要的重量级依赖；可前置声明时优先前置声明。
- 公共头文件禁止全局`using namespace`。

### 版权头

新增源码文件必须添加版权头。许可正文以仓库 [OAT.xml](../../../OAT.xml) 的CANN 2.0模板为准，不得缩写、改词或改动标点。C/C++和头文件使用块注释；Python、Shell、CMake等支持行注释的文件使用`#`注释。

C/C++/头文件模板：

```c
/**
 * Copyright (c) <year> <copyright owner>.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
```

Python、Shell、CMake文件模板：

```bash
# Copyright (c) <year> <copyright owner>.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
```

说明：

- `<year>`填新文件的创建年份，`<copyright owner>`填实际版权持有人；提交前替换这两个占位项。
- 修改已有文件时，保留原有年份和署名，不因格式调整或补全许可正文而批量重置。
- 脚本的shebang必须保留在第一行；已有Python编码声明保留在合法位置，版权头放在其后。
- 公共头文件的版权头使用已有的Doxygen `@cond IGNORE_COPYRIGHT` / `@endcond`包裹时，保留这两个标记。
- Markdown、RST、`VERSION`等文件是否需要源码版权头，以`OAT.xml`的豁免配置为准。不要给纯值文件添加会影响读取的注释。

### 头文件保护宏

新增头文件使用include guard（`#ifndef` / `#define` / `#endif`），命名与文件路径对应的全大写下划线形式，不使用`#pragma once`，以保持全仓一致。

```c
#ifndef SHMEM_HOST_RMA_H
#define SHMEM_HOST_RMA_H

/* ... declarations ... */

#endif // SHMEM_HOST_RMA_H
```

命名规则：

- 宏名 = 文件路径去除扩展名，转大写，分隔符用`_`。
- 例：`include/host/data_plane/shmem_host_rma.h`在仓库中使用`SHMEM_HOST_RMA_H`。
- 入口头`include/shmem.h`使用`SHMEM_API_H`。

---

### 文档与中英文版本

文档写法参考《[CANN文档写作规范](https://gitcode.com/cann/community/blob/master/contributor/docs/document_writing_specs.md)》，本仓按下面的要求维护文档。

- 新增或修改用户文档、开发文档、贡献指南、API说明、样例及测试使用说明时，必须在同一个PR中提供对应的中文和英文版本。
- 两种语言中的接口行为、参数单位、默认值、限制、运行步骤、代码示例和警告必须一致。可以按语言习惯调整句子，不能省略影响使用的条件。
- 每份正文提供另一种语言的链接；发布平台对手册索引格式另有规定时，语言切换放在上层入口或导航控件中。只有文件存在或标题已翻译，不算完成双语更新；API自动生成页面也要检查生成后的说明文字，不能用相同的英文正文充当中文版本。
- 手册中的Markdown文档放在`docs/zh/`和`docs/en/`，两边的相对路径和文件名保持对应；在线手册的API参考页放在`docs/sphinx/`。Sphinx配置文件和手册入口分别为`docs/conf.py`和`docs/index.rst`。与样例、测试代码放在一起的少量说明，可使用中文无后缀、英文`_en`后缀的方式。
- `user_guide/`说明怎样使用SHMEM；`developer_guide/`说明怎样修改、测试和维护SHMEM；`api/`保存可直接阅读的Markdown接口说明。
- 普通文档采用小写英文单词和下划线命名，名称应说明内容，优先控制在50个字符以内。中英文README放在同一目录时，中文文件命名为`README.md`，英文文件命名为`README_en.md`；API参考页可按实际接口或类名命名，正文中的API名称、命令和工具规定的文件名保持原样。
- 新增Markdown格式的API参考文档时，每个API或类单独使用一个文件。按组件或语言分类时，分别放入对应子目录，在上层的`api/README.md`中提供入口。
- 迁移现有文档时，保留中英文各一份的Python接口参考`api/python.md`。Host和Device接口参考由Doxygen和Sphinx根据公开头文件和`docs/sphinx/`下的RST文件生成。修改这些接口的说明时，更新对应的源文件并重新构建手册。
- Markdown使用UTF-8编码，不带BOM。标题逐级组织，建议不超过四级，不手工添加章节序号。仅移动文件或修正链接时，保留已有标题编号，避免旧书签失效。重写相关章节时去掉编号，并在同一PR中更新中英文引用，核对章节链接。
- 用目录索引安排阅读顺序，目录名和文件名不加`01_install`这样的序号。版本号、接口名中的数字保留。需要显示章节编号时，由Sphinx等工具自动生成。引用其他章节时使用标题和链接。安装步骤等有先后顺序的操作可以使用有序列表。
- 文档总入口为`docs/README.md`和`docs/README_en.md`。`docs/zh/`和`docs/en/`已按语言分开，两种语言的目录和各分类目录都用`README.md`作为入口，方便读者打开目录时直接查看索引。索引只链接已有内容，不为尚未编写的内容建立空白占位页。
- 新增、移动、重命名或删除文档时，在同一个PR中更新中英文分类索引和相关链接。分类入口变化时，同时更新语言目录和文档总入口。README只用于仓库导航。在线中文手册的目录由`docs/index.rst`维护，每个主题只列一次。提供中英文版本时，中文目录只列中文版。提交前检查两种语言的仓库链接和在线手册的侧边栏。
- 发布到昇腾社区的产品手册还必须遵守社区规范的“产品文档增量规范”。手册索引只保留一级标题和目录项；同一索引不重复链接同一个Markdown文件，嵌套目录按社区格式标识，最多五级，建议不超过四级。
- 新增或移动的图片使用PNG或JPG格式，放在`docs/`下。图片直接由Git保存，按内容命名，使用相对路径引用。
- `docs/zh/`和`docs/en/`中的文档将配图放在文档同级的`figures/`目录。仓库根目录下的文档将配图放在`docs/figures/`，样例README的配图放在`docs/figures/examples/<样例名>/`。根目录文档和样例的中英文版本共用同一张图时，只保存一份。若图中文字等内容不同，在对应的配图目录下用`zh/`和`en/`区分。
- 中文与英文、中文与数字、数值与单位之间不加空格；中文行文使用中文标点。代码、路径、URL、取值范围和数学表达式保留原有语法。表格不超过九列，单元格不留空；代码块标明语言，链接使用有含义的文字并检查目标和章节锚点。
- 说明前置条件、具体操作、预期结果和错误处理。示例中写清何时等待通信完成，以及何时可以复用或释放内存。
- 使用已有术语，首次出现的缩写给出全称或解释。少用长句，不自造需要读者另行学习的简称。对“线程安全”“远端可见”等要求，要写出调用者实际需要遵守的条件。
- 区分完整程序和说明步骤的代码片段。完整程序必须能按给出的命令运行；片段注明省略了哪些准备步骤，不把未定义变量或伪代码当成可直接运行的例子。

移动或拆分已有文档时，同时更新导航、图片路径和所有引用，并检查中英文内容是否对应。自动生成的页面应修改其来源后重新生成，不直接编辑构建产物。普通功能改动只处理相关文档，避免移动无关文件。

---

## 命名规范

### 公共API前缀

SHMEM公共API分为标准接口和扩展接口：

- 标准接口使用`aclshmem_*`。
- 扩展接口使用`aclshmemx_*`。
- 内部实现可使用`aclshmemi_*`，但只能存在于内部实现范围内。

公共头文件、示例代码和用户使用文档中不得出现`aclshmemi_*`作为用户可调用接口或用户可依赖类型。

不得通过以下方式规避：

```c
/* 不允许 */
typedef struct aclshmemi_context aclshmem_context_t;

/* 不允许 */
#define aclshmem_create_context aclshmemi_create_context

/* 不允许 */
static inline int aclshmem_do_something(...)
{
    return aclshmemi_do_something(...);
}
```

### 宏定义命名

新增宏定义应区分公共可见范围和内部实现范围。

公共标准宏使用：

```c
ACLSHMEM_<模块/能力>_<语义名>
```

公共扩展宏使用：

```c
ACLSHMEMX_<模块/能力>_<语义名>
```

内部宏使用：

```c
ACLSHMEMI_<模块/能力>_<语义名>
```

要求：

- 公共头文件中的新增公共宏使用`ACLSHMEM_*`或`ACLSHMEMX_*`。
- 内部新增宏使用`ACLSHMEMI_*`。
- `ACLSHMEMI_*`不得出现在`include/**`中。
- `ACLSHMEMI_*`不得出现在`examples/**`推荐用法中。
- 公共宏和内部宏均使用全大写下划线，不使用驼峰或无项目前缀命名。
- 仅供内部实现使用的调试开关、路径宏、传输细节宏不得放入公共头文件。
- 本规则强制约束增量宏定义。存量兼容宏若已完成整改，应从公共头文件、示例和用户文档中移除。

现有公共宏可参考`ACLSHMEM_MAX_TEAMS`、`ACLSHMEM_SYNCBIT_SIZE`等命名形态。新增宏示例不应使用仓库中不存在的具体名称伪装成可用接口；需要说明命名规则时，使用`ACLSHMEM_<模块/能力>_<语义名>`、`ACLSHMEMX_<模块/能力>_<语义名>`、`ACLSHMEMI_<模块/能力>_<语义名>`这类模板表达。

### 环境变量命名

环境变量使用`SHMEM_*`前缀。

推荐：

```bash
SHMEM_LOG_LEVEL=INFO
SHMEM_UID_SESSION_ID=127.0.0.1:8899
SHMEM_CYCLE_PROF_PE=0
```

不推荐：

```bash
ACLSHMEM_LOG_LEVEL=INFO
ACLSHMEM_UID_SESSION_ID=127.0.0.1:8899
```

环境变量新增要求：

- 使用`SHMEM_*`前缀。
- 名称使用全大写下划线。
- 不使用驼峰。
- 不使用`ACLSHMEM_*`。
- 不使用内部实现前缀。
- 必须在用户文档中说明默认值、取值范围、单位和生效时机。
- 涉及性能、内存大小、传输路径或调试行为的环境变量必须说明兼容性和安全影响。

示例说明格式：

```markdown
### SHMEM_LOG_LEVEL

Controls SHMEM runtime log level.

Values:
- ERROR
- WARN
- INFO
- DEBUG

Default: WARN.
Effective time: read during SHMEM initialization, for example
`aclshmemx_init_attr`.
```

### 标准接口与扩展接口

标准接口`aclshmem_*`用于稳定、通用、跨平台的SHMEM能力，例如：

- 初始化、结束和基础信息查询。
- 对称内存管理。
- PE和team查询。
- RMA、原子、同步和信号操作。

扩展接口`aclshmemx_*`用于平台相关、执行域相关或增强能力，例如：

- stream语义接口。
- block / warp / vector / AIV / AIC等设备线程域接口。
- 特定传输引擎配置或优化接口。
- 非标准初始化和上下文扩展接口。
- 依赖特定芯片、特定CANN版本或实验能力的接口。

新增接口时，如果能力属于通用SHMEM语义，优先设计为`aclshmem_*`；如果能力依赖特定执行模型、后端、stream、传输引擎或实验性扩展，应设计为`aclshmemx_*`。

---

## C/C++格式与命名空间

SHMEM C/C++代码采用Google C++风格的基本约束，并结合项目既有习惯。仓库根目录提供`.clang-format`，以仓库配置为准；新增代码不应通过手工排版对抗clang-format。

`.clang-format`关键配置：

- `BasedOnStyle: Google`
- `ColumnLimit: 120`
- `IndentWidth: 4`，`UseTab: Never`
- `PointerAlignment: Left`（星号靠近类型，例如`int* ptr`）
- `BreakBeforeBraces: Custom`，`AfterFunction: true`（函数左大括号换行，其余紧凑）
- `SortIncludes: false`（include顺序由开发者按语义组织，不强制字母序）

基本要求：

- 缩进使用4个空格。
- 单行不超过120列。
- 指针声明写成`int* ptr`，以`.clang-format`的输出为准。
- 函数名、变量名、文件名使用`snake_case`。
- 枚举值、公共宏和公共常量使用全大写下划线。
- 不使用tab。
- 函数参数较多时按语义分组换行，避免强行挤在一行。
- 有意未使用的参数应按项目既有方式显式标记，例如使用`(void)param;`。
- 确需例外时应先讨论是否调整格式配置。

示例：

```c
ACLSHMEM_HOST_API void aclshmemx_putmem_on_stream(
    void* dst,
    void* src,
    size_t elem_size,
    int32_t pe,
    aclrtStream stream);
```

### 命名空间

公共头文件中禁止使用：

```cpp
using namespace std;
```

不推荐：

```cpp
// public header
using namespace std;

class Foo {
public:
    vector<int> values;
};
```

推荐：

```cpp
// public header
class Foo {
public:
    std::vector<int> values;
};
```

源文件中也应避免文件级`using namespace`。

不推荐：

```cpp
using namespace std;

void foo()
{
    vector<int> values;
}
```

推荐：

```cpp
void foo()
{
    std::vector<int> values;
}
```

允许函数内部局部命名空间别名：

```cpp
void create_endpoint()
{
    namespace local_alias = fully::qualified::namespace_name;
    local_alias::Endpoint endpoint;
}
```

---

## 公共类型与ABI

API（Application Programming Interface，应用编程接口）规定用户可调用的函数和类型。ABI（Application Binary Interface，应用二进制接口）还包括导出符号、调用方式和结构体布局。修改公共类型时，两者都要检查。

### 公共类型要求

- 类型名使用`aclshmem_*_t`或`aclshmemx_*_t`。
- 枚举值使用`ACLSHMEM_*`或`ACLSHMEMX_*`。
- 公共结构体字段使用`snake_case`。
- 公共结构体字段应有注释，说明用途、生命周期、单位和合法范围。
- 面向ABI的结构体建议包含`version`、`size`或等价版本字段。
- 对外结构体新增字段时优先尾部追加，不重排已有字段。
- 尾部追加字段不自动保证ABI兼容。实现必须识别调用方的版本和结构体大小，不能读取旧结构体中不存在的字段；新增字段的默认值和保留字段的处理方式必须写清楚。
- 公开结构体、枚举、常量或句柄的新增和变更，必须同步更新Python表示、默认值、参数转换和文档，并检查旧的Python调用方式是否仍可使用。
- 指针字段必须说明所有权、是否可为空、是否要求对称内存、是否要求对齐。
- enum字段必须说明非法值处理方式。
- 结构体初始化应提供初始化宏、初始化函数或明确的零初始化约定。
- 公共数据结构中不得出现`aclshmemi_*`字段类型、内部句柄或内部上下文指针。

使用公共头文件中的真实类型，不在规范或示例中重新定义一份结构体。以下片段假定已经取得`rank`、`nranks`和所需的`heap_size`：

```cpp
aclshmemx_init_attr_t attributes{};
attributes.my_pe = rank;
attributes.n_pes = nranks;
attributes.local_mem_size = heap_size;
```

其余初始化参数按所选bootstrap方式填写。保留类型默认初始化写入的`option_attr.version`和`timeout_config.struct_size`，保留字段保持为零。不要重新赋值整个`option_attr`而覆盖版本信息；当前完整布局见[公开类型定义](../../../include/host/shmem_host_def.h)。

### 内部类型要求

内部类型不得成为用户需要声明、传入、保存或解释的对象。

不允许：

```c
typedef struct aclshmemi_context aclshmem_context_t;
```

确有必要暴露状态或句柄时，应封装成公共opaque类型。形式如下，该片段是命名模板，不是仓库现有接口：

```c
typedef struct <public_context>* <public_context_t>;
```

并在文档中明确：

- 创建接口。
- 销毁接口。
- 是否可复制。
- 是否可跨线程使用。
- 是否可跨PE使用。
- finalize后是否失效。
- 失败后句柄是否有效。

用户不应依赖公共句柄的内部布局。句柄的创建、销毁、复制、并发访问和失效规则必须由公共API文档说明。

### 存量兼容策略

本节规则强制约束新增公共API、公共类型和公共宏。存量不符合规则的公共符号不得扩大使用范围。

确需保留的历史兼容符号，应满足：

- 不在新增代码中继续使用。
- 不在示例和新文档中推荐使用。
- 有明确替代接口。
- 有迁移说明。
- 有删除计划或兼容性说明。

若历史内部前缀符号已经完成整改，例如由`aclshmemi_*`迁移到`aclshmemx_*`，则公共头文件、示例和用户文档中不应再保留旧内部前缀别名。

---

## Host API与Device API

### Host API

Host API指由Host CPU调用的接口，负责初始化、配置、资源管理、同步和任务下发。

Host API应满足：

- 使用`ACLSHMEM_HOST_API`或项目统一导出宏。
- 命名使用`aclshmem_*`或`aclshmemx_*`。
- 注释中明确执行域为Host。
- 明确是否线程安全。
- 明确是否阻塞。
- 对异步提交接口说明完成条件。
- 对stream接口说明入队成功、本地完成和stream同步要求。
- 对分配、释放和查询接口说明特殊返回值。
- 对将进入Device路径的参数做必要合法性检查，避免Device release路径重复兜底。

Host API不强制全部返回`int`。规则如下：

- 管理类、配置类、提交类和新增功能类接口原则上返回`int`或`aclshmem_error_code_t`。
- 内存分配类接口可以返回指针，但必须明确失败返回`NULL`的语义。
- 释放类接口可以返回`void`，但必须明确空指针行为和调用前置条件。
- 查询类接口可以通过返回值或输出参数返回结果，但必须明确失败处理方式。
- C/C++公共接口不向调用方抛出C++异常。
- 公共API不返回未文档化的特殊值。

示例：

```c
ACLSHMEM_HOST_API int aclshmemx_init_attr(
    aclshmemx_bootstrap_t bootstrap_flags,
    aclshmemx_init_attr_t* attributes);
ACLSHMEM_HOST_API void* aclshmem_malloc(size_t size);
ACLSHMEM_HOST_API int aclshmem_finalize(void);
ACLSHMEM_HOST_API void aclshmem_free(void* ptr);
```

### Device API

Device API指在设备执行上下文中调用的接口，负责数据搬运、远端访存、原子和同步。

Device API应满足：

- 使用`ACLSHMEM_DEVICE`或项目统一device标记。
- 注释中明确调用域，例如device-only、block、warp、vector、AIV、AIC或host/device皆可。
- 不引入发布路径上的非必要runtime分支。
- 不依赖未文档化的编译宏组合。
- 对内存可见性、同步需求和线程域限制写清楚。
- 对传输引擎、芯片型号、CANN版本依赖写清楚。
- 对UB workspace、sync_id、event_id、notify地址等资源写清楚生命周期和复用规则。
- Device release路径不做非必要兜底检查。
- Device侧防御性`if-else`检查应放在debug模式。

Device API注释应明确：

- 支持的数据类型。
- 指针地址空间要求，例如global memory、UB、LocalTensor。
- 对称地址要求。
- PE参数合法范围。
- 是否同步返回。
- 是否需要`quiet`、`fence`、`barrier`、`sync`或engine-specific quiet。
- 并发限制，例如同一PE、同一remote address、同一sync_id是否支持并发。
- 使用不支持类型、平台或线程域时的行为。
- 哪些错误应由Host侧检查，哪些debug检查仅在Device debug模式启用。

### Device侧release/debug检查边界

Device侧代码应区分三类分支。

| 类型 | release路径是否允许 | 说明 |
|---|---:|---|
| 业务语义分支 | 允许 | 例如按线程域、数据类型、传输引擎选择不同实现 |
| 编译期能力分派 | 允许 | 例如`#if`、`if constexpr`、模板特化 |
| 防御性参数检查 | 默认不允许 | 应放入debug模式或Host侧检查 |
| 状态兜底检查 | 默认不允许 | 应在Host侧、初始化阶段或提交阶段处理 |
| 慢路径fallback | 默认不允许 | 除非已证明是必要语义且有性能评估 |
| 平台兼容fallback | 默认不允许 | 应在Host侧能力查询或初始化阶段处理 |

Device release路径不推荐：

```c
if (ptr == NULL) {
    return;
}

if (!is_supported_engine(engine)) {
    fallback_to_other_engine(...);
}

if (!is_aligned(ptr, 32)) {
    slow_path(...);
}
```

Device debug路径应通过项目已发布的统一检查机制覆盖空指针、对齐、PE合法性等防御性条件。对外规范不预置具体debug宏名。

Device侧检查宏要求：

- 若宏位于公共头文件，使用`ACLSHMEM_*`或`ACLSHMEMX_*`前缀。
- 若宏只位于内部实现文件，使用`ACLSHMEMI_*`前缀。
- debug check在release编译中必须为空实现或被编译器完全优化掉。
- debug check不得改变release行为。
- debug check不得引入用户可依赖的错误返回语义。

---

### Host接口的Python支持

新增C/C++ Host公共API时，必须在同一个PR中提供可用的Python版本。为这些接口新增或扩展的公开结构体、枚举、常量、配置字段和句柄也在此要求内。

提交内容必须包括：

- `src/host/python_wrapper/`中的原生绑定，以及需要的参数检查和数据转换。
- `src/python/shmem/`中相应的公开入口和导出项。沿用所属模块的约定，让用户能从`shmem`或`shmem.core`调用；仅注册一个未导出的内部绑定不算完成。
- 参数的单位、范围、默认值、允许为空的条件，以及资源的创建、复用和释放方式。
- 与Host API对应的实例选择、线程限制、异步提交、通信完成和远端可见条件。耗时调用释放GIL时，保证参数和资源在调用期间仍然有效；回调使用Python对象前取得GIL。GIL是Python的全局解释器锁。
- C/C++返回码与Python返回值或异常的对应关系。沿用已有封装的错误处理方式，不让C++异常越过C接口边界。
- 配套的中英文API说明、调用示例和测试。至少检查公开入口能否导入、有效参数能否传入原生调用、非法参数怎样报错、资源能否正确释放。异步接口还要检查等待和资源复用过程。

Python对象中的字段必须实际传给原生接口，不能只添加一个不会被读取的属性。Python绑定检查与C/C++ ABI检查分别执行；绑定可用不代表结构体布局兼容。

---

## API注释

公共API使用Doxygen风格注释。新增或修改公共API时，注释至少包含：

- `@brief`：一句话说明接口行为。
- 参数说明：每个参数标注`[in]`、`[out]`或`[in,out]`。
- 返回值：说明成功值和失败错误码。
- 执行域：Host、Device、stream、block、warp、vector、AIV或AIC。
- 阻塞语义：blocking、non-blocking、入队或异步提交。
- 完成条件：何时本地缓冲区可复用、何时远端可见、用哪个接口等待，以及等待覆盖哪个实例、stream或Device执行范围。需要远端PE配合时，另外说明协调步骤。
- 线程安全：是否可并发调用，是否要求外部串行化。
- 内存要求：是否要求对称内存、地址空间、对齐、大小单位和生命周期。
- Device检查边界：哪些合法性由Host侧保证，哪些debug检查仅在debug模式启用。
- 失败行为：失败后输出参数、句柄、stream任务和内存状态是否有效。

注释中避免重复代码字面含义。例如不要把`count`注释成 "the count"。应说明单位、范围和行为影响。

推荐模板：

```c
/**
 * @brief Submit a non-blocking put operation to a remote PE.
 *
 * @param[in] dst Destination symmetric address on the remote PE. Must not be NULL.
 * @param[in] src Source buffer on the local PE. Must not be NULL.
 * @param[in] elem_size Number of bytes to transfer.
 * @param[in] pe Remote PE number. Must be in the valid PE range.
 *
 * @note Address requirements: dst points to symmetric memory on pe. src is
 *       used as supplied and may be any valid local device GM buffer.
 * @note RDMA-enabled configuration: If initialization enables RDMA by setting
 *       ACLSHMEM_DATA_OP_ROCE, complete transfer ranges for both operands must
 *       remain within their respective symmetric memory allocations. Runtime
 *       dispatch may select RDMA
 *       for the target PE; callers need not determine the per-operation engine.
 * @note Execution domain: Host.
 * @note Blocking semantics: non-blocking. Returning from this void API only
 *       means the submission path has returned; it is not a completion signal.
 * @note Completion: for work ordered on the library-managed default stream,
 *       call aclshmem_quiet() before reusing the source buffer. It does not
 *       cover independent work on another stream or work issued by Device code.
 *       A receiving PE must coordinate with the sender before reading or
 *       releasing its destination buffer. sync and fence do not replace quiet.
 * @note Failure behavior: this existing API does not return a status code.
 *       Implementations must document diagnostics and error propagation
 *       through the established project mechanism.
 * @note Thread safety: serialize Host instance selection and submission across
 *       threads, and follow the queue ownership rules of the selected engine.
 */
ACLSHMEM_HOST_API void aclshmem_putmem_nbi(void* dst, void* src, size_t elem_size, int32_t pe);
```

Device API注释示例：

```c
/**
 * @brief Put data from the current device execution context to a remote PE.
 *
 * @param[in] dst Destination symmetric address on the remote PE.
 * @param[in] src Source address in device global memory.
 * @param[in] size Number of bytes to transfer.
 * @param[in] pe Remote PE number.
 *
 * @note Address requirements: dst points to symmetric memory on pe. src is
 *       used as supplied and may be any valid address in device global memory.
 * @note RDMA-enabled configuration: If initialization enables RDMA by setting
 *       ACLSHMEM_DATA_OP_ROCE, complete transfer ranges for both operands must
 *       remain within their respective symmetric memory allocations. Runtime
 *       dispatch may select RDMA
 *       for the target PE; callers need not determine the per-operation engine.
 * @note Execution domain: Device.
 * @note The caller must ensure that dst and src are non-NULL, properly aligned,
 *       and that pe is valid. These conditions may be checked only in debug
 *       builds. Release device code does not perform defensive fallback checks.
 * @note Completion: use the quiet or wait operation documented for this Device
 *       execution scope and engine. A Host wait does not automatically complete
 *       Device-issued work; sync and fence alone do not guarantee NBI completion.
 */
/* device-side public API declaration */
```

---

## 错误处理与日志

### 返回码

以下返回码规则适用于返回状态码的C/C++接口。分配、查询等接口按各自文档说明成功值和失败值。

- 成功返回`0`或`ACLSHMEM_SUCCESS`。
- 失败返回稳定的负值错误码，或返回文档明确的失败值。
- C/C++公共接口不向调用方抛出C++异常。Python封装按已有约定报告返回码或抛出Python异常，并说明对应关系。
- 公共API不返回未文档化的特殊值。
- 只有公开文档明确说明的底层错误码，才可以直接返回给调用者。

错误码应能区分下列原因：

- 参数错误：空指针、越界、非法枚举值、非法size、非法alignment。
- 状态错误：未初始化、重复初始化、finalize后调用、上下文不匹配。
- 资源错误：内存不足、句柄失效、sync_id不足、event不足、底层依赖不可用。
- 运行错误：超时、远端不可达、设备执行失败、stream提交失败。
- 能力错误：当前平台、芯片、CANN版本、传输引擎或后端不支持。
- 内部错误：不变量破坏或不应发生的状态，应记录日志并返回稳定错误码。

### 调用侧处理

调用有状态返回值的公共API后应检查返回值。失败路径应及时退出或进入统一错误处理逻辑，不应继续使用：

- 无效指针。
- 无效句柄。
- 无效team。
- 无效stream。
- 未完成初始化的上下文。
- 分配失败返回的`NULL`。
- 提交失败但仍假定存在的异步任务。

示例：

```c
int ret = aclshmemx_set_sdma_config(offset, ub_size, sync_id);
if (ret != ACLSHMEM_SUCCESS) {
    SHM_LOG_ERROR("aclshmemx_set_sdma_config failed, ret=" << ret);
    return ret;
}

void* buf = aclshmem_malloc(size);
if (buf == NULL) {
    SHM_LOG_ERROR("aclshmem_malloc failed, size=" << size);
    aclshmem_finalize();
    return ACLSHMEM_MALLOC_FAILED;
}
```

### 日志

- 对外日志应使用项目统一logger或logger回调。
- 错误日志应包含API名称、错误码和关键上下文。
- 日志不得泄漏敏感信息、密钥、用户数据内容、完整内存dump或未经脱敏的网络地址。
- 同一失败路径避免重复打印，防止日志噪声掩盖根因。
- 公共API默认不应输出大量INFO日志。
- 性能路径中的日志必须可关闭，或按日志级别控制。
- Device侧调试输出不得进入默认发布路径。
- Device侧release路径不得通过日志替代错误处理。
- 日志中的错误码必须与返回码一致，避免误导排障。

推荐格式：

```c
SHM_LOG_ERROR("aclshmem_team_split_strided failed, ret=" << ret
              << ", start=" << start
              << ", stride=" << stride
              << ", size=" << size);
```

---

## 异步与同步语义

带有`nbi`、`on_stream`或其他异步语义的接口必须明确：

- 成功返回是否仅表示提交成功。
- 成功返回是否表示任务已入队。
- 数据何时本地可复用。
- 远端数据何时可见。
- 用户需要调用哪个完成性接口。
- Host发起和Device发起的操作是否属于同一完成域。
- stream同步、device同步、SHMEM quiet、barrier、sync之间的关系。

### 必须区分的状态

| 状态 | 含义 |
|---|---|
| 提交成功 | API参数检查通过，任务已提交到运行时、内部队列或传输引擎 |
| 入队成功 | 任务已进入stream、SQ、WQ或engine队列 |
| 本地完成 | 本地buffer可复用，或本地写入已完成 |
| 远端可见 | 远端PE可以观察到数据更新 |
| 通信完成 | 当前执行域发起的通信操作已完成 |
| 全局同步完成 | 指定team或所有PE达到同步点 |

### 怎样等待通信完成

下面这些操作的作用不同，文档和示例必须选用与实际通信路径匹配的方式。

| 操作 | 可以依赖的行为 |
|---|---|
| `quiet`或传输引擎的`quiet` / `wait` | 等待该接口规定范围内的通信完成；说明对应的实例、队列和执行范围 |
| `barrier` | 等待参与PE到达，并按接口约定完成此前的通信；跨stream工作需要先建立依赖 |
| `sync` | 等待参与PE到达并提供规定的内存可见性；不保证此前NBI通信完成 |
| `fence` | 保证接口规定范围内的操作顺序；不作为通信完成或缓冲区可复用的依据 |
| stream同步 | 等待指定stream上的任务执行完毕；需要SHMEM quiet的路径先在同一stream提交quiet |

Host `aclshmem_quiet()`等待库管理的默认stream上已排序的工作。`aclshmemx_quiet_on_stream(stream)`只提交等待操作，调用后仍需同步该stream。Host、Device和不同stream发起的通信不自动互相覆盖；跨stream必须先建立依赖。接收方在读取或释放目标缓冲区前，还要与发送方协调。

### 示例代码要求

示例代码中，如果使用异步接口，必须显式展示完成性操作，例如：

```c
aclshmem_putmem_nbi(dst, src, size, pe);

/* Required before reusing src or assuming remote visibility. */
aclshmem_quiet();
```

stream示例必须展示同步步骤，或明确要求调用者在复用资源前同步。下面片段假定SHMEM已初始化，缓冲区有效，`stream`是调用方创建的有效stream：

```c
aclshmemx_putmem_on_stream(dst, src, size, pe, stream);
aclshmemx_quiet_on_stream(stream);

aclError acl_ret = aclrtSynchronizeStream(stream);
if (acl_ret != ACL_SUCCESS) {
    return ACLSHMEM_INNER_ERROR;
}
```

---

## 内存与对齐

SHMEM通信路径对内存布局、对称性、cache line、page、UB workspace和硬件DMA对齐敏感。新增公共结构体、共享状态、通信缓冲区、对称堆分配和内存池切分逻辑时，应按分配来源和使用场景分别说明对齐要求。

不得只写“按cache line对齐”或“按硬件要求对齐”这类泛化描述。

### 对称堆分配

- 用户/API语义统一使用“对称内存（symmetric memory）”；仅在描述底层预留堆、`heap_base`、`heap_size`
  或分配器实现时使用“对称堆（symmetric heap）”。
- 用户可通信的对称内存应通过公共内存API获取，例如`aclshmem_malloc`、`aclshmem_calloc`、`aclshmem_align`、`aclshmemx_malloc`、`aclshmemx_calloc`或`aclshmemx_align`。
- 示例代码和用户文档不得要求用户依赖内部堆实现。
- 使用`aclshmem_align(alignment, size)`时，`alignment`必须为2的幂。
- 调用侧必须处理分配失败返回`NULL`的情况。
- `size == 0`、分配失败和返回`NULL`的语义必须在接口注释或调用侧处理逻辑中体现。
- 各PE上的对称内存必须保持一致的分配关系。所有PE应按相同顺序、相同大小或文档明确允许的方式分配。
- 不得把普通`malloc/new`的Host地址作为SHMEM对称地址传入RMA、AMO、signal或同步API。
- 不得在公共ABI中暴露内部allocator布局、chunk header、free list、页表或远端地址翻译细节。

### 初始化属性与对称内存大小

涉及`local_mem_size`、heap size、page size或内部映射大小时：

- 单位必须写明为byte。
- 是否要求所有PE一致必须写清楚。
- 是否按page向上对齐必须写清楚。
- 不得在业务代码中散落裸数字。
- 应使用统一宏或helper做对齐，例如`ALIGN_TO(size, page)`或项目统一封装。
- 对齐失败、整数溢出和size超过上限必须有错误处理。
- 公共结构体中表示内存大小的字段应使用`size_t`、`uint64_t`或项目统一类型，不使用不明确宽度的`int`。

### AscendCL Device/Host内存二次分配

基于`aclrtMalloc`、`aclrtMallocHost`或其他AscendCL内存申请接口获取大块内存并自行切分时，每个子段必须满足对应AscendCL API的size和起始地址对齐要求。

Device内存二次分配应遵守：

- 子段大小按32字节向上对齐后额外保留32字节，即类似`ALIGN_UP(len, 32) + 32`模式。
- 子段起始地址满足64字节对齐。
- 大块内存切分逻辑必须集中封装，不得在业务代码中手写不同版本的`ALIGN_UP`。
- 不得假设普通`malloc/new`返回的Host地址可直接满足Device DMA、RMA或异步拷贝路径要求。

对齐与溢出检查要求：

- `alignment`必须为2的幂，否则视为参数错误。
- 对齐计算（align_up）必须检查`alignment`合法性，非法时返回错误或0。
- 指针对齐检查必须同时验证`alignment`合法性和地址对齐。
- 涉及size加法或乘法时必须检查整数溢出。
- 对齐与溢出检查helper属于内部实现，不得放入`include/**`；应使用项目统一封装，不得在业务代码中手写不同版本。

### Ascend C LocalTensor、UB和数据搬运

Ascend C LocalTensor、UB workspace和数据搬运相关代码应明确以下要求：

- LocalTensor/UB相关缓冲区默认按32字节粒度设计和检查。
- 如果具体API要求512B、64B、128B或其他粒度，必须在API注释、config结构和示例中写明。
- UB workspace字段必须说明：
  - 地址空间。
  - size单位。
  - 最小容量。
  - 对齐要求。
  - 生命周期。
  - 是否可跨调用复用。
  - 是否可被多个core并发使用。
- `sync_id`、`event_id`、notify地址、flag地址等同步资源必须说明分配来源和复用规则。
- 不同TPosition、不同传输引擎、不同芯片型号的对齐要求可能不同，不得把某一接口的32B或512B约束推广成全仓唯一规则。

### cache line、L2 cache line和page

- 需要scalar cache line对齐时，使用项目统一常量，不硬编码`64`。
- 需要L2 cache line对齐时，使用项目统一常量，不硬编码`512`。
- 需要SHMEM page对齐时，使用项目统一常量，不硬编码`2 * 1024 * 1024`。
- 共享状态、同步flag、signal、doorbell、notify地址和跨PE访问的元数据结构必须避免伪共享。
- 固定布局结构体必须配合`static_assert(sizeof(...))`、字段offset检查或ABI测试。
- 公共ABI不得依赖未文档化的编译器padding、临时结构体布局或内部allocator实现。

示例：

```c
static_assert(SCALAR_DATA_CACHELINE_SIZE == 64, "Unexpected scalar cache line size");
static_assert(L2_CACHELINE_SIZE == 512, "Unexpected L2 cache line size");
```

### 对齐检查

涉及对齐的公共Host API应在入口处检查：

- alignment是否为2的幂。
- pointer是否满足alignment。
- size是否满足最小粒度。
- size对齐计算是否溢出。
- 对称地址是否来自合法对称堆。
- UB workspace是否满足size和地址空间要求。

检查失败应返回参数错误，不得继续提交通信操作。

Device API release路径不应重复做上述非必要兜底检查。Device侧只在debug模式下保留对应`DCHECK`或断言。

---

## msSanitizer约束

### 检查范围

新增代码涉及以下路径时，必须评估是否需要使用msSanitizer做内存检测或竞争检测：

- SHMEM RMA路径。
- SHMEM AMO路径。
- signal / wait / sync路径。
- Device kernel访问路径。
- 工具支持范围内的DMA / SDMA / RDMA / UDMA / MTE等传输路径。
- 跨PE远端访问路径。
- runtime内部异步拷贝路径。

后续新增DMA / SDMA / RDMA / UDMA / MTE等传输路径或相关接口时，必须主动拉起msSanitizer支持范围检查，确认工具是否覆盖该路径，并在PR中记录检查结论、验证命令和结果。若工具暂不支持，应说明原因并补充等效验证依据或后续验证计划。

### 使用方式

SHMEM的msSanitizer验证通过编译插桩和运行时工具拉起完成。

新增代码需要参考以下使用方式：

- 使用`bash scripts/build.sh -mssanitizer`或组合样例参数，例如`bash scripts/build.sh -examples -mssanitizer`。
- `USE_MSSANITIZER=ON`时，CMake会按`SOC_TYPE`与bisheng版本设置sanitizer编译选项：非Ascend950固定为`-g --cce-enable-sanitizer`；Ascend950在新版本CANN下同样启用该选项，旧版本仅加`-g`（此时AscendC API相关内存检测不可用，详见cmake配置日志）。
- 运行时必须使用mssanitizer拉起目标程序，例如：

```sh
mssanitizer -- application parameter1 parameter2 ...
```

样例验证可参考allgather方式：

```sh
bash scripts/build.sh -examples -mssanitizer
cd examples/allgather
mssanitizer -- bash run.sh -pes 2
```

### PR要求

涉及以下变更时，PR说明中应注明msSanitizer验证结果：

- 新增allocator。
- 修改对称堆。
- 修改Host buffer管理。
- 修改Device buffer管理。
- 修改通信buffer生命周期。
- 修改RMA、AMO、signal、sync、DMA路径。
- 修改非`aclrt`地址进入Device或通信路径的逻辑。

PR提交前应使用msSanitizer拉起本地测试。无法由msSanitizer覆盖的路径应在PR中说明原因，并提供等效验证依据或后续验证计划。

---

## 示例代码

示例代码是用户学习API的第一入口，应遵守比普通测试更严格的对外边界。

示例代码必须满足：

- 只使用`aclshmem_*`和`aclshmemx_*`公共API。
- 不包含内部头文件。
- 不调用内部函数。
- 不使用`aclshmemi_*`或`ACLSHMEMI_*`。
- 不依赖未文档化环境变量。
- 环境变量示例使用`SHMEM_*`。
- 展示完整的初始化流程。
- 展示返回值检查。
- 展示通信完成操作。
- 展示资源释放流程。
- 异步示例必须包含完成性操作。
- Device示例必须说明执行域、启动方式和Host侧参数检查。
- 多PE示例必须说明运行命令、PE数量、预期输出和常见失败排查入口。

下面是调用顺序的骨架，不是可直接编译的完整程序。`bootstrap_flags`、`attributes`、`kSize`和`remote_dst`需要由具体样例按前置条件准备：

```c
int main(int argc, char** argv)
{
    /* Build attributes with aclshmemx_set_attr_uniqueid_args or project helper first. */
    int ret = aclshmemx_init_attr(bootstrap_flags, &attributes);
    if (ret != ACLSHMEM_SUCCESS) {
        return ret;
    }

    int my_pe = aclshmem_my_pe();
    int npes = aclshmem_n_pes();

    void* buf = aclshmem_malloc(kSize);
    if (buf == NULL) {
        aclshmem_finalize();
        return ACLSHMEM_MALLOC_FAILED;
    }

    if (my_pe == 0 && npes > 1) {
        aclshmem_putmem_nbi(remote_dst, buf, kSize, 1);
        aclshmem_quiet();
    }

    aclshmem_barrier_all();
    aclshmem_free(buf);
    aclshmem_finalize();
    return 0;
}
```

Device示例中，参数合法性应在Host侧检查：

```c
if (dst == NULL || src == NULL || size == 0) {
    return ACLSHMEM_INVALID_PARAM;
}

if (!is_aligned(dst, 32) || !is_aligned(src, 32)) {
    return ACLSHMEM_INVALID_PARAM;
}

/* Launch kernel after validation. */
```

不推荐在Device kernel中重复兜底：

```c
if (dst == NULL || src == NULL) {
    return;
}
```

---

## 测试与验证

新增代码至少应包含与风险匹配的验证：

- 命名或头文件边界变更：增加静态检查或脚本检查。
- 公共API行为变更：增加单元测试或系统测试。
- 异步语义变更：覆盖提交成功、入队成功、完成、远端可见和异常路径。
- Device API变更：覆盖不同线程域、编译宏组合和芯片能力组合。
- Device release/debug检查变更：确认release路径不引入非必要`if-else`兜底检查。
- 内存分配或对齐变更：覆盖size为0、非法alignment、未对齐地址、溢出、分配失败和释放路径。
- msSanitizer相关变更：覆盖非`aclrt`地址进入通信或Device访问路径的验证场景。
- ABI相关变更：检查结构体大小、字段顺序、字段offset和初始化兼容性。
- Host API或公开类型变更：同时检查Python导出、参数转换、默认值、错误处理、资源释放和对应的调用测试。
- 文档变更：检查中英文内容、相互链接、章节锚点、图片和示例命令；改名或移动时更新所有仓内引用。
- 示例变更：确保示例可编译、可运行，并有可验证输出。
- 传输引擎变更：覆盖MTE、SDMA、RDMA、UDMA等对应路径。
- 性能路径变更：除正确性测试外，应保留性能基线对比。

测试代码可以使用内部helper，但公共示例和用户文档不得使用内部符号。

Device侧性能路径测试应至少确认：

- release编译下debug check被消除。
- release路径无新增非必要防御性分支。
- debug编译下非法参数能被debug check捕获。
- Host侧参数检查覆盖Device release路径依赖的前置条件。

---

## 发布前检查清单

提交公共API、公共头文件、Device侧性能路径或示例前，至少检查以下项：

- 新增或修改的`include/**`不引入`aclshmemi_*`接口或数据结构。
- 新增或修改的`include/**`不引入`ACLSHMEMI_*`公共宏。
- 新增或修改的`examples/**`和对外文档中无内部前缀推荐用法。
- 新增公共API使用`aclshmem_*`或`aclshmemx_*`。
- 新增公共类型使用`aclshmem_*_t`或`aclshmemx_*_t`。
- 枚举值使用`ACLSHMEM_*`或`ACLSHMEMX_*`。
- 新增公共宏使用`ACLSHMEM_*`或`ACLSHMEMX_*`。
- 新增内部宏使用`ACLSHMEMI_*`，且不得进入公共头文件、示例和用户文档。
- 环境变量使用`SHMEM_*`，不使用`ACLSHMEM_*`。
- 公共头文件和examples公共include头文件无全局`using namespace`。
- 新增头文件使用include guard（`#ifndef`/`#define`/`#endif`），命名与文件路径对应。
- 新增源码文件含版权头，年份与署名正确。
- 许可正文与`OAT.xml`的模板一致，脚本shebang和原有版权信息未被破坏。
- 新增Host公共接口及相关公开类型已有可用的Python绑定、对外入口、说明、示例和测试。
- 新增或修改的文档已同时更新中英文，参数、限制、例子和等待方式一致。
- 示例代码只包含公共头文件，只调用公共API。
- 异步接口注释和示例写明完成性操作。
- Host API与Device API的调用域写清楚。
- Device release路径不包含非必要兜底`if-else`检查。
- Device防御性检查已放入debug模式。
- 返回值和错误码语义可被用户稳定依赖。
- 公共结构体的版本、生命周期、字段单位和ABI影响已说明。
- 内存对齐要求已写明分配来源、对齐粒度和失败处理。
- 非`aclrt`地址进入通信或Device访问路径的新增逻辑已完成msSanitizer验证。
- 相关测试、静态检查或等效验证已执行。

提交前按改动文件运行仓库现有检查，例如：

```bash
pre-commit run --show-diff-on-failure --files docs/zh/developer_guide/coding_style.md docs/en/developer_guide/coding_style.md
```

创建或更新PR前，在最后一次本地提交后检查该PR的全部文件。下面以`upstream/master`为目标；目标不同则替换相应分支：

```bash
git fetch upstream master
PRE_COMMIT_BASE="$(git merge-base upstream/master HEAD)"
pre-commit run --show-diff-on-failure --from-ref "$PRE_COMMIT_BASE" --to-ref HEAD
```

钩子改写文件后，检查差异、提交修正，再执行检查，直到退出码为0且没有新改写。本机缺少pre-commit时，在隔离环境中安装；不要改动检查配置或跳过钩子来消除失败。

### 增量提交检查命令

本节命令用于检查本次新增或修改的代码。历史代码中可能存在兼容别名、内部示例或迁移中的存量用法，不应把全仓命中直接等同于新增代码违规。对普通PR或补丁，优先检查staged diff或review diff。

```bash
# 新增公共区域不得引入 aclshmemi_* 或 ACLSHMEMI_* 推荐用法。
git diff --cached -U0 -- include examples docs \
  | rg '^\+.*\baclshmemi_|\+.*\bACLSHMEMI_'

# 新增公共 API 避免驼峰命名，需要结合上下文人工判断。
git diff --cached -U0 -- include \
  | rg '^\+.*\b[A-Za-z0-9]+[A-Z][A-Za-z0-9_]*\s*\('

# 示例和对外文档不得新增内部路径 include。
git diff --cached -U0 -- examples docs \
  | rg '^\+.*#\s*include\s*[<"].*(internal|detail|private|src)/'

# 新增环境变量不得使用 ACLSHMEM_*。
git diff --cached -U0 -- src examples docs \
  | rg '^\+.*(getenv\("ACLSHMEM_|ACLSHMEM_[A-Z0-9_]+=)'

# 公共头文件和 examples 公共 include 头文件不得新增全局 using namespace。
git diff --cached -U0 -- include 'examples/**/include' \
  | rg '^\+.*\busing\s+namespace\b'

# 异步示例需要人工复核完成性操作。
git diff --cached -U0 -- examples docs \
  | rg '^\+.*(nbi|on_stream|quiet|barrier|sync|Synchronize)'
```

### 全量基线辅助命令

本节命令只用于评估仓库历史基线和清理范围。若当前基线仍包含历史兼容符号或存量示例命中，需要先形成清理计划或allowlist；不得直接用全量命中否定普通新增代码。

```bash
rg -n "\baclshmemi_" include examples docs \
  --glob '!**/coding_style.md'

rg -n "\bACLSHMEMI_" include examples docs \
  --glob '!**/coding_style.md'

rg -n "\busing\s+namespace\b" include 'examples/**/include'
```

### Device侧检查命令

Device侧release/debug检查可使用辅助命令发现新增分支，并要求人工复核：

```bash
# 辅助发现 Device 侧新增 if 分支，需要人工判断是否为业务语义分支。
git diff --cached -U0 -- include/device src \
  | rg '^\+.*\bif\s*\('

# 辅助发现新增 fallback 语义。
git diff --cached -U0 -- include/device src \
  | rg '^\+.*\b(fallback|slow_path|return;|return\s+0;)\b'
```

检查要求：

- Device侧新增`if`如果属于参数检查、状态检查、对齐检查或能力兜底，应放入debug check或迁移到Host侧。
- Device侧新增`if`如果属于业务语义分支，应在代码或PR中说明必要性。
- Device侧新增fallback必须说明是否属于功能语义必需路径，并提供性能影响评估。

### 自动化检查提示

可将下面内容和本文件一起提供给自动化检查工具作为检查要求：

```text
请按 docs/zh/developer_guide/coding_style.md 检查本次改动，优先关注：
1. 新增或修改的 include/** 是否出现 aclshmemi_* 接口、数据结构或 ACLSHMEMI_* 公共宏。
2. 公共 API 是否只使用 aclshmem_* 或 aclshmemx_* 前缀。
3. 公共宏是否使用 ACLSHMEM_* 或 ACLSHMEMX_*，内部宏是否使用 ACLSHMEMI_*。
4. 新增或修改的 examples/** 是否只使用公共 API，是否包含内部头文件或内部符号。
5. 环境变量是否使用 SHMEM_*，是否错误使用 ACLSHMEM_*。
6. 公共头文件是否存在 using namespace。
7. Device release 路径是否新增非必要 if-else 兜底检查；防御性检查是否在 debug 模式。
8. 内存路径是否说明对齐要求，非 aclrt 地址进入通信或 Device 路径是否纳入 msSanitizer 验证范围。
9. 异步接口和示例是否明确 quiet、barrier、sync、stream synchronize 或 engine-specific quiet 等完成性操作。
10. 公共结构体、公共类型、错误码和 ABI 影响是否有注释和兼容性说明。
```

---

## 兼容性策略

历史兼容别名可以在必要时保留，但新增能力应优先以正式公共前缀发布。确需废弃旧接口时，应提供迁移说明、替代接口和足够的过渡期。

公共API一旦发布，不应随意改名、改变参数含义或改变返回码语义。必须破坏兼容性时，应通过版本说明和发布说明明确告知用户。

兼容性处理原则：

- 新增代码不得继续使用deprecated接口。
- 新增示例不得展示deprecated接口。
- 新增文档不得推荐deprecated接口。
- 删除deprecated符号前，应确认影响范围并提供迁移说明。
- 源码兼容破坏、ABI破坏和行为语义变化应分别说明。
- 对用户可见的同步完成语义变化必须作为兼容性风险处理。
- 对公共结构体字段顺序、大小、对齐和初始化方式的修改必须评估ABI影响。
- Device release路径行为变化必须评估性能和兼容性影响。
- 将Device侧兜底检查迁移到Host侧时，必须确认Host侧覆盖全部用户入口。

若内部前缀历史别名已经整改为`aclshmemx_*`、`ACLSHMEM_*`或`ACLSHMEMX_*`，则公共头文件、示例代码和用户文档中不应继续保留`aclshmemi_*`或`ACLSHMEMI_*`兼容入口。

---

## 参考

- 仓库根目录：[`SHMEM`](https://gitcode.com/cann/shmem)
- 贡献指南：[CONTRIBUTING.md](../../../CONTRIBUTING.md)
- 文档规范：[CANN文档写作规范](https://gitcode.com/cann/community/blob/master/contributor/docs/document_writing_specs.md)
- 版权头与豁免文件：[OAT.xml](../../../OAT.xml)
- 许可协议：`LICENSE`（CANN Open Software License Agreement Version 2.0）
- 格式配置：仓库根目录`.clang-format`（`BasedOnStyle: Google`，120列，4空格，指针左对齐）
- 对标参考：NVSHMEM API命名约定（`nvshmem_*` / `nvshmemx_*` / `NVSHMEM_*`，按host-only / gpu-only / host+gpu区分调用域）

> 本指南随版本演进，修订请通过Issue或PR提出。新增规则应附可验证的检查命令或评审步骤。
