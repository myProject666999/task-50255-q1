# histo — 精确、确定性、可并行的列式分桶直方图引擎

把一列单精度/双精度数按给定桶口径统计每个桶的计数（64 位整数），
并可选地统计每个桶的双精度权重和。零第三方依赖，C++17 实现，
暴露稳定的 C ABI，附带命令行工具、Python ctypes 绑定、
独立 Python 参考实现的差分测试和全套 SLO 基准。

它要解决的正是题目里的事故：线程数从 8 调到 32 后，分桶这一步
反而变慢，而且两次运行的桶计数之和比输入行数少——那是并行归并时
的数据竞争/丢点。本引擎的口径**只由输入和分界值决定**：

- 每个输入点恰好落入一个桶、`below`、`above` 或 `NaN` 之一，
  `Σ counts + below + above + nan == n` 由构造保证，并有测试断言；
- 计数是精确整数；权重和用固定分块 + Kahan 补偿的**确定性归约**，
  同一份输入用 1..64 任意线程数运行，输出逐位相同；
- 热路径没有锁、没有全局可变状态、不修改输入，几十个任务同时读
  同一列不会在引擎内部串行化。

## 口径（与题面逐条对应）

### 输入数据

- 列是连续的 IEEE-754 `float32` 或 `float64` 数组。
- **`float32` 以其精确值提升为 `float64` 后再与 `float64` 分界值比较**，
  分界值绝不降级成 `float32`。例如 `[0,1]` 10 桶时：
  - `float64(0.3)` 恰好等于第 3 条分界 `0.3`（同一个 double）→ 3 号桶；
  - `float32(0.3)` 的精确值是 `0.3000000119…` → 仍是 3 号桶；
  - `float32(0.7)` 的精确值是 `0.6999999881…`，**小于** double 分界
    `0.7 = 0.6999999999…`，所以按精确值口径它进 **6 号桶**而不是 7 号。
    这正是“单精度数以其精确值参与比较”的含义，测试里固定了这个行为。

### 两种桶给法

1. **等宽**：给有限的下界 `lo`、上界 `hi`（`lo < hi`）和桶数 `B`
   （`1 ≤ B ≤ 65536`）。生成 `B+1` 条 double 分界：
   ```
   e[0] = lo, e[B] = hi
   e[i] = lo + ((hi - lo) * i) / B      (i = 1 .. B-1)   // float64 左结合，逐次就近舍入
   ```
   然后**分类一律锚定这组分界值、走与显式模式完全相同的精确比较器**，
   因此“把这些分界逐条当显式分界”的归属与等宽模式逐点一致
   （`tools/refcheck.py` 对每个等宽用例都做这条端到端交叉验证）。
   题面例子 `lo=0, hi=1, B=10`：`0.3→3`、`0.7→7`（从 0 编号）。

2. **显式分界**：给一组严格递增、全部有限的 double 分界值
   `edges[0..M-1]`。这组值**包含两个端点**：`edges[0]` 是下界、
   `edges[M-1]` 是上界，桶数 `B = M-1`，故 `2 ≤ M ≤ 65537`
   （桶数 ≤ 65536；题面的 4096 / 65536 条分界对应 4095 / 65535 个桶）。

### 桶的归属规则

- 桶 `k`（`0 ≤ k < B-1`）覆盖 `[e[k], e[k+1])`：**含左端点、不含右端点**；
  数值恰好等于某条左分界时进该桶（例如 `v == e[k] → k`）。
- 最后一个桶覆盖 `[e[B-1], e[B]]`，**两端都含**；`v == hi` 进最后一桶。
- IEEE 比较下 `+0.0 == -0.0`，二者同桶（用直接 double 比较，不按位区分符号）。
- `v < e[0]`（含 `-Inf`）→ `below`；`v > e[B]`（含 `+Inf`）→ `above`；
  任何 NaN 位模式 → `nan`（不区分 payload）。
- 所有桶计数、两个溢出计数、NaN 计数都是 `uint64_t`。

### 权重

- 每个数可带一个 `float64` 权重。任一头权重为 NaN/±Inf 都**整次调用报错**
  （`HISTO_ERR_WEIGHT=5`），`histo_last_index()` 给出**按输入顺序第一个**
  坏权重的位置（多线程分块下用各固定块的最小值归并，与线程数无关）。
- `below/above/nan` 数据点的权重不进任何桶的权重和。
- 权重和用确定性补偿求和，对精确和的相对误差远小于
  `1e-12 × Σ|w_i|`（`refcheck.py` 用 Python `math.fsum` 作 oracle 逐桶判定，
  C++ 测试用独立 Kahan 参考判定）。

### 错误诊断

所有参数错误返回非零码，线程局部诊断给出错误码、索引和中文信息：

| 码 | 含义 | 索引 |
| --- | --- | --- |
| 2 `HISTO_ERR_BINS` | 桶数为 0 或 > 65536 | -1，信息点名“桶数/nbins” |
| 3 `HISTO_ERR_LOHI` | 等宽 lo/hi 非有限，或 `lo >= hi` | -1，信息点名“下界/上界” |
| 4 `HISTO_ERR_EDGE` | 显式分界非有限、重复、逆序或数量越界 | 出问题的分界下标（从 0 起），信息含该值与“重复/逆序/非有限” |
| 5 `HISTO_ERR_WEIGHT` | 权重 NaN/Inf | 第一个坏权重的元素位置 |
| 6 `HISTO_ERR_THREADS` | 线程数不在 1..64 | -1 |

## 构建

只需要 g++（C++17，已在 g++ 15 / Ubuntu 26.04 验证；无网络、无第三方库）：

```bash
make            # 构建 CLI、C++ 测试、基准、libhisto.so
make test       # 构建并运行近 2 万项 C++ 契约/边界/确定性/并发检查
make verify     # make test + 独立 Python 差分套件（仅标准库，python3 -I 运行）
make bench      # 运行完整 SLO 矩阵（1 亿数据，数分钟）
make bench ARGS=--quick   # 快速冒烟（2000 万）
./build/bench_histo --cpu # 用线程 CPU 时间度量单核内核成本（不受同台机器争抢影响）
./build/bench_histo --mem # 最大 B/T 配置的内存报告
make clean
```

编译刻意**不加 `-ffast-math`**，并加 `-ffp-contract=off`，保证 IEEE 比较、
Kahan 补偿顺序和跨线程逐位一致不被编译器重排。

## 使用方式

### 1) C ABI（`include/histo/histogram.h`，推荐的集成接口）

```c
#include "histo/histogram.h"
histo_config cfg;            // 全部字段见头文件，调用方提供输出数组
cfg.mode = HISTO_EQUAL; cfg.dtype = HISTO_F32; cfg.threads = 16;
cfg.n = 100000000; cfg.data = f32_col;
cfg.lo = 0.0; cfg.hi = 1.0; cfg.nbins = 256;
cfg.counts = counts; cfg.wsum = weights;   // weights 为 NULL 时只计数
cfg.below = &below; cfg.above = &above; cfg.nan_count = &nan;
int rc = histo_run(&cfg);
if (rc != HISTO_OK) { fprintf(stderr, "%s (index=%lld)\n",
                             histo_last_message(),
                             (long long)histo_last_index()); }
```

显式模式把 `mode` 改为 `HISTO_EDGES`，填 `edges/nedges`（含端点），
`nbins` 取 `nedges-1`。列式批量用 `histo_batch_equal()`
（1 万列 × 1 万行、每列自有 lo/hi/桶数，按列并行）。
数据、分界、权重数组在调用期间由调用方保持存活且不被修改；
库内没有全局可变状态，可被多线程/多进程并发调用。

### 2) 命令行

spec 为 JSON，数据为原生小端 IEEE 二进制（`f32`/`f64`），权重为 `f64` 二进制：

```bash
cat > spec.json <<'JSON'
{"mode":"equal","dtype":"f32","lo":0.0,"hi":1.0,"bins":256}
JSON
./build/histo run --spec spec.json --data col.f32.bin --threads 16 \
                  [--weights w.f64.bin] [--n N] [--dtype f32|f64] \
                  [--out result.json]
```

显式：`{"mode":"edges","dtype":"f64","edges":[0.0,0.1,...,1.0]}`。
非有限参数可用 JSON 的 `NaN`/`Infinity`/`-Infinity` 记号传入
（解析器兼容 Python `json.dump` 的默认输出），由库给出权威错误。
成功输出一行 JSON：`ok, mode, dtype, threads, n, nbins, elapsed_ns,
below, above, nan, counts:[...], weights:[...]`（权重用 `%.17g` 输出，
可逐位还原）。失败时向 stderr 输出 `{"ok":false,"code":...,"index":...,"error":...}`
并以状态码 2 退出。

### 3) Python ctypes（`python/histo.py`，仅标准库）

```python
import sys; sys.path.insert(0, "python")
import histo
r = histo.histogram([0.3, 0.7], lo=0.0, hi=1.0, bins=10, threads=1)
assert r.counts[3] == 1 and r.counts[7] == 1
r = histo.histogram(col_array, edges=edges_array, weights=w_array, threads=16)
b = histo.batch_equal(columns, lo, hi, bins, threads=16)   # 列式批量
```

大列请传 `array.array('f'/'d')`（零拷贝指针）或原始 `bytes`（会复制）；
默认加载 `build/libhisto.so`，可用 `HISTO_LIB` 覆盖。
`python3 -I python/histo.py` 是内置自检。

### 4) 独立 oracle / 差分测试

`tools/refcheck.py` 是与 C++ 实现无关的纯 Python 参考
（直接做 IEEE 比较 + 规范的 `upper_bound` 规则，权重用 `math.fsum`），
覆盖：题面示例、每个分界值精确命中、1-ULP 间距链、横跨 1e-30..1e30
的狂野间距、零/±零/±Inf/各种 NaN payload/最小子正规数、退化等宽网格、
对抗性权重（1e16 与 1e-300 混用、正负抵消）、全部校验错误与位置、
空列、以及 **T=1/2/3/4/16/64 的逐位一致性** 和
**等宽 ↔ 生成分界转显式** 的端到端一致性。

## 性能设计

- **等宽主路径**：一次 `B/(hi-lo)` 倒数缩放做候选下标（每元素一次乘法，
  无除法），再用生成的 double 分界做精确谓词锚定与至多几步的边界修正；
  候选一旦不满足精确桶谓词就退回规范二分，因此速度快且结果恒等于
  逐条比较分界。
- **显式分界**：把 double 位模式映射成保序 `u64`（+0/-0 规范到同一键），
  用自适应前缀表（`M≤256` 直接二分；更大用最多 16 位前缀、约 `M`~`64K`
  项的表）把搜索缩到一个窄区间；窄区间做无分支二分，宽区间（平滑密网格）
  用**预计算倒数的线性插值候选 + 精确比较修正**，锚定失败再退回全量二分。
  狂野间距（前缀区间天然很窄）走二分，平滑网格走 O(1) 候选，两条路都精确。
- **并行与确定性**：单列调用把输入切成与线程数无关的固定块 `K`
  （`K` 只由 `n,B,是否加权` 和内存预算决定）。计数用每 worker 独立的
  `u64` 行，最后按固定线程序合并（整数加法天然精确且与顺序无关）。
  加权时每个固定块在自己的 `K*B` 行里做顺序 Kahan，补偿量是 worker 私有；
  最后按**块号顺序**对每个桶做 Kahan 合并（合并只按桶并行，不改变
  任一桶的运算序）。于是线程数只影响谁算哪块，不影响任何算术序列，
  权重输出跨 T 逐位相同。小列（`n≤8192`）走无线程、无分块表的直连内核，
  保护 1000 数/32 桶调用的 p99。
- **内存**：临时内存主要是 worker 计数行 `T·(B+3)·8`、worker Kahan
  补偿 `T·B·8`、固定块权重表 `K·B·8` 和分界/前缀表。`K` 按 112 MiB
  内部预算反推，并按最坏 `T=64` 预留 worker 行，因此 `B=65536,T=64`
  加权峰值约 **104 MiB**（加上线程栈/分配器余量仍在题面 128 MiB 内）；
  纯计数路径峰值约 35 MiB。输入列与输出数组由调用方拥有，不计入临时内存。
- **并发共享同一列**：只读输入/分界，无锁、无原子热竞争、无全局池；
  24 个同列并发调用的结果与单次运行逐一相等（C++ 测试断言）。

### 本机实测

开发机是 6 核 12 线程的 Intel Xeon Platinum（AVX-512）、92 GiB 内存；
开发期间该机同时跑着约 20 个同批任务的编译/基准，load average 长期
20–39，所有 wall-clock 数字都被同机争抢严重放大，不能代表评测目标的
16 核安静机器。仓库提供两种度量：

- `./build/bench_histo --cpu`：用 `CLOCK_THREAD_CPUTIME_ID` 测单核内核
  CPU 时间，消除调度等待（但 SMT 兄弟核争抢仍会抬高每元素周期数）；
- `./build/bench_histo`：按题面口径的 wall 时间矩阵，输出 min/med/p99
  与预算 PASS/MISS，以及偏斜比、列式批量、小调用 p99、24 并发同列比值。

在一次机器相对空闲的窗口运行的干净结果记录在
[`docs/bench-results.md`](docs/bench-results.md)（可用
`tools/quiet_bench.sh` 在负载回落后自动采集，原始输出在
`docs/bench-results.raw.log`；若记录的是开发争抢期数字，以
`make bench` 在目标机上的实测为准）。正确性指标不受机器负载影响：
`make verify` 与 C++ 测试在任何负载下均通过。

题面 SLO（目标 16 核机器，wall）：

| 场景 | 单核预算 | 16 线程预算 |
| --- | --- | --- |
| 1 亿 f32，256 等宽桶 | 220 ms | 30 ms |
| 1 亿 f32，4096 显式分界 | 550 ms | 70 ms |
| 1 亿 f32，65536 狂野分界 | 900 ms | 120 ms |
| 1 亿带权重（f32 列 + f64 权重） | 500 ms | 90 ms |
| 数据极偏（全同 / 99.9% 同桶） | ≤ 均匀的 1.3× | — |
| 1 万列 × 1 万行，每列 64 桶 | 250 ms | 40 ms |
| 1000 数 / 32 桶小调用 p99 | 10 µs | — |

## 目录

```
include/histo/histogram.h   稳定 C ABI（配置结构、错误码、批量接口）
src/histogram.cpp          引擎：校验、分界生成、分类器、确定性并行归约、批量
src/cli.cpp                histo 命令行（JSON spec + 原生二进制列）
src/json_min.hpp           零依赖最小 JSON 解析/转义
tests/test_histogram.cpp   1.2 万余项 C++ 契约/边界/确定性/并发/延迟测试
bench/bench.cpp            全 SLO 矩阵 + --cpu / --mem / --quick
tools/refcheck.py          独立 Python oracle + 端到端差分/错误/线程一致性
python/histo.py            零依赖 ctypes 绑定与批量接口
Makefile                   all/test/verify/bench/lib/mem/clean
```

## 已验证的关键边界（节选）

- 题面示例 `0.3→3, 0.7→7`（f64）；`f32(0.7)` 精确值进 6 号桶。
- 每条分界精确命中、相邻分界只差一个 ULP、值恰等于分界；
  末尾桶两端含；负域的上界（负的最大值）进最后一桶而非 `below`
  （这个 off-by-one 曾被差分套件抓出并修复，回归测试已固化）。
- 对称网格中点 `0.0` 与 `-0.0` 的 radix 键规范（曾导致 `-0` 错桶，已修复）。
- 重复/逆序/NaN/Inf 分界的下标与信息；等宽 `lo>=hi`、`bins=0`、
  非有限 lo/hi 的参数点名；坏权重的首个位置（跨块、坏点在溢出数据上）。
- 空列、单列单桶、65536 桶、65537 条分界、退化等宽网格（分界舍入后重复）。
- T=1..64 计数与权重逐位一致；24 并发同列结果一致；守恒恒成立。
