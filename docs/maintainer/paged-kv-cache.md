# NInfer Paged KV Context Store

本文定义 NInfer 在单 GPU、单 resident model、少量并发请求下的 growing KV 存储架构。它是
[小规模并发推理架构](concurrent-inference-architecture.md)所依赖的 KV substrate。

本文定义 KV pool layout、page ownership、容量预留、逻辑 frontier、prefix retention 和生命周期，
同时定义 device block-table representation、single-sequence 与 batched paged KV execution view、受影响
Op 的状态效果、kernel 寻址约束和性能准入条件。具体 allocator 算法和 CUDA kernel 代码不由本文规定。

---

## 1. Requirements

- `max_concurrency=2..8` 的 active requests 共享各类 growing KV capacity；
- 单个 request 可以使用 main KV pool 的大部分容量，不按 slot 平均切分；
- 不同 request 的物理 KV 不要求连续；
- active、retained 和 speculative provisional KV 使用同一套 reservation accounting；
- prefix state 可以在不复制 KV payload 的情况下从 retained owner 转移给 active request；
- active request 一旦 admission，其声明范围内的 prefill、decode 和 speculative temporary growth
  都有 completion capacity guarantee；
- 一个 GPU execution unit 期间，page mappings 和 logical valid frontiers 保持稳定；
- BF16、INT8-G64 以及 target 定义的其他固定 bytes-per-token layouts 使用同一管理语义；
- common allocator 不理解 GQA、MHA、MLA、MTP 或 DFlash 等模型语义；
- single-sequence prefill/cached consumers 和 batched ordinary/MTP/DFlash decode consumers 都直接消费
  paged KV，不要求任何 sequence 的 growing KV 物理连续；
- paged 寻址不能引入 gather-to-contiguous copy，并必须通过与冻结 baseline 相同 workload 的性能准入。

### 1.1 Non-goals

- request preemption、swap 或跨 GPU storage；默认完整注意力路径不 offload，显式 RAM-KV 实验见 §15；
- active requests 之间共享可写 prefix、page reference counting 或 copy-on-write branching；
- 在每个任意 token 边界零重算的 longest-common-prefix reuse（有界完整状态检查点见 §10）；
- 用一个 universal raw-byte allocator 在 serving 期间动态重分不同 KV layouts 的显存；
- 为 bounded cyclic KV 或 operator transient K/V 强行提供同一种 paging；
- 在 serving 期间改变 pool layout 或 page size；
- scheduler、active-batch formation 或其他非 KV model-execution policy；
- 借 KV storage 设计重组 Attention 源码目录、重命名 Attention family 或扩大支持的数学 domain。

---

## 2. Three independent granularities

KV 设计必须区分三个彼此独立的粒度：

| 粒度 | 含义 | 固定值或约束 |
|---|---|---|
| allocation granularity | 一个 homogeneous pool 一次取得或释放多少 token 的 payload | 当前各 growing pool 均为 `P=64` |
| valid-frontier granularity | 哪些逻辑 KV positions 可以被读取 | 1 token |
| reusable-state granularity | 哪些 prefix positions 拥有完整 continuation state | 由完整 sequence state checkpoint 决定 |

Page boundary 既不是 Attention 语义边界，也不是 prefix-cache hit boundary。一个合法 frontier 可以位于
page 内部任意 token offset。

当前 Qwen3.6 target 的 Linear Attention state 不能从 KV prefix 单独重建。Prefix lookup 只能使用保留了
完整 continuation state 的 target-declared checkpoint。当前可复用位置是 current resume frontier 和一份
有效时的 typed rewrite checkpoint，以及有界 RAM 中保存的完整 prefix checkpoints；具体 claim/restore
语义见 §10。没有完整 continuation image 的更短 token prefix 不能直接命中。

Paged KV Store 本身可以按任意 logical frontier truncate；这不表示上层拥有在任意位置恢复整个模型的
能力。Reusable position 必须由 target 的完整 checkpoint 证明；增加新的 checkpoint 不需要改变 page
geometry。

---

## 3. KV pool set and capacity model

### 3.1 Homogeneous pools

一个 Engine 在 startup 时由 exact target、KV dtype 和 speculative backend 建立一个固定的 KV pool set：

```text
ordinary Engine:
    Main Text KV Pool

MTP Engine:
    Main Text KV Pool
    MTP KV Pool

DFlash Engine:
    Main Text KV Pool
    DFlash Full-Context KV Pool (only when the drafter has a full-attention layer)
```

MTP 与 DFlash 是 engine-wide mutually exclusive backends，因此一个 Engine 当前最多包含两个 growing
KV pools。DFlash local cyclic KV 属于 fixed state，不在这个 pool set 中。
Qwen3.8-27B DFlash2 的五层全部使用 local sliding attention，因此没有 DFlash Full pool，
backend entitlement 为零；35B-A3B 的第六层使用 full attention，保留独立 Full pool。
这个区别来自 compile-time Variant 的层拓扑，不是可选的历史裁剪策略，Main Text KV 不变。

这些名称属于 target/runtime 对 pool 的使用方式。Common KV Store 只看到一组 immutable pool layouts
和 opaque pool handles，不根据 feature name、attention type 或 runtime string 分派。

### 3.2 Capacity is a vector

Engine 的 startup configuration 给出：

```text
max_context                  单个 sequence 的逻辑上限 S
kv_capacity                  Explicit(K_main) 或 Automatic(R) 的 sizing policy
max_concurrency              active sequence 上限
selected speculative backend off、MTP 或 DFlash
```

`max_concurrency` 只确定 control lanes、block-table rows 和 fixed per-sequence resources 的数量，不把 KV
容量切成等份。`EngineOptions.max_context` 只约束任何单条 sequence 的 frontier；
`EngineOptions.kv_capacity` 解析为 Main pool 的 shared physical page-group 数。Backend capacity 不是独立
用户配置，而由 resolved Main capacity、selected backend、`max_concurrency` 和 exact target frontier
contract 唯一导出。

默认完整注意力 Planner 将 Main contract 归一化为 physical page capacity（RAM-KV 例外见 §15）：

```text
L     = ceil(S / P_main)
M_min = max(L, max_concurrency)
M_max = max_concurrency * L
M     = resolved physical page groups in [M_min,M_max]
Main physical page groups = M
per-allocation logical page capacity = L
```

Explicit policy 使用 `M=ceil(K_main/P_main)`。Automatic policy 带有必须保留的 device headroom `R`，在
权重加载并同步后查询剩余显存 `F`。CLI/server 的 `R` 固定为 1 GiB；Engine policy 可以显式指定该值。
Exact target 用同一个完整 physical candidate builder 得到：

```text
B(M)     = persistent + workspace + request transient + CUDA Graph allowance
B_min    = B(M_min)
B_step   = B(M_min+1) - B(M_min)
M_auto   = min(M_max, M_min + floor((F-R-B_min)/B_step))
```

Automatic 要求 `F>=R+B_min`；当 `M_min=M_max` 时直接取该单点。未达到 `M_max` 时，最终
`planned_slack=F-B(M)` 位于 `[R,R+B_step)`，从而不会把显存压到一个 page-group 以下的随机余量。
`B(M)` 包含 Main 与 selected backend 的 coupled growing pools，且
persistent 部分直接来自生产 `LayoutBuilder`，workspace 来自生产 schedule 的 capacity recipe；common
resolver 不维护模型维度或 bytes-per-token 公式，也不做 allocation probing。最终 plan 再由同一 builder
按 `M` 生成并核对 reservation curve。

`R` 是 capacity solver 刻意不消费的 sizing headroom。CUDA allocator、context 和 module 的物理占用不全
等同于 arena payload；因此 Instance 与 Graph 完整建立并同步后再次查询实际 free memory，并与 policy、
planned slack 一起报告。默认 1 GiB 同时吸收这部分差值，并为同一 GPU 上后续的小额占用留下实际余量。

Engine 对外同时报告 configured `max_context` 和 resolved `kv_capacity=M*P_main`。最后一个 physical page
的 rounding tail 只属于 storage padding，不能让 sequence frontier 超过 `S`。Admission 以 page-group
entitlement 计费，因此多个 active/retained requests 的 page-rounded entitlements 之和不能超过 `M`。

内部使用 target-derived capacity vector：

```text
KVCapacity = {
    main_page_groups,
    optional_backend_page_groups,
}
```

Main per-allocation logical capacity 是 `L`，physical capacity 是 `M` page groups。Backend 的 logical
capacity 和 physical page-group count 必须分别描述：MTP 的额外 physical headroom 不能被解释为更大的
per-sequence logical context。Backend sizing 由 selected backend 的 fixed frontier relation 推导，不能从
main/backend bytes-per-token 比例推导，也不能独立配置。Explicit 要求 raw `K_main >= S`；两种 policy
都要求 `M >= max_concurrency` 且 `M <= max_concurrency*L`，分别保证一个 request 可达到 `S`、每个
active lane 至少可获得一页、且不接受 lanes 永远无法使用的 physical capacity。

### 3.3 Physical separation, coordinated capacity

物理分池不表示 Main 与 backend 可以互借容量，但两者的即时 mapped extent 也不要求保持大小关系。
对 request `r`，分别记 Main 与 backend 的 reservation entitlement 为 `E_main(r)`、
`E_backend(r)`，当前已取得物理 page 的范围为 `M_main(r)`、`M_backend(r)`。运行期必须分别满足：

```text
0 <= M_main(r)    <= E_main(r)
0 <= M_backend(r) <= E_backend(r)
```

不存在普遍成立的 `M_backend(r) <= M_main(r)`。两种 backend 的临时推进关系不同：

- MTP 的 autoregressive draft 会在 target verify 前写入 provisional backend KV；一个 round 内 Backend
  mapped extent 可以暂时领先 Main。target verify 只需按自身可见域 materialize Main，不能为了维持虚假的
  mapped-frontier 大小关系而额外占用 Main page；
- DFlash Full 只保存从 target-produced committed features 生成的 persistent context，proposal query K/V
  是 transient workspace，local K/V 是 fixed cyclic state，因此它通常落后于 Main。

已提交的稳定 KV frontier 仍满足 backend 不领先 Main；MTP 的领先只存在于 round 内已映射的 provisional
范围，不能被解释为已提交状态。

当前 registered targets 的 Main、MTP 和 DFlash Full pools 都使用 `P=64`。令
`C=max_concurrency`，MTP draft window 为 `K_draft`。Startup capacity profile 固定为：

```text
speculative_backend = off:
    Main physical=M, logical-per-allocation=L
    no backend growing pool

speculative_backend = MTP:
    Main physical=M, logical-per-allocation=L
    MTP physical=M + C*ceil((K_draft-1)/P), logical-per-allocation=L

speculative_backend = DFlash:
    Main physical=M, logical-per-allocation=L
    with a full-attention draft layer: DFlash Full physical=M, logical-per-allocation=L
    all-local draft layers: no backend growing pool
```

MTP 的额外 physical groups 覆盖最多 `C` 条 concurrent rows 各自相对 Main entitlement 多出的
`K_draft-1` provisional positions；它不增加 block-table width，也不允许任一 allocation 超过 `L` logical
pages。
DFlash Full 不存在这类 provisional lead，因此不需要额外 headroom。All-local DFlash2 的
context frontier 仍跟踪已提交 target features，prefix/rewrite checkpoint 仍保存完整 cyclic KV；
没有 Full pool 时不预留、materialize 或 graph-capture 一个不会被读写的 backend pool。

两个 pools 不共享 physical pages；它们只是为相同数量的 logical 64-token groups 分别规划 typed
payload。由于 materialize 时机不同，一个 pool 有空闲 page 而另一个 pool 已全部 materialize 是正常
状态。例如 MTP draft 可能使 Backend 暂时多 materialize 一个 page，DFlash 则可能让 Main 多
materialize 若干 pages。任一 pool 都只需在自己的 entitlement 内取得页面，不能借用、重解释或动态
重分配另一个 pool 的 typed capacity。

因此，startup 必须在建立任一 pool 前完成全部 typed slabs、fixed state、workspace 和 driver allowance
的显存规划。Explicit 无法兑现时拒绝 Engine configuration，不静默降低 capacity；Automatic 根据权重
加载后的剩余显存只解析一次最大合法 `M`。最终 pool 建立后两种 policy 都不再扩容、重分配或重建
Graph。Retained eviction 后，若一个 request set 仍满足 Main entitlement contract，却无法取得必要
backend reservation，这是 sizing/accounting invariant violation；运行期按 Engine failure 处理，不能等待
碰巧释放 backend pages。

任一 pool 已 materialize 全部 entitlement 而另一个 pool 仍有 free pages，都不表示容量 sizing
失败。空闲 pages 不能解释为另一种 payload，属于 coordinated profile 的 typed slack，不是外部碎片。
Exact backend 在 startup 时已固定，Engine 应一次性规划各 typed slabs，而不是引入 variable-size raw
allocator、runtime repartition 或 compaction。

---

## 4. Pool layout and grouping rule

### 4.1 The grouping invariant

只有同时满足以下条件的 cache planes 才能组成一个 homogeneous page-group pool：

1. 使用同一 cache-ordinal domain；
2. 由同一个 logical valid frontier 管理；
3. 一起 reserve、materialize、truncate、retain 和 release；
4. 适合相同的 token page size `P`；
5. 不存在有意义的独立 ownership 或独立容量复用需求。

因此 grouping boundary 由 frontier 和 lifetime 决定，不由“属于同一个 request”或“属于同一个模型”
决定。

当前 pool grouping 是：

| Pool | Grouped planes | Pool frontier |
|---|---|---|
| Main Text | 所有 target full-attention layers 的 K、V 和 optional code/scale planes | target materialized KV frontier |
| MTP | MTP layer 的 K、V 和 optional code/scale planes | MTP KV frontier |
| DFlash Full | DFlash full-context layer 的 K、V planes | DFlash context frontier |

Text、MTP 和 DFlash 不组成同一个 physical page group，因为它们可以具有不同 valid/provisional
frontiers、不同 retention readiness 和不同 consumer geometry。

### 4.2 Allocator-visible layout

每个 pool layout 至少给出：

- page size `P`；
- plane 数量；
- 每个 plane 的 element type、logical page payload bytes、physical strides 和 alignment；
- pool page-group count；
- target-owned plane index mapping。

KV Store 只使用这些 storage facts。Head count、head dimension、GQA/MHA/MLA 关系、quantization 公式、
MTP/DFlash 身份以及 Attention 语义全部由 target layout 和 consuming Op 解释。Allocator 不包含
attention-type variant。

Consumer 对 K/V plane 使用统一的逻辑坐标 `K/V[d,h,p]`。Physical axis order 由 homogeneous pool
固定，不由 allocator 或单次 request 选择：

```text
Pool            K/V or code plane       INT8-G64 scale plane
Main Text/MTP   [D, P, Hkv, Nphysical]  [D/64, P, Hkv, Nphysical]
DFlash Full     [D, P, Nphysical, Hkv]  not used
```

Main Text/MTP 使用 contiguous page-major order。对 element bytes `E` 和第一维 extent `X`（K/V/code
为 `D`，scale 为 `D/64`）：

```text
nb[0] = E
nb[1] = X * nb[0]
nb[2] = P * nb[1]
nb[3] = Hkv * nb[2]
```

DFlash Full 使用 contiguous head-major page-run order：

```text
nb[0] = E
nb[1] = X * nb[0]
nb[2] = P * nb[1]
nb[3] = Nphysical * nb[2]
```

Plane 之间可以有 slab alignment，但单个 plane 内不允许 padding、axis permutation 或 target-specific
第三种 physical order。对逻辑 position `p`：

```text
b = floor(p / P)
o = p mod P
g = block_table[b]

Main/MTP:    K[d,h,p] = k_pages[d,o,h,g]
             V[d,h,p] = v_pages[d,o,h,g]

DFlash Full: K[d,h,p] = k_pages[d,o,g,h]
             V[d,h,p] = v_pages[d,o,g,h]
```

INT8 code 使用同一公式；scale 把 `d` 换成 quant group `d/64`。K、V、code 和 scale 不保存各自的
page pointer table，而是使用同一个 pool-local page-group ID `g`。

Common allocator 接收已经确定的 closed plane order、bytes、strides 和 alignment，不从中推导 head、codec
或 Attention 语义。Production wrapper 只接受其 route 对应的上述 closed stride formula。Kernel 在
page/tile 粒度计算 base，不在 hot loop 中解释 arbitrary layout，也不存在 runtime layout selector。

### 4.3 Closed physical orders

Main Text 与 MTP 使用 page-major：

```text
plane
├── physical page 0: head 0, head 1, ... head H-1
├── physical page 1: head 0, head 1, ... head H-1
└── ...
```

一个 page-group ID 在每个 Main/MTP plane 中选择一个 contiguous `P*Hkv` slice。

DFlash Full 使用 head-major page run：

```text
plane
├── head 0: physical page 0, page 1, ... page N-1
├── head 1: physical page 0, page 1, ... page N-1
└── ...
```

一个 DFlash page-group ID 在每个 head slab 中选择一个 `P`-position slice；这些 head slices 不要求彼此
物理相邻。该 order 让一个拥有单 KV head、连续遍历长 context 的 CTA 读取连续 page runs，同时保留完全
相同的 pool allocation、page ID 和 block-table 语义。

Allocator 可以返回任意 page IDs，consumer correctness 和 launch topology 不依赖 ID 连续性。以上两个
order 是 registered growing pools 的完整集合；Main/MTP Op 只接受 page-major，DFlash Full Op 只接受
head-major，不提供 arbitrary-stride 或 dual-layout execution path。

### 4.4 Logical position domain

Page table 使用 autoregressive cache ordinal，而不是 RoPE/MRoPE coordinate：

```text
logical block b covers cache positions [b*P, (b+1)*P)
```

Multimodal 三轴位置、`rope_delta` 和其他 position transformation 不改变 KV slot ownership。它们属于
Attention input metadata。

### 4.5 Fixed bytes per logical position

对一个 cache family 的 `layers=L`、KV heads `H`、head dimension `D`：

```text
BF16 bytes/token
    = 2(K,V) * L * H * D * 2

INT8-G64 bytes/token
    = 2(K,V) * L * H * D
    + 2(K,V) * L * H * (D/64) * sizeof(FP16 scale)
```

一个 homogeneous pool 的 logical page-group payload 是其全部 grouped planes 的 bytes/token 之和乘以
该 pool 的 `P`。Startup physical pool bytes 则由 registered plane storage spans 之和再加 slab/head
alignment 得出；alignment 不改变 allocator 的 page-group ID 计数。不同 pools 的 page-group payload
无需相等。

---

## 5. Physical page-group pool

### 5.1 One allocation unit within one pool

一个 Main Text page group 表示同一段 `P_main` positions 在全部 Main Text planes 中的 payload：

```text
Main Text page-group id = g

target layer 3 K plane   -> page[g]
target layer 3 V plane   -> page[g]
target layer 7 K plane   -> page[g]
target layer 7 V plane   -> page[g]
...
```

MTP 和 DFlash pools 各自拥有独立的 page-group ID namespace、free set 和 block tables。数值相同的
page ID 在不同 pool 中没有任何 ownership 关系。

### 5.2 Plane slabs

同一个 pool 内的 grouped planes 不要求组成一个连续 blob。每个 plane 拥有 Engine-lifetime-stable storage；
pool-local page-group ID `g` 按该 pool 的 closed physical order，在每个 plane 中选择对应的 logical page
group slices：

```text
Main/MTP plane:    [page 0: all heads] [page 1: all heads] ...
DFlash Full plane: [head 0: all pages] [head 1: all pages] ...

page-group g      -> plane 0 slices selected by g
                  -> plane 1 slices selected by g
                  -> ...
```

一个 pool 只有一个 page-group ID namespace、一个 free set 和一份 per-sequence block table。§7 中的
page-group payload 是 reservation/accounting unit 的总 bytes；不同 planes 之间不要求物理相邻。

Plane base 在 Engine lifetime 内保持不变。Consumer 使用 plane base、registered strides 和 `g` 计算地址；
不得把 block table 展开为 per-layer、per-head 或 per-plane device pointer arrays。Allocator 可以优先返回
连续 page IDs 改善 locality，但 kernel correctness 和 launch topology 不能依赖这种连续性。

### 5.3 Why K/V and layers remain grouped inside a pool

同一 pool 内的 K、V、code、scale 和 full-attention layers 具有相同 frontier 和 lifetime。将它们分别
分配不会产生可单独释放的有效资源，却会引入：

- 每层或每 plane 的独立 block table；
- 重复 reservation counters；
- layer-by-layer partial allocation failure；
- retained ownership 的重复 bookkeeping。

因此 Main Text layers 应分组，但 Main Text 与 MTP/DFlash 不应分组。

### 5.4 Fragmentation and locality

每个 pool 内所有 page groups 等价，因此不产生 variable-size external fragmentation，也不需要
compaction。Allocation success 只依赖该 pool 的 free-page 总数，不依赖 largest contiguous hole。

例如 Main Text pool 有 128 Ki token-equivalents，`P=64`，共 2048 pages：

```text
A owns 48 Ki = 768 pages
B owns 48 Ki = 768 pages
free          = 512 pages
```

A release 后，768 个旧 pages 与尾部 512 个 pages 可能被 B 的物理区间隔开。新请求 C 需要
64 Ki，即 1024 pages：

```text
total free pages = 1280
needed pages     = 1024
```

连续 allocator 会因为最大 hole 只有 768 pages 而失败；paged allocator 可以把 C 的前 768 个 logical
pages 映射到 A 的旧 pages，再从尾部取得 256 pages，因此无需搬移 B。

Retained allocation 持有的 pages 不是 free capacity。若 retained A 阻塞 active admission，Prefix Cache
先 eviction A；这是 occupancy 回收，不是 compaction。

唯一的 payload slack 是每个 pool allocation 的最后一个未填满 page，最多 `P-1` positions。对于
`P=64`，8 个 active allocations 在一个 pool 中的最大尾页 slack 为：

```text
8 * 63 = 504 token-equivalents
504 / 131072 = 0.38% of a 128 Ki pool
```

Allocator 应优先给同一 sequence 分配连续 page IDs，使相邻 logical pages 在 plane slab 中尽可能连续；
但连续 run 不是 admission 条件。找不到连续 run 时使用任意 free pages，不能因此拒绝 request。
Active pages 不搬迁。

---

## 6. Per-sequence allocation bundle

一个 admitted sequence 持有与 slot identity 无关的 allocation bundle：

```text
SequenceKVBundle
├── Main Text PoolAllocation
└── selected Backend PoolAllocation (MTP or DFlash Full, iff enabled)
```

每个 `PoolAllocation` 独立包含：

```text
PoolAllocation
├── ordered logical-block -> pool-local page-group mapping
├── mapped page-group count
├── total reserved entitlement
└── target-owned valid frontier
```

MTP 与 DFlash 互斥。Backend 关闭时 bundle 只有 Main；启用某个 backend 时，每个 admitted sequence
必须同时拥有 Main 与该 backend 的 allocation，不能按 request 降级成缺少 backend state 的 bundle。

### 6.1 Three extents per pool

每个 pool allocation 必须区分：

| Extent | Ownership |
|---|---|
| reserved entitlement | admission/resource layer；保证未来可取得的 pool-local pages |
| mapped extent | KV Store；已经绑定 page IDs 的逻辑范围 |
| valid frontier | target sequence state；当前可以被 consuming Op 读取的 prefix |

Mapped extent 可以暂时大于 valid frontier，用于 prefill chunk 或 speculative round 的 provisional writes。
Mapped 不等于 committed。

不同 pool allocations 可以具有不同 mapped extents 和 valid frontiers。Store 不计算它们之间的语义关系。

### 6.2 Slot execution views

Active slot 对每个 enabled pool 拥有一行固定地址的 device block-table metadata，最大宽度为：

```text
ceil(max_pool_logical_extent[s] / P[s])
```

一个 pool 的 rows 组成固定地址矩阵：

```text
device_block_tables[s][slot][logical_block] -> pool-local page-group ID
```

每行 contiguous，元素为 I32 page ID。行宽由该 pool 的 maximum logical extent 决定；并发 Engine 的
行数固定为 `max_concurrency`。矩阵是 execution metadata，不是 KV capacity，也不拥有 physical pages。

`PoolAllocation` 持有 authoritative ordered mapping；lane admission 时把 mapping 安装到对应 row。
Retained state 不占用已绑定的 table row；当前 runtime 的完整 SequenceState 物理上 lane-affine，因此 reuse
时重新绑定同一 lane row，而不是搬迁 fixed continuation state。KV allocator 本身仍不从 row 推导 ownership。
未映射的 tail entries 不具有 consumer-visible 含义，可以在 debug/test 中使用 invalid sentinel，但
production kernel 不为每次读取增加 page-ID bounds branch。

Single-sequence prefill/cached Op 取得一个 table row 的 `PagedKVLayerView`。Batched decode Op 取得共享
plane bases、完整 table matrix 的 `PagedKVBatchLayerView`，再通过独立 `table_rows[B]` selector 为每个
compact batch row选择 allocation。Compact row、control lane 和 block-table row 因此不必相同，也不要求
KV payload gather。

### 6.3 Stable execution unit

在一次 prefill chunk 或 decode round 开始前，KV Store 为每个可能写入的 pool materialize 本 unit 的
最大 logical extent，并发布完整 mappings。GPU work in-flight 期间：

- 所有参与 pools 的 block tables 不增删、不改写；
- page payload 不搬迁；
- consuming operators 使用该 unit 冻结的 valid-frontier inputs；
- slot recycling 和 retained ownership transfer 禁止发生。

所有 mapping 更新、frontier commit 和 page release 都发生在 GPU boundary。

---

## 7. Fixed page size

Page size 是 homogeneous pool layout 的属性，不是整个 KV Store 的全局语义。当前全部 registered
growing pools 固定为：

```text
P_main          = 64
P_mtp           = 64
P_dflash_full   = 64
```

三个 pools 拥有独立的 storage、page ID namespace 和 capacity，但采用同一个 `P=64`。`P` 不是 request
option，也不在 serving 期间动态变化。

### 7.1 Design basis

一个 pool 的 `P` 由 storage 和 consumer locality 决定：

- consuming Attention 常用 key tile 覆盖多少连续 positions；
- prefill chunk 或 proposal block 如何跨 page；
- page-table lookup、address discontinuity 和 boundary handling 的频率；
- per-sequence block-table metadata；
- active/retained allocation 的尾页 slack；
- 单 plane page 是否足够大，能形成连续、合并良好的读写区间。

Prefix hit granularity不参与 `P` 的选择。合法 retained frontier 可以位于 page 内任意 offset；只有完整
Linear Attention/backend state 是否存在才决定该 frontier 能否复用。

### 7.2 Main Text geometry

当前 target 的 main decode Attention 以 32/64-key 作为主要读取尺度，Text prefill chunk 是 128 的
倍数。固定 `P_main=64` 后：

- 一个 page 足以覆盖一个 aligned 64-key span；
- 128-token aligned prefill interval 只跨两个 pages；
- 128 Ki context 只需 2048 entries，native 256 Ki context 只需 4096 entries；
- 最大的 27B Main Text BF16 pool 每个 page-group 为 4 MiB，单 allocation 的尾页 slack 小于 4 MiB；
- block-table metadata 相对 KV payload 可忽略，同时 32-key tile 不跨 page、64-key tile 与 page 对齐。

### 7.3 Backend page sizes

MTP full Attention 的 context traversal 与相应 target full Attention 使用相同的 `P_mtp=64` 和
page-major order。DFlash proposal block 为 16 positions，`P_dflash_full=64` 正好容纳四个 proposal
blocks；其 Full pool 使用 §4.3 的 head-major page-run order。两者保留独立 pool ownership 和 capacity，
只共享 page size、allocation 与 block-table 语义。

### 7.4 Current pool payloads at `P=64`

下表只计算 KV payload，不含静态 slab alignment：

| Pool layout | KV storage | bytes/token | page-group payload | worst tail slack |
|---|---|---:|---:|---:|
| 27B Main Text | BF16 | 65536 | 4.0000 MiB | 3.9375 MiB |
| 27B Main Text | INT8-G64 | 33792 | 2.0625 MiB | 2.0303 MiB |
| 27B Main Text | FP8-E4M3-G64 | 33792 | 2.0625 MiB | 2.0303 MiB |
| 27B Main Text | NVFP4-G16 | 18432 | 1.1250 MiB | 1.1123 MiB |
| 27B Main Text | K8V4 (FP8 key / NVFP4 value) | 26112 | 1.5938 MiB | 1.5742 MiB |
| 35B-A3B Main Text | BF16 | 20480 | 1.2500 MiB | 1.2305 MiB |
| 35B-A3B Main Text | INT8-G64 | 10560 | 0.6445 MiB | 0.6345 MiB |
| 35B-A3B Main Text | FP8-E4M3-G64 | 10560 | 0.6445 MiB | 0.6345 MiB |
| 35B-A3B Main Text | NVFP4-G16 | 5760 | 0.3516 MiB | 0.3471 MiB |
| 35B-A3B Main Text | K8V4 (FP8 key / NVFP4 value) | 8160 | 0.4980 MiB | 0.4932 MiB |
| 27B MTP | BF16 | 4096 | 0.2500 MiB | 0.2461 MiB |
| 27B MTP | INT8-G64 | 2112 | 0.1289 MiB | 0.1269 MiB |
| 27B MTP | FP8-E4M3-G64 | 2112 | 0.1289 MiB | 0.1269 MiB |
| 27B MTP | NVFP4-G16 | 1152 | 0.0703 MiB | 0.0693 MiB |
| 27B MTP | K8V4 (FP8 key / NVFP4 value) | 1632 | 0.0996 MiB | 0.0986 MiB |
| 35B-A3B MTP | BF16 | 2048 | 0.1250 MiB | 0.1230 MiB |
| 35B-A3B MTP | INT8-G64 | 1056 | 0.0645 MiB | 0.0634 MiB |
| 35B-A3B MTP | FP8-E4M3-G64 | 1056 | 0.0645 MiB | 0.0634 MiB |
| 35B-A3B MTP | NVFP4-G16 | 576 | 0.0347 MiB | 0.0342 MiB |
| 35B-A3B MTP | K8V4 (FP8 key / NVFP4 value) | 816 | 0.0498 MiB | 0.0493 MiB |
| 35B-A3B DFlash Full | BF16 | 4096 | 0.2500 MiB | 0.2461 MiB |

27B Main Text BF16 的 4 MiB page group 分布在全部 full-attention planes。单层单个 K 或 V plane
每个 page ID 对应的 aggregate bytes 为 128 KiB；35B-A3B Main Text BF16 对应 64 KiB。Consumer 始终
看到一个 pool-specific typed plane view，而不是跨模型机制的 composite payload。

假设 page ID 为 32-bit，128 Ki context 的单个 block-table row 为 8 KiB。即使
`max_concurrency=8` 且每个 slot 同时持有 main 与一个 backend row，全部 metadata 也只有 128 KiB。

---

## 8. Vector reservation and admission

NInfer 不支持 preemption，因此 admission 必须为 sequence 的最大物理 KV extent 建立完整 reservation
vector。Target 根据 request 和 fixed Engine mode 计算：

```text
KVReservation(request) = {
    main_total_pages,
    optional_backend_total_pages,
}
```

计算包含：

- prompt 尚未 materialize 的 main/backend positions；
- maximum permitted generated output；
- selected backend 可能触及的 bounded provisional tail；
- 每个 pool 自己的 page rounding；
- retained bundle 已经持有的 mapped pages；
- request 是否能够或必须建立 backend continuation。

对每个 pool `s` 分别保持：

```text
active_mapped[s]
+ active_reserved_but_unmapped[s]
+ retained_mapped[s]
<= total_page_groups[s]
```

Admission 是跨所有 pools、fixed state 和 output capacity 的原子 transaction。任何一个必要 pool 无法
完成 reservation，request 都不获得 slot 或部分 allocation。

这个 per-request vector check 不表示 backend 是一个可以正常先于 main contract 耗尽的独立 admission
维度。Startup `KVCapacityProfile` 必须满足 §3.3 的 active-set implication：当 request 在 slot、fixed state
和 advertised main capacity 上可 admission 时，selected-backend reservation 也必须可兑现。Retained
backend pages 在判断前先按 active-priority policy eviction。

Reservation 只承诺 pool-local page 数量，不提前选择 IDs。Prefill/decode 推进把 reserved capacity 转为
mapped pages，不改变总 entitlement。因此一个 admitted request 不会因其他 request 后来增长而失去
已经承诺的 KV capacity。

Retained bundle 没有 future-growth reservation。Claim 时，各已有 allocations 从 retained mapped 转为
active mapped，并为 incoming suffix、output 和 provisional tail 分别预留差额。

Boundary claim 的 admission check 使用 checkpoint 截断后的 mapped vector；trailing full pages 可以在同一
atomic transaction 中转为可用容量，但在完整 reservation vector 成功前不修改 retained ownership 或
mapping。

Engine 选定的 speculative backend 在 Engine lifetime 内固定。启用 backend 时，每个 admitted sequence
在整个 active lifetime 都保留对应 allocation 和 entitlement；某一 round 因剩余 output/context 只能执行
ordinary target progress，不构成 backend capability 降级，也不能据此释放 backend state。完成时要么把
完整、可继续的 bundle 一起 retain，要么释放整个 bundle。

Admission 被 retained occupancy 阻塞时，Prefix Cache 选择并释放完整 retained entries，再重新执行
atomic admission。KV Store 不自行选择 eviction victim。

---

## 9. KV lifecycle

### 9.1 Admission

```text
WAITING
  -> claim optional retained SequenceKVBundle
  -> reserve required pages in every pool
  -> bind bundle to active sequence state
  -> install pool mappings in an active slot execution view
```

这些步骤与 fixed Linear Attention/backend state 和 output capacity 一起构成 concurrent architecture 的
atomic admission transaction。

### 9.2 Prefill chunk

在 chunk launch 前，target 确定该 chunk 会写哪些 pools 以及各自最大 position。KV Store 分别
materialize 所需 pages。Chunk 成功后，target 才推进对应 pool frontiers。

Chunk 内部分 layers 已写、但 unit 未成功完成时，不发布新的 frontier；GPU/state-integrity failure 按
Engine-wide failure 处理。

### 9.3 Ordinary decode

Main Text decode 通常增加一个 materialized position。当前尾页尚有空间时不分配；跨越
`P_main` boundary 时，在 round launch 前从 main entitlement 中绑定下一个 page。

Backend pool 是否在同一 round 增长由 target decode mode 决定，不与 main page ID 绑定。

### 9.4 Truncate and rollback

每个 pool 根据自己的 valid/provisional frontier 独立计算需要保留的 page 数：

```text
needed_pages[s] = ceil(max(valid_frontier[s], provisional_frontier[s]) / P[s])
```

完全位于该范围之后的 pool-local pages 返回对应 free set。最后一个部分使用的 page 保留；frontier
之后的 bytes 可以是 stale data，但不得进入 execution view 的有效范围。

### 9.5 Finish, retain, release

Request 到达 model completion 后执行两种互斥操作之一：

```text
retain:
    active sequence transfers complete SequenceKVBundle ownership to Prefix Cache

release:
    every PoolAllocation returns mapped pages to its own pool
    all unused reservations are cancelled
```

启用 speculative backend 时，只有 Main、backend 和其他 continuation state 位于同一 exact frontier 的
完整 bundle 才能进入 Prefix Cache。不完整状态释放整个 bundle，不能发布 target-only reusable entry。

Slot 和 device table rows 随后可以复用。Network response lifetime 不延长 KV ownership。
Cancellation 在第一个观察到它的 GPU boundary release bundle；不修改 in-flight round mappings。

---

## 10. Prefix reuse

### 10.1 Reusable checkpoints

一个 retained entry 发布 target 已证明拥有完整 continuation state 的 reusable checkpoints。当前
Qwen3.6 retained sequence 包含：

- current resume frontier；
- 一份有效时的 typed rewrite checkpoint，其 kind 为 `TurnClosure` 或 `ResponseReplay`；
- 普通 Text/None/MTP 的有界 RAM prefix checkpoints（Vision、DFlash、稀疏 RAM-KV 不启用）。

每个 checkpoint 都必须同时描述：

- Main Text allocation 可到达的 frontier 和 page mapping；
- selected backend 的 allocation、frontier 和 continuation state（backend 关闭时无此项）；
- Linear Attention state 和继续执行所需的 hidden state；
- position/model-continuation metadata；
- 与上述状态一致的 prefix identity。

Current resume frontier 和 rewrite checkpoint 引用同一个 exclusively owned KV bundle；checkpoint 不是第二份
KV allocation。Incoming prompt 的复用路径为：

- prompt 正好结束在 current resume frontier，且 decode anchor 完整时，直接成为 decode-ready；
- prompt 完整包含 current resume frontier 并有 suffix 时，从该 frontier prefill suffix；
- prompt 正好结束在 matching rewrite checkpoint 时，恢复 checkpoint 并从其 hidden state 完成
  finalization；
- prompt 匹配已保存 rewrite checkpoint 并在其后有新 suffix 时，claim bundle、truncate 到 checkpoint
  frontier、恢复 checkpoint，再 prefill suffix；
- 较短输入或后半段被修改时，选择完整 identity 匹配的最远 RAM prefix checkpoint，
  恢复后只 prefill 剩余 suffix；没有任何完整匹配 checkpoint 时才是 cache miss。

`TurnClosure` / `ResponseReplay` 只记录快照的捕获用途，不改变 payload 的数学内容和 page ownership。
只要完整 prefix identity 匹配，runtime 可以跨当前 desired kind 恢复已有快照，并按实际快照 kind 报告
restore path。新 desired frontier 已落在 selected reuse frontier 之前且没有对应快照时，不回退 page
allocation 来强制重算；本次保留既有快照并延迟新 capture。

RAM checkpoint 是所有 compute ranks 的原始 convolution / FP32 recurrent bytes 加 primary rank 的
normalized tail hidden，不是另一份 KV。每 Program 的 image payload 上限为 2 GiB，按
`max_concurrency` 均分；预算不足容纳一份完整 image 的 lane 不启用此扩展。复用开启且至少可容纳
两份 image 时，先在 `min(64, max(1, prompt_tokens/2))` 保存早期检查点，再回到原有 chunk grid。
后续 interval 按 prompt 长度与 image 容量计算，并向上取整到完整 prefill wave，只在跨越 interval
的实际 chunk 末端及最终 prompt frontier 捕获，不复制每个小 chunk。追加历史达到预算后回收
最冗余的内部 image，可容纳两份时保留首个和最新端点；不逐 token 保存整个历史。Transfer 同步完成后
image 才可见，不增加显存。捕获和 suffix 前的恢复计入 prefill 时间；MTP exact hit 的延迟恢复计入
首次 decode 时间，不计入首 token 延迟。

Claim 时仍校验 token/type/position/media identity，并把 Main/MTP KV truncate 到所选 frontier。
Suffix prefill 前恢复每个 rank 的 GDN 分片。MTP exact hit 的首 token 仅从已保存 tail hidden 采样；
Sequence 可继续独占持有该 frontier 的完整 RAM image，用显式 deferred frontier 标记 GPU GDN slot
尚不可读。首次 decode 或后续 suffix prefill 消费状态前原样恢复；首 token 即 terminal 时保留完整
image，不必先上传 GDN。重选 GPU rewrite checkpoint、导入另一 RAM image、full reset 或 eviction
会替换/清除该标记，不能把旧 GPU slot 当作所选 frontier。MTP bridge/proposal 在首 token 发布后、
首次 decode 前物化，仍使用同一 bridge 公式。切换分支时丢弃
所选 frontier 之后的 images 的有效标记，避免旧分支状态被新 ledger 误认。Full reset 使旧
frontiers 全部失效，但复用有界 host buffers，避免每次无关请求重新分配/清零大量 RAM。
取消释放当前 lane 的 images。Retained eviction 或覆盖旧分枝前，可将完整状态转入下述历史缓存；
关闭 prefix reuse 的新请求不捕获新检查点，也不使用历史命中，已有历史仍按预算淘汰。
只报告 checkpoint frontier 为 cached tokens，其后即便 token 相同也按
实际重算计费。这是完整状态恢复，不是稀疏注意力；额外 prefill 分块可能改变浮点结合顺序，
不能据此声称与不同分块的 cold run bit-equivalent。

没有对应完整状态时不能直接截断到 common prefix；限制来自 Linear Attention/backend continuation
state，而不是 KV page size。

### 10.2 Non-page-aligned frontier

例如 Main Text `P=64`、retained frontier `F=1000`：

```text
mapped main pages = ceil(1000 / 64) = 16
last page valid offsets = [0, 40)
```

Ownership transfer 后可以从 logical position 1000 继续。无需把 frontier 向下取整到 960，也无需复制
或重算最后一页。Backend allocation 使用自己的 `P` 和 frontier 独立描述，不要求与 main 尾页对齐。

### 10.3 Exclusive bundle ownership

一个 retained bundle 同时只能被一个 active request claim。所谓 pin 是 retained entry 持有各 pool
allocations，使相应 IDs 不属于各自 free sets；不需要 page refcount 或特殊 allocator role。

选择 rewrite 或 RAM prefix checkpoint 时，claim transaction 保留包含 checkpoint frontier 的最后一个部分 page，并把其后的完整
pages 返回各自 pool；随后各 pool 的 exact frontier 和 fixed continuation state 一起切换到该 checkpoint。
该过程不复制 retained KV payload。

多个 active requests 不共享同一可写 retained bundle。已完成 sibling 可以先归档完整 KV/GDN，再为
新 lane 分配私有 GPU pages 并恢复。并发请求之间不共享可写 KV 或 GDN，不引入 GPU page refcount/COW。

### 10.4 Historical branches

Text/None/MTP、完整 GPU KV、prefix reuse 开启时，在覆盖/截断 retained 分枝或驱逐 lane 前，
Program 将有效 Main/MTP KV 原始字节保存为不可变 host chunks（每块64页/4096 tokens），同时保存
完整 per-rank GDN 和 tail-hidden 检查点、token ledger 与 prefix identity。首 token 快路径仍直接
使用当前 lane 的 resident 状态；只有需要换分枝时发生历史 KV 传输。

Planner 在 resident 和历史分枝中选择 identity 完整匹配的最远检查点。恢复历史时先在新 request
的独占 GPU allocation 中导入原始 KV，各 plane/head 按 image 的完整 stride 读取，再恢复对应
GDN/tail/MTP bridge。分枝内没有保存完整状态的位置仍要重算；cached tokens 只报告保存的 frontier。
`ABD → ABC → ABDE` 因而可恢复 ABD 的检查点，并继续 E；多个对话树进入同一历史集合。
来自同一已恢复 lineage、未被覆盖的完整 host chunk 可以共享；独立重算的相同 token 不据此合并
KV，以免把不同浮点关联结果混为同一状态。部分尾块重新导出，GPU pages 始终私有。

`--prefix-cache-tokens` 默认384000，0关闭历史缓存，保留原有当前 GPU reuse。
预算只计算历史中不重复的 Main Text chunks，按64-token页取整；不乘 TP rank，也不重复计算共享块。
超限时按 LRU 删除分枝，比较顺序为：
先比该分枝的独占字节数是否大于 0（独占字节数为 0 的分枝排在能释放内存的分枝之后），再比最近
使用时间戳升序（更久未命中的先淘汰），最后比独占字节数降序（一次多释放一点）。最近使用始终是
主键：淘汰单位是整枝且分枝大小高度异质，若以独占字节数为主键会优先淘汰热分枝。
"独占字节数"指该分枝持有的 chunk 中不被任何其他归档分枝共享的那部分字节数；lane 对 chunk 的
引用不计入，因为整枝淘汰时所有 lane 的分枝引用都会被清除。
归档 GDN images 另有每 Program 2 GiB上限，
先从最冷分枝移除内部检查点，仍不够则淘汰分枝；
当前 lanes 的 images 仍受独立2 GiB预算限制。
QUASAR INT8-G64 的384K主KV加MTP约12.8 GiB主机RAM；按1M tokens折算约33.4 GiB，此外还有状态、元数据和传输期间的临时所有权。
这不是 RSS 硬上限。已选择的 plan 持有恢复资源直到 admission 完成，预算淘汰不会使其悬空。
Vision、DFlash、稀疏 RAM-KV 不进入此缓存。此传输不改 codec 或重算 GDN，但不同 suffix/prefill
分块可能改变浮点关联；不能声称与不同 schedule 的 cold full-prefill 输出逐位一致。

---

## 11. Speculative decoding

MTP/DFlash runtime 不管理自己的显存 allocator。它们的 growing KV 仍从 common KV Store 中 target-defined
backend pool 获取，只是与 Main Text pool 物理分离。

一次 speculative round 的 KV 过程是：

```text
1. main/backend reservations 已在 admission 时完成
2. round boundary 分别 materialize 本轮各 pool 最大可能触及的位置
3. target writes provisional Main Text KV
4. backend writes provisional MTP 或 DFlash KV
5. acceptance 产生 target-owned committed frontiers
6. rejected tails 在各 pool 中分别变为 logically unreachable
7. 各 pool 独立释放不再引用的完整 trailing pages
```

不同 requests 接受不同 proposal length，只改变各自 bundle frontiers，不形成新的 pool type。Rejected
bytes 可以留在部分尾页；后续 append 在它们重新变为 valid 前必须完整覆盖对应 code 和 scale planes。

KV Store 不理解 proposal、verify 或 acceptance，也不推导 Main Text、MTP 与 DFlash frontiers 之间的
关系。Target 把每个 pool 的最终 frontier 作为 transaction result 提交。

---

## 12. KV resources outside growing pools

并非所有 K/V-shaped state 都按 context 增长：

| Resource | Storage class | Reason |
|---|---|---|
| target full-attention KV | Main Text paged pool | 每个 target materialized token 增长 |
| MTP persistent KV | MTP paged pool | 独立 MTP frontier |
| DFlash full-context KV | DFlash Full paged pool | 独立 DFlash context frontier |
| DFlash local sliding-window KV | fixed per-sequence KV state | 容量固定为 window，不随总 context 增长 |
| DFlash boundary-local snapshot | fixed per-sequence KV state | 固定 checkpoint payload |
| Vision/temporary query K/V | shared execution workspace | 只在一个 operator/phase 内存活 |

### 12.1 Fixed cyclic physical contract

DFlash local sliding-window 和 boundary-local snapshot 使用同一个 closed cyclic layout，但拥有彼此独立的
storage。当前 registered target 对每个 local layer 固定为：

```text
capacity        = 4096
padded_capacity = 4096
K/V dtype       = BF16
K/V shape       = [128, 4096, 8] = [D, padded_capacity, Hkv]

nb[0] = sizeof(BF16)
nb[1] = D * nb[0]
nb[2] = padded_capacity * nb[1]

physical_slot(p) = p mod capacity
K[d,h,p] = k[d, physical_slot(p), h]
V[d,h,p] = v[d, physical_slot(p), h]
```

每个 active sequence 持有五层 local K/V 和五层等形状 boundary-local K/V。两组 plane bases 在其 fixed
state unit lifetime 内稳定；save/restore 复制完整五层 payload，不能通过 aliasing 让 live local state 与
checkpoint 共用可写 storage。

`CyclicKVCacheLayerView` 只携带 contiguous K/V tensors、capacity 和 geometry，不携带 block table、page
ID、allocator handle 或 mutable frontier。Caller 用绝对位置和 live interval 定义有效内容。Cyclic storage
不进入 growing pools，不参与 page reservation，不使用 `PagedKVLayerView`，也不因 paged migration 改变
modulo/window 语义。

Fixed KV state 从按 admitted sequence 管理的 fixed-state pool 获取。Engine 必须始终能够为
`max_concurrency` 个 active sequences 提供这类固定资源。当前 retained entry 只使用原 lane 的空闲
fixed unit；new admission 可以 claim 或先驱逐 retained entry，不能降低 active concurrency guarantee。

---

## 13. Correctness invariants

1. 一个 page-group ID 在其所属 pool 内至多属于一个 active 或 retained allocation；
2. pool grouping 只包含共享 frontier、lifetime 和 page geometry 的 planes；
3. reserved-but-unmapped entitlement 不能被同一 pool 的其他 request 或 retained entry 消费；
4. admission 对完整 pool reservation vector 原子成功或失败；
5. 一个 execution unit 内所有 pool mappings 不变；
6. operator 只能读取对应 pool valid frontier 内的 positions；
7. frontier publish 前，该 pool position 的完整 K/V 以及必要 code/scale planes 必须已经写入；
8. page recycle 不要求清零，但新 owner 不得从旧 frontier 或 stale bytes 推导有效状态；
9. page mapping 使用 cache ordinal，不使用 RoPE/MRoPE coordinate；
10. prefix hit 必须由完整 SequenceState 证明，KV token match 或 page match 本身不构成 hit；
11. active pages 不因 compaction、retained eviction 或其他 request growth 被搬迁；
12. admitted request 的合法最大 per-pool growth 必须始终被 reservation vector 覆盖；
13. `KVCapacityProfile` 必须按 §3.2–§3.3 从 `max_context`、`kv_capacity`、`max_concurrency` 和 selected
    backend 唯一导出；MTP physical headroom 不扩大 per-allocation logical capacity，backend 不得先于
    Main entitlement contract 耗尽；
14. 一个 pool allocation 的 logical block 在该 pool 全部 grouped planes 中使用同一个 page-group ID；
15. active slot table row 只镜像 allocation mapping，不拥有 page payload 或 frontier；
16. growing-cache Op 只消费 `PagedKVLayerView` 或 `PagedKVBatchLayerView`，不取得 allocator、request
    identity 或 lifecycle authority；
17. K/V、code 和 scale 的 logical axes、pool-specific closed physical order、exact strides 和 storage
    bounds 必须与 §4.2 一致；
18. 一个 page-group ID 在全部 grouped planes 中选择同一 logical page group，但不要求这些 slices
    物理相邻；
19. DFlash local 与 boundary-local 分别拥有 §12.1 的完整 fixed cyclic payload；absolute position 只通过
    `p mod 4096` 选择 physical slot，两者不共享可写 backing storage；
20. MTP Vision prefill，以及任一 selected backend 下的 prefix reuse 和 ordinary tail round，都不得把
    sequence 降级为缺少该 backend continuation state。

---

## 14. Edge cases

| Case | Required behavior |
|---|---|
| context 在 page 中间结束 | 只推进 exact frontier，保留相应 pool 的部分尾页 |
| prefill chunk 跨多个 pages | launch 前分别 materialize 所需 pool pages，unit 内 mappings 冻结 |
| speculative tails 不同 | Main、MTP 或 DFlash 按各自 frontier 独立 trim |
| accepted length 为零 | target 决定各 pool progress；KV Store 不产生特殊状态 |
| retained frontier 非 page-aligned | 原 offset 精确复用，不向 page boundary 取整 |
| prompt 正好结束在已保存 rewrite checkpoint | exclusive claim 后恢复完整 checkpoint，从 checkpoint hidden 完成 finalization |
| 命中已保存 rewrite checkpoint 且有 suffix | exclusive claim 后 truncate pages、恢复完整 checkpoint，再 prefill suffix |
| 更短 token prefix match | 恢复其内最远完整 checkpoint 并重算尾段；无任何 checkpoint 则 miss |
| retained occupancy 阻塞 admission | Prefix Cache eviction 完整 entry 后重试 atomic admission |
| retained eviction 后，request set 满足 main contract 但 backend reservation 失败 | startup sizing 或 accounting invariant violation；不是正常等待条件 |
| request cancellation | in-flight unit 完成后的 boundary release bundle |
| admitted request materialize 时无 free page | reservation-accounting violation，作为 Engine failure |
| 一个 request 使用 main pool 大部分容量 | 合法，只要其他 per-pool entitlements 仍满足 invariants |

---

## 15. Consumer boundary

Paged KV storage 同时服务 single-sequence prefill/cached routes 与 batched decode routes：

```text
shared typed page planes + fixed block-table matrix
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
one selected table row   table_rows[B] selectors
single-sequence Op       batched decode Op
```

Storage view 只解释 physical planes 与 page translation。Per-row context lengths、valid columns 和 compact
batch membership 由 consuming Op 的 typed inputs 表达；allocator、frontier commit 和 prefix ownership 均不
进入 view。

### 15.1 `PagedKVLayerView`

Single-sequence growing KV consumer 使用一个 non-owning typed view。Tensor shape 同时表达 logical
extent 和所属 pool 的 closed physical order。逻辑字段为：

```text
PagedKVLayerView
├── k_pages           Tensor (route-closed physical axes)
├── v_pages           Tensor (route-closed physical axes)
├── k_scale_pages     optional Tensor (same pool order)
├── v_scale_pages     optional Tensor (same pool order)
├── block_table       I32 Tensor [Nlogical]
├── head_dim          D
├── num_kv_heads      Hkv
├── dtype             BF16 or I8
└── quant_group       0 or 64
```

`P` 和 `Nphysical` 由 route 对 page tensors shape 的解释给出，logical capacity 为
`Nlogical*P`。当前所有注册
growing routes 只接受 `P=64`；kernel 将其作为 compile-time fact，而不是在 inner loop 中执行 runtime
division。Main/MTP causal routes 只接受 contiguous `[D,P,Hkv,Nphysical]` 及相同 order 的 scale
planes；DFlash Full append/context routes 只接受 contiguous `[D,P,Nphysical,Hkv]`。Op 不接受 permuted、
arbitrary-stride 或另一 pool profile 的 growing view。

同一 pool 的每个 layer view 引用不同 plane slabs，但引用同一个 active slot block-table row。View 不含：

- allocation、reservation 或 free-list handle；
- request identity、slot identity 或 batch row；
- mapped extent 或 valid/provisional frontier；
- prefix-cache ownership 或 backend mode；
- per-page K/V pointers。

这些事实分别属于 KV Store、target sequence state 或 scheduler。Consumer wrapper 根据 Tensor shape 和
execution envelope 验证静态范围；caller 保证实际访问位置已 mapped 且位于该 Op 声明的有效域。

### 15.2 `PagedKVBatchLayerView`

Batched growing KV consumer 使用同一组 typed plane tensors 和完整 block-table matrix：

```text
PagedKVBatchLayerView
├── k_pages / v_pages
├── optional k_scale_pages / v_scale_pages
├── block_tables       I32 Tensor [Nlogical,C]
├── head_dim / num_kv_heads
└── dtype / quant_group

Op inputs
└── table_rows         I32 Tensor [B]
```

`table_rows[b]` 为 compact row `b` 选择一个 active allocation 的 table row。View 不内嵌 `B`、membership、
context length 或 valid-column metadata；同一 exact-`B` invocation 可以选择任意互不冲突的 active rows。
Plane bases和table matrix base在Engine lifetime内稳定，row selector和table content是round data。

### 15.3 Device address contract

对当前 `P=64`，两类 route 共享 page translation：

```text
logical_block = position >> 6
page_offset   = position & 63
physical_page = block_table[logical_block]

Main/MTP element_address = plane_base
                         + d             * nb[0]
                         + page_offset   * nb[1]
                         + kv_head       * nb[2]
                         + physical_page * nb[3]

DFlash element_address  = plane_base
                         + d             * nb[0]
                         + page_offset   * nb[1]
                         + physical_page * nb[2]
                         + kv_head       * nb[3]
```

Batched consumer 先使用 `table_rows[b]` 选出 `block_tables[:,table_rows[b]]`，随后执行完全相同的
logical-block translation；batch axis 不改变 pool layout 或 page ID domain。

INT8 scale 使用 quant group `d/64` 作为第一维坐标，并使用 scale Tensor 自己的 `nb`。一个 key tile
取得 `physical_page` 后，同一 pool 的 K、V、code 和 scale 都复用该 page-group ID。Exact strides 由
§4.2 对该 pool 唯一确定。

上述公式是 Op contract，不要求 production kernel 在每个 element 上执行四次通用整数乘法。Wrapper
验证 route-closed strides；CTA 在 page/head 粒度计算 base 并广播，inner loop 继续使用静态 row/vector
offsets。Production kernel 不检查 page ID 是否为 sentinel；mapping completeness 已由 execution-unit
materialization 保证。

### 15.4 Pool-to-consumer binding

Target/runtime 在调用 Op 前组合两类互不拥有的 view：

```text
pool.layer_planes(layer)
        +
selected allocation table row or table matrix
        =
PagedKVLayerView or PagedKVBatchLayerView
```

Main Text consumer 只能绑定 Main Text pool；MTP consumer 只能绑定 MTP pool；DFlash full-context
consumer 只能绑定 DFlash Full pool。Common Op 不接收 pool kind，也不根据 target、layer role 或 backend
string 选择 pool。

---

## 16. Op contracts

Growing-cache 参数只接受 paged view；不存在 parallel continuous overload，也没有名为
`paged_attention` 的第二套数学 Op。Paging 是 cache storage/addressing contract；Attention 的公式、
可见域和 per-sequence isolation 保持不变。Exact ABI 由对应 `include/ninfer/ops/` header 负责，本文只定义
storage/view boundary。

### 16.1 Affected entries

| Entry | Cache contract | State effect |
|---|---|---|
| `gqa_attention` | writable `PagedKVBatchLayerView` + `table_rows[B]` | 为 `B` 条独立 sequences append valid K/V columns，并执行一次 ragged causal Attention |
| `gqa_attention_cached` | read-only `PagedKVLayerView` | 只读已经 populated 的 paged cache |
| `gqa_kv_append` | writable `PagedKVLayerView` | 写入全部 supplied rows，BF16 copy 或 INT8-G64 encode |
| `kv_cache_append_prefix` growing entry | writable `PagedKVBatchLayerView` + counts/table rows | 只写每行 device count 选择的 exact prefix |
| `bidirectional_gqa_attention` | read-only `PagedKVBatchLayerView` + table rows | batched 读取 DFlash Full pool；query K/V 仍是 transient Tensor |
| `kv_cache_append_prefix` cyclic entry | batched `CyclicKVCacheLayerView` + lane selectors | DFlash local fixed window，不属于 growing pool |
| `swa` | batched `CyclicKVCacheLayerView` + lane selectors | DFlash local fixed window，不属于 growing pool |

这些 entries 不构成 parallel storage-overload family。Workspace capacity query 由
现有execution envelope和token interval决定；paging不会成为一个workspace route，也不额外申请与context
长度成正比的transient buffer。

Growing `KVCacheLayerView` 和依赖连续 `[D,padded_context,Hkv]` 的实现不属于产品。固定 cyclic storage
拥有独立 layout/container，不复用 paged pool，也没有 continuous-growing backing abstraction。

### 16.2 Tensor domains

Main Text 和 MTP causal `gqa_attention` 接受 request-major batched tensors：

```text
Q/Out          BF16 [D,Hq,W,B]
K/V            BF16 [D,Hkv,W,B]
positions      I32  [W,B]
valid_columns  optional I32 [B]
table_rows     I32  [B]
```

`B=1` 覆盖 single-sequence prompt/decode route；`B=2..8` 覆盖 batched decode/verify 的 `W=1..16`。
`valid_columns[b]` 只让每行的 prefix `[0,Vb)` 生效。`positions` 是 KV logical ordinal，不是
RoPE/MRoPE coordinate。对 row `b` 的 query position `p`，causal visible domain 仍是该 allocation 的
`[0,p]`；page boundary 不产生 mask boundary。

`gqa_attention_cached` 和 `gqa_kv_append` 保留 single-sequence `[D,H,T]` tensor domain，用于 prefill
拆分路径，不构成第二套 growing-cache storage contract。

DFlash full-context entry 使用 `[D,H,W,B]` query block、per-row `context_lengths[B]`、
`valid_columns[B]` 和 `table_rows[B]`。每行只读取自己 allocation 的 context `[0,Lb)`，再加该行完整
transient query K/V segment；不同 rows 的 KV domain 永不互相可见。

### 16.3 Wrapper validation and caller promises

Wrapper 必须验证：

- K/V page tensors 的 logical geometry 一致、`P=64`，并精确匹配该 route 在 §4.2 的 closed
  contiguous order；
- physical page count、head geometry、dtype 和 optional scale planes 一致；
- single view 的 block table 是 contiguous I32 `[Nlogical]`；batch view 的 table matrix 是 contiguous
  I32 `[Nlogical,C]`，row selectors 是 contiguous I32 `[B]`；
- BF16 cache 不携带 scale planes，INT8-G64 cache 的 scale shape 和 strides 完整；
- causal `max_visible_keys <= Nlogical*P`；
- DFlash `max_context <= Nlogical*P`；
- input/output Tensor domain 与当前 entry 的已注册 geometry 一致。

Wrapper 不读取 device positions、context length、commit count 或 page IDs。Caller 保证：

- execution envelope 覆盖本次 exact device values；
- page tensors 由 pool binding 在对应 registered plane storage bounds 内建立；
- 本次最大可能访问的每个 logical block 已在 launch 前 materialize；
- read domain 不超过 target-owned valid frontier；
- writable rows 的全部 K/V code/scale bytes会在 frontier publish 前完成；
- Op in-flight 期间所有 selected block-table rows 不变化。

对 device-count prefix append，materialization 按 envelope 的最大可能 per-row write extent完成，而不是按
host 不可见的 exact counts 猜测。每行 rejected tail 不写入，Op 本身也不推进 frontier。

---

## 17. Kernel addressing design

### 17.1 Addressing primitive

Kernel 只接收 layer plane bases、一个 block-table row pointer 和现有 execution inputs。Page translation
应是 route-local inline device primitive；当前生产 route 对 `P=64`、其 closed physical order、head
geometry 和 codec 编译期专用。Page/head bases 在 CTA 或 tile 粒度计算并共享，不能把 stride formula
机械地留在每次 scalar/vector access 上。

不得实现一个在 inner loop 中解释 arbitrary page size、arbitrary layout 或 cache-kind variant 的通用
runtime accessor。可以共享 shift/mask、page-base calculation 和 INT8 codec 等窄 primitive，但 BF16、
INT8、causal prefill、causal small-T 和 DFlash context 保留各自可独立优化的 kernel body。

### 17.2 Causal small-T BF16

现有 small-T partial/reduce 分解保持不变：

```text
partial grid: (KV head, split)
reduce grid:  (Q head, D chunk, query token)
```

不增加 batch dimension。寻址约束为：

1. growing cache 寻址不包含基于 `padded_context` 的 flat cache index；
2. 对每个 logical key tile 取得一次 page ID，计算当前 KV head 的 page-local K/V bases；
3. page ID 在 CTA 内共享，不能由每个 vector lane 重复查询；
4. current K/V rows 仍从 input Tensor直接参与 Attention，同时写入对应 page；
5. 不让其他 split依赖本 split的 cache write；
6. partial accumulator、softmax statistics 和 reducer layout 不因 paging 改变。

当前 BF16 key tile 为32 keys，`P=64`恰好包含两个 tiles。Route planner必须避免保留会产生任意
`split_start` 的 `ceil(window/active_splits)` 分割。正常路径按完整32-key tiles分配；极短 context 若为
增加并行度拆分一个 tile，sub-page span 的 start/end 也必须落在 page-local有效范围内。任何 vectorized
global load 都不得跨两个 physical pages。

### 17.3 Causal small-T INT8-G64

INT8 code和FP16 scale使用同一 page ID。一个 key tile 的 translation 顺序为：

```text
logical tile -> physical page ID
             -> K/V code page bases
             -> K/V scale page bases
```

32/64-key implementation blocks都整除 `P=64`。Route可以继续针对 T 和 context选择不同 warp数、
key block和dynamic shared-memory profile，但 split span必须以 page-compatible tile units表达。现有24、
480等经验跨度不是语义；若它们造成跨页tile，必须在 paged route tuning 中重新选择，而不能为
保留旧 heuristic引入逐元素boundary branch。

Append/encode阶段应以至少 `(token, kv_head)` 为page-translation共享单位。四个64-d quant groups不能
各自从global memory重复加载同一个 block-table entry。Codec公式和最终 code/scale bits不变。

### 17.4 Causal prefill and cached prompt route

Prefill 保持现有两阶段效果：

```text
fill current K/V rows into cache
    -> Attention reads complete populated history
```

Fill kernel按每个 logical token选择 page。一个 execution unit可以从 page中间开始并跨任意数量pages；
不要求 prefill chunk、retained frontier或positions[0] page-aligned。

Attention key loop继续从logical position 0遍历到当前query可见上界。当前 BF16和INT8 prefill的
key tile均为64，因而一个完整key tile正好对应一个physical page：

```text
logical block b -> block_table[b] -> one K page group and one V page group
```

每个 tile 的 page ID 在 K stage 和 V stage 之间复用。现有 Q staging、online softmax、MMA和output
epilogue不因 paging 改变。最后一个partial tile继续通过logical visibility mask清零越界rows，不能读取
未初始化page tail作为有效key。

Cached prompt route使用相同page-aware key traversal，但不执行fill。

### 17.5 Standalone append

Full append和device-count prefix append都直接写最终physical pages，不建立连续staging cache。

- BF16 copy：一个 `(token, kv_head)` work unit查询一次page并协作复制完整D；
- INT8 encode：同一work unit复用page ID写code与scale；
- sequential positions允许一个CTA处理多个tokens，但跨page时必须重新取得page ID；
- device-count prefix route先读取一次合法count，再只调度或mask `[0,count)`；
- paged与cyclic append编译为不同physical-address routes，不在每个store上保留runtime cache-kind branch。

### 17.6 DFlash full-context Attention

DFlash transient query K/V保持连续；只有persistent full context改为paged。现有32/64-key blocks均整除
`P=64`，每个context tile取得一次page ID。Split partial和reduce workspace语义保持不变。

`context_length=0` 的direct route不访问block table。DFlash local和boundary-local cache继续使用独立
cyclic storage，不能因full-context migration改变其modulo/window语义。

### 17.7 CUDA Graph behavior

Plane slab bases和每个slot的block-table row pointer在Engine lifetime内稳定。跨replay变化的是table
content、positions、context length和commit count的device values，而不是kernel pointer arguments。

在需要新page的execution unit之前：

```text
reserve entitlement already exists
    -> bind physical page ID
    -> update host allocation mapping
    -> publish corresponding device table entry
    -> launch/replay consumer on the same ordered stream
```

Graph capture不以page IDs、physical contiguity或retained owner为key。Mapping update必须先于consumer，
in-flight期间禁止改写同一row；Op和kernel内部不调用allocator，也不等待host page fault。

Startup graph construction为每个temporary row保留一个private page，并可将同一page ID重复写入该row的
全部logical entries，以覆盖任意reachable context envelope。只有eager code warm和每个executable的一次
smoke会真实访问这些pages；准备时只清零当前exact `B`对应的private pages。Definition capture和
update/upload validation不执行consumer，不能因此扫描或清零整个physical pool。

### 17.8 Prohibited implementations

以下实现即使功能正确也不接受：

- 每次Attention前把paged KV gather成request-contiguous buffer；
- 为每个layer、K/V或scale维护独立logical page table；
- block table存放per-plane 64-bit pointers；
- 每个scalar/vector lane独立执行同一个page-table lookup；
- 一个physical page启动一次独立CUDA kernel；
- 假设相邻logical pages拥有相邻physical IDs；
- page boundary回退到保留的continuous-cache kernel；
- 把 exact-`B` invocation 永久 padding 到 `max_concurrency` 并读取 inactive table rows。

### 17.9 INT8-G64 的 D256 Hadamard 旋转语义

INT8-G64 路径在量化坐标上施加固定的归一化 Sylvester D256 正交旋转（`src/ops/kernel/hadamard_d256.cuh`，
`gqa_hadamard_d256_inplace` / `gqa_hadamard_d256_contiguous_inplace`），BF16 路径不变。

- **写入侧**：所有 INT8 写缓存路径（prefill fill/fill-page、SIMT tiled decode append
  （TokenTile 1–2 短解码与 ChunkedSmallT 的尾块）、tc-volta、QPN 三个变体）在
  `absmax/127` 量化之前对 key 与 value 行先做同一旋转（一 warp 承载整行 256 维，
  lane `l` 持 `l + 32*r`）。code 与 scale 平面的布局、宽度、索引与未旋转
  路径完全一致，只有数值不同。旋转摊平离群 channel 的能量分布，降低对称量化的坐标误差。
  **新增任何 INT8 写缓存路径时必须同步接入旋转**——曾有两个漏接（tiled decode append、
  flash append）被严格化后的 fixture 以整行 code/scale 失配捕获。
- **Q 侧**：Q 在注意力 kernel 内做同样的瞬时旋转（不写缓存），因此 `Q·K` 在正交变换下不变。
- **输出侧**：PV 输出位于旋转后的 value 坐标，必须撤销旋转。prefill 在 kernel 内用已死的 smem arena
  暂存整行后逐行施加同一变换（该变换是归一化正交 Hadamard，自逆）；decode 在 split reduce 之后由
  一次性 `gqa_attention_small_t_inverse_rotate_kernel` 完成。撤销必须发生在分支归约合并之后。
  该 kernel 的 Masked 跳过条件必须用**请求内**列号（`token + column_begin`）与
  `valid_columns[batch]` 比较；用绝对 `output_column`（含 `batch * full_width` 偏移）会跳过
  所有 batch≥1 请求的撤销，使输出残留在旋转后坐标。
- **路由**：VoltaFlash 路由（width ≥ 64 单 batch prefill）服务 BF16 与全部量化 KV 格式
  （INT8/FP8/NVFP4/K8V4，见 17.10）。INT8 分支是旋转感知的：append kernel 一 warp 承载整行 D256，
  先旋转 K/V 再按 group-64 `absmax/127` 量化（code/scale 布局与未旋转路径一致）；INT8 Q staging
  施加同一行旋转（普通 Flash 的 `volta_flash_convert_q_i8_kernel` 与 split-D 的
  `prepare_q_rotated`）；输出侧在 stream-K fixup / split-D 合并归一化之后，由
  `volta_flash_convert_out_i8_kernel` 把 FP32 结果逆旋转恰好一次再转 BF16（融合进既有转换
  kernel，不新增独立旋转 kernel 或中间张量）。已有旋转缓存与新追加数据因此共享同一坐标。
  BF16 分支保持逐元素 kernel 与变更前行为。新格式的 Flash 分支共用同一三段结构（codec append、
  按格式反量化 gather、旋转感知的 Q staging 与一次性逆旋转），由 view 的 `storage` 字段分派。
  见 `gqa_attention.cpp` 的 `volta_flash_route_possible`
  （`BFloat16 || Int8Group64 || Fp8E4M3Group64 || Nvfp4Group16 || Fp8KeyNvfp4Value`）。
- **判定口径**：旋转改变 FP32 加法结合顺序，logits、MTP 接受率与生成 token 与未旋转路径**不逐位一致**，
  属预期。正确性以独立朴素 FP32 oracle 的容差等价判定（`tests/ops/test_hadamard_d256.cpp` 给出变换的
  正交性/自逆性与 group-64 量化失真不劣化的 CPU 证据；`test_hadamard_d256_device.cu` 与 vendored
  上游参照逐位一致），不以生产实现互相对比、更不要求逐位一致。INT8 注意力契约
  （`kAttentionInt8Criterion`）的 `gross_absolute` 重校准历史 1.1e-3（未旋转 61 用例定标）→ 2.2e-3
  （旋转 FP 结合代价，实测需求 2.01e-3）→ 3.2e-3（128-token 新 prefill 用例，旋转侧需求 2.92e-3；
  未旋转基线在同一形状下对旧定标同样超标，故该步由形状而非旋转驱动）。`relative_l2` 不变，仍为主
  精度指标。操作员级 64 用例对照中旋转侧 rel_l2 占比最高 0.95×，"端到端不劣化"由整机对公共 oracle
  的测量判定，不由本层替代。
- **禁止**：为旋转引入独立的量化/反量化/旋转 kernel 或中间张量（会破坏减半带宽目标）；对 BF16 路径
  施加旋转；只旋转 K 不旋转 V（收益减半且与输出侧撤销不对称）。

### 17.10 FP8 / NVFP4 / K8V4 codec 几何、scale 语义与路由

p4 变更加入的三种量化 KV 存储（`--kv-dtype fp8|nvfp4|k8v4`），与 INT8-G64 共享旋转坐标契约
（17.9）：量化输入恒为 D256 旋转后的行。

- **平面几何**（单源 `kv_cache_plane_geometry`，`src/core/paged_kv_cache.cpp`；7.4 表格的新行由此重算）：
  - **FP8 E4M3 G64**（`fp8`）：code = 每旋转维 1 个 E4M3 字节（256 B）+ 每 64 维 1 个 FP16 scale
    （8 B）= 264 B/(层,头,token)，与 INT8-G64 逐字节等宽；
  - **NVFP4 G16**（`nvfp4`）：code = 每字节 2 个 E2M1 码（128 B）+ 每 16 维 1 个 E4M3 scale 字节
    （16 B）= 144 B；
  - **K8V4**（`k8v4`，非对称）：key 平面用 FP8 几何（264 B），value 平面用 NVFP4 几何（144 B）
    = 408 B。两平面独立、互不混用（`decoder_state.cpp::plan_cache` 由几何构建 4 个独立平面，
    `test_kv_cache.cpp::check_k8v4_planes` 断言平面 region 两两不相交）。
- **scale 语义**：FP8 scale = 组 absmax（FP16 舍入），code = E4M3(x/scale)（`__nv_cvt_float_to_fp8`
  satfinite，sm_70 上为软件路径，与参考逐位一致）；NVFP4 scale = 组 absmax/6（E4M3 字节），
  code = E2M1(x/scale)，用软件 RN-even 打包器（E2M1 硬件 cvt 仅 Blackwell，sm_70 会 `__trap`）。
- **kernel 分派**：注意力 kernel（Volta TC small-T decode、SIMT tiled、QPN、prefill fill、
  `gqa_kv_append`）经单一 codec 策略模板参数选择算术：`KvI8G64` / `KvFp8G64`
  （`gqa_attention_kv_g64_codec.cuh`）、`KvNvfp4G16`（`gqa_attention_nvfp4_g16_codec.cuh`）、
  `KvK8V4`（`gqa_attention_k8v4_codec.cuh`，K 方法委托 `KvFp8G64`、V 方法委托 `KvNvfp4G16`）。
  量化/反量化全部融合进注意力与 append kernel；codec 头只含 `__device__` 助手，
  无独立 `__global__` 量化/反量化 kernel（T0 `!__global__` 断言门控）。
- **路由**：`volta_flash_route_possible` 放行三种新 storage（BF16/INT8 谓词行为不变）。Flash 三段
  结构按格式分派：append 的量化委托 `KvCodec::quantize_row`（一 warp 一行，
  `volta_flash_append_kv_codec_kernel`）；gather 按格式反量化（FP8 为 E4M3×FP16 scale，
  NVFP4 为 E2M1 nibble×E4M3 scale，K8V4 的 K/V 各走各的 codec）；Q staging 与一次性逆旋转由
  `storage != BFloat16` 统一驱动。路由/容量的公开入口按 code dtype 反推 storage
  （`kv_storage_for_code_dtype`）：K8V4 反推为 `Fp8E4M3Group64`，同在接受集合内，故"是否走
  Flash"的布尔决策正确；真实按格式分派由 launcher 经 `PagedKVBatchLayerView::storage`
  完成，公开 API 签名不变。
- **容量口径**（27B 生产 TP2：2 kv 头/GPU、16 full-attention 层、head_dim 256）：每 token KV =
  FP8 16,896 B（=INT8）/ NVFP4 9,216 B（0.5455×）/ K8V4 13,056 B（0.7727×）；420,096-token 共享池
  = 6.6105 / 3.6057 / 5.1081 GiB/GPU；同 VRAM 预算 K8V4 可容 543,653 token（1.294× INT8）。
  并发上限（2 lane + 共享池 token 上限）格式无关。规格仓库
  `openspec/changes/p4-kv-storage-formats/evidence/` 的三篇 `*-capacity.md` 为单源重算记录。
- **容差契约**（scheme-relative，独立朴素 FP32 oracle；规格仓库
  `evidence/*-oracle-tolerances.md`）：`kAttentionFp8Criterion.rel_l2` 3.4e-3、
  `kAttentionNvfp4Criterion` 4.0e-3、`kAttentionK8V4Criterion` 3.3e-3（最坏实测 + ~11% 余量）；
  outlier-channel 回归界 FP8 0.030 / NVFP4 0.110 / K8V4 0.141（漏旋转缺陷落在 ≈1.4，约 10× 于界，
  界可判别旋转契约）。
- **已知缺陷史**（防回归）：① Volta TC 小 T 门控曾只认 `is_fp8||is_nvfp4`，K8V4 被误路由进
  INT8-only SIMT tiled kernel（把 128 B NVFP4 value 平面按 256 int8 读 → OOB illegal memory
  access），已在 `gqa_attention_decode.cu` 三处门控补 `kv_codec_is_k8v4`；② NVFP4
  `quantize_row` 的 E2M1 打包曾因 `__shfl_sync` 用全 warp mask 而 Volta 死锁（仅 16 个 active
  lane 到达 shuffle 点），改为 16-lane block 受限 mask（`0xFFFFu << base` + 源钳制）后修复。

---

## 18. Correctness qualification

Paging不得改变Attention数学结果、cache codec或状态效果。现有独立Attention oracle继续从逻辑
positions和represented cache values计算结果，不复制production page traversal。

### 18.1 Required mapping patterns

每个受影响Op至少使用以下三种physical mapping执行同一logical case：

| Pattern | Purpose |
|---|---|
| identity | `logical block b -> physical page b`，便于oracle和boundary诊断 |
| contiguous offset | page IDs连续但不从0开始，排除隐含base假设 |
| fragmented permutation | logical相邻pages映射到非相邻IDs，证明无连续性依赖 |

三者必须产生相同逻辑结果和相同目标rows的cache bits。

### 18.2 Required cases

- positions/context覆盖 `0, 1, 31, 32, 63, 64, 65, 127, 128` 等tile/page边界；
- prefill从page中间开始，跨一个和多个pages；
- current retained frontier 位于 page 中间并在同一 tail page 继续 append；
- rewrite-checkpoint restore 截断 fragmented mapping、释放 trailing pages 并从 exact checkpoint
  继续；
- BF16 append bit-exact；
- INT8-G64 code和FP16 scale bits与独立codec oracle一致；
- cached-only route不修改任意cache plane；
- prefix append的count为0、page边界前后和full count；
- rejected/provisional stale bytes不进入valid read domain；
- DFlash full-context长度为0、page边界和最大registered范围；
- cyclic DFlash local behavior保持其固定窗口语义；
- graph replay之间更新同一个stable table row的content，下一replay读取新mapping；
- 同一 pool 中多个 allocations 绑定不同 table rows，在一次 batched invocation 中使用不同 context
  lengths、valid columns 和 row selectors 后仍互不串扰；
- page release/recycle后，新owner不能观察旧owner的stale bytes为valid state。

---

## 19. Performance qualification

### 19.1 Cost model

`P=64`时，一个page-table entry为4 bytes，而每个KV head读取一个完整page的K+V payload约为：

| Format | K+V payload per KV head per page |
|---|---:|
| D256 BF16 | 64 KiB |
| D256 INT8-G64 incl. scales | 33 KiB |
| D128 BF16 | 32 KiB |

因此page-table payload本身不是主要带宽成本。需要实测防止的是重复lookup、跨页vector load、TLB/cache
locality下降、split imbalance和原有`cp.async`/MMA overlap被破坏。性能 qualification 只评估和调整
route-local tile、split、lookup sharing 和 staging；storage layout 不是 route tuning variable。

### 19.2 Comparison boundary

Paged KV 的初始准入使用删除前单独保存的 continuous production binary 作为 reference。Reference 与
candidate 必须使用同一 RTX 5090、toolchain、build profile、artifact geometry、数学语义、workload、
dtype、context、cache condition 和 measurement procedure。Reference binary 和结果只是一次性比较证据，
不属于产品；production tree 和 benchmark 都没有 continuous runtime route、control kernel 或
compatibility switch。后续 paged route 变更以当前已准入的 paged production route 为 reference。

Candidate 可以按 §17 调整 tile、split、lookup sharing 和 staging。需要归因 page translation 成本时，
可以增加 topology 与 split policy 匹配的受控对照，但该对照不替代 production gate。短 kernel 使用
reference/candidate 成对交替测量，结合重复分布和绝对 latency；长 route 使用吞吐中位数。只有结果无法
解释或超过 gate 时才使用 profiler，不建立长期 benchmark research framework。

### 19.3 Representative coverage

性能证据覆盖实际 route，而不是所有参数的笛卡尔积：

- 两个 exact target 的 BF16/INT8-G64 causal decode `B=1,2,4,8`、`T=1` 和代表性 verify small-T；
- causal prefill/cached-only 的一个普通 chunk 和一个长 chunk，并包含 non-aligned prefix base；
- standalone append 的 small-T 与一个 prefill-sized chunk；
- DFlash full-context 的 `T=1` 和完整 proposal block，覆盖普通与长 context；
- identity mapping 与一个固定 fragmented permutation；
- production CUDA Graph replay，以及 ordinary、MTP、DFlash 的 real-artifact request paths。

§18 已覆盖 page/tile 边界的 correctness，不为每个 boundary 重复建立性能 case。只有现有 production
route 在某个 context seam 改变 kernel topology 时，才在 seam 两侧补测。

### 19.4 Admission gates

对 latency 指标定义：

```text
latency_regression = candidate_median / reference_median - 1
```

对 throughput 指标定义：

```text
throughput_regression = 1 - candidate_median / reference_median
```

下列 gate 对每个列出的 target、dtype、route 和 workload case 独立成立，不能跨 cases 求平均，也不能用
另一条 route 的加速抵消当前 route 的回退。阈值是最大可接受回退，不是预期回退；目标仍是与 reference
持平或更快。若 measurement noise 大到无法判断是否越过阈值，该结果无效，必须改善测量条件或增加
有效重复，不能按通过处理。

Storage/addressing route 只有同时满足以下条件才准入：

1. 两个 targets 的代表性 end-to-end decode throughput中位数相对同一 batch profile baseline 回退不超过
   1%；
2. context不小于2K的causal decode/cached Attention和DFlash full-context kernel中位数回退不超过3%；
3. prefill Attention吞吐中位数回退不超过3%；
4. standalone append不出现超过5%的可重复带宽回退；
5. CUDA Graph replay不产生额外host synchronization、per-page launch或mapping-dependent recapture；
6. §18 correctness matrix全部通过。

短context的单个极小kernel容易受timer noise影响，不能用一个相对百分比点否决或掩盖结果；它同时受
repeat distribution、绝对latency和end-to-end gate约束。任何稳定超过上述门槛的回退都必须先定位到
lookup、TLB、split、staging或reduction，再调整对应 route；不能通过 continuous fallback 绕过准入。

### 19.5 Current qualification record

初始 paged storage migration 已在 RTX 5090、CUDA 13.1、`sm_120a` 上完成准入。下列冻结
contiguous-KV reference 只记录当时的 `B=1` paging migration，不是当前并发吞吐数据：

- causal matrix 覆盖两个 registered geometries、BF16/INT8-G64、append/cached、`T=1/4/16`、
  `L=2K/8K`、identity/fragmented mapping 和 CUDA Graph cold-cache execution；对临界 case 使用
  reference/candidate 交替重复，未出现可重复的 3% 以上回退；
- causal prefill、standalone append 和 DFlash full-context 分别通过 3%、5% 和 3% gate；
- identity、contiguous-offset、fragmented、page-boundary、multi-allocation、retention/recycle 和 graph
  replay correctness 均通过；
- 两个真实 artifacts 的 ordinary、MTP、DFlash 和 prefix-reuse execution 均通过。

代表性 product-route 结果如下；throughput 越高越好，round latency 越低越好：

| Route | Frozen reference | Paged result | Change |
|---|---:|---:|---:|
| 27B ordinary decode | 80.698 tok/s | 84.443 tok/s | +4.64% |
| 35B-A3B ordinary decode | 333.403 tok/s | 341.756 tok/s | +2.51% |
| 27B MTP round | 26.845 ms | 26.065 ms | -2.91% |
| 35B-A3B DFlash steady round | 10.312 ms | 10.005 ms | -2.97% |

---

## 20. Fixed decisions and tuning freedom

以下是实现必须遵守的 architecture contract：

- `EngineOptions.max_context=S` 是 per-sequence logical ceiling，`EngineOptions.kv_capacity` 是
  `Explicit(K_main)` 或 `Automatic(R)`；令 `L=ceil(S/64)`、`M_min=max(L,max_concurrency)`、
  `M_max=max_concurrency*L`，Explicit 取 `M=ceil(K_main/64)`，Automatic 根据完整 target physical
  reservation curve 与权重加载后的空闲显存扣除 headroom `R` 后，直接求得区间内最大的 `M`；
  CLI/server 的 `R` 为 1 GiB；Main 与 DFlash Full 的
  per-allocation logical capacity 均为 `L`、physical capacity 均为 `M` pages，MTP 的 logical capacity
  为 `L`、physical capacity 为 `M + max_concurrency*ceil((K_draft-1)/64)` pages，其中 `K_draft` 是
  speculative draft window；Explicit 不满足 `K_main>=S`、任一 policy 的 resolved
  `M` 不在 `[M_min,M_max]`，或 minimum/runtime reservation 无法容纳时即拒绝；
- growing KV 使用 homogeneous pools、pool-local I32 page-group IDs 和 allocation-owned ordered mapping；
- 全部 registered growing pools 的 page size 为 `P=64`；
- Main Text/MTP 的 K/V 与 code planes 固定为 contiguous page-major `[D,P,Hkv,Nphysical]`，INT8-G64
  scale planes 固定为 `[D/64,P,Hkv,Nphysical]`；DFlash Full K/V 固定为 contiguous head-major page-run
  `[D,P,Nphysical,Hkv]`；
- exact strides 由 §4.2 对每个 homogeneous pool 唯一确定；request 和 runtime mode 不选择 order；
- K/V/code/scale 及同 pool layers 共享一个 page-group ID 和一份 per-sequence block table；
- device tables 使用 startup-fixed `max_concurrency` rows；single-sequence Ops 消费一行
  `PagedKVLayerView`，batched Ops 消费完整 `PagedKVBatchLayerView` 和独立 row selectors；
- no gather-to-contiguous、no per-plane/per-head pointer tables、no continuous fallback、no
  arbitrary-layout runtime dispatch；
- DFlash local 与 boundary-local 使用 §12.1 的 fixed contiguous cyclic layout，不进入 growing pools；
- ownership、reservation、frontier、request identity 和 slot identity 不进入 Op view。

以下内容属于 route-specific implementation profile，可以在不改变 storage contract 时测量和调整：

- BF16/INT8 route 的 warps per CTA、split count、keys per split 和 32/64-key route interval；
- block-table entry 在 register/shared memory 中的广播方式；
- append kernel 每个 CTA 处理的 tokens/heads；
- allocator 优先选择连续 free IDs 的 heuristic；
- route-private staging、workspace representation 和 reduction decomposition。

改变 `P`、pool grouping、page ID model 或 closed pool orders 都是 architecture contract 变更，不属于
 kernel tuning。任何实现都不能在 kernel 内暗中建立第三套 storage contract。

## 15. Optional native RAM-KV experiment

`EngineOptions.ram_kv.gpu_tokens>0` 显式启用近似模式，默认关闭。现在是 training-free **Q/K
mean-vector retrieval**，参考外部 KVMem。SM70 27B Text/None/MTP 的 TP2 PP1 支持 1–8 路并发，
TP1 和 PP2 支持单路。TP1/TP2 PP1 可启用 CPU 视觉，媒体请求只用稠密窗口。
GPU 视觉、DFlash、TP4、35B-A3B 不支持此模式。
媒体请求限于 `prefill_chunk+8192-draft_window`，为 MTP 草稿预留空间。
稠密模式下媒体请求不触发检索或恢复前缀，避免将 Text1D 检索索引应用于 MRoPE 媒体历史。

每路逻辑容量为 `max_context`。Main 的 GPU pool 按 `每路窗口上限/64 × max_concurrency` 页预留。
上限至少为 `prefill_chunk+8192`（PP2 为 `prefill_chunk*pipeline_chunks+8192`），最高为页对齐逻辑容量。
每路运行时窗口取 `ceil(实际占用 / ratio / 64) × 64`，再限制在最低窗口和上限之间。默认
`ratio=1.7`。MTP 可在自己的 entitlement 内额外保留一页供草稿预写。Core 按运行时窗口维护映射，
GPU workspace 按已预留的最大窗口规划。配置 `--ram-kv-window auto` 时按 `max_context` 算上限。

每个 allocation 独占一个匿名 RAM archive，按 actual K/V/code/scale planes 规划，不为 GDN 层分配
虚构 KV。保存/恢复是原始 packed bytes 的逐页复制；不反量化、不重新量化。预算
`ram_kv.budget_bytes` 检查全部 ranks 和 lanes 的最大 archive bytes，默认十进制 32 GB，**不是进程 RSS
限制**；整个服务器的硬预算需另用 cgroup，评测工具设置 MemoryMax=32000000000、swap=0。

`tools/v100/bench_ram_kv.py --ram-budget-bytes N` 设置 archive 上限，
`--process-memory-limit-bytes N` 独立设置整进程 cgroup 上限，两者均默认 32000000000。
工具的 `--window` 是 GPU 窗口上限。工具默认 `--ratio 1` 用于复现固定窗口控制，
可设置 `--ratio 1.7` 测产品默认行为。显存预留按 GPU 上限估算。实际占用低于生效窗口
时不会淘汰历史，但检索索引和页表维护仍可能产生开销。

Family 用未旋转 K 的 128-token 块均值与当前 user-query Q 做余弦排序。K 从原始 BF16/INT8
packed page 解码并逆旋转，仅生成检索索引，不改变注意力里的 packed bytes。Core 仅消费
page ranking，优先保留全部当前 append pages、最近 4096 tokens、512-token sink，随后按排序填充窗口。
长 prefill 每 8K token 刷新一次，末尾 query 预跑捕获 Q 后恢复 GDN 状态再重跑；相同页集合不搬移
resident payload，不在 decode graph 中保存 host archive pointers。新 query 可以从 RAM 重新调入冷页。
Prefill 超过窗口时也会淘汰，
因此它不是只改变 decode 的完整语义缓存。

写表继续用 original logical page -> physical page；`read_indices` 将 original logical page 映射到
chronological resident index，`read_tables` 将其映射到 physical page。每路拥有各自的写表、读表和
检索索引，GQA 批次通过 request table row 选中对应表。GQA 的私有 I32 position remap
只用于 KV 寻址/因果遮罩；已计算的 Q/K 和 RoPE 保持 original positions。排序保证 compact key<=query
等价于选中集合内 original key<=query，未选中的 key 不参与 softmax。所有 query/write pages 必须
驻留，metadata 在执行期间冻结。A2 原始写入和 A1 compact 写入指向同一 physical bytes。

Main/MTP/peer archives 各自拥有，页操作同序执行。MTP provisional tail 受原始 token frontier 遮罩，
回滚按 logical extent 截断，不把 resident page count 当作 logical frontier。Prefix reuse 仍要求完整
GDN continuation checkpoint；近似模式复用已有近似状态，不保证与新 query ranking 的 cold rerun
一致。不能用 KV 字节无损、identity-window parity 或九项 QA 正确声称普遍不降智。

资格检查包括 exact code/scale eviction/reload、FP64 Q/K mean/cosine and selected-key attention oracle、原始因果位置与
future-column masking、真实 Engine Text/MTP/prefix。长测结果按实际占用、窗口、committed decode、
prefill、缓存命中、质量和整进程内存分别报告；外部 llama.cpp 结果不是原生实现的速度证据。

QUASAR TP2 / INT8 KV / 动态 MTP4 的双路检查使用每路 11296 输入、160 输出、15552-token GPU 上限。
两路都在低于 GPU 上限时触发动态窗口换页，且实际执行双行 decode。Graph 和 eager 的提交 ID、
草稿计数与页搬运量一致，每个模式观察到 279797760 字节页搬运。
同一机器的 HTTP 长测同时提交 170020 与 100018 输入 token，每路生成 64 个 token，
测得对应末段的 GPU Main 驻留窗口分别为 100032 与 58880 tokens。两路共处理 270038 个输入 token。

## 21. 可选磁盘第三层：历史 KV 降级与恢复

历史 KV 的默认两级是 **device**（GPU 独占 page）与 **host**（`--prefix-cache-tokens` 预算下的归档分枝，
见 §10.4）。`EngineOptions.disk_kv_dir` 非空且 `disk_kv_capacity_gib>0` 时启用**磁盘第三层**，
构成 device → host → disk 的三级层次。默认 64 GiB：仅给 `--disk-kv-dir` 即以 64 GiB 容量启用；
`--disk-kv-gib 0` 是显式关闭（不创建任何文件、不发生任何降级）；未指定目录时磁盘层完全关闭，
行为与关闭前逐字节一致。启用后，当 host 预算耗尽、`trim_prefix_history()` 选中让位分枝时，
不再直接丢弃，而是把该分枝的独占、尚未降级的 chunk 异步写入 NVMe 存储；写入成功后释放其 host 字节
并记录磁盘身份，分枝仍留在历史集合中、可被再次匹配，从而避免第二轮请求的完整重算。

### 21.1 降级粒度与内容身份

降级粒度为 `kDiskKvChunkPages`（64 页 = 4096 token），即归档时的 chunk 边界。每个 chunk 的内容身份为
`DiskKVIdentity{lo, hi, tag, frontier}`：`lo`/`hi` 是沿 ledger 前缀滚动的 128 位 FNV 双摘要
（`DiskKvPrefixDigest`，纯前缀函数、可分块推进），`tag` 是 program 级格式/宽度类标识，`frontier` 是
chunk 页尾位置。同一身份携带同一 payload 字节，因此槽位仅凭内容身份即可寻址，索引丢失可扫描槽位头
重建。摘要链的产生点（历史分枝归档、同伴 lane 归档）与消费点（前缀复用匹配、恢复）覆盖全部路径
（§2 覆盖清单）；匹配侧对已降级分枝用 `disk_recoverable_frontier` 截断可恢复边界，匹配失败有
`disk_kv_match_misses` 可观测计数。

### 21.2 磁盘格式与 KV 格式绑定

存储自包含（无 CUDA、无引擎类型），由 `src/core/disk_kv_store.{h,cpp}` 实现，可秒级独立编译与单元测试。
数据文件为 4 KiB 对齐的定长槽位，每个槽位带 48 字节自描述头（magic、内容身份四字段、payload CRC32C、
最近使用戳、payload 长度）；索引文件把身份映射到槽位，通过 tmp+rename 原子替换，读方只会看到完整旧版
或完整新版索引，绝不看到半写。存储在打开时记录其 KV 存储格式标识（引擎传入 `KvCacheStorage` 原始值）；
与当前引擎格式不一致时在打开时拒绝使用该存储文件并给出明确原因（format mismatch），绝不复用异格式存储。
淘汰是 page 粒度 LRU，按最近使用戳经有序索引 O(log n) 定位最旧未保护槽位。

**容量可变与重启自适应收养**：槽位容量（`slot_count`）不是建库时的不变量。打开既有存储时若请求容量
与 meta 记录不同，则收养该存储：数据文件经 `ftruncate` 扩容（稀疏扩展，新区域读为零即空槽位头）
或缩容（截断），并重写 meta 的 `slot_count`。缩容时槽位号超出新容量的索引条目被丢弃——截断后旧索引
的结构校验自然失败，落入既有的"扫描槽位头重建索引"慢路径，越界条目被剪枝并原子持久化，索引侧零新代码。
扩容时既有有效条目保持可恢复，新增空槽位进入 LRU 空闲集；同容量重开为无操作（保留严格尺寸检查的
损坏检测契约）。两个崩溃窗口均自愈：`ftruncate` 后、meta 重写前进程死亡，则下次打开重放同一调整
（幂等）；meta 重写后、缩容索引持久化前进程死亡，则越界索引条目在下次打开被拒绝并重建。
槽位尺寸（载荷类别）或 KV 格式族不一致仍是硬失败，不混用不同载荷类别的数据；
回滚旧二进制后需以匹配新 meta 的 `--disk-kv-gib` 打开（可恢复，非数据丢失）。

### 21.3 恢复语义

命中一个携带已降级 chunk 的归档分枝时，`disk_recoverable_frontier` 给出该分枝可恢复的最远页尾边界
（chunk 自页 0 连续、且每个已降级 chunk 仍在存储中）；plan 侧只选 `checkpoint_pages` 不超过该边界的
前缀检查点。恢复时 `load_disk_restore_images` 按需从磁盘读回每个已降级 chunk 的完整 payload，
`restore_archived_prefix` 复用既有的页前缀导入路径把这些 chunk 导入请求的独占 GPU page——host 常驻
chunk 与磁盘 chunk 走同一导入路径，磁盘 chunk 仅替换数据来源。恢复后的 KV 与降级前一致。

**恢复读的预取（p16）**：`load_disk_restore_images` 读回某已降级 chunk 时，**先**查一个有界 LRU
image 缓存（`disk_restore_prefetch`，按 chunk 的 `DiskKVIdentity` 键控）；命中则直接消费该 image、
不再发起磁盘读，未命中才落回原有的同步磁盘读路径（§21.4 的回退语义不变，命中/未命中产出的
`DiskChunkImage` 逐字节一致，仅时延不同）。该缓存由后台读线程预填充：plan 在最终化一个计划到
含已降级 chunk 的归档前缀时（`request_plan` 尾部，`disk_restore_planned` 置位处）调用
`submit_disk_restore_prefetch`，把该前缀覆盖到的、尚未入缓存的已降级 chunk 提交给一个单线程
`HostWorkerPool`（`disk_restore_prefetch_pool`，有界 FIFO，容量 `kDiskRestorePrefetchQueueCapacity`）
异步读出并写入 LRU 缓存。缓存受 `kDiskRestorePrefetchByteCap`（256 MiB）字节上限约束：越界时按 LRU
淘汰最旧 image，单个超过上限的 image 直接不缓存（恢复时按未命中走磁盘读），故 host RAM 有界。
预取池仅当磁盘层启用且 store 打开成功时构造，故磁盘层关闭/打开失败时预取自动 no-op，不新增任何
公共配置项（沿用 `--disk-kv-dir`/`--disk-kv-gib`）。命中计数 `disk_restore_prefetch_hits` 为
program 私有可观测量。

扩展命中（归档内容 + 新后缀）只能匹配不超过归档 prompt 边界的前缀检查点，即分枝的内层检查点——
端点检查点位于其后、落在生成 token 路径上，永不匹配。因此 state 压力 trim（§19）丢弃内层检查点时
每个分枝保留最大的一个内层检查点：丢光内层检查点会使分枝对该命中模式不可匹配（降级后亦不可恢复），
退化为完整重算，磁盘层即失去价值。

### 21.4 失败回退

页缺失、槽位撕裂、CRC 失配或身份不符时，存储只丢弃该失败槽位、保留其余全部磁盘身份；
`load_disk_restore_images` 返回 false，请求回退到完整重算（`ReusePath::FullReset`）并照常完成——
绝不因单页故障删除其他磁盘身份，也绝不失败请求。降级写入仍在途的 chunk 视为不可用（`demoted` 未置位），
匹配侧按 `disk_recoverable_frontier` 自然截断，同样回退重算。写入持久失败的分枝留在 host
（`disk_demotion_failed` 标记避免热重提交循环），容忍预算越界，后续 trim 再择新 victim。

### 21.5 异步与不阻塞保证

降级通过 `HostWorkerPool`（2 写线程、有界 FIFO 队列，容量 `kDiskDemotionQueueCapacity`）异步执行；
plan/serve 路径从不阻塞在磁盘 I/O 上。plan 线程是唯一提交者、工作线程只会缩小队列，因此提交前
`queued >= 容量` 的预检即可证明入队不阻塞；队列满时该分枝保持 host 常驻、稍后重试。

恢复预取（§21.3）同样不阻塞：预取池（1 读线程、有界 FIFO，容量 `kDiskRestorePrefetchQueueCapacity`）
由 plan 线程在计划最终化时非阻塞提交；队列满（磁盘远落后）或缓存被禁用时 `submit_disk_restore_prefetch`
直接 no-op，恢复随即按未命中走同步磁盘读，正确性不受影响。预取池声明在 demotion 池与 `disk_kv_store`
之后，析构顺序保证其在途/排队的预取读在 store 仍存活时被 join 排空，不存在悬空 store 指针。

### 21.6 选项与可观测性

CLI/serve 提供 `--disk-kv-dir DIR` 与 `--disk-kv-gib N`（默认 64 GiB；`--disk-kv-gib 0` 显式关闭，
无目录时完全关闭）。启动 JSON 记录
`disk_kv_dir`/`disk_kv_capacity_gib`/`disk_kv_enabled`。运行时查询接口 `Engine::disk_tier_stats()`
返回占用（capacity/used/active pages）与累计事件计数（写/读/失败/CRC/身份/淘汰/索引重建/恢复回退）。
host 层命中事件同时推进磁盘层最近使用戳（`touch_archived_prefix` 对每个已降级 chunk 调
`store->touch`），使同一分枝在两级都处于靠后的淘汰位置。

### 21.7 资格与边界

磁盘层只对 Text/None/MTP 的历史分枝生效（与 §10.4 一致）；Vision、DFlash、稀疏 RAM-KV 不进入该层。
磁盘层是 host 预算的补充而非替代：host 预算（`--prefix-cache-tokens`）先耗尽才触发降级，磁盘容量
（`--disk-kv-gib`）独立封顶、写满后经 LRU 淘汰最旧未保护槽位。端到端恢复须与完整重算对照测量首 token
延迟；恢复失败回退、进程重启索引重建、写满容量 LRU 边界的行为由 `src/core/disk_kv_store.{h,cpp}` 的
独立单元测试覆盖，整模型 A/B 与重启测量在具备 GPU 与 `.ninfer` 产物的环境完成。

### 21.8 跨重启冷恢复（内容寻址）

进程重启后内存分枝台账（`prefix_history`）为空：重发的同一会话在匹配循环里没有内存命中。磁盘层启用时，
plan 在"无内存命中"处对重发请求的 token 台账重推 `DiskKVIdentity` 链——与归档时**同一套** chunk 切分
（pages = ceil(tokens/page_size)、按 `kDiskKvChunkPages` 切 chunk、按 page-tail 推进摘要）与
`DiskKvPrefixDigest` 滚动摘要序列。`disk_cold_recoverable_frontier` 从页 0 起逐 chunk 用 `store->contains()`
探测，停在首个缺失身份的 chunk，返回可恢复的最远页尾前沿；全缺失或台账为空时返回 0。不新增 on-disk
格式，也不改 `DiskKVStore` 存储契约，故既有的 KV 目录几何不变。

**身份链键控于分枝的可复用（prompt）边界**（`disk_reuse_boundary` = 最大内层检查点 frontier，即
`save_prefix_checkpoint` 在 prompt 边界捕获的检查点），**而非执行前沿**：执行前沿含已生成 token，重发的
prompt 台账无法重推其摘要，键控到执行前沿时末 chunk 摘要必失配、冷恢复退化整段重算。归档时
`archive_prefix` 的滚动摘要只推进到该边界；无内层检查点的分枝（边界 0）保持全台账链供内存路径使用，
但不冷可恢复。

GDN（线性注意力）端点状态不在 KV chunk 中、也无法从 token 重推，故随降级一并持久化：`submit_disk_demotion`
把可复用边界的检查点 image（`branch.checkpoints` 中 `frontier == disk_reuse_boundary` 的
`PrefixCheckpoint.image`，`prefix_checkpoint_bytes()` 字节：各 rank 线性注意力递归状态 + rank 0 tail hidden）
以独立身份 `DiskKVIdentity{lo, hi, disk_kv_gdn_tag, pages}` 写入 `dir/"gdn"` 子目录的独立内容寻址存储
（`disk_kv_gdn_tag = disk_kv_tag ^ kDiskKvGdnStateTagXor`，`lo/hi` 为台账 `[0,边界)` 的滚动摘要，`pages =
prefix_page_count(边界)`）。该身份同样可由重发台账重推，无需持久化分枝结构。KV chunk 与 GDN 端点分属两个
几何（槽位尺寸）不同的存储，故 GDN 走独立子目录，避免与 KV 存储的槽位尺寸冲突（尺寸不符是打开时硬失败）。

命中（前沿 > 0 且 GDN 端点 image 在库）时，plan 置 `reuse = RestorePrefixCheckpoint`、`reuse_base = 前沿`，
经既有 `read()` + 页前缀导入路径把重推的 chunk 导入请求独占 GPU page；GDN 端点 image 经 `read()` 读回后经
`restore_prefix_checkpoint` 写回各 rank GDN 槽位与 tail hidden——与 §21.3 的 host 常驻 chunk 走同一导入路径，
仅数据来源替换为磁盘。物化对后续计算可见（流间有序，与既有恢复物化契约一致）。

回退：KV 前沿为 0、GDN 端点缺失、或任一 `read()` 失败（缺页/撕裂/CRC/身份不符）时，请求回退到
`ReusePath::FullReset` 完整重算并照常完成，绝不删除其他有效磁盘身份。该层仅在"无内存命中 + 磁盘层启用"
时参与，门控在 `prefix_history` 匹配之后，不拖慢常见内存命中路径；前沿为 0 计入 `disk_kv_match_misses`。

与容量收养（§21.2）交互：内容身份不依赖槽位容量，故改变 `--disk-kv-gib` 重开后同一台账仍重推同一身份链；
缩容被剪枝的越界槽位对应身份自然缺失，`disk_cold_recoverable_frontier` 在其处截断，与收养的越界截断一致。
