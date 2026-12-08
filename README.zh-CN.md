# 5 轮 Ascon-Hash256 严格半自由起始（Strict SFS）实用碰撞分析

[English](README.md) · **简体中文**

针对官方 **NIST SP 800-232** 规范下 **5 轮 Ascon-Hash256**（采用标准末端 5 轮常数 `87 78 69 5a 4b`）的严格半自由起始（Strict SFS）全 256 位实用碰撞成果归档，包含独立可复验的碰撞见证数据、方法说明报告、复杂度与实证统计分析报告、CUDA GPU 求解器源码及零依赖 Python 验证脚本。

[仓库目录结构](#仓库目录结构) · [核心成果一览](#核心成果一览) · [一键验证碰撞](#一键验证碰撞) · [GPU 求解器复现](#gpu-求解器复现)

---

## 仓库目录结构

```text
.
├── README.md                                                     # 英文主说明
├── README.zh-CN.md                                               # 中文主说明
├── verify_all.py                                                 # 顶层统一验证入口
└── ascon/
    ├── README.md                                                 # ASCON 成果目录说明
    ├── verify_results.py                                         # ASCON 统一验证脚本
    └── 5r-ascon-hash256-sfs/                                     # 5 轮 Ascon-Hash256 Strict SFS 碰撞
        ├── abstract_5r_ascon_hash256_sfs_practical_collision.md  # 成果摘要与受校验碰撞块
        ├── methodology_report.md                                 # 方法说明报告（Inside-Out 线性连接器架构）
        ├── complexity_analysis.md                                # 复杂度与 2^40.30 大样本统计分析报告
        ├── tables/
        │   ├── results_comparison.md                             # 攻击模型与文献对比表
        │   ├── experimental_validation.md                        # 8× V100 逐卡日志与独立性统计表
        │   └── trail_details.md                                  # 基准 rot=0 尾部锚点与 P1 逐轮精确状态表
        ├── verification/
        │   ├── collisions.json                                   # 结构化碰撞见证数据（P1）
        │   └── verify_collisions.py                              # 零依赖 NIST SP 800-232 独立验证脚本
        └── src/
            └── ascon5r_sfs_a100_bench.cu                         # v8 审计加固版 CUDA 求解器（sm_70 / sm_80）
```

---

## 核心成果一览

| 算法 | 成果 | 攻击模型 | 核心亮点 | 摘要 | 方法说明报告 | 复杂度分析报告 | 验证脚本 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ASCON** | **5 轮 Ascon-Hash256（Strict SFS）** | 严格半自由起始碰撞（NIST 末端 5 轮常数 `87 78 69 5a 4b`，双 64 位块 + `0x01` 填充，全 256 位摘要） | `[8, 34, 60, 5, 9]` 纺锤形中间双轮 $\mathbb{F}_2$ 精确线性连接器；外围代价 $2^{44}$；8× V100 运行 **59.4 分钟**（`378.33 M/s`，评估 $2^{40.30}$ 对）捕获并验证完整 256 位碰撞对 `P1` | [Abstract](ascon/5r-ascon-hash256-sfs/abstract_5r_ascon_hash256_sfs_practical_collision.md) | [methodology_report.md](ascon/5r-ascon-hash256-sfs/methodology_report.md) | [complexity_analysis.md](ascon/5r-ascon-hash256-sfs/complexity_analysis.md) | [verify_collisions.py](ascon/5r-ascon-hash256-sfs/verification/verify_collisions.py) |

### 已验证碰撞见证（`P1`，旋转分支 `rot = 61`）

- **共同 320 位初态 $S_{\text{init}} = (x_0..x_4)$**：
  `258abac3019fd7e0 1fe8928ba0e60190 2a11c03ef0c098b1 64ae34dc3e52cffd 1c5d44f8cef8ed6e`
- **消息 $M$（16 字节，小端序）**：`0000000000000000 0000000000000000`（64 位字：`0000000000000000`, `0000000000000000`）
- **消息 $M'$（16 字节，小端序）**：`8032000008100201 c9068030a4451b48`（64 位字：`0102100800003280`, `481b45a4308006c9`）
- **共同 256 位摘要（32 字节，小端传输序）**：
  `c55b5378e225ff9a 5cfc9d59e9bdb033 8e6b075c4f35f3fd 4b5cd8cdd72f4c44`
  （64 位字表示：`9aff25e278535bc5 33b0bde9599dfc5c fdf3354f5c076b8e 444c2fd7cdd85c4b`）

---

## 一键验证碰撞

在仓库根目录执行（仅依赖 Python 3.8+ 标准库）：

```bash
python3 -B verify_all.py
```

或单独运行底层验证脚本：

```bash
cd ascon/5r-ascon-hash256-sfs
python3 -B verification/verify_collisions.py \
  --markdown abstract_5r_ascon_hash256_sfs_practical_collision.md \
  --negative-controls
```

脚本将依次独立校验：
1. Ascon 5-bit S 盒位切片 ANF 与 NIST SP 800-232 Table 6 查表全 32 输入一致性，以及官方 12 轮初始化向量 KAT；
2. `P1` 经完整双块吸收、`0x01` 填充、四轮挤压后的 256 位全摘要相等及吸收第二块后的 320 位状态完全合并；
3. 逐轮活跃 S 盒数 `[8, 34, 60, 5, 9]`、精确 DDT 权重 `[16, 106, 193, 10, 18]` 以及 $R_0/R_1$ 代数不变量；
4. Markdown 摘要文档中的展示字段与 `collisions.json` 逐比特一致；
5. 负向对照测试（切换 First-5 轮常数、4/6 轮数、翻转消息 1 比特均破坏碰撞）。

---

## GPU 求解器复现

CUDA 搜索器源码位于 [ascon/5r-ascon-hash256-sfs/src/ascon5r_sfs_a100_bench.cu](ascon/5r-ascon-hash256-sfs/src/ascon5r_sfs_a100_bench.cu)：

```bash
cd ascon/5r-ascon-hash256-sfs/src
# 单卡编译运行（V100 使用 sm_70，A100 使用 sm_80）
nvcc -o ascon ascon5r_sfs_a100_bench.cu -O3 -arch=sm_70 -std=c++11 --ptxas-options=-v
./ascon --worker 0 --num-workers 1 --run-id demo_run --minutes 60 --report-min 5
```
