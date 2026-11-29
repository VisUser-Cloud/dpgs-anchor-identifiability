# 面向高斯表面重建的小视差深度锚点可辨识性分析

**Small-Parallax Depth-Anchor Identifiability for Gaussian Surface Reconstruction**

<p align="left">
  <a href="https://github.com/VisUser-Cloud/dpgs-anchor-identifiability/releases"><img src="https://img.shields.io/github/v/release/VisUser-Cloud/dpgs-anchor-identifiability?label=release" alt="release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/VisUser-Cloud/dpgs-anchor-identifiability" alt="license"></a>
  <img src="https://img.shields.io/github/languages/top/VisUser-Cloud/dpgs-anchor-identifiability" alt="language">
</p>

稀疏视角、短基线的三维重建里，一个点的深度即使估错，也可能在其它视角上拿到很高的图像匹配分。DP-GS 一类方法会把这类点当作「深度锚点」，用它们推算周围像素的深度，锚点的误差也随之扩散到整个表面。

本仓库研究一个更基础的问题：**给定一个锚点，能否判断它和邻近候选深度是可区分的？** 做法是固定局部法线、沿视线双向小幅扰动候选深度，用「最优备选深度与当前深度的匹配代价差」（cost margin）衡量可辨识性，并在三相机受控仿真与 DTU 实拍数据（`scan24`、`scan83`）上检验它作为筛选判据的价值。

<p align="center">
  <img src="results/paper_figures/fig1_controlled_mechanism.png" alt="受控三视图实验" width="100%">
</p>

<p align="center"><em>图 1　受控三视图：(a) 实测候选点的扰动代价曲线；(b) 退化门控通过率与初始错锚率；(c) 三种排序的等预算错锚率对比</em></p>

---

## 方法要点

| 环节 | 做法 | 代码 |
| --- | --- | --- |
| 可辨识性评分 | 固定法线，沿视线双向扰动候选深度，取最优备选与当前深度的匹配代价差 | `code/anchor_probe.py` |
| 等预算锚点筛选 | 在同一保留比例下比较 `original` / `confidence` / `angle` / `margin` 四种排序 | `code/training_anchor_filter.py`、`code/dpgs_anchor_filter.patch` |
| 受控仿真 | 三相机、基线 0–0.20 m 扫描，观察退化如何随视差变化 | `code/run_controlled_baseline.py` |
| 实拍传播 | 冻结候选深度，经法线引导传播与 TSDF 融合生成网格 | `code/run_frozen_dtu.py`、`code/run_frozen_mesh.py` |
| 网格评测 | DTU 标准 20 mm 截断 Chamfer，并同步统计真值扫描覆盖率 | `code/run_frozen_mesh.py`、`results/evaluation_audit.json` |

## 主要结果

**受控仿真（表 1）**：基线为 0 时，所有候选的代价间隔都为零，固定门槛筛选通过率为 0%，三种排序的错锚率都回到 46%–48% 的基线水平——小基线下的深度歧义是结构性的，不是调参问题。

**DTU 实拍（表 2）**：等预算保留 70% 时，代价间隔在大重叠视图上取得最低错锚率（`scan24` 0.077%、`scan83` 0.200%），但在小重叠视图上不如三角化角（`scan24` 0.737% vs 0.704%，`scan83` 0.499% vs 0.133%）。它能提示深度歧义，但筛选收益取决于视差条件。

**网格评测（表 4）**：`scan83` 上代价间隔组截断 Chamfer 最低（**1.362 mm**），却只覆盖 **8.29%** 的真值扫描点；三角化角组覆盖率 **71.60%**，Chamfer 为 2.197 mm。精度与完整度被推向相反的两端。

> 结论：单看截断 Chamfer 会奖励「只重建一小块好表面」的退化解。评价稀疏视角重建质量时，应同时报告**截断距离**与**扫描覆盖率**。

`results/paper_tables/` 下的四份 CSV 与论文表 1–表 4 一一对应，`results/summary.json` 汇总了正文引用的全部统计量。

## 仓库结构

```
.
├── code/                      # 评分、仿真、筛选、传播、融合、评测与绘图脚本
│   ├── upstream/              # 冻结实验复用的 DP-GS 官方模块与许可证
│   ├── anchor_probe.py        # 沿视线深度扰动评分
│   ├── run_controlled_baseline.py
│   ├── run_frozen_dtu.py
│   ├── run_frozen_mesh.py
│   ├── summarize_results.py
│   └── plot_paper_figures.py  # 论文图 1–3（600 DPI）
├── results/
│   ├── paper_tables/          # 表 1–4 汇总 CSV
│   ├── paper_figures/         # 图 1–3（png + 矢量 pdf）
│   ├── controlled_baseline/   # 受控三视图实验记录
│   ├── frozen_colmap*/        # DTU 等量筛选与传播记录
│   ├── frozen_tsdf/           # 四种种子配置的网格评价记录（case.json / results.json）
│   ├── evaluation_audit.json  # 双向最近邻与超阈值计数审计
│   └── input_manifest.json    # 随附输入文件的字节数与 SHA-256
└── README.md
```

## 复现

实测环境为 Python 3.10.22、PyTorch 2.13.0+cu126、Open3D 0.19.0（版本见 `code/requirements.txt`，PyTorch 可按本机硬件选择 CUDA 或 CPU 版本）。

```powershell
python -m pip install -r code/requirements.txt

python code/run_controlled_baseline.py --output results_reproduced/controlled_baseline
python code/run_frozen_dtu.py --output results_reproduced/frozen_colmap
python code/run_frozen_dtu.py --splits large_overlap --resolution 8 --output results_reproduced/frozen_colmap_low_shift
python code/run_frozen_mesh.py --output results_reproduced/frozen_tsdf
python code/summarize_results.py --results results_reproduced
python code/plot_paper_figures.py --results results_reproduced
```

复现脚本输出到 `results_reproduced/`，不会覆盖 `results/` 中随附的原始实测记录与原图。

## 数据与网格文件

为控制仓库体积，`data/`（三视图图像、相机内外参、COLMAP 初始化点云、单目法线、结构光真值点云与观测掩膜，约 360 MB）与各场景的 `mesh_world.ply`（单个 17–36 MB，其中两个全景点云 133 MB / 117 MB）未随仓库发布。原始公开数据可用 `python code/fetch_inputs.py --help` 按需流式拉取；各网格实验目录内保留了 `case.json`（配置）与 `results.json`（评测结果），可用于复算表 4。

## 评测口径

截断 Chamfer 沿用 DTU 标准 20 mm 阈值与固定随机下采样种子 `0`。扫描覆盖率定义为支撑平面（地平面 `Plane*.mat`）以上全部真值扫描点中，距重建网格小于 20 mm 的占比；观测掩膜 `ObsMask` 只用于网格到扫描的精度方向 `d2s`，可由 `results/evaluation_audit.json` 中 `s2d` 方向的截断计数直接复算。

## DP-GS 训练接入

`code/dpgs_anchor_filter.patch` 提供训练期种子掩膜筛选的接入补丁。按官方说明配置好 DP-GS 环境后，在提交 `dc1ce835ea3c6bb7887333c50df7a13497a45c09` 上应用该补丁，并把 `code/anchor_probe.py`、`code/training_anchor_filter.py` 复制到 DP-GS 仓库根目录。启动训练时追加：

```bash
--anchor_rank margin --anchor_retention 0.70
```

即可启用等预算代价间隔筛选（`--anchor_rank` 亦支持 `confidence`、`angle` 或默认的 `original`）。

## 引用

如果本仓库或其中的分析对您有帮助，欢迎引用：

```bibtex
@software{lu_dpgs_anchor_2026,
  author  = {陆柏毓},
  title   = {面向高斯表面重建的小视差深度锚点可辨识性分析},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/VisUser-Cloud/dpgs-anchor-identifiability}
}
```

仓库根目录的 `CITATION.cff` 会被 GitHub 自动识别，可直接点右侧「Cite this repository」导出 BibTeX / APA。

## 许可

本仓库自有代码与文档采用 [MIT 许可证](LICENSE)；`code/upstream/` 下的文件来自 DP-GS，遵循其原始许可证（见 `code/upstream/LICENSE.md`）。

## 参考

- [DP-GS](https://github.com/hanl2010/DP-GS) — 深度传播与高斯表面重建基线
- [DTU MVS Dataset](https://roboimagedata.compute.dtu.dk/?page_id=36) — 实拍评测数据与真值点云
