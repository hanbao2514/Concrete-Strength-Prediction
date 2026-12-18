# 新配方混凝土的抗压强度预测

这组实验比较给定材料用量和目标龄期时，模型能否准确预测强度、估计 7 至 28 天增长量并避免曲线下降。项目含原始数据、训练程序、折外预测和核验程序。无需 GPU。
推荐使用 64 位 Python 3.12。在解压后的本目录打开终端。Windows PowerShell 可直接运行以下命令，虚拟环境仅建立在本目录。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check.py
.\.venv\Scripts\python.exe experiment.py --jobs 2
.\.venv\Scripts\python.exe check.py rerun
.\.venv\Scripts\python.exe audit.py rerun
```

macOS 和 Linux 先用 `python3 -m venv .venv`，后续把解释器路径换成 `.venv/bin/python`。首次安装依赖需联网，读取数据和训练可离线完成。使用 `--jobs 1` 可串行运行。报告对应的本地运行使用五个 CPU 工作进程。

- 已有的 `results/` 是报告参考结果。重训默认写进 `rerun/`，可用 `--out` 指定其他输出目录。
- `python analysis.py rerun` 根据该目录中的 records、predictions 和 curves 三个 CSV 重算其余汇总文件，无需重训。
- `python check.py` 检查参考结果。它会用中心差分逐一检查四类网络的反向传播，检查分组边界、折号、预测与曲线的一致性，并独立重算 MAE、RMSE 和 R²。不带参数时读取 `results/`。检查用到 assert，请勿以 python -O 运行。
- 每次划分重新训练。不同 CPU、底层数学库、版本可能导致少量数值差异。比较新结果和报告前，请先检查依赖版本和 ZIP 文件摘要。

## 数据与许可

原始数据版权归 Prof. I-Cheng Yeh。Yeh, I. (1998). [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

原论文为 I-Cheng Yeh (1998). [Modeling of strength of high-performance concrete using artificial neural networks](https://doi.org/10.1016/S0008-8846(98)00165-3). Cement and Concrete Research, 28(12), 1797–1808.

[UCI 原始下载](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip) 原样存于 `data/uci.zip`，保留其中的 Concrete_Readme.txt。本地 SHA-256 为 `dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7`。

训练直接读取 `data/Concrete_Data.xls`，该文件为官方压缩包原件的逐字节副本，SHA-256 为 `710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4`。加载前会核对两个文件是否一致。若需编辑原表，请使用副本。

对原始数据的改动仅保存在派生文件中。按 XLS 实际数值对九列同时去重，保留首次出现的行，未做小数位舍入。七项成分单位为 kg/m³，龄期为天，强度为 MPa。保留同输入不同强度的记录。配对增长量和相邻龄期分析先按精确配方与龄期求平均。315 个近似配方组只决定如何拆分与重抽样，不合并其测值。

## 代码说明

- `model.py` 用 NumPy 实现前向计算、分段线性插值、反向传播及 Adam。隐藏层为 32 和 16 个 tanh 单元。固定训练 300 轮，损失为标准化目标的均方误差加 0.0002 倍各层权重平方和，偏置不正则化。每批 64 条，学习率在第 201 轮由 0.003 变为 0.0006。每折对种子 17、43、89 的预测取平均。
- `experiment.py` 读取 XLS，按组随机五折并训练。分组种子为 2026、2027 和 2028。每折只用训练集估计标准化参数。主实验覆盖七个方案，拆分敏感性对照只用极端随机树和单调增量网络。
- `analysis.py` 计算逐条误差、曲线下降、增长量和按配方组的配对百分位区间。固定预测后有放回抽样 10,000 次，每次抽取与原组数相同的组，保留组内全部记录与重复划分。单点与增长量分别有 315 和 108 组。区间未包含重新训练的不确定性。
- `check.py` 是独立核验入口。除软件库提供的回归器和数值函数外，项目没有使用外部项目的训练脚本。

- `audit.py` 独立读取原表，用整数距离和并集合并重建近似分组，用 scikit-learn 复算 MAE、RMSE、R²，核对曲线增量与 28 天分层，使用频数矩阵重新计算配对重抽样区间。默认检查 results。

## 报告与数据的对应关系

| 内容 | 文件与筛选条件 |
| --- | --- |
| 图 1 | `growth.csv`，取 mono、2026 下的 dy。原始两端测值可由 `records.csv` 以 mix、day 求均值复原。 |
| 表 1 | `metrics.csv`，比较 trees 和 mono 的 MAE。seen 按统一的近似配方定义计算。 |
| 图 2、表 2 | `model.py` 与 `experiment.py` 中的结构和对照。 |
| 表 3 | `metrics.csv` 的 near 行与 `shape.csv` 按 model 对应。 |
| 图 3 | `paired.csv` 与 `paired_growth.csv` 中以 mono 为 model 的行。 |
| 图 4 | `predictions.csv` 选择 near、2026，以 id 连接 `records.csv`，筛选 mix 为 345 和 347，day 为 3、7、28、90。 |
| 表 4 | `at28.csv` 中 multi 为 False 表示只测 28 天，为 True 表示该配方还有其他龄期。n 除以三为原记录数。 |
| 误差诊断 | `by_age.csv`、`by_repeat.csv`、`by_fold.csv` 按龄期、划分、折汇总。 |
| 曲线检查 | `curves.csv` 含每折未见配方的九个节点。表 3 从第 3 天算起，用 8 个节点。下降判据为后值比前值低超过 1e-8 MPa。 |
| 相邻实测与增长量 | `adjacent.csv` 记录相邻观测的真实变化 dy 与预测变化 dp。`growth.csv` 专门检查从 7 至 28 天的差。 |

`id` 为清洗后的零起始行号，`excel_row` 是带表头的原表行号，`mix` 是七项配比按字典序编码的精确配方号，`group` 是 1 kg/m³ 连通分组号。`near_seen` 表示该测试记录是否有同组样本在训练集。每行评分等权，n 包含三次重复，预测误差为预测值减实测值。

| 字段 | 取值 |
| --- | --- |
| split | random 按行，exact 按精确配方，tol0.5、near、tol2 分别按阈值 0.5、1、2 kg/m³ 的连通分量 |
| model | ridge 岭回归，trees 极端随机树，iso 为树预测逐日保序校正，raw 和 log 为普通网络，free 和 mono 为自由及单调增量网络 |

## 方法来源

- [Runje & Shankaranarayana, ICML 2023](https://proceedings.mlr.press/v202/runje23a.html) 提供通过结构实现单调性的背景。此处实现的是对数龄期上的分段增量模型。
- [Kingma & Ba, Adam](https://arxiv.org/abs/1412.6980) 给出优化算法。
- [scikit-learn](https://scikit-learn.org/stable/) 提供 Ridge、ExtraTreesRegressor、KFold 和 StandardScaler。[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.isotonic_regression.html) 提供保序回归和连通分组使用的数值工具。
- [FHWA 养护成熟度简介](https://www.fhwa.dot.gov/pavement/pccp/pubs/06004/06004.pdf) 介绍时间与温度对强度发展的影响。这里的龄期约束属于建模假设。数据没有完整的温度、来源和批次信息，结果不应用于结构验收。
