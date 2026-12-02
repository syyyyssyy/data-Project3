# 当代人工智能作业三：CIFAR-10 图像分类

自己设计并训练一个 CNN，完成 **数据加载 → 训练 → 验证选型 → 测试评估 → 可视化 → 误差分析** 的完整流程。
实验报告见 [report.md](report.md)，图表及原始指标保存在 `outputs/`。运行与复现说明见本文档。

**当前最好的结果：测试集准确率 96.25%**（ResNet-18 + ImageNet 预训练微调，11.18 M 参数，
40 轮，含 TTA）；不加 TTA 为 95.94%。相对 87.25% 基线提升 **+9.00 个百分点**。
架构对比与预训练对照及 GPU 复现命令见 [4.6 节](#46-架构与预训练对照gpu)。
最终权重已从魔搭取回，本地 CPU 复算普通测试准确率为 95.94%，与云端一致。扩展实验还比较了不同随机种子的验证成绩，并统计了 TTA 前后的猫狗混淆（见下文 4.6、4.7 节）。

## 1. 环境

| 项目 | 版本 |
|---|---|
| Python | 3.13.7 |
| PyTorch | 2.15.0 (CPU) |
| torchvision | 0.29.2 |
| matplotlib | 3.11.2 |
| 硬件 | 本地 16 线程 CPU 用于基线/消融；魔搭 NVIDIA A10 用于架构对照 |

### 安装

```bash
# 1) 建虚拟环境（本项目用 3.13）
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell

# 2) 装依赖：CPU 版
pip install -r requirements.txt

# 2') 如果有 NVIDIA GPU，换成 CUDA 版（其余代码不用改）
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 2. 快速开始

```bash
# 第一步：下载并自检 CIFAR-10（只需跑一次，约 170MB，会自动用镜像加速）
python prepare_data.py

# 第二步：复现自建 SmallCNN 的最佳阶段模型（60 轮，CPU 上约 83 分钟）
python train.py --tag final_sgd_60 --epochs 60 --optimizer sgd --lr 0.05 --pad-mode reflect --dropout 0.0

# 加上测试时增强（TTA，不需要重训，只多一次前向）
python tta_eval.py --run outputs/runs/<该次目录>

# 最终预训练 ResNet-18 的魔搭训练及评估命令见下方 4.6 节
# 最终权重已取回；可用下述命令在本地 CPU 复算普通测试结果
python eval_checkpoint.py --run outputs/runs/20261126-184411_gpu_r18_pre_s42 --device cpu

# 冒烟测试：只跑 20 个 batch，十几秒内验证整条流程没坏
python train.py --tag smoke --epochs 1 --max-train-batches 20 --max-val-batches 10

# 批量跑消融实验（结果自动汇总到 docs/实验结果汇总.csv）
python run_ablation.py --epochs 20 --list                  # 先看清单
python run_ablation.py --epochs 20 --only aug_ pad_        # 只跑名字含这些关键词的

# 在干净（无增强）训练集上评估过拟合程度
python eval_clean.py

# 任意两次实验的每类准确率对比图
python compare_runs.py --a <目录A> --b <目录B>

# 从已保存指标重绘配对增强、逐类提升和可选的 GPU 效率图（不重新训练）
python plot_report_figures.py

# 可解释性：Grad-CAM
python gradcam.py --n 8 --stage 2                       # 正确样本关注哪里
python gradcam.py --n 8 --stage 2 --use-misclassified   # 分错时看了哪里

# 用最终权重复核普通/TTA 的逐类召回率和猫狗混淆（数据存放在提交目录外的 ../data）
python analyze_tta_errors.py --run outputs/runs/20261126-184411_gpu_r18_pre_s42 --data-dir ../data
```

所有产物写到 `outputs/runs/<时间戳>_<tag>/`：

```
config.json                  本次实验的完整超参（复现的关键）
history.csv                  逐轮 loss / acc / lr / 用时
curves.png                   loss 与 accuracy 曲线
confusion_matrix.png         行归一化混淆矩阵（报告用这张）
confusion_matrix_counts.png  原始计数混淆矩阵
misclassified.png            分错的样本（每个真实类最多 2 张，优先取置信度高的）
gradcam.png                  Grad-CAM：正确样本
gradcam_misclassified.png    Grad-CAM：错误样本
metrics.json                 测试准确率、每类准确率/精确率、参数量、训练耗时
tta_metrics.json             TTA 结果（普通 vs TTA 的验证/测试准确率）
confusion_matrix.csv         混淆矩阵原始数字
best.pt                      验证集最优权重
```

## 3. 代码结构

```
├── prepare_data.py      下载数据 + 自检（形状、取值范围、类别分布）
├── train.py             训练入口，所有命令行参数在这里定义
├── run_ablation.py      批量跑消融/对比实验，结果自动汇总成 CSV
├── eval_clean.py        在干净（无增强）训练集上评估，用于判断过拟合程度
├── compare_runs.py      任意两次实验的每类准确率对比图
├── tta_eval.py          测试时增强（水平翻转概率平均）评估，结果落盘
├── eval_checkpoint.py   对 --no-test 训练保存的最佳权重做最终测试评估
├── gradcam.py           Grad-CAM 可解释性可视化
├── analyze_tta_errors.py  逐类复算普通/TTA 混淆矩阵
├── plot_report_figures.py  生成逐类提升、配对增强及可选 GPU 效率图
├── verify.py            从结果文件核对报告中的关键数字
├── src/
│   ├── config.py        全部超参数（Config 数据类）+ CIFAR 归一化常量
│   ├── data.py          数据下载/校验、训练/验证集划分、三种增强策略
│   ├── models.py        SmallCNN（自建）与 ResNet-18（迁移学习对照）
│   ├── engine.py        训练循环、评估、优化器/调度器、早停
│   └── utils.py         随机种子、混淆矩阵、各项指标与可视化
├── docs/
│   ├── 实验记录.md       每次实验一行：改动、验证/测试准确率、结论
│   ├── 实验结果汇总.csv  由 run_ablation.py 自动生成
│   ├── 干净数据评估.csv  由 eval_clean.py 自动生成（真实过拟合程度）
│   └── TTA结果.csv       普通预测与 TTA 的对照
├── outputs/              图表、配置、指标与模型权重
└── report.md             实验报告（引用 outputs/ 中的图表）
```

### 提交目录说明

本目录集中放置提交所需的代码、依赖、实验记录、`report.md` 和 `outputs/` 产物。运行命令时先进入本目录；脚本和报告中的图片链接都以这里为项目根目录。`outputs/` 包含报告引用的图片、全部实验指标和可加载的最终模型权重，打包时应保持目录层级。

`data/` 为运行时下载的 CIFAR-10，执行 `python prepare_data.py` 可重新生成；`.venv/` 是本机虚拟环境。两者不在提交目录中。`.gitignore` 没有忽略 `outputs/`，通过 Git 提交时也能包含实验产物。

### 设计说明

- **训练/验证/测试三分**：从 50000 张训练集里按固定种子切 10%（5000 张）做验证集，
  验证集用于选择最佳轮次和比较方案；各方案训练结束后，分别用验证集最优权重
  在测试集上评估一次，报告最终方案及对照方案的表现。
- **两套 transform**：训练集走上「随机裁剪 + 翻转（+ 颜色抖动 + RandomErasing）」，
  验证/测试集只做 ToTensor + Normalize，保证评估口径一致。
- **归一化**用 CIFAR-10 的逐通道均值/标准差 `(0.4914, 0.4822, 0.4465) / (0.2470, 0.2435, 0.2616)`，
  比作业示例里的 `(0.5, 0.5, 0.5)` 更贴近真实分布。
- **可复现**：种子固定 random / numpy / torch 三处；本地 CPU 运行使用 `num_workers=0`，云端 GPU 配置使用 `num_workers=4`；
  每轮训练结束把 `history.csv` 落盘，中途中断不丢结果。

## 4. 实验结果

### 4.1 baseline（SmallCNN + AdamW + 补黑边，40 轮）

| 项目 | 数值 |
|---|---|
| 模型 / 参数量 | SmallCNN / 0.289 M |
| 训练设置 | basic 增强（补黑边），AdamW，lr 1e-3，wd 5e-4，cosine + 1 轮 warmup，batch 128 |
| 最优验证集准确率 | **87.84%**（第 38 轮） |
| 测试集准确率 | **87.25%**（loss 0.4006） |
| 训练耗时 | 44 分 25 秒（每轮约 62 秒） |

每类准确率（测试集，召回率）：

| 类别 | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| acc | 89.4% | 93.8% | 82.6% | **73.7%** | 87.7% | 79.8% | 89.9% | 90.4% | 92.9% | 92.3% |

![训练曲线](outputs/runs/20261119-102748_baseline/curves.png)

![混淆矩阵](outputs/runs/20261119-102748_baseline/confusion_matrix.png)

**结果解读**：

- 收敛正常：验证准确率在第 10 轮就到 80%，之后缓慢爬升，第 38 轮达到最优 87.84%。
- 该配置下最后 5 轮验证准确率基本持平（87.5%–87.8%），但**这不代表模型已到容量上限**——
  后面换成 SGD 后，同样 40 轮在第 40 轮仍在提升（见 4.5）。
- 训练/验证差距约 3.5 个百分点，属于轻度过拟合；验证 loss 从第 13 轮起停在 0.40 附近。
- 最大混淆是 **cat ↔ dog**（各 11%），其次 bird→airplane 3%、airplane→ship 3%。

### 4.2 增强消融（20 轮，基准 abl_ref20 = 85.36%）

| 实验 | 改动 | 干净训练 acc | 验证 acc | 测试 acc | Δ测试 |
|---|---|---|---|---|---|
| abl_ref20 | 对照 | 88.83% | 85.36% | 84.93% | — |
| abl_aug_none | 去掉增强 | **98.72%** | 83.64% | 83.60% | −1.33 |
| abl_aug_strong | +ColorJitter/RandomErasing | 87.91% | 84.72% | 84.22% | −0.71 |
| abl_pad_reflect | 镜像填充去黑边 | 89.49% | **85.74%** | **85.63%** | **+0.70** |

三条结论：① 没有增强时**干净训练集 98.7%**、验证 83.6%，差 15.1 个点是严重过拟合，
增强的真正作用是**抑制记忆**；② 增强过强会整体掉点（训练和验证同时下降），
20 轮预算下增强是"用难度换泛化"，轮数不够就亏；③ `RandomCrop(padding=4)` 的黑边
平均占 13.4% 像素，改成镜像填充后**在 seed 42/43/44 三个种子的配对实验中
测试准确率全部提升，平均 +0.81 个百分点（+0.63 ~ +1.10），测试 loss 平均 −0.025**。

> ⚠️ 注意：训练日志里的 `train_acc` 是在「训练集+增强」上算的，**不能跨实验比较**
> （增强越强被压得越低）。要比较过拟合程度必须跑 `python eval_clean.py`，
> 上表的"干净训练 acc"就是它算出来的。这一条本身就是个值得写进报告的教训。

### 4.3 逐因子筛选（20 轮，基准仍是 abl_ref20）

前面只优化了增强维度，这一轮把其余设置也各测一次。SGD 组同时改变了优化器和初始学习率：

| 开关 | 实验 | 改动 | 验证 acc | Δ验证 | 判定 |
|---|---|---|---|---|---|
| 优化器 | `abl_sgd` | SGD lr 0.05，动量 0.9 | **87.74%** | **+2.38** | **改用 SGD** |
| 调度器 | `abl_no_sched` | 去掉余弦退火 | 83.78% | −1.58 | 保留 cosine |
| 标签平滑 | `abl_label_smooth` | 0.1 | 84.44% | −0.92 | 不用 |
| Dropout | `abl_dropout_0` | 去掉（0.3→0） | 85.58% | +0.22 | 倾向去掉（弱证据） |

**SGD 配方在这些对照里验证准确率最高**：20 轮就到 87.74%，接近 40 轮的 AdamW 基线。
这里的 lr=0.05 没有单独调过，所以结论是“SGD 0.05 优于 AdamW 0.001 这两套配方”，不能把 +2.38 点全部归因于优化器。

### 4.4 组合与 TTA

把胜者逐步组合，每步只加一个改动（均为 20 轮）：

| 实验 | 配置 | 验证 acc | 测试 acc | 相对上一档 |
|---|---|---|---|---|
| `abl_sgd` | SGD + 补黑边 + dropout 0.3 | 87.74% | 87.26% | — |
| `combo_sgd_reflect` | + 镜像填充 | 87.94% | 87.54% | +0.20 |
| `combo_sgd_reflect_nodrop` | + 去掉 dropout | **88.66%** | **88.27%** | **+0.72** |
| 同上 + TTA | 推理时水平翻转平均 | 89.34% | **88.88%** | +0.61 |

**dropout 单独测只有 +0.22（噪声内），进组合后变成 +0.72**——因子不独立。
SGD 收敛更充分，去掉 dropout 后模型恰好落在"够拟合又不过拟合"的位置
（训练 91.5% / 验证 88.66%，差距仅 2.8 点）。这说明**单因子收益不能简单相加，组合必须实测**。

**TTA** 的做法是推理时把原图与水平翻转图的 softmax 概率平均，不重训、无超参；
合法性来自训练时用了随机水平翻转，且 CIFAR-10 十类翻转后语义不变。

**20 轮的组合（88.27%）超过了 40 轮的 AdamW + 镜像填充（87.60%）。**
这说明在本次实验中，合适的配置可以抵消一部分训练轮数差异。

### 4.5 SmallCNN 阶段的最终配置（架构升级前）

```
SGD（动量 0.9，lr 0.05）+ 余弦退火 + 1 轮 warmup
+ basic 增强（随机裁剪用镜像填充 + 随机水平翻转）
+ 无 Dropout、无标签平滑
+ 推理时 TTA（水平翻转概率平均）
```

| 模型 | 轮数 | 验证 acc | 测试 acc | 测试 loss | 相对 baseline |
|---|---|---|---|---|---|
| baseline（AdamW + 补黑边） | 40 | 87.84% | 87.25% | 0.4006 | — |
| AdamW + 镜像填充 | 40 | 88.44% | 87.60% | 0.3765 | +0.35 |
| 组合配置 | 20 | 88.66% | 88.27% | — | +1.02 |
| **final_sgd** | 40 | **90.42%** | **89.72%** | **0.3093** | **+2.47** |
| **final_sgd + TTA** | 40 | **91.00%** | **90.60%** | — | **+3.35** |
| **final_sgd_60** | 60 | **90.96%** | **90.46%** | **0.2994** | **+3.21** |
| **final_sgd_60 + TTA** | 60 | **91.60%** | **91.63%** | — | **+4.38** |

![baseline vs final_sgd](outputs/compare_baseline_vs_final_sgd.png)

每类准确率的变化（测试集）：**10 个类别全部提升**，其中
**cat 73.7% → 79.6%（+5.9）**、**dog 79.8% → 85.0%（+5.2）**、frog +3.4、deer +2.7，
说明改进不是靠某一类凑出来的。cat↔dog 的互相混淆也从各 11% 降到各 8% 左右。

40 轮模型在第 40 轮仍在提升；延长至 60 轮后，最优权重出现在第 57 轮。
TTA 将 60 轮模型的测试准确率从 90.46% 提升到 91.63%（+1.17 个百分点）。
普通与 TTA 的验证/测试结果保存在
[`tta_metrics.json`](outputs/runs/20261124-192418_final_sgd_60/tta_metrics.json)。

### 4.6 架构与预训练对照（GPU）

本地 CPU 跑不动 11.2 M 的 ResNet-18（单轮 62 秒 vs A10 的 12 秒），这三组放到
魔搭 A10 上跑。训练一律 `--no-test`（训练阶段不碰测试集），**选型只看验证集**。

| 模型 | 轮数 | 参数量 | 验证 acc | 测试 acc | +TTA | 训练耗时 |
|---|---|---|---|---|---|---|
| SmallCNN | 60 | 0.289 M | 91.08% | 90.39% | 90.93% | 4.0 min |
| ResNet-18（从零） | 40 | 11.18 M | 92.96% | 93.42% | 93.90% | 8.0 min |
| **ResNet-18（预训练）** | 40 | 11.18 M | **96.20%** | **95.94%** | **96.25%** | 8.0 min |

![baseline vs ResNet-18 预训练](outputs/compare_baseline_vs_resnet18.png)

- **两套模型方案的差距**：从零训练 ResNet-18 比同平台 SmallCNN 的普通测试高
  **3.03 个百分点**（90.39 → 93.42）；两组轮数为 40 和 60，不能只归因于架构。
- **预训练配方高 2.52 个百分点**（93.42 → 95.94）。两组学习率不同
  （0.01 vs 0.05），因此这是完整方案差距，**不能单独归因为预训练**。
- **稳定性**：先在 seed=42 的同一划分下比较三种架构方案，再对选定的预训练配置补做 seed=43/44 验证。三次最佳验证准确率为 96.20 / 96.34 / 96.06，均值 **96.20% ± 0.14**；划分不同，96.34% 不能当成官方测试成绩。只有 seed=42 评估了测试集，本地最终权重也是这一组。
- **负结果**：把预训练配置从 40 轮改为 60 轮反而变差（第 11 轮最优，
  验证 94.70%，第 19 轮早停）。余弦周期也随总轮数改变，可能影响了训练；
  现有实验不能确定唯一原因。

最终模型：

```
ResNet-18（ImageNet 预训练，stem 改为 7×7/stride1 + 去 maxpool）
+ SGD 0.01 + 余弦退火 + basic 增强（镜像填充）+ 40 轮
+ 推理时 TTA（水平翻转概率平均）
```

在魔搭 NVIDIA A10 上，三个候选训练阶段均使用 `--no-test`，按验证集准确率选型；
之后为报告对照，分别对三组保存的最佳权重执行普通测试与 TTA。

```bash
# 同平台 SmallCNN（60 轮）
python train.py --tag gpu_smallcnn_s42 --epochs 60 --optimizer sgd --lr 0.05 \
    --pad-mode reflect --dropout 0.0 --seed 42 --num-workers 4 --device cuda --no-test

# ResNet-18 从零训练（40 轮）
python train.py --tag gpu_r18_scratch_s42 --arch resnet18 --epochs 40 \
    --optimizer sgd --lr 0.05 --pad-mode reflect --seed 42 --num-workers 4 --device cuda --no-test

# ResNet-18 ImageNet 预训练微调（40 轮；最终方案）
python train.py --tag gpu_r18_pre_s42 --arch resnet18 --pretrained --epochs 40 \
    --optimizer sgd --lr 0.01 --pad-mode reflect --seed 42 --num-workers 4 --device cuda --no-test

# 候选训练结束后，对预先设定的三个架构方案分别执行：
python eval_checkpoint.py --run outputs/runs/<某个对照组目录> --device cuda
python tta_eval.py --run outputs/runs/<同一个对照组目录> --device cuda
```

预训练方案另外运行 seed 43 和 44，**只比较验证集**，未对这两组评估官方测试集。首次在云端使用 `--pretrained` 时，torchvision 需要取得 ImageNet 初始化权重；评估已保存的 `best.pt` 则无需再次下载。详细参数均记录在各运行目录的 `config.json`。
本地已归档 GPU 指标、图表与最终模型权重 [`best.pt`](outputs/runs/20261126-184411_gpu_r18_pre_s42/best.pt)。
用该权重在本地 CPU 重算的普通测试准确率为 **95.94%**、loss 为 **0.1652**，与云端一致。

### 4.7 可解释性（Grad-CAM）

下图是改进 SmallCNN 的案例；SmallCNN 取 stage2（8×8）特征图，最终 ResNet-18 取 `layer4`。热图表示对**模型预测类别**分数有较强正向贡献的区域，不能当作物体分割结果或所有错例的成因证明。

![Grad-CAM 正确样本](outputs/runs/20261124-005134_final_sgd/gradcam.png)

![Grad-CAM 错误样本](outputs/runs/20261124-005134_final_sgd/gradcam_misclassified.png)

SmallCNN 的狗→鹿、鸟→船等错例中，热点有时偏向物体局部及周围区域。最终 ResNet-18 的[正确样本热图](outputs/runs/20261126-184411_gpu_r18_pre_s42/gradcam.png)多覆盖物体主体；[错误样本热图](outputs/runs/20261126-184411_gpu_r18_pre_s42/gradcam_misclassified.png)里有些热点也在动物身上，说明看到了目标仍可能用错区分类别的特征。两组热图只用于定性分析，详细讨论见 [report.md 的 7.2 节](report.md#72-误分类样本与-grad-cam)。

同一份最终权重的逐类复算保存在 [tta_error_analysis.json](outputs/runs/20261126-184411_gpu_r18_pre_s42/tta_error_analysis.json)：水平翻转 TTA 使猫类召回率从 **91.4% 升到 92.3%**，猫→狗由 **47 张降到 44 张**；狗类召回率保持 **93.3%**，狗→猫仍为 **48 张**。整体测试准确率由 **95.94% 升到 96.25%**。因此 TTA 有小幅帮助，猫狗互相混淆仍是主要难点之一。

## 5. 常见问题

- **`torch` 装不上 / 找不到模块**：确认用的是 `.venv` 里的解释器，而不是系统 Python。
- **数据下载慢**：脚本已内置镜像（Google 上的同源副本），失败会自动回退官方源；
  `data/` 目录也可直接从别处拷贝，检测到已存在就不会重复下载。
- **想用 GPU**：加 `--device cuda`；`auto` 会自动选（有 GPU 就用 GPU）。
- **`final_sgd_60` 复现不出来？** 检查是否使用了 60 轮、`--lr 0.05`、
  `--dropout 0.0` 和 `--pad-mode reflect`；完整配置见对应运行目录的 `config.json`。
