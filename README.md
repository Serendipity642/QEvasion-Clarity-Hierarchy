# 对话问答回避检测与跨场景迁移研究（含标签层级扩展）

基于 QEvasion 与 QNLI 的完整实验与期末大作业扩展代码。覆盖数据读取、EDA、TF-IDF+LR、Sentence-Transformer+LR、字段适配器迁移，以及粗粒度—细粒度标签层级辅助分类。

## 1. 运行环境

Python 3.13（Windows / Linux / macOS 均可，CPU 即可运行），依赖见 `requirements.txt`：

```bash
python -m pip install -r requirements.txt
```

首次运行会自动从 hf-mirror 下载 `sentence-transformers/all-MiniLM-L6-v2`（约 90MB）到本地缓存。

## 2. 数据与版本

将官方 parquet 放入 `data\`（`qevasion_train.parquet`、`qevasion_test.parquet`、`qnli_train.parquet`、`qnli_test.parquet`）。若缺少任一文件，运行：

```bash
python download_data.py
```

固定随机种子：Python / NumPy / PyTorch 均为 42。代码通过 `Path(__file__).resolve().parent` 自动定位 `data\` 与 `outputs\`，无需修改路径。

## 3. 一键运行

在代码根目录执行：

```bash
python run_all.py
```

一键完成：数据校验 → EDA → 基线与改进 → 错误分析 → QNLI 迁移 → 标签层级扩展，并把图表、指标、预测文件与配置输出到 `outputs\`。CPU 全流程约 3 分钟。

## 4. 字段适配器

| 数据集 | text_a | text_b | label | group |
|---|---|---|---|---|
| QEvasion | question | interview_answer | clarity_label (Clear Reply=0, Ambivalent=1, Clear Non-Reply=2) | title |
| QNLI | question | sentence | label (entailment=0, not_entailment=1) | 无 |

切换场景只改 `config.py` 中的 `ADAPTERS`，训练、评估与可视化代码不变。

## 5. 标签层级扩展（大作业新增）

`src/hierarchy.py` 在训练集内部按 `title` 分组 80/20 划分（训练 3182 / 验证 266），避免同源采访泄漏。测试集 `evasion_label` 308/308 全为空字符串，故扩展实验不占用官方测试集。

两层标注为确定性层级映射（跨层冲突数 = 0）：
- Clear Reply ← Explicit
- Ambivalent ← Dodging / Implicit / General / Deflection / Partial/half-answer
- Clear Non-Reply ← Declining to answer / Claims ignorance / Clarification

四组对比（同划分、同 TF-IDF uni+bigram + LR C=1.0 balanced、种子 42）：

| 方法 | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| A 粗粒度直接分类 | 0.5677 | 0.4485 | 0.4197 | 0.4257 |
| B 细粒度硬映射 | 0.5977 | 0.4629 | 0.4272 | 0.4258 |
| C 分层二阶段 | 0.5827 | 0.4657 | 0.4388 | 0.4471 |
| D 细粒度软概率融合 | 0.6541 | 0.7375 | 0.4420 | 0.4373 |

分层二阶段（C）Macro-F1 最高，相对直接三分类提升 0.0214；Clear Reply 的 F1 由 0.3472 提升至 0.4052。

## 6. 目录结构

- `config.py`：路径、种子、数据版本、字段适配器与模型参数
- `download_data.py`：官方数据下载与版本核验
- `run_all.py`：一键全流程入口
- `src/data.py`：数据读取、适配器、EDA 与图表
- `src/models.py`：TF-IDF+LR、Sentence-Transformer+LR 与指标
- `src/errors.py`：误判归因与改进假设
- `src/transfer.py`：跨场景迁移与适配器配置
- `src/hierarchy.py`：标签层级扩展
- `outputs\`：全部指标、图表、预测文件与配置

## 7. 复现说明

关闭并重开 Python 环境后再次执行 `python run_all.py`，全部模型指标与扩展对比结果保持一致（固定种子 42，CPU 上 LogisticRegression 为确定性求解）。原任务最佳模型 TF-IDF+LR 在官方测试集上 Macro-F1 = 0.4400。
