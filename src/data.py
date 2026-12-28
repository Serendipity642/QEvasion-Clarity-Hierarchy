"""数据准备 + 探索性数据分析（EDA），对应报告（一）（二）与表1、图1-图3。"""
import hashlib
import json
import re
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (ADAPTERS, DATA, DATA_VERSIONS, OUT, REPORT_LABELS, SEED,
                    VERSION_DATE, nwords)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(name, split="train"):
    cfg = ADAPTERS[name]
    df = pd.read_parquet(DATA / cfg[f"{split}_file"])
    if name == "qnli":
        n = cfg[f"sample_{split}"]
        df = df.sample(n=n, random_state=SEED).reset_index(drop=True)
    return df


def build_samples(df, adapter_name):
    """统一适配器：text_a / text_b / label / group / id。"""
    cfg = ADAPTERS[adapter_name]
    out = pd.DataFrame()
    out["text_a"] = df[cfg["text_a_column"]].fillna("").astype(str)
    out["text_b"] = df[cfg["text_b_column"]].fillna("").astype(str)
    lab = df[cfg["label_column"]]
    if adapter_name == "qnli":
        # GLUE QNLI parquet 中 label 为整数 0=entailment, 1=not_entailment
        out["label"] = lab.astype(int)
    else:
        mapped = lab.map(cfg["label_mapping"])
        assert not mapped.isna().any(), f"存在未覆盖的标签取值：{sorted(set(lab.dropna()) - set(cfg['label_mapping']))}"
        out["label"] = mapped.astype(int)
    out["group"] = df[cfg["group_column"]].fillna("").astype(str) if cfg["group_column"] else ""
    out["id"] = df[cfg["id_column"]].astype(str) if cfg["id_column"] else [str(i) for i in range(len(df))]
    out["text"] = out["text_a"] + " [SEP] " + out["text_b"]
    return out


def data_preparation_report(tr, te, qtr, qte):
    """（一）数据准备检查清单：版本日期、缺失、空文本、重复、异常长度、标签命名、代码片段。"""
    lines = ["【数据版本与日期】"]
    versions = dict(DATA_VERSIONS)
    vp = OUT / "data_version.json"
    if vp.exists():
        try:
            versions.update(json.loads(vp.read_text(encoding="utf-8")))
        except Exception:
            pass
    for ds, meta in versions.items():
        lines.append(f"  {ds}: revision={meta['revision']} | last_modified={meta['last_modified']} "
                     f"| 获取日期={meta['download_date']} | 来源={meta['source']}")
    lines.append("【本地文件校验】")
    for fn in [ADAPTERS["qevasion"]["train_file"], ADAPTERS["qevasion"]["test_file"],
               ADAPTERS["qnli"]["train_file"], ADAPTERS["qnli"]["test_file"]]:
        p = DATA / fn
        lines.append(f"  {fn}: size={p.stat().st_size} bytes, sha256={sha256(p)[:16]}...")
    lines.append(f"QEvasion 标签命名：{sorted(ADAPTERS['qevasion']['label_mapping'].keys())}；"
                 "报告中 Ambivalent Reply 对应数据中的 Ambivalent。")
    lines.append("【标签映射】")
    lines.append(f"  QEvasion clarity_label: {ADAPTERS['qevasion']['label_mapping']}")
    lines.append(f"  QNLI label: {ADAPTERS['qnli']['label_mapping']}（parquet 中为整数 0/1）")
    lines.append("【数据检查（缺失/空文本/重复/异常长度）】")
    for name, df in [("QEvasion train", tr), ("QEvasion test", te),
                     ("QNLI train(3k)", qtr), ("QNLI test(500)", qte)]:
        ca, cb, lc = (("question", "interview_answer", "clarity_label") if name.startswith("QEvasion")
                      else ("question", "sentence", "label"))
        core = [ca, cb, lc]
        empty_a = (df[ca].fillna("").astype(str).str.strip() == "").sum()
        empty_b = (df[cb].fillna("").astype(str).str.strip() == "").sum()
        dup = df.duplicated(subset=[ca, cb]).sum()
        al = df[cb].map(nwords)
        lines.append(f"{name}: 样本={len(df)}, 核心字段缺失={int(df[core].isna().any(axis=1).sum())}, "
                     f"空文本A={int(empty_a)}, 空文本B={int(empty_b)}, 重复文本对={int(dup)}, "
                     f"文本B长度 P95={al.quantile(.95):.0f} 词, 最长={al.max()} 词")
    e_blank = int((te["evasion_label"].fillna("").astype(str).str.strip() == "").sum())
    lines.append(f"注意：QEvasion test 的 evasion_label 有 {e_blank}/{len(te)} 条为空字符串（细粒度策略未标注），"
                 "isna() 统计为 0 但等效于缺失；不影响 clarity_label 三分类建模。")
    lines.append("处理原则：未在数据理解前删除任何样本；仅对核心字段做共性与长度统计。")
    text = "\n".join(lines)
    (OUT / "data_preparation.txt").write_text(text, encoding="utf-8")
    with open(OUT / "data_version.json", "w", encoding="utf-8") as f:
        json.dump(versions, f, ensure_ascii=False, indent=2)

    # 报告"实验过程记录"第1项：数据读取与标签映射 —— 可直接截图的代码片段及对应输出
    snippet = '''# 代码片段：数据读取与标签映射
from datasets import load_dataset
import pandas as pd
from config import ADAPTERS, DATA, SEED, VERSION_DATE

# 在线读取可用：ds = load_dataset("ailsntua/QEvasion")

# 本次读取本地官方 train/test parquet，保证离线可复现
tr = pd.read_parquet(DATA / ADAPTERS["qevasion"]["train_file"])
te = pd.read_parquet(DATA / ADAPTERS["qevasion"]["test_file"])

# 标签映射（Ambivalent 即报告中的 Ambivalent Reply）
label_mapping = ADAPTERS["qevasion"]["label_mapping"]
tr["label"] = tr["clarity_label"].map(label_mapping)
te["label"] = te["clarity_label"].map(label_mapping)

# 统一字段适配器：text_a / text_b / label / group
tr["text_a"], tr["text_b"] = tr["question"], tr["interview_answer"]
te["text_a"], te["text_b"] = te["question"], te["interview_answer"]
tr["group"], te["group"] = tr["title"], te["title"]

print("标签映射:", label_mapping)
print("train:", len(tr), "test:", len(te), "seed:", SEED, "date:", VERSION_DATE)
'''
    out_snippet = "\n".join([
        snippet,
        "----- 运行输出 -----",
        f"标签映射: {ADAPTERS['qevasion']['label_mapping']}",
        f"train: {len(tr)} test: {len(te)} seed: {SEED} date: {VERSION_DATE}",
    ])
    (OUT / "代码片段_数据读取与标签映射.txt").write_text(out_snippet, encoding="utf-8")
    return text


def eda(tr, te, qtr, qte, s_qtr, s_qte):
    """（二）EDA + 表1 + 图1/图2/图3 + 供报告引用的事实清单。"""
    lines = []

    # 1. 字段类型与缺失比例
    info = pd.DataFrame({
        "字段": tr.columns,
        "dtype": [str(t) for t in tr.dtypes],
        "train缺失比例": tr.isna().mean().round(4).values,
        "test缺失比例": te.isna().mean().round(4).values,
    })
    info.to_csv(OUT / "表_字段类型与缺失比例.csv", index=False, encoding="utf-8-sig")
    lines.append("【字段类型与缺失比例】详见 表_字段类型与缺失比例.csv")
    lines.append(info.to_string(index=False))

    # 2. 类别分布
    c_tr = tr["clarity_label"].value_counts()
    c_te = te["clarity_label"].value_counts()
    e_tr = tr["evasion_label"].value_counts()
    e_blank = int((te["evasion_label"].fillna("").astype(str).str.strip() == "").sum())
    lines.append("\n【clarity_label 分布】")
    lines.append(pd.DataFrame({"train": c_tr, "test": c_te}).to_string())
    lines.append("\n【evasion_label 分布（训练集）】")
    lines.append(e_tr.to_string())
    lines.append(f"测试集 evasion_label 为空字符串的样本数={e_blank}/{len(te)}"
                 "（细粒度策略未标注，故不绘制测试集 evasion_label 分布；空字符串不计入 isna 缺失比例）")

    # 3. 长度分布（按 clarity_label 比较）
    for df in (tr, te):
        df["q_len"] = df["question"].map(nwords)
        df["a_len"] = df["interview_answer"].map(nwords)
    by_label = tr.groupby("clarity_label")[["q_len", "a_len"]].agg(["mean", "median", "count"]).round(2)
    lines.append("\n【按 clarity_label 的长度统计】")
    lines.append(by_label.to_string())

    # 4. president / title 样本量与同源泄漏
    lines.append("\n【president 样本量（train）】")
    lines.append(tr["president"].value_counts().to_string())
    lines.append("\n【title 样本量（train，前10 / 唯一值数）】")
    lines.append(tr["title"].value_counts().head(10).to_string())
    lines.append(f"title 唯一值数={tr['title'].nunique()}")
    a, b = set(tr["url"].dropna()), set(te["url"].dropna())
    overlap = int(te["url"].isin(a).sum())
    lines.append(f"\n【url 同源泄漏】train url={len(a)}, test url={len(b)}, 交集={len(a&b)}, "
                 f"test 命中={overlap}/{len(te)} ({overlap/len(te):.1%})")

    # 5. 表1（4行×5列）
    def row(name, df, ca, cb, core):
        return [name, len(df), int(df[core].isna().any(axis=1).sum()),
                round(df[ca].map(nwords).mean(), 2), round(df[cb].map(nwords).mean(), 2)]
    t1 = pd.DataFrame([
        row("train", tr, "question", "interview_answer", ["question", "interview_answer", "clarity_label"]),
        row("test", te, "question", "interview_answer", ["question", "interview_answer", "clarity_label"]),
        row("迁移数据-train", qtr, "question", "sentence", ["question", "sentence", "label"]),
        row("迁移数据-test", qte, "question", "sentence", ["question", "sentence", "label"]),
    ], columns=["数据划分", "样本数", "缺失样本", "平均问题长度", "平均回答长度"])
    t1.to_csv(OUT / "表1_数据统计记录.csv", index=False, encoding="utf-8-sig")
    lines.append("\n【表1 数据统计记录】")
    lines.append(t1.to_string(index=False))

    # 6. 图1：类别分布（train/test × clarity_label/evasion_label）
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    order = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
    vals = [c_tr.get(k, 0) for k in order]
    vals_te = [c_te.get(k, 0) for k in order]
    for r, (v, df, title) in enumerate([(vals, tr, "训练集 clarity_label 分布"),
                                        (vals_te, te, "测试集 clarity_label 分布")]):
        ax[0, r].bar(order, v, color=["#3b82f6", "#f59e0b", "#ef4444"])
        ax[0, r].set_title(title)
        ax[0, r].set_ylabel("样本数")
        ax[0, r].set_ylim(0, max(v) * (1.18 if r == 0 else 1.35))
        ax[0, r].tick_params(axis="x", rotation=12)
        offset = max(v) * (0.012 if r == 0 else 0.03)
        for i, num in enumerate(v):
            ax[0, r].text(i, num + offset, f"{num}\n({num/len(df):.1%})", ha="center", fontsize=9)
    ax[1, 0].bar(e_tr.index, e_tr.values, color="#6366f1")
    ax[1, 0].set_title("训练集 evasion_label 分布")
    ax[1, 0].set_ylabel("样本数")
    ax[1, 0].tick_params(axis="x", rotation=45)
    ax[1, 1].axis("off")
    ax[1, 1].set_title("测试集 evasion_label")
    ax[1, 1].text(0.5, 0.55,
                  f"测试集 evasion_label 全为空字符串\n({e_blank}/{len(te)} 条未标注细粒度策略)\n故不绘制类别分布",
                  ha="center", va="center", fontsize=12, transform=ax[1, 1].transAxes)
    plt.tight_layout()
    plt.savefig(OUT / "图1_类别分布.png", dpi=160)
    plt.close()

    # 7. 图2：长度分布 + 按 clarity_label 比较（对应报告"图2"单个槽位）
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].hist(tr["q_len"].clip(upper=120), bins=30, color="#0ea5e9", edgecolor="white")
    ax[0].set_title("question 长度分布（词数，截断120）")
    ax[0].set_xlabel("词数")
    ax[1].hist(tr["a_len"].clip(upper=400), bins=30, color="#8b5cf6", edgecolor="white")
    ax[1].set_title("interview_answer 长度分布（词数，截断400）")
    ax[1].set_xlabel("词数")
    data_a = [tr.loc[tr["clarity_label"] == k, "a_len"].clip(upper=1000) for k in order]
    ax[2].boxplot(data_a, tick_labels=order)
    ax[2].set_title("回答长度（按 clarity_label）")
    ax[2].set_ylabel("词数（截断1000）")
    ax[2].tick_params(axis="x", rotation=12)
    plt.tight_layout()
    plt.savefig(OUT / "图2_长度分布.png", dpi=160)
    plt.close()

    # 8. 补充图：按 clarity_label 比较 question 与 answer 长度（不占报告图号）
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    data_q = [tr.loc[tr["clarity_label"] == k, "q_len"].clip(upper=100) for k in order]
    ax[0].boxplot(data_q, tick_labels=order)
    ax[0].set_title("question 长度（按 clarity_label）")
    ax[0].set_ylabel("词数（截断100）")
    ax[1].boxplot(data_a, tick_labels=order)
    ax[1].set_title("interview_answer 长度（按 clarity_label）")
    ax[1].set_ylabel("词数（截断1000）")
    for a_ in ax:
        a_.tick_params(axis="x", rotation=12)
    plt.tight_layout()
    plt.savefig(OUT / "补充图_按标签分组长度箱线图.png", dpi=160)
    plt.close()

    (OUT / "eda_facts.txt").write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)
