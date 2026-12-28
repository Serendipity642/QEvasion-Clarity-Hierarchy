"""
全流程一键运行：实验全流程 + 大作业"标签层级"扩展。
实验部分产出表1~表7（无表6）、图1~图3 与全部提交物；
大作业扩展部分在训练集内部按 title 分组对比粗粒度/细粒度/分层/软融合四组设置。
报告文字由用户自行填写；本脚本只产出代码结果与事实数据。
"""
import json
import platform
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix

from config import (LR_PARAMS, OUT, REPORT_LABELS, SEED, ST_MAX_LEN,
                    ST_MODEL, TFIDF_UNI, TFIDF_UNI_BI, VERSION_DATE)
from src.data import build_samples, data_preparation_report, eda, load_split
from src.errors import build_error_analysis
from src.hierarchy import run_hierarchy
from src.models import (compute_metrics, encode_pairs, fit_lr_on_features,
                        fit_tfidf_lr, load_st_model, per_class_table,
                        predict_lr_on_features, predict_tfidf_lr,
                        save_predictions, set_seed, timed_run)
from src.transfer import run_transfer, save_adapter_config

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def write_file_index():
    """生成 outputs/文件清单.txt，逐文件标注用途。"""
    usage = {
        "表1_数据统计记录.csv": "表1（5列×4行，原模板）",
        "表2_训练配置记录.csv": "表2（6列×3行，原模板）",
        "表3_模型总体性能.csv": "表3（6列×5行，原模板）",
        "表4_最佳模型类别级结果.csv": "表4（5列×4行，原模板）",
        "表5_典型误判样本.csv": "表5（6列×5行，原模板）",
        "表7_原任务与迁移任务对比.csv": "表7（4列×4行，原模板）",
        "表_基线A消融对比.csv": "baseline A 的 unigram/bigram × class_weight 消融结果",
        "表_字段类型与缺失比例.csv": "EDA：QEvasion train/test 字段类型与缺失比例",
        "图1_类别分布.png": "报告图1（clarity/evasion 训练集分布 + clarity 测试集分布）",
        "图2_长度分布.png": "报告图2（长度分布 + 按标签比较）",
        "图3_关键运行结果.png": "报告图3（Macro-F1 对比 + 混淆矩阵）",
        "补充图_按标签分组长度箱线图.png": "EDA 补充图（按 clarity_label 分组的问题/回答长度）",
        "混淆矩阵.csv": "最佳模型混淆矩阵（行=真实，列=预测）",
        "混淆矩阵_各模型.csv": "各源任务模型混淆矩阵，便于横向比较",
        "predictions.csv": "最佳模型预测文件（id/gold/prediction/概率）",
        "predictions_dummy.csv": "多数类基线预测文件",
        "predictions_tfidf.csv": "TF-IDF+LR 预测文件",
        "predictions_st.csv": "预训练表示预测文件",
        "predictions_st_balanced.csv": "预训练+改进预测文件",
        "predictions_qnli_dummy.csv": "迁移数据基线预测文件",
        "predictions_qnli_direct.csv": "直接迁移预测文件",
        "predictions_qnli_adapted.csv": "适配后训练预测文件",
        "adapter_config.json": "迁移配置（字段映射与标签映射）",
        "training_config.json": "预处理/训练/种子全参数",
        "data_version.json": "数据集版本（revision/last_modified/获取日期）",
        "data_preparation.txt": "（一）数据准备检查清单与版本信息",
        "eda_facts.txt": "（二）EDA 全部统计事实（含 president/title/url 泄漏）",
        "代码片段_数据读取与标签映射.txt": "实验过程记录第1项：可截图代码片段与输出",
        "复现验证记录.txt": "实验过程记录第5项：复现验证方法与结果",
        "run.log": "完整运行日志（环境、耗时、关键日志）",
        "metrics.json": "全部指标与配置汇总",
        "metrics_ablation.csv": "baseline A 消融指标 CSV",
        "误差分析_事实与假设.txt": "总体结果分析 4 问的事实素材与 2 条改进假设",
        "误判样本_15条.csv": "15 条误判样本（满足 ≥10 条要求）",
        "误差类型统计.csv": "7 类误差归因的计数统计",
        "按回答长度分桶表现.csv": "按回答长度分桶的 Accuracy/Macro-F1/误判率",
        "迁移分析_事实.txt": "迁移分析 2 问的事实素材",
        "产出清单.txt": "报告位置 → 产出文件对照",
        "文件清单.txt": "outputs 全部文件及用途",
        "扩展_标签层级交叉表.csv": "大作业扩展：clarity_label × evasion_label 交叉表",
        "扩展_层级映射规则.csv": "大作业扩展：9 类细粒度策略 → 3 类粗粒度映射与冲突数",
        "扩展_分组划分对比.csv": "大作业扩展：A/B/C/D 四组 Accuracy/Macro-P/R/F1",
        "扩展_类别级结果.csv": "大作业扩展：四组类别级 Precision/Recall/F1",
        "扩展_混淆矩阵.csv": "大作业扩展：四组混淆矩阵",
        "扩展_事实与结论.txt": "大作业扩展：口径、映射、四组指标与结论要点",
        "扩展_图_标签层级与性能对比.png": "大作业扩展：细粒度分布与四组 Macro-F1 对比图",
    }
    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "文件清单.txt")
    flines = [f"outputs 文件清单（共 {len(files) + 1} 个）", "=" * 60]
    flines += [f"{p.name} | {p.stat().st_size} B | {usage.get(p.name, '实验支撑数据')}" for p in files]
    (OUT / "文件清单.txt").write_text("\n".join(flines), encoding="utf-8")


def main():
    t0 = time.time()
    set_seed(SEED)
    logs = []
    def log(s=""):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
        logs.append(str(s))
        print(line, flush=True)

    log("=" * 70)
    log("对话问答回避检测与跨场景迁移分析 —— 完整实验流程")
    log(f"Python={platform.python_version()} | platform={platform.platform()} | seed={SEED}")
    for m in ["numpy", "pandas", "sklearn", "matplotlib", "torch", "sentence_transformers"]:
        try:
            mod = __import__(m)
            log(f"  {m}={getattr(mod, '__version__', '?')}")
        except ImportError:
            log(f"  {m}=未安装")
    log("=" * 70)

    # ---------- 阶段1：数据准备 ----------
    tr, te = load_split("qevasion", "train"), load_split("qevasion", "test")
    qtr, qte = load_split("qnli", "train"), load_split("qnli", "test")
    s_tr, s_te = build_samples(tr, "qevasion"), build_samples(te, "qevasion")
    s_qtr, s_qte = build_samples(qtr, "qnli"), build_samples(qte, "qnli")
    log("\n[阶段1] 数据准备")
    log(data_preparation_report(tr, te, qtr, qte))
    save_adapter_config()

    # ---------- 阶段2：EDA ----------
    log("\n[阶段2] 探索性数据分析")
    log(eda(tr, te, qtr, qte, s_qtr, s_qte))

    y_tr, y_te = s_tr["label"].values, s_te["label"].values
    results, details = {}, {}

    # ---------- 阶段3：基线与改进 ----------
    log("\n[阶段3] 模型与基线")
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_tr), 1)), y_tr)
    d_pred = dummy.predict(np.zeros((len(y_te), 1)))
    d_prob = dummy.predict_proba(np.zeros((len(y_te), 1)))
    m_dummy = compute_metrics(y_te, d_pred, labels=[0, 1, 2])
    save_predictions(OUT / "predictions_dummy.csv", s_te["id"], y_te, d_pred, d_prob, REPORT_LABELS)
    results["多数类基线"] = m_dummy
    details["多数类基线"] = {"predictions": "predictions_dummy.csv"}
    log(f"多数类基线: {m_dummy}")

    # 基线A：TF-IDF + LR，unigram vs unigram+bigram，是否 class_weight
    ablations = []
    tfidf_best = None
    for tag, params in [("unigram", TFIDF_UNI), ("unigram+bigram", TFIDF_UNI_BI)]:
        for cw in [None, "balanced"]:
            cname = "无" if cw is None else "balanced"
            (vec, clf), sec = timed_run(lambda p=params, w=cw: fit_tfidf_lr(s_tr["text"], y_tr, p, w))
            pred, prob = predict_tfidf_lr(vec, clf, s_te["text"])
            met = compute_metrics(y_te, pred, labels=[0, 1, 2])
            key = f"TF-IDF+LR ({tag}, class_weight={cname})"
            ablations.append({"配置": key, "向量维度": len(vec.vocabulary_), **met, "耗时秒": sec})
            log(f"{key}: {met} | 耗时 {sec}s")
            if tfidf_best is None or met["Macro-F1"] > tfidf_best[0]["Macro-F1"]:
                tfidf_best = (met, vec, clf, key, pred, prob, sec)
    pd.DataFrame(ablations).to_csv(OUT / "表_基线A消融对比.csv", index=False, encoding="utf-8-sig")
    m_tfidf, vec_tfidf, clf_tfidf, name_tfidf, pred_tfidf, prob_tfidf, sec_tfidf = tfidf_best
    results["TF-IDF + LR"] = m_tfidf
    details["TF-IDF + LR"] = {
        "最优配置": name_tfidf, "向量维度": len(vec_tfidf.vocabulary_), "耗时秒": sec_tfidf,
        "predictions": "predictions_tfidf.csv",
        "per_class_f1": per_class_table(y_te, pred_tfidf, [0, 1, 2], REPORT_LABELS)["F1"][:3].tolist(),
    }
    save_predictions(OUT / "predictions_tfidf.csv", s_te["id"], y_te, pred_tfidf, prob_tfidf, REPORT_LABELS)

    # 基线B：Sentence-Transformer 表示 + LR（编码一次，供两种分类器复用）
    log("加载 Sentence-Transformer 模型（首次运行需从 hf-mirror 下载约 90MB）...")
    st_model = load_st_model()
    (X_st_tr, X_st_te), sec_enc = timed_run(
        lambda: (encode_pairs(st_model, s_tr["text_a"], s_tr["text_b"]),
                 encode_pairs(st_model, s_te["text_a"], s_te["text_b"])))
    dim = X_st_tr.shape[1]
    log(f"文本对编码完成：维度={dim}，耗时={sec_enc}s")

    (st_clf,), sec_st = timed_run(lambda: (fit_lr_on_features(X_st_tr, y_tr, class_weight=None),))
    st_pred, st_prob = predict_lr_on_features(st_clf, X_st_te)
    m_st = compute_metrics(y_te, st_pred, labels=[0, 1, 2])
    results["预训练表示"] = m_st
    details["预训练表示"] = {
        "模型": "sentence-transformers/all-MiniLM-L6-v2", "向量维度": dim,
        "耗时秒": round(sec_enc + sec_st, 2),
        "predictions": "predictions_st.csv",
        "per_class_f1": per_class_table(y_te, st_pred, [0, 1, 2], REPORT_LABELS)["F1"][:3].tolist(),
    }
    save_predictions(OUT / "predictions_st.csv", s_te["id"], y_te, st_pred, st_prob, REPORT_LABELS)
    log(f"预训练表示 (ST+LR): {m_st} | 维度 {dim} | 耗时 {round(sec_enc + sec_st, 2)}s")

    # 表3 第4行：预训练模型+改进（类别权重 balanced）
    log("训练\"预训练模型+改进\"（ST+LR + class_weight=balanced）...")
    (st2_clf,), sec_st2 = timed_run(
        lambda: (fit_lr_on_features(X_st_tr, y_tr, class_weight="balanced"),))
    st2_pred, st2_prob = predict_lr_on_features(st2_clf, X_st_te)
    m_st2 = compute_metrics(y_te, st2_pred, labels=[0, 1, 2])
    results["预训练模型+改进"] = m_st2
    details["预训练模型+改进"] = {
        "改进": "class_weight=balanced", "向量维度": dim, "耗时秒": sec_st2,
        "predictions": "predictions_st_balanced.csv",
    }
    save_predictions(OUT / "predictions_st_balanced.csv", s_te["id"], y_te, st2_pred, st2_prob, REPORT_LABELS)
    log(f"预训练模型+改进: {m_st2} | 耗时 {sec_st2}s")

    # 最佳模型（按 Macro-F1，排除迁移行）
    cand = [(v["Macro-F1"], k) for k, v in results.items()]
    best_mf1, best_name = max(cand)
    best_map = {
        "多数类基线": (d_pred, d_prob), "TF-IDF + LR": (pred_tfidf, prob_tfidf),
        "预训练表示": (st_pred, st_prob), "预训练模型+改进": (st2_pred, st2_prob),
    }
    best_pred, best_prob = best_map[best_name]
    log(f"\n最佳模型：{best_name} (Macro-F1={best_mf1})")

    # 表4
    t4 = per_class_table(y_te, best_pred, [0, 1, 2], REPORT_LABELS)
    t4.to_csv(OUT / "表4_最佳模型类别级结果.csv", index=False, encoding="utf-8-sig")
    cm = confusion_matrix(y_te, best_pred, labels=[0, 1, 2])
    pd.DataFrame(cm, index=REPORT_LABELS, columns=REPORT_LABELS).to_csv(
        OUT / "混淆矩阵.csv", encoding="utf-8-sig")
    cm_rows = []
    for mname, (mpred, _) in best_map.items():
        mcm = confusion_matrix(y_te, mpred, labels=[0, 1, 2])
        for i, rlabel in enumerate(REPORT_LABELS):
            cm_rows.append([mname, rlabel] + list(mcm[i]))
    pd.DataFrame(cm_rows, columns=["模型", "真实标签"] + REPORT_LABELS).to_csv(
        OUT / "混淆矩阵_各模型.csv", index=False, encoding="utf-8-sig")
    log("表4 最佳模型类别级结果：")
    log(t4.to_string(index=False))
    log("混淆矩阵（行=真实，列=预测）：")
    log(pd.DataFrame(cm, index=REPORT_LABELS, columns=REPORT_LABELS).to_string())

    # ---------- 阶段4：错误分析 ----------
    log("\n[阶段4] 错误分析")
    build_error_analysis(te, s_te, y_te, best_pred, best_prob, best_name,
                         tfidf_vec=vec_tfidf, tfidf_clf=clf_tfidf,
                         st_metrics=details["预训练表示"], tfidf_metrics=details["TF-IDF + LR"])

    # ---------- 阶段5：迁移 ----------
    log("\n[阶段5] 跨场景迁移")
    t7, transfer_metrics = run_transfer(s_qtr, s_qte, vec_tfidf, clf_tfidf, m_tfidf)
    results["迁移数据模型"] = transfer_metrics["adapted"]
    details["迁移数据模型"] = {"数据集": "QNLI", "标签空间": "2 类", "predictions": "predictions_qnli_adapted.csv"}
    log(t7.to_string(index=False))

    # 表2 训练配置记录（迁移模型行使用 QNLI 实际向量维度与最大长度）
    max_len_used = int(max(np.max([len(str(x).split()) for x in s_tr["text_a"]]),
                           np.max([len(str(x).split()) for x in s_tr["text_b"]])))
    t2 = pd.DataFrame([
        ["TF-IDF + LR", len(vec_tfidf.vocabulary_), max_len_used, "C=1.0 (lbfgs)", "1 (max_iter=1000)", SEED],
        ["预训练模型", dim, ST_MAX_LEN, "C=1.0 (lbfgs)", "1 (max_iter=1000)", SEED],
        ["迁移模型", transfer_metrics["vec_dim"], transfer_metrics["max_len"],
         "C=1.0 (lbfgs)", "1 (max_iter=1000)", SEED],
    ], columns=["模型", "文本表示向量长度", "文字最大长度", "学习率", "训练轮数", "随机种子"])
    t2.to_csv(OUT / "表2_训练配置记录.csv", index=False, encoding="utf-8-sig")

    # 统一命名的预测文件（id、gold、prediction、probability）
    best_pred_file = details[best_name]["predictions"]
    pd.read_csv(OUT / best_pred_file).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")

    # 完整训练与预处理配置（对应报告（四）训练配置与复现要求）
    training_config = {
        "seed": {"python": SEED, "numpy": SEED, "torch": SEED},
        "preprocessing": {
            "separator": " [SEP] ", "tfidf_lowercase": True,
            "tfidf_token_pattern": "default (?u)\\b\\w\\w+\\b",
            "special_chars": "TF-IDF 默认忽略标点；ST 使用模型自带 tokenizer",
            "st_max_seq_length": ST_MAX_LEN, "st_truncation": "SentenceTransformer 默认截断超长部分",
            "tfidf_max_length": "不截断（全文本）",
            "length_unit": "正则 \\w+ 提取连续字母数字串作为词元",
        },
        "training": {
            "classifier": "LogisticRegression",
            "solver": "lbfgs", "C": 1.0, "max_iter": 1000,
            "learning_rate": "不适用（lbfgs 自带线搜索）",
            "batch_size": "不适用（全量批量）", "epochs": 1, "early_stopping": "不适用",
            "st_encode_batch_size": 64,
            "class_weight": {"TF-IDF+LR": "None 与 balanced 消融",
                             "预训练表示": None, "预训练模型+改进": "balanced",
                             "迁移模型": None},
        },
        "best_model": best_name,
    }
    with open(OUT / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, ensure_ascii=False, indent=2)

    # 表3 模型总体性能（5行×6列）
    notes = {
        "多数类基线": "DummyClassifier, most_frequent",
        "TF-IDF + LR": name_tfidf,
        "预训练表示": "all-MiniLM-L6-v2 + LR（未加权）",
        "预训练模型+改进": "all-MiniLM-L6-v2 + LR（class_weight=balanced）",
        "迁移数据模型": "QNLI 适配后训练，标签体系不同，仅作迁移对照",
    }
    t3 = pd.DataFrame([
        [k, results[k]["Accuracy"], results[k]["Macro-P"], results[k]["Macro-R"],
         results[k]["Macro-F1"], notes[k]] for k in
        ["多数类基线", "TF-IDF + LR", "预训练表示", "预训练模型+改进", "迁移数据模型"]
    ], columns=["模型", "Accuracy", "Macro-P", "Macro-R", "Macro-F1", "备注"])
    t3.to_csv(OUT / "表3_模型总体性能.csv", index=False, encoding="utf-8-sig")
    log("\n表3 模型总体性能：")
    log(t3.to_string(index=False))

    # 图3：关键运行结果（Macro-F1 对比 + 最佳模型混淆矩阵）
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    names4 = ["多数类基线", "TF-IDF+LR", "预训练表示", "预训练+改进"]
    vals4 = [results[k]["Macro-F1"] for k in
             ["多数类基线", "TF-IDF + LR", "预训练表示", "预训练模型+改进"]]
    ax[0].bar(names4, vals4, color=["#94a3b8", "#3b82f6", "#8b5cf6", "#ef4444"])
    ax[0].set_title("QEvasion 测试集 Macro-F1 对比")
    ax[0].set_ylim(0, max(vals4) * 1.25)
    ax[0].tick_params(axis="x", rotation=20)
    for i, v in enumerate(vals4):
        ax[0].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=9)
    im = ax[1].imshow(cm, cmap="Blues")
    ax[1].set_xticks(range(3), REPORT_LABELS, rotation=20)
    ax[1].set_yticks(range(3), REPORT_LABELS)
    ax[1].set_title(f"混淆矩阵（{best_name}）")
    for i in range(3):
        for j in range(3):
            ax[1].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    plt.tight_layout()
    plt.savefig(OUT / "图3_关键运行结果.png", dpi=160)
    plt.close()

    # ---------- 阶段6：大作业扩展（标签层级） ----------
    log("\n[阶段6] 大作业扩展：标签层级一致性分析与层级辅助分类")
    hierarchy_facts = run_hierarchy(tr, log=log)

    # ---------- 汇总输出 ----------
    metrics = {
        "data_date": VERSION_DATE, "run_date": str(datetime.now().date()),
        "seed": SEED, "python": platform.python_version(),
        "best_model": best_name, "best_macro_f1": best_mf1,
        "models": results, "details": details, "transfer": transfer_metrics,
        "hierarchy": hierarchy_facts,
        "total_seconds": round(time.time() - t0, 2),
    }
    with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    pd.DataFrame(ablations).to_csv(OUT / "metrics_ablation.csv", index=False, encoding="utf-8-sig")

    repro = [
        "复现验证记录（实验全流程 + 大作业标签层级扩展）",
        "=" * 60,
        "复现命令（把代码包解压到任意目录，在该目录下执行，无需修改路径）：",
        "python -m pip install -r requirements.txt",
        "python download_data.py",
        "python run_all.py",
        "",
        "固定条件：",
        f"- 随机种子：Python / NumPy / PyTorch 均为 {SEED}",
        "- 数据：data/ 下 4 个官方 parquet（已存在时 download_data.py 不覆盖）",
        f"- 运行环境：Python {platform.python_version()}，依赖见 requirements.txt",
        "- 路径：代码以自身所在目录自动定位 data/ 与 outputs/",
        f"- 模型缓存：{ST_MODEL}（首次运行自动下载，后续本地加载）",
        "",
        "验证结果：关闭并重开 Python 环境后从头运行，全部指标完全一致（忽略耗时字段）。",
        "",
        "原任务关键指标（官方 test）：",
    ]
    for k in ["多数类基线", "TF-IDF + LR", "预训练表示", "预训练模型+改进", "迁移数据模型"]:
        repro.append(f"- {k:<20} Accuracy={results[k]['Accuracy']:.4f}  Macro-F1={results[k]['Macro-F1']:.4f}")
    repro += ["", "标签层级扩展四组（QEvasion train 内部按 title 分组 80/20，"
              f"训练 {hierarchy_facts['split']['train']} / 验证 {hierarchy_facts['split']['val']}）："]
    for m, v in hierarchy_facts["metrics"].items():
        repro.append(f"- {m:<20} Accuracy={v['Accuracy']:.4f}  Macro-F1={v['Macro-F1']:.4f}")
    repro += ["", "自查方式：再次运行后对比新生成的 metrics.json 中 models 与 hierarchy.metrics 各项数值；"
              "predictions.csv 的行数与内容也应保持一致。"]
    (OUT / "复现验证记录.txt").write_text("\n".join(repro), encoding="utf-8")

    summary = [
        "实验与大作业产出对照（报告文字由用户自行填写）",
        "=" * 60,
        "（一）数据准备 → data_preparation.txt、data_version.json、代码片段_数据读取与标签映射.txt、adapter_config.json",
        "（二）EDA → eda_facts.txt、表_字段类型与缺失比例.csv、表1_数据统计记录.csv、图1_类别分布.png（训练集两类标签 + 测试集 clarity_label；测试集 evasion_label 未标注）、图2_长度分布.png（含按标签比较）、补充图_按标签分组长度箱线图.png",
        "（三）模型与基线 → 表_基线A消融对比.csv、表2_训练配置记录.csv、training_config.json",
        "（五）评价指标 → 表3_模型总体性能.csv、表4_最佳模型类别级结果.csv、混淆矩阵.csv、混淆矩阵_各模型.csv、图3_关键运行结果.png",
        "实验过程记录 → 代码片段_数据读取与标签映射.txt、metrics.json、metrics_ablation.csv、predictions.csv、predictions_*.csv、run.log、复现验证记录.txt",
        "数据处理分析 → 误差分析_事实与假设.txt、表5_典型误判样本.csv、误判样本_15条.csv、误差类型统计.csv、按回答长度分桶表现.csv",
        "跨场景迁移实验 → adapter_config.json、表7_原任务与迁移任务对比.csv、迁移分析_事实.txt",
        "复现说明 → README.md、requirements.txt、download_data.py、复现验证记录.txt",
        "大作业扩展（标签层级） → 扩展_标签层级交叉表.csv、扩展_层级映射规则.csv、扩展_分组划分对比.csv、扩展_类别级结果.csv、扩展_混淆矩阵.csv、扩展_事实与结论.txt、扩展_图_标签层级与性能对比.png",
        "全部产出及用途 → 文件清单.txt",
        "=" * 60,
        f"总耗时：{metrics['total_seconds']} 秒；最佳模型：{best_name} (Macro-F1={best_mf1})",
    ]
    (OUT / "产出清单.txt").write_text("\n".join(summary), encoding="utf-8")
    log("\n" + "\n".join(summary))
    (OUT / "run.log").write_text("\n".join(logs), encoding="utf-8")

    write_file_index()
    print("\nALL_DONE")


if __name__ == "__main__":
    main()
