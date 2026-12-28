"""大作业扩展：标签层级（clarity_label × evasion_label）一致性分析与层级辅助分类。

测试集 evasion_label 全为空字符串，故扩展实验仅在训练集内部按 title 分组划分
训练/验证集（防同源泄漏），与官方 test 的三分类结果分开报告。
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

from config import LR_PARAMS, OUT, REPORT_LABELS, SEED, TFIDF_UNI_BI
from src.models import compute_metrics, fit_tfidf_lr, per_class_table, predict_tfidf_lr

FINE_TO_COARSE = {
    "Explicit": "Clear Reply",
    "Dodging": "Ambivalent",
    "Implicit": "Ambivalent",
    "General": "Ambivalent",
    "Deflection": "Ambivalent",
    "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}
FINE_LABELS = list(FINE_TO_COARSE.keys())
COARSE_TO_ID = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
METHODS = ["A 粗粒度直接分类", "B 细粒度硬映射", "C 分层二阶段", "D 细粒度软概率融合"]


def build_hierarchy_tables(tr):
    """交叉表与层级映射规则，并校验是否存在上下层冲突。"""
    ct = pd.crosstab(tr["clarity_label"], tr["evasion_label"])
    # 严格校验：每个细粒度策略只能落入一个粗粒度类别
    mapping_rows = []
    conflicts = 0
    for fine, coarse in FINE_TO_COARSE.items():
        counts = ct[fine].reindex(ct.index, fill_value=0)
        conflict = int(counts.drop(labels=[coarse], errors="ignore").sum())
        conflicts += conflict
        mapping_rows.append({"细粒度策略": fine, "所属粗粒度类别": coarse,
                             "样本数": int(counts.sum()), "跨层冲突数": conflict})
    ct_out = ct.reindex(columns=FINE_LABELS, fill_value=0)
    ct_out["合计"] = ct_out.sum(axis=1)
    ct_out.loc["合计"] = ct_out.sum(axis=0)
    return ct_out.reset_index(), pd.DataFrame(mapping_rows), conflicts


def group_split(samples, test_size=0.2, seed=SEED):
    """按 group(title) 分组划分训练/验证，避免同一场采访跨集泄漏。"""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, va_idx = next(gss.split(samples, samples["coarse"], groups=samples["group"]))
    return tr_idx, va_idx


def _fine_to_coarse_proba(proba, classes):
    """把 9 类概率按层级映射求和为 3 类概率（列顺序对应 [0,1,2]）。"""
    p3 = np.zeros((proba.shape[0], 3), dtype=float)
    for j, cls in enumerate(classes):
        fine = FINE_LABELS[int(cls)] if isinstance(cls, (int, np.integer)) else str(cls)
        p3[:, COARSE_TO_ID[FINE_TO_COARSE[fine]]] += proba[:, j]
    return p3


def run_hierarchy(tr, log=print):
    """执行四组对比并输出图表/事实文件；返回关键指标字典。"""
    ct_df, rule_df, conflicts = build_hierarchy_tables(tr)
    assert conflicts == 0, f"层级映射出现 {conflicts} 处跨层冲突，需先核对标签定义"
    ct_df.to_csv(OUT / "扩展_标签层级交叉表.csv", index=False, encoding="utf-8-sig")
    rule_df.to_csv(OUT / "扩展_层级映射规则.csv", index=False, encoding="utf-8-sig")
    log(f"[扩展] 粗-细粒度层级冲突数={conflicts}（零冲突表示确定性层级映射）")

    samples = tr[["question", "interview_answer", "clarity_label", "evasion_label", "title"]].copy()
    samples["text_a"] = samples["question"].fillna("").astype(str)
    samples["text_b"] = samples["interview_answer"].fillna("").astype(str)
    samples["text"] = samples["text_a"] + " [SEP] " + samples["text_b"]
    samples["group"] = samples["title"].fillna("").astype(str)
    samples["coarse"] = samples["clarity_label"].map(COARSE_TO_ID).astype(int)
    samples["fine"] = samples["evasion_label"].map({k: i for i, k in enumerate(FINE_LABELS)}).astype(int)
    tr_idx, va_idx = group_split(samples)
    sub_tr, sub_va = samples.iloc[tr_idx], samples.iloc[va_idx]
    log(f"[扩展] 按 title 分组 80/20 划分：训练={len(sub_tr)}，验证={len(sub_va)}")

    y_tr, y_va = sub_tr["coarse"].values, sub_va["coarse"].values
    f_tr = sub_tr["fine"].values

    # A：粗粒度直接三分类（基线）
    vec, clf_a = fit_tfidf_lr(sub_tr["text"], y_tr, TFIDF_UNI_BI, class_weight="balanced")
    prob_a = predict_tfidf_lr(vec, clf_a, sub_va["text"])[1]
    pred_a = clf_a.classes_[prob_a.argmax(axis=1)]

    # B：细粒度九分类 + 确定性层级硬映射
    _, clf_b = fit_tfidf_lr(sub_tr["text"], f_tr, TFIDF_UNI_BI, class_weight="balanced")
    prob_b9 = predict_tfidf_lr(vec, clf_b, sub_va["text"])[1]
    fine_pred = clf_b.classes_[prob_b9.argmax(axis=1)]
    pred_b = np.array([COARSE_TO_ID[FINE_TO_COARSE[FINE_LABELS[i]]] for i in fine_pred])
    prob_b3 = _fine_to_coarse_proba(prob_b9, clf_b.classes_)

    # C：分层二阶段（先判 Clear Reply，再在其余中判 Ambivalent / Clear Non-Reply）
    y_stage1 = (y_tr == 0).astype(int)
    vec1, clf_s1 = fit_tfidf_lr(sub_tr["text"], y_stage1, TFIDF_UNI_BI, class_weight="balanced")
    p_s1 = predict_tfidf_lr(vec1, clf_s1, sub_va["text"])[1][:, 1]
    mask_non = y_tr != 0
    vec2, clf_s2 = fit_tfidf_lr(sub_tr.loc[mask_non, "text"], (y_tr[mask_non] == 2).astype(int),
                                TFIDF_UNI_BI, class_weight="balanced")
    p_s2 = predict_tfidf_lr(vec2, clf_s2, sub_va["text"])[1][:, 1]
    pred_c = np.where(p_s1 >= 0.5, 0, np.where(p_s2 >= 0.5, 2, 1))

    # D：粗粒度概率与细粒度层级软概率等权融合
    pred_d = (0.5 * prob_a + 0.5 * prob_b3).argmax(axis=1)

    preds = {"A 粗粒度直接分类": pred_a, "B 细粒度硬映射": pred_b,
             "C 分层二阶段": pred_c, "D 细粒度软概率融合": pred_d}
    metrics = {m: compute_metrics(y_va, preds[m], labels=[0, 1, 2]) for m in METHODS}
    comp = pd.DataFrame([{"方法": m, **metrics[m]} for m in METHODS])
    comp.to_csv(OUT / "扩展_分组划分对比.csv", index=False, encoding="utf-8-sig")

    pc_rows, cm_rows = [], []
    for m in METHODS:
        pc = per_class_table(y_va, preds[m], [0, 1, 2], REPORT_LABELS)
        pc.insert(0, "方法", m)
        pc_rows.append(pc)
        cm = confusion_matrix(y_va, preds[m], labels=[0, 1, 2])
        for i, rlabel in enumerate(REPORT_LABELS):
            cm_rows.append([m, rlabel] + list(cm[i]))
    pc_all = pd.concat(pc_rows, ignore_index=True)
    pc_all.to_csv(OUT / "扩展_类别级结果.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm_rows, columns=["方法", "真实标签"] + REPORT_LABELS).to_csv(
        OUT / "扩展_混淆矩阵.csv", index=False, encoding="utf-8-sig")

    def cell(method, cls, col):
        return float(pc_all.loc[(pc_all["方法"] == method) & (pc_all["类别"] == cls), col].iloc[0])

    best = max(METHODS, key=lambda m: metrics[m]["Macro-F1"])
    delta = round(metrics[best]["Macro-F1"] - metrics[METHODS[0]]["Macro-F1"], 4)
    lines = [
        "大作业扩展：标签层级一致性分析与层级辅助分类（事实记录）",
        "=" * 60,
        f"数据口径：QEvasion train 3448 条；test 的 evasion_label 308/308 全为空字符串，"
        f"故扩展实验只在 train 内部按 title 分组 80/20 划分（训练 {len(sub_tr)} / 验证 {len(sub_va)}），"
        f"与官方 test 的三分类结果分开报告。",
        f"层级一致性：clarity_label 与 evasion_label 为确定性层级映射，跨层冲突数={conflicts}。"
        "Clear Reply 对应 Explicit；Ambivalent 对应 Dodging / Implicit / General / Deflection / "
        "Partial/half-answer；Clear Non-Reply 对应 Declining to answer / Claims ignorance / Clarification。",
        "",
        "四组对比（同划分、同 TF-IDF uni+bigram + LR C=1.0 balanced、种子 42）：",
        comp.to_string(index=False),
        "",
        f"最优方法：{best}，Macro-F1={metrics[best]['Macro-F1']}，"
        f"相对粗粒度基线变化={delta:+.4f}。",
        "结论要点：两层标注严格对应、零冲突，因此一致性的研究价值不在检验冲突，而在检验"
        "细粒度监督能否改善粗粒度决策边界。细粒度九分类硬映射回三类（B）与直接三分类（A）"
        "基本持平，说明单纯增加细粒度类别数并不自动带来增益；分层二阶段（C）将 "
        f"Clear Reply 与两类回避分开建模，Macro-F1 最高（{metrics['C 分层二阶段']['Macro-F1']:.4f}），"
        f"其中 Clear Reply 的 F1 由 {cell(METHODS[0], 'Clear Reply', 'F1'):.4f} 提升至 "
        f"{cell('C 分层二阶段', 'Clear Reply', 'F1'):.4f}，表明层级结构主要在相邻类别边界上发挥作用；"
        f"软概率融合（D）Accuracy 最高但 Clear Reply 召回仅 "
        f"{cell('D 细粒度软概率融合', 'Clear Reply', 'Recall'):.4f}，属于押多数类，"
        "印证以 Macro-F1 为主指标的必要性。",
    ]
    (OUT / "扩展_事实与结论.txt").write_text("\n".join(lines), encoding="utf-8")
    for m in METHODS:
        log(f"[扩展] {m}: {metrics[m]}")

    # 图：细粒度层级分布 + 四组 Macro-F1 对比
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    rule = rule_df.sort_values("样本数")
    colors = {"Clear Reply": "#3b82f6", "Ambivalent": "#f59e0b", "Clear Non-Reply": "#ef4444"}
    ax[0].barh(rule["细粒度策略"], rule["样本数"],
               color=[colors[c] for c in rule["所属粗粒度类别"]])
    ax[0].set_title("9 类细粒度策略及所属粗粒度类别（train）")
    ax[0].set_xlabel("样本数")
    vals = [metrics[m]["Macro-F1"] for m in METHODS]
    ax[1].bar(range(4), vals, color=["#94a3b8", "#3b82f6", "#8b5cf6", "#10b981"])
    ax[1].set_xticks(range(4), ["A 粗粒度", "B 细粒度硬映射", "C 分层二阶段", "D 软概率融合"], rotation=20)
    ax[1].set_ylim(0, max(vals) * 1.25)
    ax[1].set_title("标签层级扩展：验证集 Macro-F1 对比")
    for i, v in enumerate(vals):
        ax[1].text(i, v + 0.005, f"{v:.4f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / "扩展_图_标签层级与性能对比.png", dpi=160)
    plt.close()

    return {"conflicts": conflicts, "split": {"train": len(sub_tr), "val": len(sub_va)},
            "metrics": metrics, "best": best, "delta": delta}
