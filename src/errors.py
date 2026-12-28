"""错误分析：表5、≥10 个误判样本、7 类归因、2 条改进假设与总体结果分析素材。"""
import re

import numpy as np
import pandas as pd

from config import OUT, REPORT_LABELS, nwords
from src.models import compute_metrics, per_class_table


def _overlap(a, b):
    sa = set(re.findall(r"[a-z]{3,}", a.lower()))
    sb = set(re.findall(r"[a-z]{3,}", b.lower()))
    return len(sa & sb) / max(len(sa), 1)


def classify_error(q, a, gold_name, pred_name):
    """按规则自动初筛误差类型（需人工核对），覆盖模板建议的 7 类。"""
    alen = nwords(a)
    ov = _overlap(q, a)
    qmarks = str(q).count("?") + str(q).count("；") + len(re.findall(r"\band\b", str(q).lower()))
    if alen < 8:
        return "数据噪声", "回答极短或疑似无有效文本，标注与文本可能不一致"
    if gold_name == "Clear Non-Reply" and pred_name != "Clear Non-Reply":
        return "明确拒答", "真实为明确拒答/声称无知/澄清，模型未识别拒绝信号"
    if gold_name == "Clear Reply" and pred_name == "Clear Non-Reply":
        return "标签边界模糊", "明确回答被判为明确不回答，两类边界存在歧义"
    if alen > 300 and gold_name in ("Ambivalent Reply", "Clear Non-Reply"):
        return "长而空泛", f"回答长（{alen} 词）但缺少问题要求的具体信息，模型受长度误导"
    if qmarks >= 2 and gold_name == "Ambivalent Reply":
        return "部分回答", "多问句或复合问题只回应其中一部分，模型按整体语义判为明确回答"
    if ov < 0.12 and alen > 60:
        return "主题转移", f"问答词项重叠低（{ov:.2f}），复述背景或引入新议题"
    if gold_name == "Clear Reply" and pred_name == "Ambivalent Reply":
        return "隐式回答", "未直接表态但可从语义推出答案，模型倾向保守判为模糊"
    return "标签边界模糊", f"真实 {gold_name} 与预测 {pred_name} 处于相邻类别，判别边界模糊"


def build_error_analysis(df_te, s_te, y_true, y_pred, proba, best_name,
                         tfidf_vec=None, tfidf_clf=None, st_metrics=None, tfidf_metrics=None):
    """输出表5、≥10 个误判样本、2 条改进假设与分析事实。"""
    ids = np.arange(len(y_true))
    wrong = ids[y_true != y_pred]
    rows = []
    for i in wrong:
        true_n = REPORT_LABELS[int(y_true[i])]
        pred_n = REPORT_LABELS[int(y_pred[i])]
        etype, reason = classify_error(s_te.iloc[i]["text_a"], s_te.iloc[i]["text_b"], true_n, pred_n)
        rows.append({
            "序号": int(i),
            "问题摘要": str(s_te.iloc[i]["text_a"])[:120],
            "回答摘要": str(s_te.iloc[i]["text_b"])[:180],
            "真实标签": true_n,
            "预测标签": pred_n,
            "误差类型/原因": f"{etype}：{reason}",
            "回答词数": nwords(s_te.iloc[i]["text_b"]),
            "置信度": round(float(proba[i].max()), 4),
        })
    err = pd.DataFrame(rows)
    err["序号"] = range(1, len(err) + 1)
    cols5 = ["序号", "问题摘要", "回答摘要", "真实标签", "预测标签", "误差类型/原因"]
    err[cols5].head(5).to_csv(OUT / "表5_典型误判样本.csv", index=False, encoding="utf-8-sig")
    err[cols5].head(15).to_csv(OUT / "误判样本_15条.csv", index=False, encoding="utf-8-sig")
    (OUT / "误差类型统计.csv").write_text(
        err["误差类型/原因"].str.split("：").str[0].value_counts().to_string(), encoding="utf-8-sig")

    # 按回答长度分桶的表现（对应总体结果分析第4问）
    alens = s_te["text_b"].map(nwords).values
    bins = [("<200 词", alens < 200), ("200-500 词", (alens >= 200) & (alens <= 500)),
            (">500 词", alens > 500)]
    bucket_rows = []
    for bname, mask in bins:
        if mask.sum() == 0:
            continue
        bm = compute_metrics(y_true[mask], y_pred[mask], labels=[0, 1, 2])
        bucket_rows.append({"回答长度分桶": bname, "样本数": int(mask.sum()),
                            "Accuracy": bm["Accuracy"], "Macro-F1": bm["Macro-F1"],
                            "误判率": round(float((y_true[mask] != y_pred[mask]).mean()), 4)})
    bucket_df = pd.DataFrame(bucket_rows)
    bucket_df.to_csv(OUT / "按回答长度分桶表现.csv", index=False, encoding="utf-8-sig")

    # 总体结果分析素材
    lines = [f"最佳模型：{best_name}", f"误判总数：{len(wrong)}/{len(y_true)}",
             "说明：表5 与 15 条误判的误差类型/原因由规则自动初筛，写入报告前请人工核对文本。", ""]
    lines.append("【各类别 F1 与混淆矩阵】")
    lines.append(per_class_table(y_true, y_pred, [0, 1, 2], REPORT_LABELS).to_string(index=False))
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    lines.append(pd.DataFrame(cm, index=REPORT_LABELS, columns=REPORT_LABELS).to_string())
    lines.append("")
    lines.append("【误判与回答长度的关系】")
    if len(err):
        lines.append(f"误判样本平均回答长度={err['回答词数'].mean():.1f} 词；"
                     f"全部样本平均回答长度={s_te['text_b'].map(nwords).mean():.1f} 词")
        lines.append(f"按误差类型：\n{err['误差类型/原因'].str.split('：').str[0].value_counts().to_string()}")
    lines.append("")
    lines.append("【按回答长度分桶的表现】")
    lines.append(bucket_df.to_string(index=False))
    lines.append("")
    lines.append("【按 president 分组的表现（QEvasion test 的 president 字段为空，故用 url 分组示例）】")
    grp = df_te.assign(correct=(y_true == y_pred)).groupby("url")["correct"].agg(["count", "mean"])
    lines.append(grp.sort_values("count", ascending=False).head(10).round(3).to_string())
    lines.append("")
    if tfidf_vec is not None and tfidf_clf is not None:
        lines.append("【TF-IDF+LR 各类别最高权重词（表面特征线索）】")
        feat = np.array(tfidf_vec.get_feature_names_out())
        for j, name in enumerate(REPORT_LABELS):
            top = feat[np.argsort(tfidf_clf.coef_[j])[-12:][::-1]]
            lines.append(f"  {name}: {', '.join(top)}")
        lines.append("")
    if st_metrics and tfidf_metrics:
        lines.append("【TF-IDF vs 预训练表示 各类别 F1 对比】")
        lines.append(pd.DataFrame({
            "TF-IDF+LR": tfidf_metrics["per_class_f1"],
            "预训练表示": st_metrics["per_class_f1"],
        }, index=REPORT_LABELS).round(4).to_string())
    lines.append("")
    lines.append("【2 条可验证的改进假设】")
    lines.append("1. 引入问题-回答交互特征（如 TF-IDF 余弦相似度、疑问词与答案中是否出现对应实体）"
                 "并同时使用 class_weight='balanced'，预期可提升样本数最少的 Clear Non-Reply 类 Recall；"
                 "验证方式：在同一测试集上比较 Macro-F1 与该类 Recall 的变化。")
    lines.append("2. 对超过模型最大长度的回答采用\"首尾拼接 + 关键句抽取\"而非直接截断，"
                 "预期可减少长而空泛类误判；验证方式：按回答长度分桶（<200 / 200-500 / >500 词）"
                 "比较改进前后的 F1 与长回答子集误判率。")
    (OUT / "误差分析_事实与假设.txt").write_text("\n".join(lines), encoding="utf-8")
    return err
