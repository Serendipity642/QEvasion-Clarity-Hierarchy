"""跨场景迁移：字段适配器配置、直接迁移、适配后训练、表7 与迁移分析素材。"""
import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from config import ADAPTERS, DIRECT_TRANSFER_MAP, OUT, TFIDF_UNI_BI
from src.models import compute_metrics, fit_tfidf_lr, predict_tfidf_lr, save_predictions


def save_adapter_config():
    with open(OUT / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(ADAPTERS, f, ensure_ascii=False, indent=2)


def run_transfer(s_qtr, s_qte, qe_vec, qe_clf, qe_tfidf_metrics):
    """表7 四行：原方法基线 / 迁移数据基线 / 直接迁移 / 适配后训练。"""
    y_qtr = s_qtr["label"].values
    y_qte = s_qte["label"].values
    qn_names = ["entailment", "not_entailment"]

    # 行2：迁移数据基线（多数类）
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_qtr), 1)), y_qtr)
    d_pred = dummy.predict(np.zeros((len(y_qte), 1)))
    d_prob = dummy.predict_proba(np.zeros((len(y_qte), 1)))
    m_dummy = compute_metrics(y_qte, d_pred, labels=[0, 1])
    save_predictions(OUT / "predictions_qnli_dummy.csv", s_qte["id"], y_qte, d_pred, d_prob, qn_names)

    # 行3：直接迁移（原任务模型不重训，标签空间显式桥接）
    raw_pred, raw_prob = predict_tfidf_lr(qe_vec, qe_clf, s_qte["text"])
    mapped = np.array([DIRECT_TRANSFER_MAP[int(p)] for p in raw_pred])
    m_direct = compute_metrics(y_qte, mapped, labels=[0, 1])
    # 概率按原类别分组求和，构成迁移二分类概率
    prob2 = np.column_stack([raw_prob[:, 0], raw_prob[:, 1] + raw_prob[:, 2]])
    save_predictions(OUT / "predictions_qnli_direct.csv", s_qte["id"], y_qte, mapped, prob2, qn_names)

    # 行4：适配后训练（同一套代码，仅换字段适配器配置）
    a_vec, a_clf = fit_tfidf_lr(s_qtr["text"], y_qtr, params=TFIDF_UNI_BI)
    a_pred, a_prob = predict_tfidf_lr(a_vec, a_clf, s_qte["text"])
    m_adapt = compute_metrics(y_qte, a_pred, labels=[0, 1])
    save_predictions(OUT / "predictions_qnli_adapted.csv", s_qte["id"], y_qte, a_pred, a_prob, qn_names)

    t7 = pd.DataFrame([
        ["原方法基线", qe_tfidf_metrics["Accuracy"], qe_tfidf_metrics["Macro-F1"],
         "QEvasion 三分类 TF-IDF+LR 在源测试集上的结果"],
        ["迁移数据基线", m_dummy["Accuracy"], m_dummy["Macro-F1"],
         "QNLI 二分类多数类基线，检验类别不均衡影响"],
        ["直接迁移", m_direct["Accuracy"], m_direct["Macro-F1"],
         "源模型不重训，按 Clear Reply→entailment、其余→not_entailment 桥接；标签语义不同，假设部分失效"],
        ["适配后训练", m_adapt["Accuracy"], m_adapt["Macro-F1"],
         "仅替换字段适配器，在同一代码上用 QNLI 训练数据重训，流程可复用"],
    ], columns=["实验设置", "Accuracy", "Macro-F1", "主要结论"])
    t7.to_csv(OUT / "表7_原任务与迁移任务对比.csv", index=False, encoding="utf-8-sig")

    lines = [
        "【迁移分析素材】",
        f"1. 共同点：两者均为 text_a + text_b 的文本对关系判断，例如 QEvasion 比较问题信息需求与回答供给，"
        f"QNLI 比较 question 与 sentence 是否包含答案；均存在类别不均衡与来源相似性问题。",
        f"2. 区别：QEvasion 的标签是\"回答清晰度/回避策略\"（3 类，语用层面），QNLI 的标签是\"文本蕴含/是否包含答案\""
        f"（2 类，语义层面）。因此\"把回答判为回避\"的假设在 QNLI 中不成立，直接迁移必须显式桥接标签空间。",
        f"3. 直接迁移 Accuracy={m_direct['Accuracy']}, Macro-F1={m_direct['Macro-F1']}；"
        f"适配后训练 Accuracy={m_adapt['Accuracy']}, Macro-F1={m_adapt['Macro-F1']}。"
        f"差异说明：文本对输入接口、向量化、分类器与评估代码均可复用，但标签定义与词表分布需随场景重新适配。",
        f"4. 可复用设计：字段适配器（dataset_name/text_a_column/text_b_column/label_column/label_mapping/group_column）、"
        f"统一 text_a [SEP] text_b 拼接、统一指标与预测文件格式。",
        f"5. 不再成立的假设：源任务依赖表态词与回答长度的表面线索（如明确不回答类回答更短）、三类标签语义、"
        f"以及按 president/title 分组的泄漏检查方式（QNLI 无该字段）。",
    ]
    (OUT / "迁移分析_事实.txt").write_text("\n".join(lines), encoding="utf-8")
    qn_max_len = int(max(np.max([len(str(x).split()) for x in s_qtr["text_a"]]),
                         np.max([len(str(x).split()) for x in s_qtr["text_b"]])))
    return t7, {"dummy": m_dummy, "direct": m_direct, "adapted": m_adapt,
                "vec_dim": len(a_vec.vocabulary_), "max_len": qn_max_len}
