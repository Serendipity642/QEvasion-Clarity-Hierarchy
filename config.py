"""实验统一配置：路径、随机种子、字段适配器、标签映射与训练参数。"""
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 42
VERSION_DATE = "2026-12-22"

# 数据版本（HF 仓库 revision 与最后修改时间，对应报告（一）"保存数据版本与日期"）
DATA_VERSIONS = {
    "ailsntua/QEvasion": {
        "revision": "3afc18f0b582b3cfdb927822cff57ddc6e871f9c",
        "last_modified": "2025-10-01T10:13:06.000Z",
        "download_date": VERSION_DATE,
        "source": "hf-mirror.com",
    },
    "nyu-mll/glue": {
        "revision": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
        "last_modified": "2024-01-30T07:41:18.000Z",
        "download_date": VERSION_DATE,
        "source": "hf-mirror.com",
    },
}

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# 长度口径：正则提取连续字母数字串作为词元（标点单独计词）
import re
def nwords(s):
    return len(re.findall(r"\w+", "" if s is None or (isinstance(s, float) and str(s) == "nan") else str(s)))

# 字段适配器（统一 text_a / text_b / label / group 字段）
ADAPTERS = {
    "qevasion": {
        "dataset_name": "ailsntua/QEvasion",
        "text_a_column": "question",
        "text_b_column": "interview_answer",
        "label_column": "clarity_label",
        "label_mapping": {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2},
        "group_column": "title",
        "id_column": "index",
        "train_file": "qevasion_train.parquet",
        "test_file": "qevasion_test.parquet",
    },
    "qnli": {
        "dataset_name": "nyu-mll/glue (qnli)",
        "text_a_column": "question",
        "text_b_column": "sentence",
        "label_column": "label",
        "label_mapping": {"entailment": 0, "not_entailment": 1},
        "group_column": None,
        "id_column": None,
        "train_file": "qnli_train.parquet",
        "test_file": "qnli_test.parquet",
        "sample_train": 3000,
        "sample_test": 500,
    },
}

# QEvasion 高层标签名 -> 报告中高层名称
REPORT_LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]

# 模型参数
TFIDF_UNI = dict(ngram_range=(1, 1), min_df=2, max_features=20000, sublinear_tf=True)
TFIDF_UNI_BI = dict(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
LR_PARAMS = dict(max_iter=1000, random_state=SEED)
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ST_MAX_LEN = 512
ST_BATCH = 64

# 直接迁移时的标签桥接：不同标签空间必须显式映射
# QEvasion Clear Reply(0) -> QNLI entailment(0, 包含答案)；其余 -> not_entailment(1)
DIRECT_TRANSFER_MAP = {0: 0, 1: 1, 2: 1}
