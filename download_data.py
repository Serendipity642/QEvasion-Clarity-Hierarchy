"""用 load_dataset 下载官方数据并记录数据版本（对应报告（一）数据准备）。

默认仅当 data/ 缺少 parquet 时下载；加 --force 才会重新下载并覆盖。
"""
import json
import sys
import urllib.request
from datetime import date

from config import DATA, DATA_VERSIONS, OUT

FILES = {
    "qevasion_train.parquet": ("ailsntua/QEvasion", "train"),
    "qevasion_test.parquet": ("ailsntua/QEvasion", "test"),
    "qnli_train.parquet": ("nyu-mll/glue", "train"),
    "qnli_test.parquet": ("nyu-mll/glue", "validation"),
}


def refresh_version():
    try:
        for ds in DATA_VERSIONS:
            url = f"https://hf-mirror.com/api/datasets/{ds}"
            with urllib.request.urlopen(url, timeout=15) as r:
                meta = json.load(r)
            DATA_VERSIONS[ds]["revision"] = meta["sha"]
            DATA_VERSIONS[ds]["last_modified"] = meta["lastModified"]
            DATA_VERSIONS[ds]["version_checked_date"] = str(date.today())
    except Exception as e:
        print(f"[提示] 在线版本查询失败，沿用 config.DATA_VERSIONS：{e}")
    with open(OUT / "data_version.json", "w", encoding="utf-8") as f:
        json.dump(DATA_VERSIONS, f, ensure_ascii=False, indent=2)
    print("已保存数据版本：outputs/data_version.json")


def main():
    force = "--force" in sys.argv
    missing = [fn for fn in FILES if not (DATA / fn).exists()]
    if not missing and not force:
        print("data/ 下 4 个 parquet 均已存在，未覆盖。需要重新下载请加 --force。")
        refresh_version()
        return

    from datasets import load_dataset
    qe = load_dataset("ailsntua/QEvasion")
    qn = load_dataset("nyu-mll/glue", "qnli")
    datasets = {("ailsntua/QEvasion", "train"): qe["train"],
                ("ailsntua/QEvasion", "test"): qe["test"],
                ("nyu-mll/glue", "train"): qn["train"],
                ("nyu-mll/glue", "validation"): qn["validation"]}
    for fn, key in FILES.items():
        datasets[key].to_parquet(DATA / fn)
        print(f"已保存 {fn}: {len(datasets[key])} 行")
    refresh_version()


if __name__ == "__main__":
    main()
