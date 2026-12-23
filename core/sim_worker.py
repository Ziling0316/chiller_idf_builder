"""
在「獨立的 Python process」裡跑一次 EnergyPlus（用 EnergyPlus 的 Python API：pyenergyplus），
每個系統時間步把冰機、泵浦、冷卻水塔的輸出變數記下來，存成 CSV 給主程式分析。

為什麼要獨立 process：EnergyPlus 跑起來會占用很多記憶體、出錯時可能整個程式當掉，
獨立出來跑，圖形介面（Streamlit）不會受影響。做法跟 run_episode.py 一樣（每次模擬一個 process）。

用法：python sim_worker.py job.json
job.json 由 sim_runner.py 產生。
"""
import csv
import json
import sys
import time
from pathlib import Path


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    eplus_dir = job["eplus_dir"]
    if eplus_dir not in sys.path:
        sys.path.insert(0, eplus_dir)
    from pyenergyplus.api import EnergyPlusAPI  # noqa: E402  （EnergyPlus 安裝目錄裡的模組）

    api = EnergyPlusAPI()
    state = api.state_manager.new_state()
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = Path(job["progress_path"])

    # (輸出變數名稱, key, 欄位名稱)
    variables = [tuple(v) for v in job["variables"]]
    for var, key, _ in variables:
        api.exchange.request_variable(state, var, key)

    handles = {}
    missing = set()
    rows = []
    has_kind = hasattr(api.exchange, "kind_of_sim")
    log_kinds = set(job.get("log_kinds") or [3])

    def after_warmup(s):
        # 每個 environment（設計日、實際模擬）warmup 完都會呼叫；handle 在同一次模擬裡不會變，取一次就好
        for var, key, col in variables:
            h = api.exchange.get_variable_handle(s, var, key)
            if h == -1:
                missing.add(col)
            else:
                missing.discard(col)
            handles[col] = h

    def log(s):
        if api.exchange.warmup_flag(s) or not handles:
            return
        kind = api.exchange.kind_of_sim(s) if has_kind else -1
        # 1 = 設計日、2 = 氣象檔設計期間、3 = 氣象檔模擬期間；只記錄 job 指定的種類
        if has_kind and kind not in log_kinds:
            return
        row = {
            "env": api.exchange.current_environment_num(s),
            "kind": kind,
            "month": api.exchange.month(s),
            "day": api.exchange.day_of_month(s),
            "hour": api.exchange.hour(s),
            "minute": api.exchange.minutes(s),
            "dt_hr": (api.exchange.system_time_step(s) if hasattr(api.exchange, "system_time_step")
                      else 1.0 / api.exchange.num_time_steps_in_hour(s)),
        }
        for col, h in handles.items():
            row[col] = api.exchange.get_variable_value(s, h) if h != -1 else None
        rows.append(row)

    def progress(p):
        try:
            progress_path.write_text(str(int(p)), encoding="utf-8")
        except OSError:
            pass

    api.runtime.callback_after_new_environment_warmup_complete(state, after_warmup)
    api.runtime.callback_end_system_timestep_after_hvac_reporting(state, log)
    api.runtime.callback_progress(state, progress)
    if hasattr(api.runtime, "set_console_output_status"):
        api.runtime.set_console_output_status(state, False)

    t0 = time.time()
    args = (["-w", job["epw"]] if job.get("epw") else []) + ["-d", str(out_dir), job["idf"]]
    rc = api.runtime.run_energyplus(state, args)
    api.state_manager.delete_state(state)

    csv_path = Path(job["csv_path"])
    cols = ["env", "kind", "month", "day", "hour", "minute", "dt_hr"] + [c for _, _, c in variables]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    meta = {"return_code": rc, "rows": len(rows), "missing_variables": sorted(missing),
            "seconds": round(time.time() - t0, 1), "kind_of_sim_available": has_kind}
    Path(job["meta_path"]).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    progress("100")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
