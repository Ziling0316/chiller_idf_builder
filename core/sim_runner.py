"""
步驟五之二：模擬檢查的準備與執行。

1. 找 EnergyPlus 安裝目錄（裡面要有 pyenergyplus 和 Energy+.idd）
2. 把要檢查的 IDF 改成「跑指定日期的氣象檔模擬」（不動到使用者要下載的 IDF）
3. 開一個獨立 process 執行 sim_worker.py，回報進度
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Callable, List, Optional

from .idd import IDD
from .idf import IDFDocument
from .topology import Topology

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def candidate_eplus_dirs() -> List[str]:
    """常見的 EnergyPlus 安裝位置（Windows / macOS / Linux），新版本排前面。"""
    pats = []
    env = os.environ.get("ENERGYPLUS_DIR") or os.environ.get("EPLUS_DIR")
    if env:
        pats.append(env)
    pats += ["C:/EnergyPlusV*", "C:/Program Files/EnergyPlusV*", "/Applications/EnergyPlus-*",
             "/usr/local/EnergyPlus-*", "/usr/local/energyplus*", "/opt/EnergyPlus-*", str(Path.home() / "EnergyPlus*")]
    found = []
    for p in pats:
        for d in sorted(glob.glob(p), reverse=True):
            if Path(d, "pyenergyplus").exists() and d not in found:
                found.append(d)
    return found


def eplus_ok(eplus_dir: str) -> tuple[bool, str]:
    if not eplus_dir:
        return False, "還沒設定 EnergyPlus 安裝目錄。"
    p = Path(eplus_dir)
    if not p.exists():
        return False, f"找不到資料夾 {eplus_dir}"
    if not (p / "pyenergyplus").exists():
        return False, "這個資料夾裡沒有 pyenergyplus（EnergyPlus 9.3 以後的安裝目錄才有）。"
    if not (p / "Energy+.idd").exists():
        return False, "這個資料夾裡沒有 Energy+.idd。"
    return True, "OK"


def epw_start_weekday(epw: str, month: int, day: int) -> Optional[str]:
    """跟 eplus_utils.start_weekday_name 一樣：用氣象檔那一天的年份算星期幾。"""
    try:
        with open(epw, encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i < 8:
                    continue
                parts = line.split(",", 3)
                y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
                if m == month and d == day:
                    return WEEKDAYS[datetime.date(y, m, d).weekday()]
    except (OSError, ValueError, IndexError):
        return None
    return None


def prepare_check_idf(text: str, idd: IDD, epw: str, period: tuple) -> str:
    """只改模擬控制與期間，其他內容不動。period = (起月, 起日, 迄月, 迄日)。"""
    doc = IDFDocument(text, idd)
    sc = doc.all("SimulationControl")
    if sc:
        doc.set_field(sc[0], "Run Simulation for Weather File Run Periods", "Yes")
        doc.set_field(sc[0], "Run Simulation for Sizing Periods", "No")
    else:
        doc.new_object("SimulationControl", {"Do Zone Sizing Calculation": "No", "Do System Sizing Calculation": "No",
                                             "Do Plant Sizing Calculation": "No", "Run Simulation for Sizing Periods": "No",
                                             "Run Simulation for Weather File Run Periods": "Yes"})
    rps = doc.all("RunPeriod")
    m1, d1, m2, d2 = period
    if rps:
        rp = rps[0]
        for extra in rps[1:]:
            doc.remove(extra)
    else:
        rp = doc.new_object("RunPeriod", {"Name": "Chiller Check"})
    doc.set_field(rp, "Begin Month", m1)
    doc.set_field(rp, "Begin Day of Month", d1)
    doc.set_field(rp, "End Month", m2)
    doc.set_field(rp, "End Day of Month", d2)
    doc.set_field(rp, "Begin Year", "")
    doc.set_field(rp, "End Year", "")
    wd = epw_start_weekday(epw, m1, d1)
    if wd:
        doc.set_field(rp, "Day of Week for Start Day", wd)
    return doc.render()


CHILLER_VARS = [
    ("Chiller Electricity Rate", "chiller_power_w"),
    ("Chiller Evaporator Cooling Rate", "chiller_q_w"),
    ("Chiller Part Load Ratio", "chiller_plr"),
    ("Chiller Cycling Ratio", "chiller_cycling"),
    ("Chiller COP", "chiller_cop"),
    ("Chiller Capacity Temperature Modifier Multiplier", "eplus_capft"),
    ("Chiller EIR Temperature Modifier Multiplier", "eplus_eirft"),
    ("Chiller EIR Part Load Modifier Multiplier", "eplus_eirfplr"),
    ("Chiller Evaporator Inlet Temperature", "chw_in_c"),
    ("Chiller Evaporator Outlet Temperature", "chw_out_c"),
    ("Chiller Condenser Inlet Temperature", "cw_in_c"),
    ("Chiller Condenser Outlet Temperature", "cw_out_c"),
    ("Chiller Evaporator Mass Flow Rate", "chw_kg_s"),
    ("Chiller Condenser Mass Flow Rate", "cw_kg_s"),
    ("Chiller False Load Heat Transfer Rate", "false_load_w"),
]


def output_variables(chillers: List[Tuple[str, str]], pumps: List[str], towers: List[str],
                     setpoint_nodes: List[str]) -> List[list]:
    """chillers：[(冰機名稱, 冰水出口節點)]。第 i 台冰機的欄位名稱加上 c{i}_ 前綴。"""
    v = []
    for i, (c, node) in enumerate(chillers):
        for var, col in CHILLER_VARS:
            v.append((var, c, f"c{i}_{col}"))
        if node:
            v.append(("System Node Setpoint Temperature", node, f"c{i}_setpoint_c"))
    v.append(("Site Outdoor Air Wetbulb Temperature", "Environment", "oa_wetbulb_c"))
    for i, p in enumerate(pumps):
        v.append(("Pump Electricity Rate", p, f"pump{i}_power_w"))
        v.append(("Pump Mass Flow Rate", p, f"pump{i}_kg_s"))
    for i, t in enumerate(towers):
        v.append(("Cooling Tower Fan Electricity Rate", t, f"tower{i}_fan_w"))
    for i, n in enumerate(setpoint_nodes):
        v.append(("System Node Setpoint Temperature", n, f"setpoint{i}_c"))
    return [list(x) for x in v]


@dataclass
class SimResult:
    ok: bool
    message: str
    out_dir: Path
    csv_path: Path
    err_path: Path
    meta: dict
    stdout: str = ""


def run_job(eplus_dir: str, idf_text: str, epw: str, variables: List[list], work_dir: Path,
            log_kinds: Optional[List[int]] = None, tag: str = "check",
            on_progress: Optional[Callable[[int], None]] = None, timeout_s: int = 3600) -> SimResult:
    """
    在獨立 process 跑一次 EnergyPlus（sim_worker.py），記錄指定的輸出變數。
    log_kinds：要記錄哪種模擬期間（1 = 設計日、2 = 氣象檔設計期間、3 = 氣象檔模擬期間），預設只記 3。
    epw 空白時不給氣象檔（只跑設計日）。
    """
    work_dir = Path(work_dir)
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = work_dir / f"{tag}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    idf_path = out_dir / f"{tag}.idf"
    idf_path.write_text(idf_text, encoding="utf-8")
    job = {
        "eplus_dir": str(Path(eplus_dir).resolve()),
        "idf": str(idf_path.resolve()),
        "epw": str(Path(epw).resolve()) if epw else "",
        "out_dir": str((out_dir / "eplus").resolve()),
        "csv_path": str((out_dir / "timeseries.csv").resolve()),
        "meta_path": str((out_dir / "meta.json").resolve()),
        "progress_path": str((out_dir / "progress.txt").resolve()),
        "variables": variables,
        "log_kinds": log_kinds or [3],
    }
    job_path = out_dir / "job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    worker = Path(__file__).with_name("sim_worker.py")
    proc = subprocess.Popen([sys.executable, str(worker), str(job_path)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    t0 = time.time()
    last = -1
    while proc.poll() is None:
        if time.time() - t0 > timeout_s:
            proc.kill()
            break
        try:
            p = int(Path(job["progress_path"]).read_text().strip() or 0)
        except (OSError, ValueError):
            p = 0
        if on_progress and p != last:
            on_progress(p)
            last = p
        time.sleep(0.5)
    stdout = proc.stdout.read() if proc.stdout else ""
    meta = {}
    if Path(job["meta_path"]).exists():
        meta = json.loads(Path(job["meta_path"]).read_text(encoding="utf-8"))
    err_path = Path(job["out_dir"]) / "eplusout.err"
    ok = proc.returncode == 0 and meta.get("return_code") == 0
    if proc.returncode is None:
        msg = f"模擬超過 {timeout_s} 秒，已中止。"
    elif not meta:
        msg = "模擬程式沒有正常結束（可能是 EnergyPlus 路徑或 Python 版本問題），請看輸出訊息。"
    elif meta.get("return_code") != 0:
        msg = "EnergyPlus 回報錯誤（return code ≠ 0），請看 .err 檔的 Severe / Fatal 訊息。"
    else:
        msg = f"模擬完成，共 {meta.get('rows', 0)} 筆時間步資料，耗時 {meta.get('seconds', '?')} 秒。"
    return SimResult(ok=ok, message=msg, out_dir=out_dir, csv_path=Path(job["csv_path"]), err_path=err_path,
                     meta=meta, stdout=stdout)


def run_check(eplus_dir: str, idf_text: str, idd: IDD, epw: str, period: tuple, chillers: List[Tuple[str, str]], pumps: List[str],
              towers: List[str], setpoint_nodes: List[str], work_dir: Path,
              on_progress: Optional[Callable[[int], None]] = None, timeout_s: int = 3600) -> SimResult:
    """步驟五的模擬檢查：跑一段氣象檔，記錄冰機、泵浦、冷卻水塔。"""
    variables = output_variables(chillers, pumps, towers, setpoint_nodes)
    if "CIB_SecPumpProgram" in idf_text:          # 一次／二次泵：二次泵耗電用公式算（EMS 輸出變數）
        variables += [["Secondary Chilled Water Pump Electricity Rate", "EMS", "sec_pump_w"],
                      ["Secondary Chilled Water Pump Mass Flow Rate", "EMS", "sec_pump_kg_s"]]
    return run_job(eplus_dir, prepare_check_idf(idf_text, idd, epw, period), epw,
                   variables, work_dir, [3], "check", on_progress, timeout_s)


def check_inputs_for_topology(topo: Topology):
    pumps, towers, nodes = [], [], []
    if topo.chw_loop:
        pumps += [c.name for c in topo.chw_loop.pumps()]
        pumps += [c.name for c in topo.chw_loop.demand_pumps()]        # 一次／二次泵：二次冰水泵在需求端
        if topo.chw_loop.setpoint_node:
            nodes.append(topo.chw_loop.setpoint_node)
    if topo.cw_loop:
        pumps += [c.name for c in topo.cw_loop.pumps()]
        towers += [c.name for c in topo.cw_loop.towers()]
    return pumps, towers, nodes
