"""
範例建築清單：從 EnergyPlus 安裝目錄的 ExampleFiles 找出「可以放水冷冰機」的建築，
並計算每棟建築的熱負載，讓使用者挑一棟負載跟冰機相配的建築。

兩個階段：
1. 快速掃描（不用跑模擬）：找出有水冷冰機、冰水迴路和冷卻水迴路的檔案，算樓地板面積、原本冰機的容量
2. 熱負載計算（要跑 EnergyPlus）：跑設計日（或一段氣象檔），記錄
   - 室內熱負載：各區域 Zone Predicted Sensible Load to Setpoint × 區域倍數 加總（跟 RL 程式的定義一樣）
   - 冰水迴路負載：Plant Supply Side Cooling Demand Rate（冰機實際要處理的，含新風、風扇熱）
   取尖峰值。結果存在快取檔，下次不用重算。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd

from .idd import IDD
from .idf import IDFDocument, as_float
from .plant_edit import building_problem, other_chillers, plan_removal
from .topology import CHILLER_TYPES, analyze

SCAN_OBJECTS = ["Zone", "ZoneList", "ZoneGroup", "ZoneControl:Thermostat", "BuildingSurface:Detailed", "Floor:Detailed", "Floor:Adiabatic",
                "Floor:GroundContact", "Floor:Interzone", "SizingPeriod:DesignDay", "SizingPeriod:WeatherFileDays",
                "SizingPeriod:WeatherFileConditionType"]


@dataclass
class ChillerInBuilding:
    type: str
    name: str
    cap_w: Optional[float]          # None = autosize
    compatible: bool                # 有接在冰水迴路與冷卻水迴路


@dataclass
class BuildingInfo:
    path: str
    file: str
    version: str
    zones: List[str]
    zone_mult: Dict[str, float]
    floor_area_m2: float            # 總樓地板面積（含倍數）
    cond_area_m2: float             # 有溫控（空調）的樓地板面積
    chillers: List[ChillerInBuilding]
    has_design_days: bool
    compatible: bool
    reason: str = ""
    loop_chillers: int = 1          # 預設冰機所在的冰水迴路上共有幾台冰機
    towers: int = 1                 # 冷卻水迴路上的冷卻水塔座數
    unremovable: List[str] = field(default_factory=list)   # 其中沒辦法自動移除的（附原因）

    @property
    def loop_text(self) -> str:
        """原本的冰機與冷卻水塔數量（載入後都會先變成一台冰機、一座冷卻水塔）。"""
        return f"冰機 {self.loop_chillers} 台、冷卻水塔 {self.towers} 座"

    @property
    def default_chiller(self) -> str:
        """預設要替換的冰機：有接好冰水與冷卻水迴路的第一台，熱回收冰機排後面。"""
        ok = [c for c in self.chillers if c.compatible]
        ok.sort(key=lambda c: "heat recovery" in c.name.lower())
        return ok[0].name if ok else ""


# ====================================================================== 幾何：樓地板面積
def _poly_area(pts):
    """3D 多邊形面積（Newell 法）。"""
    nx = ny = nz = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1, z1 = pts[i]
        x2, y2, z2 = pts[(i + 1) % n]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)


def zone_multipliers(doc: IDFDocument) -> Dict[str, float]:
    mult = {}
    for z in doc.all("Zone"):
        m = as_float(doc.get_field(z, "Multiplier")) if doc.has_field("Zone", "Multiplier") else None
        mult[z.name.lower()] = m or 1.0
    # ZoneGroup：整個 ZoneList 再乘一個倍數
    if doc.idd and doc.idd.has("ZoneGroup"):
        for g in doc.all("ZoneGroup"):
            zl = doc.get("ZoneList", doc.get_field(g, "Zone List Name"))
            gm = as_float(doc.get_field(g, "Zone List Multiplier")) or 1.0
            if zl:
                for zn in zl.fields[1:]:
                    if zn and zn.lower() in mult:
                        mult[zn.lower()] *= gm
    return mult


def conditioned_zones(doc: IDFDocument) -> set:
    """有 ZoneControl:Thermostat 的區域（溫控欄位可以是單一區域或 ZoneList）。"""
    out = set()
    lists = {zl.name.lower(): [z.lower() for z in zl.fields[1:] if z] for zl in doc.all("ZoneList")}
    for t in doc.all("ZoneControl:Thermostat"):
        key = (t.fields[1] if len(t.fields) > 1 else "").lower()
        out.update(lists.get(key, [key]))
    return out


def floor_area(doc: IDFDocument, mult: Dict[str, float], only: Optional[set] = None) -> float:
    counted = {}
    for z in doc.all("Zone"):
        part = doc.get_field(z, "Part of Total Floor Area") if doc.has_field("Zone", "Part of Total Floor Area") else ""
        counted[z.name.lower()] = part.strip().lower() != "no" and (only is None or z.name.lower() in only)
    total = 0.0
    for o in doc.all("BuildingSurface:Detailed", "Floor:Detailed"):
        if o.is_type("BuildingSurface:Detailed") and doc.get_field(o, "Surface Type").strip().lower() != "floor":
            continue
        zone = doc.get_field(o, "Zone Name").lower()
        if not counted.get(zone, False):
            continue
        d = doc.idd.obj(o.type)
        start = d.index("Number of Vertices") + 1
        vals = [as_float(v) for v in o.fields[start:]]
        vals = [v for v in vals if v is not None]
        pts = [tuple(vals[i:i + 3]) for i in range(0, len(vals) - 2, 3)]
        if len(pts) >= 3:
            total += _poly_area(pts) * mult.get(zone, 1.0)
    for o in doc.all("Floor:Adiabatic", "Floor:GroundContact", "Floor:Interzone"):
        zone = doc.get_field(o, "Zone Name").lower()
        if not counted.get(zone, False):
            continue
        L, W = as_float(doc.get_field(o, "Length")), as_float(doc.get_field(o, "Width"))
        if L and W:
            total += L * W * mult.get(zone, 1.0)
    return total


# ====================================================================== 快速掃描
def _maybe_candidate(text_lower: str) -> bool:
    return "condenserloop," in text_lower and ("chiller:electric" in text_lower or "chiller:constantcop" in text_lower)


def inspect_building(path: Path, idd: IDD) -> Optional[BuildingInfo]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not _maybe_candidate(text.lower()):
        return None
    doc = IDFDocument(text, idd, str(path))
    chillers = []
    for o in doc.all(*CHILLER_TYPES):
        ctype = ""
        if doc.has_field(o.type, "Condenser Type"):
            ctype = doc.get_field(o, "Condenser Type").strip().lower()
        if o.type.lower() != "chiller:electric:reformulatedeir" and ctype and ctype != "watercooled":
            continue
        topo = analyze(doc, o.name)
        cap_field = "Reference Capacity" if doc.has_field(o.type, "Reference Capacity") else "Nominal Capacity"
        cap = as_float(doc.get_field(o, cap_field)) if doc.has_field(o.type, cap_field) else None
        chillers.append(ChillerInBuilding(o.type, o.name, cap, topo.chw_loop is not None and topo.cw_loop is not None))
    if not chillers:
        return None
    mult = zone_multipliers(doc)
    zones = [z.name for z in doc.all("Zone")]
    ok = any(c.compatible for c in chillers)
    dd = bool(doc.all("SizingPeriod:DesignDay", "SizingPeriod:WeatherFileDays", "SizingPeriod:WeatherFileConditionType"))
    info = BuildingInfo(path=str(path), file=path.name, version=doc.version, zones=zones, zone_mult=mult,
                        floor_area_m2=round(floor_area(doc, mult), 1),
                        cond_area_m2=round(floor_area(doc, mult, conditioned_zones(doc)), 1),
                        chillers=chillers, has_design_days=dd,
                        compatible=ok, reason="" if ok else "冰機沒有同時接在冰水迴路與冷卻水迴路")
    if ok:
        others = other_chillers(doc, info.default_chiller)
        info.loop_chillers = 1 + len(others)
        for t, n in others:
            plan = plan_removal(doc, t, n, info.default_chiller)
            if not plan.ok:
                info.unremovable.append(f"{n}：{plan.reason}")
        cw = analyze(doc, info.default_chiller).cw_loop
        info.towers = len(cw.towers()) if cw else 0
        problem = building_problem(doc, info.default_chiller)     # 會修改 doc（已經不再使用）
        if problem:
            info.compatible, info.reason = False, problem
    return info


def scan_folder(folder: str | Path, idd: IDD, on_progress: Optional[Callable[[float, str], None]] = None) -> List[BuildingInfo]:
    files = sorted(Path(folder).glob("*.idf"))
    out = []
    for i, p in enumerate(files):
        if on_progress and i % 20 == 0:
            on_progress(i / max(len(files), 1), p.name)
        try:
            info = inspect_building(p, idd)
        except Exception:  # noqa: BLE001 - 有問題的範例檔直接略過
            info = None
        if info is not None and info.compatible:
            out.append(info)
    return out


def representatives(infos: List[BuildingInfo]) -> List[BuildingInfo]:
    """
    EnergyPlus 範例裡很多檔案是同一棟建築的變化版（例如大型辦公室有二十幾個版本），
    熱負載幾乎一樣。依「樓地板面積 + 區域數」分組，每組只留一個代表（名稱是 RefBldg / ASHRAE901 開頭的優先，其次是最短的檔名）。
    """
    groups: Dict[tuple, List[BuildingInfo]] = {}
    for i in infos:
        groups.setdefault((round(i.floor_area_m2), len(i.zones)), []).append(i)
    reps = []
    for g in groups.values():
        g.sort(key=lambda x: (x.file != "ElectricEIRChiller.idf",                    # RL 模型用的範例優先
                              bool(x.unremovable),                                    # 其他冰機能移除的優先
                              not x.file.startswith(("RefBldg", "ASHRAE901")),
                              not any(c.type == "Chiller:Electric:EIR" and c.compatible for c in x.chillers),
                              len(x.file), x.file))
        reps.append(g[0])
    return sorted(reps, key=lambda x: -x.cond_area_m2)


# ====================================================================== 熱負載（跑 EnergyPlus）
class LoadCache:
    """熱負載計算結果的快取（JSON 檔）。key = 檔案路徑 + 修改時間 + 計算方式。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    @staticmethod
    def key(building_path: str, mode: str, epw: str = "") -> str:
        p = Path(building_path)
        mt = int(p.stat().st_mtime) if p.exists() else 0
        return f"{p.resolve()}|{mt}|{mode}|{Path(epw).name if epw else ''}"

    def get(self, building_path: str, mode: str, epw: str = "") -> Optional[dict]:
        return self.data.get(self.key(building_path, mode, epw))

    def put(self, building_path: str, mode: str, epw: str, result: dict) -> None:
        self.data[self.key(building_path, mode, epw)] = result
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")


SUMMER_PERIOD = (6, 1, 9, 30)      # 氣象檔模式模擬的期間：6/1～9/30（整個夏天），從中挑冰水迴路尖峰


def prepare_load_idf(text: str, idd: IDD, mode: str, epw: str = "", period=SUMMER_PERIOD, ddy: str = "") -> str:
    """設計日模式：跑設計日（有氣象檔就換成氣象檔的設計日與地點）；氣象檔模式：跑 6/1～9/30 的氣象檔。"""
    from .designday import apply_design_days
    from .sim_runner import prepare_check_idf
    if mode == "summer":
        return prepare_check_idf(text, idd, epw, period)
    doc = IDFDocument(text, idd)
    if epw:
        apply_design_days(doc, epw, ddy or None)
    sc = doc.all("SimulationControl")
    if sc:
        doc.set_field(sc[0], "Run Simulation for Sizing Periods", "Yes")
        doc.set_field(sc[0], "Run Simulation for Weather File Run Periods", "No")
    return doc.render()


def compute_load(eplus_dir: str, idd: IDD, info: BuildingInfo, mode: str, epw: str, work_dir: Path,
                 chiller: str = "", on_progress=None, ddy: str = "") -> dict:
    """跑一次 EnergyPlus，回傳尖峰熱負載（kW）與發生時間。mode = "design"（設計日）或 "summer"（氣象檔 6/1～9/30）。"""
    from .sim_runner import run_job
    text = Path(info.path).read_text(encoding="utf-8", errors="ignore")
    doc = IDFDocument(text, idd)
    topo = analyze(doc, chiller or info.default_chiller)
    loop = topo.chw_loop.name if topo.chw_loop else ""
    variables = [["Zone Predicted Sensible Load to Setpoint Heat Transfer Rate", z, f"zl{i}"] for i, z in enumerate(info.zones)]
    if loop:
        variables.append(["Plant Supply Side Cooling Demand Rate", loop, "plant_cool_w"])
    if mode == "design" and not info.has_design_days and not epw:
        return {"ok": False, "message": "這個檔案沒有設計日（SizingPeriod），請先選氣象檔。"}
    if mode == "summer" and not epw:
        return {"ok": False, "message": "氣象檔模式需要先選氣象檔。"}
    res = run_job(eplus_dir, prepare_load_idf(text, idd, mode, epw, ddy=ddy), epw if mode == "summer" else "", variables,
                  Path(work_dir), log_kinds=[1, 2] if mode == "design" else [3], tag="load",
                  on_progress=on_progress, timeout_s=3600)
    out = {"ok": False, "message": res.message, "mode": mode, "file": info.file}
    if not res.csv_path.exists():
        return out
    df = pd.read_csv(res.csv_path)
    if df.empty:
        out["message"] = "模擬沒有輸出任何時間步。" + res.message
        return out
    zone_cols = [f"zl{i}" for i in range(len(info.zones)) if f"zl{i}" in df]
    total = sum(df[c].fillna(0) * info.zone_mult.get(info.zones[int(c[2:])].lower(), 1.0) for c in zone_cols)
    cooling = (-total).clip(lower=0)
    out.update(ok=res.ok, zone_peak_kw=round(float(cooling.max()) / 1000, 1),
               plant_peak_kw=round(float(df["plant_cool_w"].abs().max()) / 1000, 1) if "plant_cool_w" in df else None,
               chiller=chiller or info.default_chiller, loop=loop)
    if "plant_cool_w" in df and {"month", "day", "hour"} <= set(df.columns):
        i = int(df["plant_cool_w"].abs().idxmax())
        out["plant_peak_when"] = f"{int(df.at[i, 'month'])}/{int(df.at[i, 'day'])} {int(df.at[i, 'hour']):02d}:00"
        if mode == "design" and "env" in df.columns:
            out["plant_peak_when"] = f"{df.at[i, 'env']} {int(df.at[i, 'hour']):02d}:00"
    if not res.ok:
        out["message"] = res.message
    return out


def info_to_dict(i: BuildingInfo) -> dict:
    return asdict(i)
