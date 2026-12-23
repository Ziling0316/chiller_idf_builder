"""
設計日：把範例建築原本的設計日（多半是美國城市）換成使用者氣象檔的設計日，Site:Location 也換成氣象檔的地點。

EnergyPlus 決定 autosize 設備大小時只看 IDF 裡的 SizingPeriod:DesignDay，不會讀 EPW 檔頭，所以要把 EPW 的設計條件寫成這個物件。
來源優先順序：
  1. EPW 第二行 DESIGN CONDITIONS（ASHRAE 氣候設計資料）：全年「暖房 99.6%」與「冷房 0.4% 乾球配平均同時濕球」。
  2. 檔頭沒有設計條件時，從 EPW 逐時資料算。冷房取全年乾球溫度只有 0.4% 時數比它高的值，配上那些時數的平均濕球；
     暖房取只有 0.4% 時數比它低的值（= 99.6% 暖房條件）。這是用一年的資料估的，跟 ASHRAE 用多年資料算的不完全一樣。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .idd import IDD
from .idf import IDFDocument, IDFObject
from .weather import wetbulb

TAG = "冰機建置系統"


def find_ddy(epw: str) -> Optional[str]:
    p = Path(epw).with_suffix(".ddy") if epw else None
    return str(p) if p is not None and p.exists() else None


def read_location(epw: str) -> Optional[dict]:
    """EPW 第一行：LOCATION,城市,州,國家,來源,WMO,緯度,經度,時區,海拔"""
    try:
        with open(epw, encoding="latin-1") as f:
            x = f.readline().strip().split(",")
        if x[0].upper() != "LOCATION" or len(x) < 10:
            return None
        return {"name": " ".join(v for v in x[1:4] if v and v != "-").strip() or "Site",
                "lat": float(x[6]), "lon": float(x[7]), "tz": float(x[8]), "elev": float(x[9])}
    except (OSError, ValueError, IndexError):
        return None


def ddy_design_days(path: str, idd: IDD) -> List[IDFObject]:
    try:
        doc = IDFDocument(Path(path).read_text(encoding="latin-1", errors="ignore"), idd)
    except OSError:
        return []
    return doc.all("SizingPeriod:DesignDay")


def default_picks(days: List[IDFObject]) -> List[str]:
    """預設：全年暖房 99.6% 與冷房 0.4% 乾球；找不到就各取第一個暖房、冷房設計日。"""
    names = [d.name for d in days]
    heat = next((n for n in names if "htg 99.6%" in n.lower() and "ann" in n.lower()), None) or \
        next((n for n in names if "99.6" in n), None)
    cool = next((n for n in names if "clg .4%" in n.lower() and "db=>mwb" in n.lower() and "ann" in n.lower()), None) or \
        next((n for n in names if ".4%" in n and "db" in n.lower()), None)
    if heat is None:
        heat = next((d.name for d in days if "winter" in " ".join(d.fields).lower()), None)
    if cool is None:
        cool = next((d.name for d in days if "summer" in " ".join(d.fields).lower()), None)
    return [n for n in (heat, cool) if n]


def _epw_columns(epw: str):
    rows = []
    with open(epw, encoding="latin-1") as f:
        for i, line in enumerate(f):
            if i < 8:
                continue
            x = line.split(",")
            if len(x) < 22:
                continue
            try:
                rows.append((int(x[1]), int(x[2]), float(x[6]), float(x[7]), float(x[9]), float(x[20]), float(x[21])))
            except ValueError:
                continue
    a = np.array(rows, dtype=float)
    if not len(a):
        return None
    ok = (a[:, 2] < 99.9) & (a[:, 3] < 99.9) & (a[:, 4] < 999999) & (a[:, 4] > 0)
    return a[ok]


def epw_design_days(epw: str) -> Optional[List[Dict[str, object]]]:
    """從 EPW 逐時資料算冷房、暖房設計日（欄位名稱 → 值）。資料不夠回傳 None。"""
    try:
        a = _epw_columns(epw)
    except OSError:
        return None
    if a is None or len(a) < 24 * 28:
        return None
    month, day, db, dp, pr, wdir, wspd = (a[:, k] for k in range(7))
    wb = wetbulb(db, dp, pr)
    p_mean = float(np.mean(pr))
    # 冷房：0.4% 乾球 + 平均同時濕球
    db04 = float(np.percentile(db, 99.6))
    hot = db >= db04 - 0.25
    mcwb = float(np.mean(wb[hot]))
    m_hot = int(max(range(1, 13), key=lambda m: db[month == m].mean() if (month == m).any() else -99))
    sel = month == m_hot
    daily = {}
    for d_, t in zip(day[sel], db[sel]):
        daily.setdefault(d_, []).append(t)
    rng = float(np.mean([max(v) - min(v) for v in daily.values()])) if daily else 8.0
    # 暖房：99.6%（只有 0.4% 時數比它低）
    db996 = float(np.percentile(db, 0.4))
    m_cold = int(min(range(1, 13), key=lambda m: db[month == m].mean() if (month == m).any() else 99))
    common = {"Day of Month": 21, "Dry-Bulb Temperature Range Modifier Type": "DefaultMultipliers",
              "Humidity Condition Type": "WetBulb", "Barometric Pressure": round(p_mean), "Rain Indicator": "No",
              "Snow Indicator": "No", "Daylight Saving Time Indicator": "No", "Solar Model Indicator": "ASHRAEClearSky"}
    cool = {**common, "Name": f"{TAG} 冷房設計日（氣象檔 0.4% 乾球 {db04:.1f}°C）", "Month": m_hot, "Day Type": "SummerDesignDay",
            "Maximum Dry-Bulb Temperature": round(db04, 1), "Daily Dry-Bulb Temperature Range": round(rng, 1),
            "Wetbulb or DewPoint at Maximum Dry-Bulb": round(mcwb, 1),
            "Wind Speed": round(float(np.mean(wspd[hot])), 1), "Wind Direction": 0, "Sky Clearness": 1.0}
    heat = {**common, "Name": f"{TAG} 暖房設計日（氣象檔 99.6% 乾球 {db996:.1f}°C）", "Month": m_cold, "Day Type": "WinterDesignDay",
            "Maximum Dry-Bulb Temperature": round(db996, 1), "Daily Dry-Bulb Temperature Range": 0.0,
            "Wetbulb or DewPoint at Maximum Dry-Bulb": round(db996, 1),
            "Wind Speed": round(float(np.mean(wspd[month == m_cold])), 1), "Wind Direction": 0, "Sky Clearness": 0.0}
    return [heat, cool]


def _pressure(elev_m: float) -> float:
    """標準大氣壓力（依海拔）。"""
    return 101325.0 * (1 - 2.25577e-5 * elev_m) ** 5.25588


def header_design_days(epw: str) -> Optional[List[Dict[str, object]]]:
    """
    讀 EPW 第二行 DESIGN CONDITIONS（ASHRAE 氣候設計資料）產生冷房、暖房設計日。
    欄位順序（ASHRAE 2009 之後的格式）：
      Heating：最冷月份、99.6% 乾球、99% 乾球、…、99.6% 時的平均風速、風向
      Cooling：最熱月份、乾球日溫差、0.4% 乾球、0.4% 平均同時濕球、…、第 15、16 個是 0.4% 時的平均風速、風向
    這一行是空的（DESIGN CONDITIONS,0）或讀不到時回傳 None。
    """
    try:
        with open(epw, encoding="latin-1") as f:
            f.readline()
            second = f.readline()
    except OSError:
        return None
    loc = read_location(epw)
    x = [v.strip() for v in second.strip().split(",")]
    if not x or x[0].upper() != "DESIGN CONDITIONS" or "Heating" not in x or "Cooling" not in x:
        return None
    try:
        h = x[x.index("Heating") + 1: x.index("Cooling")]
        end = x.index("Extremes") if "Extremes" in x else len(x)
        c = x[x.index("Cooling") + 1: end]
        f = lambda v: float(v)
        cm, rng, db04, wb04 = int(f(c[0])), f(c[1]), f(c[2]), f(c[3])
        c_ws, c_wd = f(c[14]), f(c[15])
        hm, db996 = int(f(h[0])), f(h[1])
        h_ws, h_wd = f(h[13]), f(h[14])
    except (ValueError, IndexError):
        return None
    if not (1 <= cm <= 12 and 1 <= hm <= 12 and -60 < db996 < 40 and 0 < db04 < 60 and wb04 <= db04):
        return None
    p = round(_pressure(loc["elev"] if loc else 0.0))
    src = x[2] if len(x) > 2 and x[2] else "ASHRAE"
    common = {"Day of Month": 21, "Dry-Bulb Temperature Range Modifier Type": "DefaultMultipliers",
              "Humidity Condition Type": "WetBulb", "Barometric Pressure": p, "Rain Indicator": "No",
              "Snow Indicator": "No", "Daylight Saving Time Indicator": "No", "Solar Model Indicator": "ASHRAEClearSky"}
    heat = {**common, "Name": f"{TAG} 暖房設計日（99.6% 乾球 {db996:g}°C，{src}）", "Month": hm, "Day Type": "WinterDesignDay",
            "Maximum Dry-Bulb Temperature": db996, "Daily Dry-Bulb Temperature Range": 0.0,
            "Wetbulb or DewPoint at Maximum Dry-Bulb": db996, "Wind Speed": h_ws, "Wind Direction": h_wd, "Sky Clearness": 0.0}
    cool = {**common, "Name": f"{TAG} 冷房設計日（0.4% 乾球 {db04:g}°C、平均濕球 {wb04:g}°C，{src}）", "Month": cm,
            "Day Type": "SummerDesignDay", "Maximum Dry-Bulb Temperature": db04, "Daily Dry-Bulb Temperature Range": rng,
            "Wetbulb or DewPoint at Maximum Dry-Bulb": wb04, "Wind Speed": c_ws, "Wind Direction": c_wd, "Sky Clearness": 1.0}
    return [heat, cool]


def weather_design_days(epw: str):
    """
    從 EPW 產生設計日：先讀第二行的 ASHRAE 設計條件，沒有才用逐時資料估。
    回傳 (設計日欄位清單, 來源說明)；都做不到回傳 (None, "")。
    """
    d = header_design_days(epw)
    if d:
        return d, "EPW 檔頭的 ASHRAE 設計條件（DESIGN CONDITIONS）"
    d = epw_design_days(epw)
    if d:
        return d, "EPW 逐時資料估算（檔頭沒有 ASHRAE 設計條件；只用一年資料，可能跟 ASHRAE 的值差 1°C 左右）"
    return None, ""


def apply_design_days(doc: IDFDocument, epw: str, ddy: Optional[str] = None, names: Optional[List[str]] = None):
    """
    換掉建築檔的設計日與 Site:Location。回傳 (修改紀錄, 用了哪些設計日, 來源說明)。
    沒有可用的資料時什麼都不改。
    """
    log, used = [], []
    src = ""
    new_objs: List[IDFObject] = []
    if ddy:
        days = ddy_design_days(ddy, doc.idd)
        pick = names or default_picks(days)
        new_objs = [d for d in days if d.name in pick]
        for o in new_objs:
            o.tag = f"{TAG}：設計日（來自 {Path(ddy).name}）"
            o.modified = False                   # 保留 .ddy 原本的文字
            o.removed = False
        src = Path(ddy).name
    if not new_objs and epw:
        gen, why = weather_design_days(epw)
        if gen:
            for g in gen:
                o = IDFObject(type="SizingPeriod:DesignDay", fields=[], pre="\n", modified=True,
                              tag=f"{TAG}：設計日（{Path(epw).name}：{why.split('（')[0]}）")
                for k, v in g.items():
                    doc.set_field(o, k, v)
                new_objs.append(o)
            src = f"{Path(epw).name}：{why.split('（')[0]}"
    if not new_objs:
        return log, used, ""
    for o in doc.all("SizingPeriod:DesignDay"):
        doc.remove(o)
        log.append((o.type, o.name, "整個物件", "", "刪除", "換成氣象檔的設計日"))
    loc = read_location(epw) if epw else None
    anchor = None
    if loc:
        for o in doc.all("Site:Location"):
            doc.remove(o)
        anchor = doc.new_object("Site:Location", {"Name": loc["name"], "Latitude": loc["lat"], "Longitude": loc["lon"],
                                                  "Time Zone": loc["tz"], "Elevation": loc["elev"]},
                                tag=f"{TAG}：地點改成氣象檔的地點")
        log.append(("Site:Location", loc["name"], "整個物件", "", "改成氣象檔的地點", f"緯度 {loc['lat']}、經度 {loc['lon']}"))
    for o in new_objs:
        if anchor is not None and anchor in doc.objects:
            doc.objects.insert(doc.objects.index(anchor) + 1, o)
        else:
            doc.objects.append(o)
        anchor = o
        used.append(o.name)
        log.append((o.type, o.name, "整個物件", "", "新增", f"設計日來源：{src}"))
    return log, used, src
