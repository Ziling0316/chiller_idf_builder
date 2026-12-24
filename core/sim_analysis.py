"""
步驟六之二：模擬跑完之後的檢查。

1. .err 檔：有沒有 Severe / Fatal、有沒有跟冰機曲線有關的警告
2. 抽樣驗算：用系統算出來的曲線，套 EnergyPlus 的公式重算每一步的耗電，跟 EnergyPlus 的結果比
   （確認 EnergyPlus 真的用了你改的曲線）
3. 分布：冷卻水溫超出曲線範圍的時數、PLR 太低（開開關關）或等於上限（能力不夠）的時數、COP 範圍
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .checks import Check
from .pipeline import CurveSet, effective_pumps
from .spec import ProjectConfig


@dataclass
class ErrSummary:
    completed: bool = False
    warnings: int = 0
    severe: int = 0
    fatal: int = 0
    relevant: List[str] = field(default_factory=list)
    severe_lines: List[str] = field(default_factory=list)


def parse_err(path: Path, keywords: List[str]) -> ErrSummary:
    s = ErrSummary()
    if not Path(path).exists():
        return s
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    s.completed = "EnergyPlus Completed Successfully" in text
    m = re.search(r"Completed Successfully--\s*(\d+)\s*Warning;\s*(\d+)\s*Severe", text)
    if m:
        s.warnings, s.severe = int(m.group(1)), int(m.group(2))
    else:
        s.warnings = len(re.findall(r"\*\* Warning \*\*", text))
        s.severe = len(re.findall(r"\*\* Severe  \*\*", text))
    s.fatal = len(re.findall(r"\*\*  Fatal  \*\*", text))
    keys = [k.lower() for k in keywords if k]
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if "** Severe" in ln or "**  Fatal" in ln:
            block = [ln] + [x for x in lines[i + 1:i + 6] if x.strip().startswith("**   ~~~   **")]
            s.severe_lines.append("\n".join(block))
        if "** Warning" in ln or "** Severe" in ln:
            block = [ln] + [x for x in lines[i + 1:i + 6] if x.strip().startswith("**   ~~~   **")]
            joined = "\n".join(block)
            if any(k in joined.lower() for k in keys) or "reference conditions" in joined.lower():
                s.relevant.append(joined)
        i += 1
    return s


SHORTFALL_FAIL_FRAC = 0.05     # 全部冰機滿載還追不上的時數超過運轉時數的 5% → 不匹配（紅色）


def _setpoint(df: pd.DataFrame) -> pd.Series:
    """冰機出口節點有設定值就用它，沒有（-999）就用迴路設定節點的值；跟 EnergyPlus 的判斷順序一樣。"""
    cols = [c for c in df.columns if c.startswith("setpoint")]
    sp = pd.Series(np.nan, index=df.index)
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce")
        sp = sp.where(sp.notna(), v.where(v > -100))
    return sp


def _chiller_frame(df: pd.DataFrame, i: int) -> pd.DataFrame:
    """把第 i 台冰機的欄位（c{i}_…）取出來、去掉前綴；冰機自己出口節點的設定溫度排第一，再來是迴路設定節點。"""
    pre = f"c{i}_"
    sub = pd.DataFrame({c[len(pre):]: df[c] for c in df.columns if c.startswith(pre) and c != f"{pre}setpoint_c"},
                       index=df.index)
    if f"{pre}setpoint_c" in df:
        sub["setpoint0_c"] = df[f"{pre}setpoint_c"]
    for k, c in enumerate([c for c in df.columns if c.startswith("setpoint")], start=1):
        sub[f"setpoint{k}_c"] = df[c]
    for c in ("env", "kind", "month", "day", "hour", "minute", "dt_hr", "oa_wetbulb_c"):
        if c in df:
            sub[c] = df[c]
    return sub


def analyze(df: pd.DataFrame, cfg: ProjectConfig, cs_map: Dict[str, CurveSet], pump_names: List[str],
            chiller_names: List[str]) -> Dict:
    """
    多台冰機：每台各自驗算，再看泵浦與整個冰水系統。
    回傳 {"checks": [...], "stats": {冰機名稱: {...}}, "on": {冰機名稱: DataFrame（有運轉的時間步，含驗算欄位）}}
    """
    out: List[Check] = []
    if "kind" in df.columns and (df["kind"] == 3).any():
        df = df[df["kind"] == 3]
    if df.empty:
        out.append(Check("fail", "模擬結果", "時間步資料", "沒有任何氣象檔模擬期間的資料。"))
        return {"checks": out, "stats": {}, "on": {}}
    df = df[df["env"] == df["env"].max()].copy()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    stats, ons = {}, {}
    units = {u.name: u for u in cfg.units}
    q_tot = pd.Series(0.0, index=df.index)
    n_on = pd.Series(0, index=df.index)
    all_full = pd.Series(True, index=df.index)          # 每一台冰機都開到滿載
    any_miss = pd.Series(False, index=df.index)         # 至少一台出水溫度維持不住
    for i, name in enumerate(chiller_names):
        if f"c{i}_chiller_q_w" not in df or name not in units or name not in cs_map:
            continue
        sub = _chiller_frame(df, i)
        r = _analyze_one(sub, units[name], cs_map[name], f"模擬結果｜{name}")
        out += r["checks"]
        stats[name] = r["stats"]
        ons[name] = r["on"]
        q_tot = q_tot + sub["chiller_q_w"].fillna(0)
        n_on = n_on + (sub["chiller_q_w"].fillna(0) > 1.0).astype(int)
        all_full &= sub["chiller_plr"].fillna(0) >= units[name].fields.max_plr - 1e-3
        sp_ = _setpoint(sub)
        if sp_ is not None:
            any_miss |= sub["chw_out_c"] > sp_.fillna(-99) + 0.3
    # ---------------- 整個冰水系統
    G = "模擬結果｜整個冰水系統"
    w = df["dt_hr"]
    if len(chiller_names) > 1:
        dist = {k: round(float(w[n_on == k].sum()), 1) for k in range(len(chiller_names) + 1)}
        out.append(Check("info", G, "同時運轉的冰機台數（時數）", "、".join(f"{k} 台 {h} h" for k, h in dist.items())))
    total_cap = sum(units[n].fields.ref_cap_w for n in chiller_names if n in units)
    if total_cap:
        peak = float(q_tot.max())
        out.append(Check("info", G, "冰機總出力尖峰", f"{peak / 1000:,.0f} kW（冰機總能力 {total_cap / 1000:,.0f} kW 的 {peak / total_cap * 100:.0f}%）"))
    # 冰機總能力跟建築負載不匹配：全部冰機都滿載、冰水出水溫度還是壓不下來
    any_on = q_tot > 1.0
    on_h = float(w[any_on].sum())
    if on_h > 0:
        short_h = float(w[any_on & all_full & any_miss].sum())
        frac = short_h / on_h
        lvl = "pass" if short_h == 0 else ("fail" if frac > SHORTFALL_FAIL_FRAC else "warn")
        out.append(Check(lvl, G, "冰機總能力跟建築負載是否匹配",
                         f"全部冰機滿載仍壓不到冰水設定溫度：{short_h:.1f} h（運轉時數的 {frac * 100:.1f}%）",
                         "" if lvl == "pass" else
                         "建築的冷房負載超過冰機總能力，冰機幾乎一直滿載，模擬結果（尤其是給 RL 的資料）沒有部分負載的變化。"
                         "請回步驟 0 挑「冰水迴路 ÷ 冰機總能力」比較接近目標的範例建築，或增加冰機。"))
    # ---------------- 泵浦
    for i, name in enumerate(pump_names):
        col = f"pump{i}_kg_s"
        if col not in df or df[col].isna().all():
            continue
        ps = next((p for p in effective_pumps(cfg) if p.object_name.lower() == name.lower()), None)
        if ps is None or not ps.max_flow_m3s:
            continue
        frac = df.loc[any_on, col] / (ps.max_flow_m3s * 999.0)
        running = frac > 0.001
        if running.any():
            fmin = float(frac[running].min())
            stats.setdefault("泵浦", {})[f"{name} 流量比例 中位數"] = round(float(frac[running].median()), 2)
            lvl = "pass" if fmin >= ps.min_flow_frac - 0.01 else "warn"
            out.append(Check(lvl, "模擬結果｜泵浦", f"泵浦「{name}」流量", f"冰機運轉時流量比例 {fmin:.2f}～{float(frac.max()):.2f}"
                             f"（設定最低 {ps.min_flow_frac:.2f}）"))
    # ---------------- 二次冰水泵（公式算，不在模擬裡）
    if "sec_pump_kg_s" in df and not df["sec_pump_kg_s"].isna().all():
        sec = next((p for p in effective_pumps(cfg) if p.role == "chw"), None)
        if sec is not None and sec.max_flow_m3s:
            frac = df["sec_pump_kg_s"] / (sec.max_flow_m3s * 998.0)
            run = frac > 0.001
            if run.any():
                kwh = float((df["sec_pump_w"].fillna(0) * df["dt_hr"]).sum()) / 1000
                stats.setdefault("泵浦", {})["二次冰水泵（公式）盤管流量比例 中位數"] = round(float(frac[run].median()), 2)
                stats["泵浦"]["二次冰水泵（公式）耗電 kWh"] = round(kwh, 1)
                low = float((df.loc[run, "dt_hr"][frac[run] < sec.min_flow_frac]).sum())
                out.append(Check("info", "模擬結果｜泵浦", "二次冰水泵（公式算）",
                                 f"盤管冰水流量 = 設計流量的 {float(frac[run].min()):.2f}～{float(frac.max()):.2f}，"
                                 f"其中 {low:.1f} h 低於最低流量比例 {sec.min_flow_frac:g}（耗電照最低流量算）；模擬期間耗電 {kwh:,.1f} kWh",
                                 "二次泵不放進 EnergyPlus 的管路計算，耗電由盤管冰水量加總套公式算，已記進 Pumps 電表。"))
    return {"checks": out, "stats": stats, "on": ons}


def _analyze_one(df: pd.DataFrame, unit, cs: CurveSet, G: str) -> Dict:
    """一台冰機的驗算與分布檢查（df 已經是這台冰機的欄位）。"""
    out: List[Check] = []
    on = df[df["chiller_q_w"] > 1.0].copy()
    total_h = float(df["dt_hr"].sum())
    on_h = float(on["dt_hr"].sum())
    stats = {"模擬時數 h": round(total_h, 1), "冰機運轉時數 h": round(on_h, 1)}
    if on.empty:
        out.append(Check("warn", G, "冰機有沒有運轉", "模擬期間冰機都沒有負載。",
                         "檢查建築的空調排程、冰機運轉排程（PlantEquipmentOperation）、或換一段比較熱的日期。"))
        return {"checks": out, "stats": stats, "on": on}

    f, m = unit.fields, cs.model
    # ---------------- 抽樣驗算（全部運轉時間步都算）
    sp = _setpoint(on)
    on["setpoint_c"] = sp
    cond = on["cw_in_c"]
    on["my_capft"] = m.capft.eval(sp.fillna(on["chw_out_c"]).to_numpy(), cond.to_numpy())
    on["my_eirft"] = m.eirft.eval(on["chw_out_c"].to_numpy(), cond.to_numpy())
    on["my_eirfplr"] = m.eirfplr.eval(on["chiller_plr"].to_numpy())
    cyc = on["chiller_cycling"].fillna(1.0)
    on["my_power_w"] = m.ref_cap_w * on["my_capft"] / m.ref_cop * on["my_eirft"] * on["my_eirfplr"] * cyc
    on["power_diff_pct"] = (on["my_power_w"] - on["chiller_power_w"]) / on["chiller_power_w"].replace(0, np.nan) * 100
    med = float(on["power_diff_pct"].abs().median())
    p95 = float(on["power_diff_pct"].abs().quantile(0.95))
    lvl = "pass" if med <= 1 else ("warn" if med <= 5 else "fail")
    out.append(Check(lvl, G, "抽樣驗算：公式重算耗電 vs EnergyPlus",
                     f"{len(on)} 個運轉時間步：差異中位數 {med:.2f}%、95 百分位 {p95:.2f}%",
                     "" if lvl == "pass" else "差很多代表 EnergyPlus 用的曲線或欄位跟系統算的不一樣（例如曲線名稱沒接上、冰機物件不是這台）。"))
    for col, mine, label in (("eplus_eirft", "my_eirft", "EIRFT"), ("eplus_eirfplr", "my_eirfplr", "EIRFPLR"),
                             ("eplus_capft", "my_capft", "CAPFT")):
        if col in on and on[col].notna().any():
            d = ((on[mine] - on[col]).abs() / on[col].abs().replace(0, np.nan) * 100).median()
            out.append(Check("pass" if d <= 0.5 else "warn", G, f"驗算：{label} 乘數", f"系統計算 vs EnergyPlus 輸出，差異中位數 {d:.3f}%"))

    # ---------------- 分布
    w = on["dt_hr"]
    def hours(mask):
        return float(w[mask].sum())
    r = unit.ranges
    lo = hours(cond < r.tcond_min - 1e-6)
    hi = hours(cond > r.tcond_max + 1e-6)
    out.append(Check("pass" if lo + hi == 0 else "warn", G, "冷卻水進水溫超出曲線範圍的時數",
                     f"低於 {r.tcond_min:g}°C：{lo:.1f} h；高於 {r.tcond_max:g}°C：{hi:.1f} h（運轉 {on_h:.1f} h）；"
                     f"實際範圍 {cond.min():.1f}～{cond.max():.1f}°C",
                     "" if lo + hi == 0 else "這些時數 EnergyPlus 會卡在邊界計算；必要時回步驟三延伸有效範圍。"))
    spv = on["setpoint_c"].fillna(on["chw_out_c"])
    lo2 = hours(spv < r.tchw_min - 1e-6)
    hi2 = hours(spv > r.tchw_max + 1e-6)
    out.append(Check("pass" if lo2 + hi2 == 0 else "warn", G, "冰水出水設定超出曲線範圍的時數",
                     f"低於 {r.tchw_min:g}°C：{lo2:.1f} h；高於 {r.tchw_max:g}°C：{hi2:.1f} h"))
    cyc_h = hours(on["chiller_cycling"].fillna(1) < 0.999)
    out.append(Check("pass" if cyc_h <= 0.1 * on_h else "warn", G, "PLR 低於最低值（開開關關）的時數",
                     f"{cyc_h:.1f} h（運轉時數的 {cyc_h / on_h * 100:.0f}%）",
                     "" if cyc_h <= 0.1 * on_h else "冰機常常負載太低。可能是建築負載遠小於冰機容量（建築檔的問題），或最低 PLR 設太高。"))
    short = on["chiller_plr"] >= f.max_plr - 1e-3
    if "setpoint_c" in on:
        short = short & (on["chw_out_c"] > on["setpoint_c"].fillna(-99) + 0.3)
    sh = hours(short)
    out.append(Check("pass" if sh == 0 else "warn", G, "能力不夠（滿載還壓不到設定溫度）的時數",
                     f"{sh:.1f} h", "" if sh == 0 else "冰水溫度壓不下來；可能是冰機太小、冷卻水太熱，或建築負載過大。"))
    cop = on["chiller_q_w"] / on["chiller_power_w"].replace(0, np.nan)
    stats.update({"COP 中位數": round(float(cop.median()), 2), "COP 5%": round(float(cop.quantile(0.05)), 2),
                  "COP 95%": round(float(cop.quantile(0.95)), 2), "COP 最大": round(float(cop.max()), 2),
                  "冷卻水進水 最低 °C": round(float(cond.min()), 1), "冷卻水進水 最高 °C": round(float(cond.max()), 1),
                  "PLR 中位數": round(float(on["chiller_plr"].median()), 2)})
    big = hours(cop > 20)
    out.append(Check("pass" if big == 0 else "fail", G, "COP 量級",
                     f"中位數 {cop.median():.2f}，95 百分位 {cop.quantile(0.95):.2f}，最大 {cop.max():.2f}；COP > 20 的時數 {big:.1f} h",
                     "" if big == 0 else "COP 超過 20 通常是外插或低負載曲線出問題。"))
    if cond.max() > 36:
        out.append(Check("warn", G, "冷卻水溫偏高", f"冷卻水進水最高 {cond.max():.1f}°C",
                         "可能是冷卻水塔容量不夠（建築檔的冷卻水塔太小）。"))

    return {"checks": out, "stats": stats, "on": on}


def load_timeseries(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)
