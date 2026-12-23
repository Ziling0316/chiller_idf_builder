"""
步驟二：從範例冰機裡挑出最接近使用者冰機的幾台。

挑選規則（依使用者需求）：
1. 壓縮機種類、容量調節方式要一樣（例如「離心式 + 變頻」）——預設當作篩選條件
2. 額定能力、額定 COP 越接近越好
3. 參考條件（冰水出水溫、冷卻水進水溫）越接近使用者的額定條件越好

差異分數 = w能力 × |能力差| ÷ 使用者能力
        + wCOP × |COP 差| ÷ 使用者 COP
        + w冰水 × |冰水溫差| ÷ 溫度尺度
        + w冷卻水 × |冷卻水溫差| ÷ 溫度尺度
分數越小越接近。溫度尺度預設 2°C：溫差 1°C 等同能力差 50%。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from .curves import ChillerModel, renormalize
from .dataset import COMPRESSOR_ZH, UNLOADING_ZH, ExampleChiller
from .spec import UserChiller


@dataclass
class Weights:
    cap: float = 1.0
    cop: float = 1.0
    tchw: float = 1.0
    tcond: float = 1.0
    temp_scale: float = 2.0


def iplv_shape_error(ex: ExampleChiller, user: UserChiller) -> float:
    """
    參考用：範例冰機「原本的三條曲線」縮放到使用者額定點後，重現 IPLV 部分負載點的均方根誤差（%）。
    只是讓使用者知道範例的部分負載形狀跟自己的冰機差多少；步驟三會用 IPLV 重擬 EIRFPLR。
    """
    pts = [p for p in user.iplv_points() if p.load_pct < 99.5]
    if not pts or not user.power_kw:
        return float("nan")
    cap = renormalize(ex.capft, user.chw_supply, user.cw_in, "c").curve_after
    eir = renormalize(ex.eirft, user.chw_supply, user.cw_in, "e").curve_after
    m = ChillerModel(ref_cap_w=user.cap_kw * 1000, ref_cop=user.cop, capft=cap, eirft=eir,
                     eirfplr=ex.eirfplr.scaled(ex.eirfplr.eval(1.0)), min_plr=ex.min_plr,
                     max_plr=max(ex.max_plr, 1.0), min_unload=ex.min_unload)
    errs = []
    for p in pts:
        r = m.power(p.cap_kw * 1000, p.tchw, p.tcond)
        errs.append((r["power_w"] / 1000 - p.power_kw) / p.power_kw * 100)
    return float(np.sqrt(np.mean(np.square(errs))))


def rank_examples(user: UserChiller, examples: List[ExampleChiller], w: Weights = Weights(),
                  same_compressor: bool = True, same_unloading: bool = True) -> pd.DataFrame:
    rows: List[Dict] = []
    for ex in examples:
        if same_compressor and ex.compressor.lower() != user.compressor.lower():
            continue
        if same_unloading and ex.unloading != user.unloading:
            continue
        cap_diff = abs(ex.ref_cap_kw - user.cap_kw) / user.cap_kw if (ex.ref_cap_kw and user.cap_kw) else 1.0
        cop_diff = abs(ex.ref_cop - user.cop) / user.cop if user.cop else 1.0
        tchw_diff = abs(ex.ref_tchw - user.chw_supply)
        tcond_diff = abs(ex.ref_tcond - user.cw_in)
        score = (w.cap * cap_diff + w.cop * cop_diff +
                 w.tchw * tchw_diff / w.temp_scale + w.tcond * tcond_diff / w.temp_scale)
        c = ex.capft
        covers_tchw = (c.xmin is None or c.xmin <= user.op_tchw_min) and (c.xmax is None or c.xmax >= user.op_tchw_max)
        covers_tcond = (c.ymin is None or c.ymin <= user.op_tcond_min) and (c.ymax is None or c.ymax >= user.op_tcond_max)
        ref_inside = ((c.xmin or -99) <= user.chw_supply <= (c.xmax or 99)) and ((c.ymin or -99) <= user.cw_in <= (c.ymax or 99))
        rows.append({
            "範例冰機": ex.name,
            "壓縮機": COMPRESSOR_ZH.get(ex.compressor, ex.compressor),
            "容量調節": UNLOADING_ZH.get(ex.unloading, ex.unloading),
            "參考能力 kW": None if ex.ref_cap_kw is None else round(ex.ref_cap_kw, 1),
            "參考 COP": round(ex.ref_cop, 2),
            "參考冰水出水 °C": round(ex.ref_tchw, 2),
            "參考冷卻水進水 °C": round(ex.ref_tcond, 2),
            "冰水溫有效範圍 °C": f"{c.xmin:g} – {c.xmax:g}" if c.xmin is not None else "—",
            "冷卻水溫有效範圍 °C": f"{c.ymin:g} – {c.ymax:g}" if c.ymin is not None else "—",
            "PLR 有效範圍": f"{ex.eirfplr.xmin:g} – {ex.eirfplr.xmax:g}" if ex.eirfplr.xmin is not None else "—",
            "涵蓋冰水操作範圍": covers_tchw,
            "涵蓋冷卻水操作範圍": covers_tcond,
            "額定點在範圍內": ref_inside,
            "能力差 %": round(cap_diff * 100, 1),
            "COP 差 %": round(cop_diff * 100, 1),
            "冰水溫差 °C": round(tchw_diff, 2),
            "冷卻水溫差 °C": round(tcond_diff, 2),
            "差異分數": round(score, 3),
            "原始曲線 IPLV 誤差 %": round(iplv_shape_error(ex, user), 1),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["差異分數", "範例冰機"]).reset_index(drop=True)
    df.insert(0, "排名", range(1, len(df) + 1))
    order = ["排名", "範例冰機", "差異分數", "參考 COP", "參考冰水出水 °C", "參考冷卻水進水 °C",
             "冰水溫有效範圍 °C", "冷卻水溫有效範圍 °C", "PLR 有效範圍", "額定點在範圍內",
             "涵蓋冰水操作範圍", "涵蓋冷卻水操作範圍", "參考能力 kW", "能力差 %", "COP 差 %",
             "冰水溫差 °C", "冷卻水溫差 °C", "原始曲線 IPLV 誤差 %", "壓縮機", "容量調節"]
    return df[order]
