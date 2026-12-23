"""
從 EPW 氣象檔算冷卻水塔的建議設計濕球溫度。

EPW 沒有直接給濕球溫度，用乾球溫度、露點溫度、大氣壓力，以濕空氣的熱力關係反算（逐時），
再取全年逐時濕球溫度「只有 0.4% 的時數比它高」的值（約 35 小時），這是 ASHRAE 氣候設計資料裡
給冷卻水塔選用的設計濕球條件。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def _psat(t_c):
    """飽和水蒸氣壓 Pa（Magnus 公式，水面）。"""
    return 610.94 * np.exp(17.625 * t_c / (t_c + 243.04))


def wetbulb(t_db, t_dp, p_pa):
    """乾球、露點（°C）與大氣壓力（Pa）→ 濕球溫度（°C）。用二分法解 ASHRAE 的濕球關係式。"""
    t_db, t_dp, p_pa = (np.asarray(x, dtype=float) for x in (t_db, t_dp, p_pa))
    pw = _psat(t_dp)
    w = 0.621945 * pw / (p_pa - pw)                       # 實際的絕對濕度 kg/kg
    lo, hi = np.minimum(t_dp, t_db), t_db.copy()
    for _ in range(50):
        mid = (lo + hi) / 2
        ps = _psat(mid)
        ws = 0.621945 * ps / (p_pa - ps)
        w_mid = ((2501 - 2.326 * mid) * ws - 1.006 * (t_db - mid)) / (2501 + 1.86 * t_db - 4.186 * mid)
        too_high = w_mid > w                               # 假設的濕球太高 → 往下找
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    return (lo + hi) / 2


def read_epw(path: str | Path):
    """回傳 (乾球, 露點, 大氣壓力) 三個陣列；缺值（99.9、999999）會去掉。"""
    db, dp, pr = [], [], []
    with open(path, encoding="latin-1") as f:
        for i, line in enumerate(f):
            if i < 8:
                continue
            x = line.split(",")
            if len(x) < 10:
                continue
            try:
                a, b, c = float(x[6]), float(x[7]), float(x[9])
            except ValueError:
                continue
            if a >= 99.9 or b >= 99.9 or c >= 999999 or c <= 0:
                continue
            db.append(a)
            dp.append(b)
            pr.append(c)
    return np.array(db), np.array(dp), np.array(pr)


def design_wetbulb(path: str | Path, exceed_pct: float = 0.4) -> Optional[dict]:
    """
    全年逐時濕球溫度中，只有 exceed_pct% 的時數比它高的值。資料不夠（少於 24 小時）回傳 None。
    回傳 {"wetbulb": °C, "hours": 有效時數, "max": 最高濕球}
    """
    try:
        db, dp, pr = read_epw(path)
    except OSError:
        return None
    if len(db) < 24:
        return None
    wb = wetbulb(db, dp, pr)
    return {"wetbulb": float(np.percentile(wb, 100 - exceed_pct)), "hours": int(len(wb)), "max": float(wb.max())}
