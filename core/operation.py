"""
多台冰機的負載分配：照 EnergyPlus 原始碼（PlantCondLoopOperation.cc）的規則重算一次，
用在步驟 4 的說明表格（讓使用者用自己的冰機看到每種方式怎麼分），以及測試用的假 EnergyPlus。

EnergyPlus 分兩層：
  第一層：負載區間（PlantEquipmentOperation:CoolingLoad）。每個時間步看冰水迴路負載落在哪個區間，
          就用那個區間的設備清單；沒有緩衝區間，區間重疊時用排在前面的，負載超過最後一個區間上限時，
          照樣用最後一個區間的清單，但總出力被限制在上限。
  第二層：清單裡的冰機怎麼分（PlantLoop 的 Load Distribution Scheme）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

SMALL = 1e-6

# 方式 → (一句話, 白話說明)
SCHEMES: Dict[str, Tuple[str, str]] = {
    "SequentialUniformPLR": (
        "依序加機，開著的負載率一樣",
        "照清單順序加機：開著的冰機總能力不夠才開下一台；開著的冰機用同一個負載率分擔。"
        "最接近一般群控「不夠才加機、運轉中平均分配」的做法，不會出現某一台負載率特別低。"),
    "SequentialLoad": (
        "依序滿載",
        "照清單順序，前一台開到滿載（最大負載率）才開下一台，最後一台分到剩下的負載。"
        "最後一台常常負載率很低，低於最低負載率時 EnergyPlus 會算成開開停停。這是 EnergyPlus 的預設值。"),
    "Optimal": (
        "依序開到最佳負載率，不夠再平均加",
        "照清單順序把每台開到「最佳負載率」（步驟 3 的 Optimum Part Load Ratio），"
        "全部都到最佳負載率還不夠時，剩下的平均加到每台。最佳負載率是 1.0 時，結果跟依序滿載一樣。"),
    "UniformLoad": (
        "每台分一樣多的 kW",
        "清單裡的冰機全部開，每台分到一樣多的冷量（kW），某台滿載了再把剩下的依序加給其他台。"
        "大小不同的冰機，小台的負載率會比大台高很多。"),
    "UniformPLR": (
        "全部開，負載率一樣",
        "清單裡的冰機全部開，用同一個負載率分擔。負載太低、全部開會低於最低負載率時，"
        "會從清單最後面開始少開幾台。"),
}


@dataclass
class Machine:
    name: str
    cap_kw: float
    min_plr: float = 0.0
    max_plr: float = 1.0
    opt_plr: float = 1.0

    @property
    def max_kw(self) -> float:
        return self.cap_kw * self.max_plr

    @property
    def min_kw(self) -> float:
        return self.cap_kw * self.min_plr

    @property
    def opt_kw(self) -> float:
        return self.cap_kw * self.opt_plr


def distribute(load_kw: float, machines: Sequence[Machine], scheme: str) -> Dict[str, float]:
    """一個時間步、一份設備清單內的分配（kW）。照 EnergyPlus 的步驟寫。"""
    out = {m.name: 0.0 for m in machines}
    rem = abs(load_kw)
    if rem < SMALL or not machines:
        return out
    if scheme == "Optimal":
        for m in machines:                                   # 1. 依序開到最佳負載
            x = min(m.opt_kw, rem) if m.opt_kw > 0 else rem
            out[m.name] = x
            rem -= x
        if rem > SMALL:                                      # 2. 剩下的平均加
            d = rem / len(machines)
            for m in machines:
                new = min(m.max_kw, out[m.name] + d)
                rem -= new - out[m.name]
                out[m.name] = new
        if rem > SMALL:                                      # 3. 還有剩就找有餘裕的
            for m in machines:
                x = min(rem, m.max_kw - out[m.name])
                out[m.name] += x
                rem -= x
    elif scheme == "SequentialLoad":
        for m in machines:
            x = min(m.max_kw, rem)
            out[m.name] = x
            rem -= x
    elif scheme == "UniformLoad":
        each = rem / len(machines)
        for m in machines:
            x = min(m.max_kw, each)
            out[m.name] = x
            rem -= x
        if rem > SMALL:
            for m in machines:
                x = min(m.max_kw - out[m.name], rem)
                out[m.name] += x
                rem -= x
    elif scheme == "UniformPLR":
        acc, cap, lm = [], 0.0, 0.0
        for m in machines:
            cap += m.max_kw
            lm = max(lm, m.min_kw / m.max_kw if m.max_kw else 0.0)
            acc.append((cap, lm))
        cap = acc[0][0]
        for i in range(len(acc) - 1, -1, -1):              # 從全部開往回減，直到每台都在最低負載率以上
            cap = acc[i][0]
            if i == 0 or rem >= acc[i][1] * acc[i][0]:
                break
        plr = min(1.0, rem / cap) if cap > 0 else 0.0
        for m in machines:
            x = min(rem, plr * m.max_kw)
            out[m.name] = x
            rem -= x
    elif scheme == "SequentialUniformPLR":
        cap = 0.0
        for m in machines:                                  # 依序加機，直到總能力夠
            cap += m.max_kw
            if rem <= cap:
                break
        plr = min(1.0, rem / cap) if cap > 0 else 0.0
        for m in machines:
            x = min(rem, plr * m.max_kw)
            out[m.name] = x
            rem -= x
    else:
        raise ValueError(f"不認得的分配方式：{scheme}")
    return out


def pick_stage(load_kw: float, uppers: List[Optional[float]]) -> int:
    """第一層：負載落在哪個區間（區間首尾相接，最後一個沒有上限）。回傳區間索引。"""
    for i, up in enumerate(uppers):
        if up is None or abs(load_kw) <= up:
            return i
    return len(uppers) - 1


def dispatch(load_kw: float, stages: List[Tuple[Optional[float], List[str]]], machines: Dict[str, Machine],
             scheme: str) -> Dict[str, float]:
    """兩層一起：先挑區間，再在那個區間的清單裡分配。"""
    i = pick_stage(load_kw, [s[0] for s in stages])
    names = stages[i][1]
    res = {n: 0.0 for n in machines}
    res.update(distribute(load_kw, [machines[n] for n in names if n in machines], scheme))
    return res
