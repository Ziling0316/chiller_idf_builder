"""
步驟六之一：跑模擬前的數值檢查。

每一項檢查回傳 Check(level, group, item, detail, advice)：
  level = "pass"（通過）/ "warn"（要注意）/ "fail"（要修正，不然模擬會錯或結果不可信）/ "info"（提醒）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .curves import EIRFPLR_BUMP_TOL, Curve, eirfplr_shape, reproduce_iplv, iplv_value
from .dataset import ExampleChiller
from .idf import IDFDocument, as_float, is_auto, version_major_minor
from .pipeline import CurveSet, effective_pumps
from .spec import LPM_TO_M3S, M_AQ_TO_PA, ProjectConfig, pump_power_w
from .topology import PUMP_TYPES, Topology

CP_WATER = 4.186      # kJ/kg·K
RHO_WATER = 0.999     # kg/L


@dataclass
class Check:
    level: str
    group: str
    item: str
    detail: str
    advice: str = ""


def _lvl(err: float, ok: float, warn: float) -> str:
    a = abs(err)
    return "pass" if a <= ok else ("warn" if a <= warn else "fail")


# ====================================================================== 步驟一：輸入資料
def _u(c):
    """ProjectConfig 取目前編輯的冰機；ChillerUnit 直接用。"""
    return c.unit if hasattr(c, "units") else c


def check_inputs(cfg) -> List[Check]:
    """一台冰機的輸入資料檢查（cfg 可以是 ProjectConfig 或 ChillerUnit）。"""
    cfg = _u(cfg)
    u = cfg.user
    G = "輸入資料"
    out: List[Check] = []
    if u.cooling_type != "水冷式":
        out.append(Check("fail", G, "冷卻方式", "EnergyPlus 範例冰機資料集只有水冷式冰機。",
                         "氣冷式冰機要改用其他範例檔或原廠曲線，這個系統目前不支援。"))
    if u.cap_kw <= 0 or u.power_kw <= 0:
        out.append(Check("fail", G, "額定能力與耗電", "額定能力和額定耗電都要大於 0。"))
        return out
    cop = u.cop
    lvl = "fail" if (cop <= 1 or cop > 15) else ("warn" if (cop < 3 or cop > 10) else "pass")
    out.append(Check(lvl, G, "額定 COP", f"{u.cap_kw:g} ÷ {u.power_kw:g} = {cop:.3f}",
                     "" if lvl == "pass" else "水冷離心機額定 COP 通常在 4.5～8 之間，請確認能力和耗電有沒有抄錯單位。"))
    if u.chw_lpm > 0:
        q = u.chw_lpm / 60 * RHO_WATER * CP_WATER * (u.chw_return - u.chw_supply)
        err = (q - u.cap_kw) / u.cap_kw * 100
        out.append(Check(_lvl(err, 5, 12), G, "冰水量 × 溫差 ≈ 額定能力",
                         f"{u.chw_lpm:g} LPM × ({u.chw_return:g}−{u.chw_supply:g})°C → {q:.1f} kW，與額定 {u.cap_kw:g} kW 差 {err:+.1f}%",
                         "差很多通常代表水量、水溫或能力抄錯。"))
    else:
        out.append(Check("fail", G, "冰水量", "冰水量沒有填。"))
    if u.cw_lpm > 0:
        q = u.cw_lpm / 60 * RHO_WATER * CP_WATER * (u.cw_out - u.cw_in)
        rej = u.cap_kw + u.power_kw
        err = (q - rej) / rej * 100
        out.append(Check(_lvl(err, 10, 20), G, "冷卻水量 × 溫差 ≈ 冷凍能力 + 耗電",
                         f"{u.cw_lpm:g} LPM × ({u.cw_out:g}−{u.cw_in:g})°C → {q:.1f} kW，與排熱 {rej:.1f} kW 差 {err:+.1f}%",
                         "冷凝器要排掉的熱 = 冷凍能力 + 壓縮機耗電。"))
    else:
        out.append(Check("fail", G, "冷卻水量", "冷卻水量沒有填。"))
    pts = u.iplv_points()
    if len(pts) < 3:
        out.append(Check("warn", G, "IPLV 點數", f"只有 {len(pts)} 點，部分負載曲線會沿用範例冰機的形狀。",
                         "送審資料的 IPLV 表通常有 100/75/50/25% 四點。"))
    else:
        full = [p for p in pts if p.load_pct >= 99.5]
        if not full:
            out.append(Check("warn", G, "IPLV 滿載點", "IPLV 裡沒有 100% 負載點。"))
        else:
            p = full[0]
            ok = abs(p.cap_kw - u.cap_kw) / u.cap_kw < 0.01 and abs(p.power_kw - u.power_kw) / u.power_kw < 0.01
            out.append(Check("pass" if ok else "warn", G, "IPLV 滿載點 = 額定點",
                             f"IPLV 100%：{p.cap_kw:g} kW / {p.power_kw:g} kW；額定：{u.cap_kw:g} kW / {u.power_kw:g} kW",
                             "" if ok else "兩者應該一樣，請確認。"))
        if len(pts) == 4:
            cops = [p.cap_kw / p.power_kw for p in sorted(pts, key=lambda p: -p.load_pct)]
            out.append(Check("info", G, "IPLV 值", f"0.01A + 0.42B + 0.45C + 0.12D = {iplv_value(cops):.2f}",
                             "可以跟送審資料上的 IPLV 數字比對，確認四點沒有抄錯。"))
        temps = sorted({round(p.tcond, 1) for p in pts if p.load_pct < 99.5})
        if len(temps) == 1 and abs(temps[0] - u.cw_in) < 0.1:
            out.append(Check("warn", G, "IPLV 冷卻水溫", "部分負載點的冷卻水進水溫都跟額定一樣。",
                             "CNS 12575 表 4 規定 75/50/25% 的冷卻水進水溫是 24/19/19°C；如果文件是照標準測的，請改成這些溫度。"))
    if u.motor == "開放式" and not 0 < u.heat_to_condenser < 1:
        out.append(Check("warn", G, "壓縮機耗電排進冷卻水的比例",
                         f"開放式馬達填的是 {u.heat_to_condenser:g}，應該介於 0 和 1 之間。",
                         "開放式馬達有一部分熱留在機房，通常約等於馬達效率（0.9～0.97）。"))
    return out


# ====================================================================== 步驟三：曲線
def _grid(c: Curve, step=0.5):
    xs = np.arange(c.xmin, c.xmax + 1e-9, step)
    ys = np.arange(c.ymin, c.ymax + 1e-9, step)
    return xs, ys


def check_curves(cfg, cs: CurveSet, ex: ExampleChiller) -> List[Check]:
    cfg = _u(cfg)
    G = "曲線"
    f, r, u = cfg.fields, cfg.ranges, cfg.user
    out: List[Check] = []
    cap, eir, plr = cs.capft.curve_after, cs.eirft.curve_after, cs.eirfplr_curve

    # 1. 歸一
    v1, v2, v3 = cap.eval(f.ref_tchw, f.ref_tcond), eir.eval(f.ref_tchw, f.ref_tcond), plr.eval(1.0)
    out.append(Check(_lvl(v1 - 1, 1e-3, 1e-2), G, "歸一：CAPFT(額定點) = 1", f"CAPFT({f.ref_tchw:g}, {f.ref_tcond:g}) = {v1:.4f}"))
    out.append(Check(_lvl(v2 - 1, 1e-3, 1e-2), G, "歸一：EIRFT(額定點) = 1", f"EIRFT({f.ref_tchw:g}, {f.ref_tcond:g}) = {v2:.4f}"))
    out.append(Check(_lvl(v3 - 1, 0.01, 0.03), G, "歸一：EIRFPLR(1.0) ≈ 1", f"EIRFPLR(1.0) = {v3:.4f}",
                     "不等於 1 時，滿載耗電會跟銘牌不同；可以勾選「強制滿載點 = 1」。"))
    if not cs.capft.ref_inside_range:
        out.append(Check("warn", G, "額定點在曲線有效範圍內",
                         f"額定點（{f.ref_tchw:g}°C, {f.ref_tcond:g}°C）不在有效範圍內，EnergyPlus 會卡在邊界計算。",
                         "把有效範圍延伸到包含額定點。"))

    # 2. 有效範圍：有沒有延伸、有沒有涵蓋操作範圍
    o = ex.capft
    ext = []
    if r.tchw_min < o.xmin - 1e-6: ext.append(f"冰水下限 {o.xmin:g}→{r.tchw_min:g}")
    if r.tchw_max > o.xmax + 1e-6: ext.append(f"冰水上限 {o.xmax:g}→{r.tchw_max:g}")
    if r.tcond_min < o.ymin - 1e-6: ext.append(f"冷卻水下限 {o.ymin:g}→{r.tcond_min:g}")
    if r.tcond_max > o.ymax + 1e-6: ext.append(f"冷卻水上限 {o.ymax:g}→{r.tcond_max:g}")
    if ext:
        out.append(Check("warn", G, "有效範圍有延伸（外插）", "、".join(ext),
                         "延伸的區域沒有原廠數據支撐，請看下面的趨勢檢查，只延伸需要的那幾度。"))
    else:
        out.append(Check("pass", G, "有效範圍沒有外插", "使用範例冰機原本的有效範圍。"))
    miss = []
    if u.op_tchw_min < r.tchw_min - 1e-6 or u.op_tchw_max > r.tchw_max + 1e-6:
        miss.append(f"冰水操作範圍 {u.op_tchw_min:g}–{u.op_tchw_max:g}°C 超出 {r.tchw_min:g}–{r.tchw_max:g}°C")
    if u.op_tcond_min < r.tcond_min - 1e-6 or u.op_tcond_max > r.tcond_max + 1e-6:
        miss.append(f"冷卻水操作範圍 {u.op_tcond_min:g}–{u.op_tcond_max:g}°C 超出 {r.tcond_min:g}–{r.tcond_max:g}°C")
    out.append(Check("warn" if miss else "pass", G, "有效範圍涵蓋操作範圍", "；".join(miss) or "操作範圍都在有效範圍內。",
                     "超出的部分 EnergyPlus 會卡在邊界計算，那段溫度的效率變化會消失。" if miss else ""))

    # 3. 趨勢
    xs, ys = _grid(cap)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    E = eir.eval(X, Y, clamp=False)
    C = cap.eval(X, Y, clamp=False)
    if np.any(E <= 0) or np.any(C <= 0):
        out.append(Check("fail", G, "曲線輸出為正", "有效範圍內有曲線值 ≤ 0，EnergyPlus 會把它當 0（冰機不耗電或沒有能力）。"))
    dEy = np.diff(E, axis=1)
    bad = int(np.sum(dEy <= 0))
    out.append(Check("pass" if bad == 0 else "warn", G, "EIRFT：冷卻水越熱越費電",
                     "整個有效範圍都成立" if bad == 0 else
                     f"有 {bad} 個格點冷卻水升高時 EIRFT 反而下降（最低出現在冷卻水 {ys[np.argwhere(dEy <= 0)[0][1]]:.1f}°C 附近）",
                     "" if bad == 0 else "多半發生在冷卻水溫很低的區域；如果是延伸出來的區域，請縮小範圍。"))
    dEx = np.diff(E, axis=0)
    bad = int(np.sum(dEx >= 0))
    out.append(Check("pass" if bad == 0 else "warn", G, "EIRFT：冰水溫度調高越省電",
                     "整個有效範圍都成立" if bad == 0 else f"有 {bad} 個格點冰水升高時 EIRFT 反而上升"))
    rise = (C[:, 1:] - C[:, :-1]) / C[:, :-1]
    worst = float(rise.max())
    if worst <= 0.0005:
        out.append(Check("pass", G, "CAPFT：冷卻水越熱，能力持平或下降", "整個有效範圍都成立"))
    else:
        out.append(Check("pass" if worst <= 0.005 else "warn", G, "CAPFT：冷卻水越熱，能力持平或下降",
                         f"冷卻水升高 0.5°C 時能力最多上升 {worst * 100:.2f}%",
                         "低冷卻水溫區小幅上升（每 0.5°C 不到 0.5%）是很多離心機曲線的特性，可以接受；"
                         "幅度大的話多半是範圍延伸過頭。"))

    # 4. 部分負載曲線
    lo = max(plr.xmin if plr.xmin is not None else 0.0, f.min_unload)
    p = np.linspace(lo, plr.xmax if plr.xmax is not None else 1.0, 81)
    fp = plr.eval(p, clamp=False)
    if np.any(fp <= 0):
        out.append(Check("fail", G, "EIRFPLR 為正", "部分負載曲線在有效範圍內出現 ≤ 0 的值。"))
    sh = eirfplr_shape(plr, lo, float(p[-1]))
    lvl = "pass" if sh["drop"] <= 1e-4 else ("pass" if sh["drop"] <= EIRFPLR_BUMP_TOL else "fail")
    out.append(Check(lvl, G, f"EIRFPLR 在 {lo:.2f}～{p[-1]:.2f} 負載越大耗電越多",
                     "一路上升" if sh["drop"] <= 1e-4 else
                     (f"有一段 {sh['drop'] * 100:.1f}% 的小起伏，在容許的 {EIRFPLR_BUMP_TOL * 100:g}% 以內" if lvl == "pass"
                      else f"負載變大時耗電比最多回落 {sh['drop'] * 100:.1f}%，曲線形狀不合理。"),
                     "" if lvl == "pass" else "請檢查 IPLV 四點的能力與耗電有沒有抄錯。"))
    ratio = p / fp
    rmax = float(ratio.max())
    out.append(Check("pass" if rmax <= 2.0 else ("warn" if rmax <= 3.0 else "fail"), G, "低負載 COP 不暴衝",
                     f"同樣水溫下，部分負載 COP 最高是額定 COP 的 {rmax:.2f} 倍（PLR {p[int(ratio.argmax())]:.2f}）",
                     "" if rmax <= 2.0 else "低負載 COP 太高，通常是曲線外插或 IPLV 低負載點的冷卻水溫沒有扣掉。"))
    if cs.eirfplr is not None and cs.eirfplr.rows:
        low = min(cs.eirfplr.rows, key=lambda r_: r_["plr"])
        ok = f.min_unload <= low["plr"] + 1e-9
        out.append(Check("pass" if ok else "warn", G, "最低卸載比例 ≤ IPLV 最低點",
                         f"最低卸載比例 {f.min_unload:g}；IPLV 最低點 {low['label']}：文件負載 {low['load_pct']:g}%，"
                         f"EnergyPlus 眼中的 PLR {low['plr']:.3f}（負載 ÷ 該點水溫下的可用能力）",
                         "" if ok else
                         f"送審資料在 PLR {low['plr']:.3f} 還有量到耗電，表示冰機降得到這麼低，但最低卸載比例設得比它高，"
                         f"EnergyPlus 會把這一點當成熱氣旁通。系統已經把這一點放在 {f.min_unload:g} 擬合，耗電照樣對得上；"
                         f"除非原廠說這個負載真的會開熱氣旁通，不然建議把最低卸載比例調到 {low['plr']:.2f} 以下。"))
    if f.min_unload < f.min_plr - 1e-9 or f.min_unload > f.max_plr + 1e-9:
        out.append(Check("fail", G, "PLR 欄位關係", "Minimum Unloading Ratio 必須介於 Minimum 與 Maximum Part Load Ratio 之間（EnergyPlus 會報錯）。"))
    if f.opt_plr > f.max_plr + 1e-9:
        out.append(Check("fail", G, "PLR 欄位關係", "Optimum Part Load Ratio 不能大於 Maximum Part Load Ratio。"))
    if plr.xmax is not None and plr.xmax < f.max_plr - 1e-9:
        out.append(Check("warn", G, "EIRFPLR 範圍涵蓋 PLR 欄位",
                         f"EIRFPLR 有效範圍上限 {plr.xmax:g}，最高負載比例 {f.max_plr:g}", "範圍外會卡在邊界。"))
    if plr.xmin is not None and plr.xmin > f.min_unload + 1e-9:
        out.append(Check("info", G, "EIRFPLR 範圍下限",
                         f"EIRFPLR 有效範圍從 {plr.xmin:g} 開始，最低卸載比例 {f.min_unload:g}：PLR 在 {f.min_unload:g}～{plr.xmin:g} 之間時，"
                         f"EnergyPlus 用 PLR {plr.xmin:g} 的耗電比（耗電不再往下降）。曲線往下延伸會轉彎，所以系統沒有延伸。"))

    # 5. 重現 IPLV 四點
    pts = u.iplv_points()
    if pts:
        for r_ in reproduce_iplv(cs.model, pts):
            out.append(Check(_lvl(r_["err_pct"], 5, 15), G, f"重現 IPLV：{r_['label']}",
                             f"冰水 {next(p.tchw for p in pts if p.label == r_['label']):g}°C、冷卻水 "
                             f"{next(p.tcond for p in pts if p.label == r_['label']):g}°C：文件 {r_['power_doc_kw']:.2f} kW、"
                             f"模型 {r_['power_model_kw']:.2f} kW（{r_['err_pct']:+.1f}%）",
                             "" if abs(r_["err_pct"]) <= 5 else _iplv_advice(f, r_)))
    for n in cs.notes:
        out.append(Check("info", G, "說明", n))
    return out


def _iplv_advice(f, r_) -> str:
    """IPLV 點重現誤差大時的建議（依原因）。"""
    if f.eirfplr_form == "quadratic":
        return ("扣掉水溫影響後的點不是「負載越大耗電越多」，系統只能用二次式取最接近的平滑曲線，4 個點不一定都能貼合。"
                "請檢查 IPLV 資料，或改選範例冰機（溫度曲線可能不適合這台冰機）。")
    if r_.get("plr", 1) <= f.min_unload + 1e-9 and f.min_plr > 0:
        return (f"這一點在 EnergyPlus 眼中的負載比例低於最低運轉比例 {f.min_plr:g}，會用開開停停的時間比例計算。"
                "如果原廠沒有說這個負載會開開停停，請把最低運轉比例調低。")
    return "請檢查 IPLV 的水溫、能力與耗電有沒有抄錯。"


# ====================================================================== 步驟五：泵浦、冷卻水塔與建築一致性
# 冰水盤管的設計水量欄位（盤管型式 → 欄位名稱）
COIL_FLOW_FIELDS = {"coil:cooling:water": "Design Water Flow Rate",
                    "coil:cooling:water:detailedgeometry": "Maximum Water Flow Rate"}
COIL_RATIO_LOW, COIL_RATIO_HIGH = 0.5, 2.0


def check_coil_flow(cfg: ProjectConfig, doc: IDFDocument, topo: Topology) -> List[Check]:
    """建築裡寫死的冰水盤管設計水量加總，跟冰機額定冰水量加總比較。"""
    B = "建築檔"
    if topo.chw_loop is None:
        return []
    total = sum(u.user.chw_m3s for u in cfg.units)
    fixed, auto = [], []
    for c in topo.chw_loop.demand_components:
        fld = COIL_FLOW_FIELDS.get(c.type.lower())
        if not fld:
            continue
        o = doc.find_by_name(c.name, [c.type])
        if o is None:
            continue
        v = doc.get_field(o, fld)
        (auto if is_auto(v) else fixed).append((c.name, as_float(v) or 0.0))
    if not fixed and not auto:
        return []
    if not fixed:
        return [Check("pass", B, "冰水盤管設計水量",
                      f"{len(auto)} 個盤管都是 autosize，由 EnergyPlus 依冰水迴路的設計條件計算。")]
    lpm = sum(v for _, v in fixed) / LPM_TO_M3S
    tot_lpm = total / LPM_TO_M3S
    if auto:
        return [Check("info", B, "冰水盤管設計水量",
                      f"寫死的 {len(fixed)} 個盤管合計 {lpm:,.0f} LPM，另有 {len(auto)} 個是 autosize，"
                      f"沒辦法完整跟冰機額定冰水量 {tot_lpm:,.0f} LPM 比較。")]
    if not total:
        return []
    ratio = lpm / tot_lpm
    lvl = "pass" if COIL_RATIO_LOW <= ratio <= COIL_RATIO_HIGH else "warn"
    advice = ""
    if ratio < COIL_RATIO_LOW:
        advice = ("盤管要的水比冰機額定水量少很多：冰機會一直在小溫差、低負載下運轉，到不了額定點。"
                  "先看步驟 0 的建築負載跟冰機總能力是否匹配；若匹配，可能是盤管的設計水溫跟冰機不同。")
    elif ratio > COIL_RATIO_HIGH:
        advice = ("盤管要的水比冰機額定水量多很多：尖峰時盤管分不到足夠的水，室內溫度可能壓不下來。"
                  "請確認冰機台數、冰機水量或冰水泵流量。")
    return [Check(lvl, B, "冰水盤管設計水量 ≈ 冰機額定冰水量",
                  f"{len(fixed)} 個盤管合計 {lpm:,.0f} LPM ÷ 冰機額定冰水量合計 {tot_lpm:,.0f} LPM = {ratio:.2f} 倍"
                  f"（{COIL_RATIO_LOW:g}～{COIL_RATIO_HIGH:g} 倍算正常；各盤管尖峰不同時發生，加總通常會比冰機水量大一些）",
                  advice)]


def check_towers(cfg: ProjectConfig, doc: IDFDocument, topo: Topology) -> List[Check]:
    """冷卻水塔設備表與冷卻水出水溫度控制。"""
    out: List[Check] = []
    G = "冷卻水塔"
    t = cfg.towers
    if not t.rows or t.total_flow_lpm() <= 0:
        return [Check("fail", G, "冷卻水塔設備表", "沒有填冷卻水塔的水量（步驟 6）。")]
    appr, rng = t.t_out - t.wetbulb, t.t_in - t.t_out
    lvl = "fail" if appr <= 0 or rng <= 0 else ("warn" if appr < 2 else "pass")
    out.append(Check(lvl, G, "設計條件", f"進水 {t.t_in:g}°C → 出水 {t.t_out:g}°C（溫差 {rng:g}°C），濕球 {t.wetbulb:g}°C，接近溫度 {appr:g}°C",
                     {"fail": "出水溫度要高於濕球、進水溫度要高於出水溫度，不然 EnergyPlus 算不出冷卻水塔大小。",
                      "warn": "接近溫度很小，算出來的冷卻水塔會很大；一般設計大約 3～5°C，請確認設備表。", "pass": ""}[lvl]))
    from .tower_ua import FREE_UA, TOWER_TYPE
    for tw in doc.all(TOWER_TYPE):
        v = as_float(doc.get_field(tw, FREE_UA))
        if v is None:
            out.append(Check("warn", G, f"{tw.name} 自然對流 UA",
                             "還是 autocalculate：EnergyPlus 的錯誤會讓它變成 −99999，模擬時風扇不開也很會散熱，"
                             "風扇和冰機耗電偏低、冰機 COP 偏高。",
                             "設定 EnergyPlus 安裝位置與氣象檔後，產生 IDF 時系統會自動填成滿速 UA × 0.1。"))
        elif v <= 0:
            out.append(Check("warn", G, f"{tw.name} 自然對流 UA", f"{v:g} W/°C，應該是正數。"))
        else:
            out.append(Check("pass", G, f"{tw.name} 自然對流 UA",
                             f"{v:,.0f} W/°C（滿速 UA × 0.1，由系統先跑一次模擬取得；避開 EnergyPlus 的 −99999 錯誤）"))
    tot_cw_lpm = sum(u.user.cw_lpm for u in cfg.units)
    ratio = t.total_flow_lpm() / tot_cw_lpm if tot_cw_lpm else 0
    ok = 0.8 <= ratio <= 1.25
    out.append(Check("pass" if ok else "warn", G, "冷卻水塔水量 ≈ 冰機冷卻水量",
                     f"冷卻水塔合計 {t.total_flow_lpm():,.0f} LPM ÷ 冰機冷卻水量合計 {tot_cw_lpm:,.0f} LPM = {ratio:.2f} 倍",
                     "" if ok else "差太多通常是設備表抄錯，或冰機冷卻水量不是現場的設計水量。"))
    need = sum(u.user.cap_kw + u.user.power_kw for u in cfg.units)
    q = t.heat_rejection_kw()
    ok = q >= 0.9 * need
    out.append(Check("pass" if ok else "warn", G, "冷卻水塔散熱量 ≥ 冰機排熱",
                     f"冷卻水塔 {q:,.0f} kW（水量 × 比熱 × 溫差）；冰機全開排熱（能力 + 耗電）{need:,.0f} kW",
                     "" if ok else "冷卻水塔散熱量不夠，最熱的時候冷卻水溫會比設計高。"))
    out.append(Check("info", G, "風扇", f"{t.total_count()} 座、{t.total_cells()} 個風扇，合計 {t.total_fan_kw():g} kW，"
                     f"變頻（最低風量 {t.min_air_ratio:g}）；寫成一座 CoolingTower:VariableSpeed:Merkel"))
    lo = max((u.ranges.tcond_min for u in cfg.units if u.ranges.tcond_min is not None), default=None)
    hi = min((u.ranges.tcond_max for u in cfg.units if u.ranges.tcond_max is not None), default=None)
    msg = f"水塔出水溫度 = 室外濕球 + {t.cw_approach:g}°C，不低於 {t.cw_min:g}°C"
    if lo is not None and t.cw_min < lo - 1e-9:
        out.append(Check("warn", G, "冷卻水出水溫度控制", msg + f"；下限低於冰機曲線的冷卻水有效範圍 {lo:g}°C",
                         f"冷卻水低於 {lo:g}°C 時 EnergyPlus 卡在邊界，那段的省電效果算不出來。"))
    else:
        out.append(Check("pass", G, "冷卻水出水溫度控制", msg))
    if hi is not None and t.t_out > hi + 1e-9:
        out.append(Check("warn", G, "設計出水溫度 vs 冰機曲線範圍",
                         f"設計出水 {t.t_out:g}°C 高於冰機曲線的冷卻水有效範圍上限 {hi:g}°C",
                         "最熱的時段冷卻水溫超出曲線範圍，EnergyPlus 卡在邊界，耗電會低估。"))
    return out


def check_primary_secondary(cfg: ProjectConfig) -> List[Check]:
    """一次／二次泵：每台冰機的一次冰水泵、冷卻水泵。"""
    out: List[Check] = []
    G = "泵浦"
    rows = []
    for u in cfg.units:
        for what, head, flow in (("一次冰水泵", u.chp_head_m, u.user.chw_m3s), ("冷卻水泵", u.cwp_head_m, u.user.cw_m3s)):
            if head is None or head <= 0:
                out.append(Check("fail", G, f"{u.name} {what}揚程", "揚程要大於 0。", "請填泵浦設備表的揚程（m）。"))
            elif head > 60:
                out.append(Check("warn", G, f"{u.name} {what}揚程", f"{head:g} m，比一般{what}高很多。",
                                 "請確認單位是公尺水柱（m），不是 kPa。"))
        rows.append(f"{u.name}：一次冰水泵 {u.user.chw_lpm:,.0f} LPM／{u.chp_head_m:g} m／"
                    f"{pump_power_w(u.user.chw_m3s, u.chp_head_m, cfg.pump_eff) / 1000:.1f} kW，"
                    f"冷卻水泵 {u.user.cw_lpm:,.0f} LPM／{u.cwp_head_m:g} m／"
                    f"{pump_power_w(u.user.cw_m3s, u.cwp_head_m, cfg.pump_eff) / 1000:.1f} kW")
    out.append(Check("info", G, "每台冰機的定速泵浦（耗電 = 水量 × 揚程 ÷ 總效率）", "；".join(rows),
                     "泵浦設備表寫的是馬達額定 kW，實際耗電通常比較低，這裡用水量和揚程算。一次冰水泵：冰機開就算這個功率。"))
    if not 0.4 <= cfg.pump_eff <= 0.95:
        out.append(Check("warn", G, "泵浦總效率", f"{cfg.pump_eff:g}", "泵浦效率 × 馬達效率通常在 0.6～0.85 之間。"))
    heads = {round(u.cwp_head_m, 3) for u in cfg.units}
    if len(heads) > 1:
        out.append(Check("info", G, "冷卻水泵合併計算",
                         "各台冷卻水泵揚程不同。EnergyPlus 裡冷卻水泵是一台變頻泵浦、耗電跟流量成正比，揚程用水量加權平均，"
                         "所以單開某一台冰機時，冷卻水泵耗電會和實際那台泵浦差幾個百分比。"))
    out.append(Check("info", G, "Chiller Flow Mode", "一次冰水泵是定速：所有冰機設成 ConstantFlow（開機時冰水量固定）。"))
    return out


def check_supply_air(cfg: ProjectConfig, doc: IDFDocument) -> List[Check]:
    """空調箱送風溫度：產生的 IDF 裡每個空調箱的送風溫度是不是都改成固定值了。"""
    from .schedules import SCHED, supply_air_managers, supply_outlet_nodes
    s = cfg.schedules
    G = "排程與溫度"
    out: List[Check] = []
    if not s.apply_sat:
        return [Check("info", G, "空調箱送風溫度", "沿用建築檔原本的設定。")]
    airloops = sorted(set(supply_outlet_nodes(doc).values()))
    if not airloops:
        return [Check("info", G, "空調箱送風溫度", "建築檔沒有空調箱（AirLoopHVAC），送風溫度設定不適用。")]
    mgrs = supply_air_managers(doc)
    done = {al for o, al in mgrs if doc.get_field(o, "Schedule Name") == SCHED["sat"]}
    miss = [al for al in airloops if al not in done]
    out.append(Check("warn" if miss else "pass", G, "空調箱送風溫度固定",
                     (f"{'、'.join(sorted(done))} 固定 {s.supply_air_c:g}°C" if done else "") +
                     (f"；找不到 {'、'.join(miss)} 送風出口的溫度設定，沿用建築檔原本的控制" if miss else ""),
                     "這些空調箱的送風溫度可能是設在盤管出口等其他節點，請檢查建築檔。" if miss else ""))
    single = sorted({al for o, al in mgrs if "SingleZone" in (o.tag or "")})
    if single:
        out.append(Check("warn", G, "原本送風溫度跟著區域負載變",
                         f"{'、'.join(single)} 原本用 SetpointManager:SingleZone（送風溫度依區域負載調整），現在固定 {s.supply_air_c:g}°C。",
                         "定風量又沒有再熱的空調箱，負載小時室溫可能會偏低；要保留原本的控制，可以取消「由系統設定」。"))
    return out


def check_pumps_and_building(cfg: ProjectConfig, doc: IDFDocument, topo: Topology) -> List[Check]:
    out: List[Check] = []
    G, B = "泵浦", "建築檔"
    units = cfg.units
    tot_chw, tot_cw = sum(x.fields.chw_flow_m3s for x in units), sum(x.fields.cw_flow_m3s for x in units)

    # 版本
    idd_v = doc.idd.major_minor if doc.idd else ""
    idf_v = version_major_minor(doc.version)
    if idd_v and idf_v:
        out.append(Check("pass" if idd_v == idf_v else "fail", B, "IDF 版本 = EnergyPlus 版本",
                         f"IDF：{doc.version}；EnergyPlus（IDD）：{doc.idd.version}",
                         "" if idd_v == idf_v else "版本不同 EnergyPlus 會直接停止。請用 EnergyPlus 內附的 IDFVersionUpdater 轉換建築檔，或上傳同版本的建築檔。"))
    for m in topo.messages:
        out.append(Check("fail", B, "冰機接管", m))
    if topo.chw_loop:
        on_loop = sorted(c.name for c in topo.chw_loop.supply_components if c.type.lower().startswith("chiller"))
        want = sorted(x.name for x in units)
        out.append(Check("pass" if on_loop == want else "fail", B, "冰水迴路上的冰機",
                         "、".join(on_loop) + ("" if on_loop == want else f"（應該是：{'、'.join(want)}）")))

    ps_mode = cfg.pump_system == "primary_secondary"
    if ps_mode:
        out += check_primary_secondary(cfg)
    for ps in effective_pumps(cfg):
        role = ("二次冰水泵" if ps_mode else "冰水泵") if ps.role == "chw" else "冷卻水泵"
        if not ps.object_name:
            if ps_mode and ps.role == "chw":
                out.append(Check("fail", G, "冰水共用變頻泵", "建築檔冰水迴路供應端找不到冰水泵。",
                                 "一次／二次泵要把它改成水路用的共用變頻泵；找不到時冰水迴路沒有泵浦送水。"))
            else:
                out.append(Check("warn", G, f"{role}", "沒有指定要修改哪一台泵浦，這台泵浦會維持建築檔原本的設定。"))
            continue
        obj = doc.find_by_name(ps.object_name, PUMP_TYPES)
        if ps_mode and ps.role == "chw":
            if obj is None:
                from .plant_edit import shared_pump_name
                obj = doc.find_by_name(shared_pump_name(ps.object_name), PUMP_TYPES)
            progs = {o.fields[0] for o in doc.all("EnergyManagementSystem:Program") if o.fields}
            out.append(Check("pass" if obj is not None else "fail", G, "水路：冰水迴路入口一台共用變頻泵",
                             f"「{obj.name}」最大 {cfg.total_chw_m3s() * 60000:,.0f} LPM（各台冰機冰水量加總）、最低流量 0"
                             if obj is not None else "找不到共用變頻泵",
                             "盤管要多少水就送多少，冰機開時至少送它的額定冰水量；這台泵只為了讓水路算對。"))
            ok_heat = "CommonPump_Heat" in progs
            ncoil = sum(1 for o in doc.all("EnergyManagementSystem:Sensor")
                        if o.fields and o.fields[0].startswith("Coil") and o.fields[0].endswith("_ChwFlow"))
            out.append(Check("pass" if ok_heat else "fail", G, "共用泵 EMS：耗電與熱照原本的系統算",
                             f"IDF 最後面的 CommonPump_Heat 每個時間步開頭改共用泵的揚程：耗電 = 一次泵（運轉中冰機的額定功率）"
                             f"+ 二次泵（{ncoil} 個盤管的冰水量套原性能曲線），加進冰水的熱 = 0.9 × 耗電。" if ok_heat else
                             "沒有產生共用泵 EMS，共用泵會照設計耗電算耗電和熱，跟原本的系統不一樣。"))
            if ok_heat and ncoil == 0:
                out.append(Check("warn", G, "二次泵耗電", "冰水迴路需求端找不到盤管，二次泵耗電一直是 0。"))
        elif obj is None:
            out.append(Check("fail", G, f"{role}", f"建築檔裡找不到「{ps.object_name}」。"))
            continue
        need = tot_chw if ps.role == "chw" else tot_cw
        if ps.max_flow_m3s < need * 0.999:
            out.append(Check("warn", G, f"{role}最大流量 ≥ 所有冰機額定水量加總",
                             f"泵浦 {ps.max_flow_m3s * 60000:.0f} LPM < 冰機合計 {need * 60000:.0f} LPM",
                             "共用泵浦要送得到所有冰機一起開時的水量。"))
        else:
            out.append(Check("pass", G, f"{role}最大流量 ≥ 所有冰機額定水量加總",
                             f"泵浦 {ps.max_flow_m3s * 60000:.0f} LPM、冰機合計 {need * 60000:.0f} LPM"))
        if ps.head_m is None:
            out.append(Check("info", G, f"{role}揚程", "沒有填，使用 EnergyPlus 預設 179352 Pa（約 18.3 m）。",
                             "揚程直接影響泵浦耗電，請盡量填泵浦規格表的數字。"))
        else:
            out.append(Check("pass", G, f"{role}揚程", f"{ps.head_m:g} m（≈ {ps.head_m * M_AQ_TO_PA:,.0f} Pa）"))
        if ps.speed == "variable":
            c = ps.coeffs
            s = sum(c)
            out.append(Check(_lvl(s - 1, 0.01, 0.05), G, f"{role}部分負載係數：滿流量時耗電比例 = 1",
                             f"C1+C2+C3+C4 = {s:.3f}", "" if abs(s - 1) <= 0.01 else "流量 100% 時耗電應該等於設計耗電。"))
            if ps.curve_order == "cubic":
                out.append(Check("info", G, f"{role}耗電曲線",
                                 "純 3 次方是理想值（相似定律），實際系統有壓差控制時省電會比較少，等於「省電上限」。"))
            if ps.min_flow_frac <= 0 and not (ps_mode and ps.role == "cw"):
                hint = ("請填原廠的冰機最低冰水量。送審資料 p.10 冰水器流速範圍 1～2.1 m/s，推得最低流量不低於額定的約 48%。"
                        if ps.role == "chw" else "請填原廠的冷凝器最低水量（送審資料只寫了流速上限 2.5 m/s）。")
                out.append(Check("warn", G, f"{role}最低流量",
                                 "最低流量比例 = 0，表示泵浦可以降到零流量；EnergyPlus 不會因為流量太低讓冰機停機。", hint))
        if ps.control_type == "Continuous" and not (ps_mode and ps.role == "chw"):
            out.append(Check("info", G, f"{role} Pump Control Type",
                             "Continuous：迴路開著就一直轉，沒負載時也會耗電。"))

    # 迴路最大流量、冷卻水塔
    for lp, role in ((topo.chw_loop, "chw"), (topo.cw_loop, "cw")):
        ps = next((p for p in effective_pumps(cfg) if p.role == role and p.object_name), None)
        if lp is None or ps is None:
            continue
        mx = doc.get_field(lp.obj, "Maximum Loop Flow Rate")
        v = as_float(mx)
        if is_auto(mx):
            has_sizing = any(doc.get_field(o, "Plant or Condenser Loop Name").lower() == lp.name.lower()
                             for o in doc.all("Sizing:Plant")) if doc.idd and doc.idd.has("Sizing:Plant") else True
            out.append(Check("pass" if has_sizing else "fail", B, f"{lp.name} 最大流量",
                             "autosize" + ("（有 Sizing:Plant）" if has_sizing else "，但沒有 Sizing:Plant"),
                             "" if has_sizing else "autosize 需要這個迴路的 Sizing:Plant 物件。"))
        elif v is not None:
            ok = v >= ps.max_flow_m3s * 0.999
            out.append(Check("pass" if ok else "fail", B, f"{lp.name} 最大流量 ≥ 泵浦流量",
                             f"迴路 {v * 60000:.0f} LPM、泵浦 {ps.max_flow_m3s * 60000:.0f} LPM",
                             "" if ok else "迴路最大流量會把泵浦流量卡住，冰機拿不到額定水量。勾選「自動調整迴路最大流量」。"))
    out += check_supply_air(cfg, doc)
    if topo.cw_loop:
        out += check_towers(cfg, doc, topo)
        chw_outs = {u.name: u.user.chw_supply for u in cfg.units}
        if len(set(chw_outs.values())) > 1:
            ex_c, dt_c = cfg.chw_design()
            out.append(Check("info", B, "各台冰機額定冰水出水溫度不同",
                             "、".join(f"{n} {v:g}°C" for n, v in chw_outs.items()) +
                             f"；冰水迴路照最低的 {ex_c:g}°C 設計（溫差依水量加權 {dt_c:g}°C），只影響建築裡 autosize 的盤管水量"))
    out += check_coil_flow(cfg, doc, topo)
    return out


def summarize(checks: List[Check]) -> dict:
    return {k: sum(1 for c in checks if c.level == k) for k in ("pass", "warn", "fail", "info")}


def check_operation(cfg: ProjectConfig) -> List[Check]:
    """多台冰機：名稱與運轉策略（負載區間、分配方式）的檢查。"""
    from .operation import SCHEMES
    G = "運轉策略"
    out: List[Check] = []
    names = [u.name.strip() for u in cfg.units]
    if any(not n for n in names):
        out.append(Check("fail", G, "冰機名稱", "有冰機沒有名稱（步驟 0）。"))
    dup = sorted({n for n in names if n and names.count(n) > 1})
    if dup:
        out.append(Check("fail", G, "冰機名稱", "名稱重複：" + "、".join(dup)))
    out.append(Check("info", G, "第二層：負載分配方式", f"{cfg.operation.distribution}（{SCHEMES[cfg.operation.distribution][0]}）"))
    if cfg.operation.distribution == "Optimal" and all(u.fields.opt_plr >= 0.999 for u in cfg.units):
        out.append(Check("info", G, "Optimal 與最佳負載率", "每台冰機的最佳負載率都是 1.0，Optimal 的結果會跟 SequentialLoad 一樣。"))
    caps = {u.name: u.user.cap_kw * u.fields.max_plr for u in cfg.units}
    plan = cfg.stage_plan()
    used = set()
    prev = 0.0
    for i, s in enumerate(plan):
        label = f"區間 {i + 1}（{prev:,.0f} kW ～ {'以上' if s.upper_kw is None else f'{s.upper_kw:,.0f} kW'}）"
        if not s.chillers:
            out.append(Check("fail", G, label, "這個區間沒有選任何冰機，負載落在這裡時冰機都不會開。"))
            continue
        used |= set(s.chillers)
        cap = sum(caps.get(n, 0) for n in s.chillers)
        if s.upper_kw is not None:
            if s.upper_kw <= prev:
                out.append(Check("fail", G, label, "上限要比前一個區間大。"))
            elif cap < s.upper_kw - 1e-6:
                out.append(Check("warn", G, label, f"開 {'、'.join(s.chillers)}，總能力 {cap:,.0f} kW 小於這個區間的上限",
                                 "負載接近上限時會供冷不足；把上限調低，或在這個區間多開一台。"))
            else:
                out.append(Check("pass", G, label, f"開 {'、'.join(s.chillers)}（總能力 {cap:,.0f} kW）"))
            prev = s.upper_kw
        else:
            out.append(Check("pass", G, label, f"開 {'、'.join(s.chillers)}（總能力 {cap:,.0f} kW）"))
    unused = [n for n in names if n and n not in used]
    if unused:
        out.append(Check("warn", G, "沒有排進任何區間的冰機", "、".join(unused), "這些冰機在模擬中永遠不會開。"))
    return out


def check_schedules(cfg: ProjectConfig) -> List[Check]:
    """步驟 5：季節、溫度與運轉時間的檢查。"""
    from .schedules import chw_valid_range
    from .spec import DAYS, GROUPS
    s = cfg.schedules
    G = "排程與溫度"
    out: List[Check] = []
    months = list(s.season_start.values())
    if len(set(months)) != len(months):
        out.append(Check("fail", G, "四季起始月份", "有兩季的起始月份一樣。"))
    if s.apply_sat:
        chw_hi = max(s.chw_setpoint.values())
        gap = s.supply_air_c - chw_hi
        lvl = "warn" if gap < 3 else ("info" if gap < 5 else "pass")
        out.append(Check(lvl, G, "送風溫度比冰水出水溫度高 5°C 以上",
                         f"送風 {s.supply_air_c:g}°C、冰水最高 {chw_hi:g}°C，相差 {gap:g}°C",
                         "" if lvl == "pass" else
                         "盤管出風大約只能冷到冰水溫度 + 3～6°C。差太少時冰水閥會全開還是做不到，實際送風溫度會自然浮高、"
                         "室內偏熱偏濕。RL 把冰水溫度調高時也會遇到這個情況，獎勵要包含舒適度（PMV 或濕度）。"))
    lo, hi = chw_valid_range(cfg)
    if lo > hi:
        out.append(Check("fail", G, "冰水出水溫度", f"各冰機曲線的冰水出水溫度有效範圍沒有交集（{lo:g} > {hi:g}°C）。",
                         "回步驟 3 調整有效範圍。"))
    elif s.chw_mode == "fixed":
        bad = {k: v for k, v in s.chw_setpoint.items() if not lo - 1e-9 <= v <= hi + 1e-9}
        out.append(Check("warn" if bad else "pass", G, "冰水出水溫度在曲線有效範圍內",
                         f"有效範圍 {lo:g}～{hi:g}°C；" + "、".join(f"{k} {v:g}°C" for k, v in s.chw_setpoint.items()) +
                         ("；超出的會被限制在範圍內" if bad else "")))
    elif s.chw_mode == "oa_reset":
        if s.chw_oa_low_c >= s.chw_oa_high_c:
            out.append(Check("fail", G, "依室外溫度重設", f"室外低溫 {s.chw_oa_low_c:g}°C 要小於室外高溫 {s.chw_oa_high_c:g}°C。"))
        sp = (s.chw_sp_at_oa_low, s.chw_sp_at_oa_high)
        ok = all(lo - 1e-9 <= v <= hi + 1e-9 for v in sp)
        out.append(Check("pass" if ok else "warn", G, "冰水出水溫度在曲線有效範圍內",
                         f"室外 ≤ {s.chw_oa_low_c:g}°C 時 {sp[0]:g}°C、室外 ≥ {s.chw_oa_high_c:g}°C 時 {sp[1]:g}°C，"
                         f"有效範圍 {lo:g}～{hi:g}°C" + ("" if ok else "；超出的會被限制在範圍內")))
        if s.chw_sp_at_oa_low < s.chw_sp_at_oa_high:
            out.append(Check("warn", G, "依室外溫度重設", "室外越熱、出水溫度反而越高，跟一般的重設方向相反，請確認。"))
    else:
        from .schedules import chw_wb_limits
        mn, mx = chw_wb_limits(s, lo, hi)
        out.append(Check("pass", G, "冰水出水溫度在曲線有效範圍內",
                         f"室外濕球 {s.chw_wb_offset:+g}°C，限制在 {mn:g}～{mx:g}°C（有效範圍 {lo:g}～{hi:g}°C）"))
    if s.apply_zone:
        low_cool = min(s.zone_cooling.values())
        if s.heating:
            gap = low_cool - s.heating_on_c
            lvl = "fail" if gap <= 0 else ("warn" if gap < 2 else "pass")
            out.append(Check(lvl, G, "暖氣開啟溫度 < 冷氣溫度",
                             f"暖氣 {s.heating_on_c:g}°C、冷氣最低 {low_cool:g}°C（差 {gap:g}°C）",
                             {"fail": "暖氣溫度不能高於冷氣溫度，EnergyPlus 的雙設定點恆溫器會出錯。",
                              "warn": "兩個溫度太接近，冷暖氣可能來回切換。", "pass": ""}[lvl]))
    g = s.groups
    for k, sch in g.items():
        if not sch.apply:
            continue
        for d in DAYS:
            p = getattr(sch, d)
            if p.on and not (0 <= p.start < p.end <= 24):
                out.append(Check("fail", G, f"{GROUPS[k]} 運轉時間", f"{DAYS[d]}：開始 {p.start} 點、結束 {p.end} 點不合理。"))

    def hours_on(sch, d):
        if not sch.apply:
            return set(range(24))
        p = getattr(sch, d)
        return set(range(p.start, p.end)) if p.on and p.end > p.start else set()
    for d in DAYS:
        ch = hours_on(g["chiller"], d)
        for k in ("chw", "cw"):
            miss = sorted(ch - hours_on(g[k], d))
            if miss:
                out.append(Check("warn", G, f"冰機開著但{GROUPS[k].split('（')[0]}沒開",
                                 f"{DAYS[d]} {miss[0]:02d}:00 起共 {len(miss)} 小時",
                                 "冰機沒有水流就不會運轉；請讓泵浦、冷卻水塔的運轉時間涵蓋冰機的運轉時間。"))
    return out
