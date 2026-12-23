"""
冰機曲線的計算：
- 曲線求值（跟 EnergyPlus 一樣，輸入超出有效範圍時卡在邊界）
- 溫度曲線重新歸一（步驟三 B）
- 用 IPLV 四點、先扣掉水溫影響後，重新擬合 EIRFPLR（步驟三 C）
- 用跟 EnergyPlus 相同的公式算某個條件下的冰機耗電（檢查用）
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np

COEF_NAMES = {
    "biquadratic": ["Coefficient1 Constant", "Coefficient2 x", "Coefficient3 x**2",
                    "Coefficient4 y", "Coefficient5 y**2", "Coefficient6 x*y"],
    "quadratic": ["Coefficient1 Constant", "Coefficient2 x", "Coefficient3 x**2"],
    "cubic": ["Coefficient1 Constant", "Coefficient2 x", "Coefficient3 x**2", "Coefficient4 x**3"],
}
CURVE_TYPES = {"biquadratic": "Curve:Biquadratic", "quadratic": "Curve:Quadratic", "cubic": "Curve:Cubic",
               "table": "Table:Lookup"}
# 部分負載曲線形狀的容許度：負載變大時耗電比最多可以「回落」多少（三次式在滿載附近常有很小的凸起）
EIRFPLR_BUMP_TOL = 0.02


def table_object_names(name: str) -> Dict[str, str]:
    """查表曲線（Table:Lookup）會用到的三個物件名稱。"""
    return {"lookup": name, "list": f"{name} 自變數清單", "var": f"{name} PLR"}


@dataclass
class Curve:
    name: str
    kind: str                          # biquadratic / quadratic / cubic
    coeffs: List[float]
    xmin: Optional[float] = None
    xmax: Optional[float] = None
    ymin: Optional[float] = None
    ymax: Optional[float] = None
    out_min: Optional[float] = None
    out_max: Optional[float] = None
    xs: Optional[List[float]] = None   # 查表曲線（kind = table）的點：PLR
    ys: Optional[List[float]] = None   # 查表曲線的點：耗電比（點與點之間直線內插，範圍外取邊界值）

    # ---------------------------------------------------------------- 求值
    def _clamp(self, v, lo, hi):
        if lo is not None:
            v = np.maximum(v, lo)
        if hi is not None:
            v = np.minimum(v, hi)
        return v

    def eval(self, x, y=None, clamp: bool = True):
        x = np.asarray(x, dtype=float)
        if clamp:
            x = self._clamp(x, self.xmin, self.xmax)
        c = self.coeffs
        if self.kind == "biquadratic":
            y = np.asarray(y, dtype=float)
            if clamp:
                y = self._clamp(y, self.ymin, self.ymax)
            out = c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y
        elif self.kind == "quadratic":
            out = c[0] + c[1] * x + c[2] * x * x
        elif self.kind == "cubic":
            out = c[0] + c[1] * x + c[2] * x * x + c[3] * x ** 3
        elif self.kind == "table":
            out = np.interp(x, self.xs, self.ys)
            if len(self.xs) >= 2:      # 比第一個點小：沿第一段直線外插（IDF 的 Extrapolation Method = Linear）
                k = (self.ys[1] - self.ys[0]) / (self.xs[1] - self.xs[0])
                out = np.where(x < self.xs[0], self.ys[0] + k * (x - self.xs[0]), out)
        else:
            raise ValueError(self.kind)
        if clamp:
            out = self._clamp(out, self.out_min, self.out_max)
        return float(out) if np.ndim(out) == 0 else out

    def terms_at(self, x, y=None) -> List[float]:
        """每一項的值（教學用：C1×1、C2×x…），不做範圍限制。"""
        c = self.coeffs
        if self.kind == "table":
            return [float(np.interp(x, self.xs, self.ys))]
        if self.kind == "biquadratic":
            mult = [1, x, x * x, y, y * y, x * y]
        elif self.kind == "quadratic":
            mult = [1, x, x * x]
        else:
            mult = [1, x, x * x, x ** 3]
        return [ci * m for ci, m in zip(c, mult)]

    def scaled(self, factor: float, name: Optional[str] = None) -> "Curve":
        """整條曲線除以 factor（六個係數各除以同一個數），用於重新歸一。"""
        return replace(self, name=name or self.name, coeffs=[c / factor for c in self.coeffs],
                       ys=None if self.ys is None else [v / factor for v in self.ys],
                       out_min=None if self.out_min is None else self.out_min / factor,
                       out_max=None if self.out_max is None else self.out_max / factor)

    @property
    def idf_type(self) -> str:
        return CURVE_TYPES[self.kind]

    @property
    def description(self) -> str:
        """給使用者看的一行說明（係數或查表的點）。"""
        if self.kind == "table":
            return "查表（點與點之間直線內插）：" + "、".join(f"PLR {x:.3f} → {y:.4f}" for x, y in zip(self.xs, self.ys))
        return "、".join(f"C{i + 1} = {v:.6f}" for i, v in enumerate(self.coeffs))

    def idf_objects(self) -> List[tuple]:
        """寫進 IDF 的物件 [(型式, {欄位: 值})]。多項式只有一個物件；查表要三個（自變數、自變數清單、查表）。"""
        if self.kind != "table":
            return [(self.idf_type, self.idf_values())]
        n = table_object_names(self.name)
        var = {"Name": n["var"], "Interpolation Method": "Linear", "Extrapolation Method": "Linear",
               "Minimum Value": self.xmin, "Maximum Value": self.xmax, "Unit Type": "Dimensionless"}
        for i, x in enumerate(self.xs, start=1):
            var[f"Value {i}"] = round(float(x), 6)
        look = {"Name": n["lookup"], "Independent Variable List Name": n["list"], "Normalization Method": "None",
                "Output Unit Type": "Dimensionless"}
        for i, y in enumerate(self.ys, start=1):
            look[f"Output Value {i}"] = round(float(y), 6)
        return [("Table:IndependentVariable", var),
                ("Table:IndependentVariableList", {"Name": n["list"], "Independent Variable 1 Name": n["var"]}),
                ("Table:Lookup", look)]

    def idf_values(self) -> Dict[str, object]:
        vals: Dict[str, object] = {"Name": self.name}
        for n, c in zip(COEF_NAMES[self.kind], self.coeffs):
            vals[n] = c
        vals["Minimum Value of x"] = self.xmin
        vals["Maximum Value of x"] = self.xmax
        if self.kind == "biquadratic":
            vals["Minimum Value of y"] = self.ymin
            vals["Maximum Value of y"] = self.ymax
        if self.out_min is not None:
            vals["Minimum Curve Output"] = self.out_min
        if self.out_max is not None:
            vals["Maximum Curve Output"] = self.out_max
        return vals

    @classmethod
    def from_idf(cls, doc, obj) -> "Curve":
        from .idf import as_float
        t = obj.type.lower()
        kind = {"curve:biquadratic": "biquadratic", "curve:quadratic": "quadratic", "curve:cubic": "cubic"}.get(t)
        if kind is None:
            raise ValueError(f"不支援的曲線型式 {obj.type}（只支援 Biquadratic / Quadratic / Cubic）")

        def g(name):
            try:
                return as_float(doc.get_field(obj, name))
            except KeyError:
                return None
        coeffs = [g(n) or 0.0 for n in COEF_NAMES[kind]]
        return cls(name=obj.name, kind=kind, coeffs=coeffs,
                   xmin=g("Minimum Value of x"), xmax=g("Maximum Value of x"),
                   ymin=g("Minimum Value of y") if kind == "biquadratic" else None,
                   ymax=g("Maximum Value of y") if kind == "biquadratic" else None,
                   out_min=g("Minimum Curve Output"), out_max=g("Maximum Curve Output"))


# ====================================================================== EnergyPlus 耗電公式
@dataclass
class ChillerModel:
    """一台 Chiller:Electric:EIR 的完整描述（額定點 + 三條曲線 + PLR 欄位）。"""
    ref_cap_w: float
    ref_cop: float
    capft: Curve
    eirft: Curve
    eirfplr: Curve
    min_plr: float = 0.1
    max_plr: float = 1.0
    min_unload: float = 0.2

    def power(self, q_load_w, tchw_set, tcond_in, tchw_out=None) -> Dict[str, float]:
        """
        跟 EnergyPlus ChillerElectricEIR 相同的計算順序：
        CAPFT 用冰水出水「設定值」與冷卻水進水溫；EIRFT 用冰水「實際」出水溫與冷卻水進水溫；
        PLR 低於 Minimum Part Load Ratio 時開開關關（耗電乘上開機時間比例），
        低於 Minimum Unloading Ratio 時 EIRFPLR 固定用 Minimum Unloading Ratio 計算（熱氣旁通空轉）。
        """
        tchw_out = tchw_set if tchw_out is None else tchw_out
        capft = self.capft.eval(tchw_set, tcond_in)
        avail = self.ref_cap_w * capft
        if avail <= 0:
            return dict(capft=capft, avail_w=0.0, plr=0.0, frac=0.0, eirft=0.0, eirfplr=0.0, power_w=0.0, q_w=0.0, cop=0.0)
        plr = max(0.0, min(q_load_w / avail, self.max_plr))
        q = min(q_load_w, avail * self.max_plr)
        frac = min(1.0, plr / self.min_plr) if (self.min_plr > 0 and plr < self.min_plr) else 1.0
        plr_e = max(plr, self.min_unload)
        eirft = self.eirft.eval(tchw_out, tcond_in)
        eirfplr = self.eirfplr.eval(plr_e)
        p = avail / self.ref_cop * eirfplr * eirft * frac
        return dict(capft=capft, avail_w=avail, plr=plr_e, frac=frac, eirft=eirft, eirfplr=eirfplr,
                    power_w=p, q_w=q, cop=(q / p if p > 0 else 0.0))


# ====================================================================== 步驟三 B：重新歸一
@dataclass
class Renormalization:
    curve_before: Curve
    curve_after: Curve
    value_at_ref: float                # 原曲線在使用者參考點的值（要除的那個數）
    terms: List[float]                 # 每一項的值（給使用者看計算過程）
    ref_x: float
    ref_y: float
    ref_inside_range: bool


def renormalize(curve: Curve, ref_x: float, ref_y: float, new_name: str,
                xmin=None, xmax=None, ymin=None, ymax=None) -> Renormalization:
    """
    把溫度曲線在 (ref_x, ref_y) 調成剛好等於 1。
    先套用使用者修改後的有效範圍（因為 EnergyPlus 會用新範圍卡邊界），再算參考點的值。
    """
    c = replace(curve, name=new_name,
                xmin=curve.xmin if xmin is None else xmin, xmax=curve.xmax if xmax is None else xmax,
                ymin=curve.ymin if ymin is None else ymin, ymax=curve.ymax if ymax is None else ymax)
    inside = ((c.xmin is None or c.xmin <= ref_x <= (c.xmax if c.xmax is not None else ref_x)) and
              (c.ymin is None or c.ymin <= ref_y <= (c.ymax if c.ymax is not None else ref_y)))
    v = c.eval(ref_x, ref_y)            # 有卡邊界的值（跟 EnergyPlus 一致）
    after = c.scaled(v, name=new_name)
    return Renormalization(curve_before=c, curve_after=after, value_at_ref=v,
                           terms=c.terms_at(ref_x, ref_y), ref_x=ref_x, ref_y=ref_y, ref_inside_range=inside)


# ====================================================================== 步驟三 C：EIRFPLR 重擬
@dataclass
class IPLVPoint:
    label: str
    load_pct: float          # 文件寫的實際負載百分比（例如 75.10）
    cap_kw: float            # 能力
    power_kw: float          # 耗電
    tchw: float              # 冰水出水溫
    tcond: float             # 冷卻水進水溫


@dataclass
class EIRFPLRFit:
    curve: Curve
    rows: List[Dict[str, float]]       # 每個 IPLV 點的修正過程
    naive_curve: Curve                 # 沒扣水溫影響、直接擬合的曲線（給使用者對照用）
    degree: int
    constrained: bool
    plr_min: float
    plr_max: float


def fit_eirfplr(points: List[IPLVPoint], ref_cap_kw: float, ref_power_kw: float,
                capft_n: Curve, eirft_n: Curve, degree: int = 2, force_full_load: bool = True,
                name: str = "EIRFPLR", xmin: Optional[float] = None, xmax: Optional[float] = None,
                min_unload: float = 0.0, min_plr: float = 0.0, form: Optional[str] = None) -> EIRFPLRFit:
    """
    每一點先做兩個修正（步驟三 C）：
      E+ 眼中的 PLR = 負載 ÷（額定能力 × CAPFT(冰水, 冷卻水)）
      扣掉溫度後的 EIRFPLR = (耗電 ÷ 額定耗電) ÷ CAPFT ÷ EIRFT
    再用這些點擬合二次（或三次）曲線，或直接做成查表（form="table"，點與點之間直線內插）。
    force_full_load=True 時，強制曲線在 PLR=1 剛好等於 1（額定點最可靠，滿載耗電完全吻合銘牌）。

    跟 EnergyPlus 的算法一致：
      PLR 低於最低卸載比例（熱氣旁通）時，EnergyPlus 用「最低卸載比例」查 EIRFPLR，所以這個點擬合時放在最低卸載比例上；
      PLR 低於最低運轉比例（開開停停）時，耗電會再乘上開機時間比例 PLR ÷ 最低運轉比例，擬合前先除回去。
    """
    form = form or ("quadratic" if degree == 2 else "cubic")
    ref_cop = ref_cap_kw / ref_power_kw
    rows = []
    for p in points:
        cf = capft_n.eval(p.tchw, p.tcond)
        ef = eirft_n.eval(p.tchw, p.tcond)
        plr = p.cap_kw / (ref_cap_kw * cf)
        frac = min(1.0, plr / min_plr) if (min_plr > 0 and plr < min_plr) else 1.0
        x_fit = max(plr, min_unload)
        naive = p.power_kw / ref_power_kw
        corrected = p.power_kw * ref_cop / (ref_cap_kw * cf * ef * frac)
        rows.append(dict(label=p.label, load_pct=p.load_pct, cap_kw=p.cap_kw, power_kw=p.power_kw,
                         tchw=p.tchw, tcond=p.tcond, capft=cf, eirft=ef, plr=plr, x_fit=x_fit, frac=frac,
                         naive=naive, corrected=corrected, naive_plr=p.cap_kw / ref_cap_kw))
    x = np.array([r["x_fit"] for r in rows])
    y = np.array([r["corrected"] for r in rows])
    xn = np.array([r["naive_plr"] for r in rows])
    yn = np.array([r["naive"] for r in rows])
    lo = float(np.floor(min(x) * 100) / 100) if xmin is None else xmin
    hi = 1.0 if xmax is None else xmax
    if form == "table":
        tx, ty = _table_points(x, y, force_full_load, hi)
        curve = Curve(name=name, kind="table", coeffs=[], xmin=min(lo, tx[0]), xmax=max(hi, tx[-1]), xs=tx, ys=ty)
        nx, ny = _table_points(xn, yn, force_full_load, hi)
        naive_curve = Curve(name=name + " (naive)", kind="table", coeffs=[], xmin=min(lo, nx[0]), xmax=max(hi, nx[-1]),
                            xs=nx, ys=ny)
        degree = 1
    else:
        kind = "quadratic" if degree == 2 else "cubic"
        curve = Curve(name=name, kind=kind, coeffs=list(_polyfit(x, y, degree, force_full_load)), xmin=lo, xmax=hi)
        naive_curve = Curve(name=name + " (naive)", kind=kind, coeffs=list(_polyfit(xn, yn, degree, force_full_load)),
                            xmin=lo, xmax=hi)
    for r in rows:
        r["fitted"] = float(curve.eval(r["x_fit"]))
    return EIRFPLRFit(curve=curve, rows=rows, naive_curve=naive_curve, degree=degree,
                      constrained=force_full_load, plr_min=float(min(x)), plr_max=float(max(x)))


def _table_points(x, y, force_full_load: bool, hi: float):
    """查表的點：依 PLR 排序；強制通過 (1, 1) 時，沒有滿載點就補一個。"""
    pts = sorted(zip((float(v) for v in x), (float(v) for v in y)))
    if force_full_load:
        pts = [(a, b) for a, b in pts if abs(a - 1.0) > 1e-6] + [(1.0, 1.0)]
        pts.sort()
    xs, ys = [], []
    for a, b in pts:
        if xs and abs(a - xs[-1]) < 1e-9:
            ys[-1] = (ys[-1] + b) / 2
            continue
        xs.append(a)
        ys.append(b)
    return xs, ys


def eirfplr_shape(curve: Curve, lo: Optional[float] = None, hi: float = 1.0) -> Dict[str, float]:
    """
    部分負載曲線的形狀：
      min_value：範圍內最小值（要大於 0）
      drop：負載變大時耗電比最多回落多少（0 = 一路上升）
      overshoot：範圍內最大值比滿載值高多少
    """
    lo = lo if lo is not None else (curve.xmin if curve.xmin is not None else 0.1)
    p = np.linspace(lo, hi, 401)
    v = np.asarray(curve.eval(p, clamp=False), dtype=float)
    drop = float(np.max(np.maximum.accumulate(v) - v))
    return dict(min_value=float(v.min()), drop=drop, overshoot=float(v.max() - v[-1]))


def eirfplr_ok(curve: Curve, lo: Optional[float] = None, tol: float = EIRFPLR_BUMP_TOL) -> bool:
    """曲線合理：範圍內都大於 0，負載變大時耗電比回落不超過 tol（預設 2%）。"""
    s = eirfplr_shape(curve, lo)
    return s["min_value"] > 0 and s["drop"] <= tol and s["overshoot"] <= tol


def _polyfit(x, y, degree, force_full_load):
    """回傳由低次到高次的係數 [C1, C2, C3(, C4)]。"""
    if not force_full_load:
        return [float(v) for v in np.polyfit(x, y, degree)[::-1]]
    # f(x) = 1 + Σ b_k (x^k − 1)，k = 1..degree，保證 f(1) = 1
    A = np.column_stack([x ** k - 1 for k in range(1, degree + 1)])
    b, *_ = np.linalg.lstsq(A, y - 1, rcond=None)
    c0 = 1 - b.sum()
    return [float(c0)] + [float(v) for v in b]


def reproduce_iplv(model: ChillerModel, points: List[IPLVPoint]) -> List[Dict[str, float]]:
    """用 EnergyPlus 的公式，在每個 IPLV 測試條件下算耗電，跟文件數字比。"""
    out = []
    for p in points:
        r = model.power(p.cap_kw * 1000, p.tchw, p.tcond)
        pred = r["power_w"] / 1000
        out.append(dict(label=p.label, load_pct=p.load_pct, power_doc_kw=p.power_kw, power_model_kw=pred,
                        err_pct=(pred - p.power_kw) / p.power_kw * 100 if p.power_kw else float("nan"),
                        cop_doc=p.cap_kw / p.power_kw if p.power_kw else float("nan"),
                        cop_model=p.cap_kw / pred if pred else float("nan"), plr=r["plr"]))
    return out


def iplv_value(cops: List[float], weights=(0.01, 0.42, 0.45, 0.12)) -> float:
    """IPLV = 0.01A + 0.42B + 0.45C + 0.12D（CNS 12575 / AHRI 550/590）。"""
    return float(sum(w * c for w, c in zip(weights, cops)))
