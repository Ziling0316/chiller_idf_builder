"""圖表（Plotly），介面上直接顯示。"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .curves import Curve, EIRFPLRFit, IPLVPoint
from .pipeline import CurveSet

PALETTE = ["#2a6f97", "#c44e52", "#55a868", "#8172b2", "#dd8452", "#64b5cd"]
FONT = dict(family="Noto Sans TC, Microsoft JhengHei, PingFang TC, sans-serif", size=13)


def _layout(fig: go.Figure, title: str, xt: str, yt: str, height=380):
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=15)), font=FONT, height=height,
                      margin=dict(l=60, r=20, t=50, b=50), plot_bgcolor="white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    fig.update_xaxes(title=xt, showgrid=True, gridcolor="#eee", zeroline=False, linecolor="#999")
    fig.update_yaxes(title=yt, showgrid=True, gridcolor="#eee", zeroline=False, linecolor="#999")
    return fig


def temperature_curves(cs: CurveSet, original: Curve, which: str, tchw_list: List[float],
                       op_tcond: Optional[tuple] = None, ref: Optional[tuple] = None) -> go.Figure:
    """CAPFT 或 EIRFT 對冷卻水進水溫度的變化；每條線是一個冰水出水溫度。原始有效範圍外用虛線。"""
    c = (cs.capft if which == "capft" else cs.eirft).curve_after
    lo, hi = min(c.ymin, original.ymin), max(c.ymax, original.ymax)
    y = np.linspace(lo - 2, hi + 2, 200)
    fig = go.Figure()
    for i, t in enumerate(tchw_list):
        v = c.eval(np.full_like(y, t), y)         # 跟 EnergyPlus 一樣卡邊界
        inside = (y >= original.ymin) & (y <= original.ymax)
        col = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(x=y, y=np.where(inside, v, np.nan), mode="lines", line=dict(color=col, width=2.5),
                                 name=f"冰水 {t:g}°C"))
        fig.add_trace(go.Scatter(x=y, y=np.where(~inside, v, np.nan), mode="lines",
                                 line=dict(color=col, width=2, dash="dot"), showlegend=False, hoverinfo="skip"))
    fig.add_vrect(x0=c.ymin, x1=c.ymax, fillcolor="#2a6f97", opacity=0.05, line_width=0)
    if ref is not None:
        fig.add_trace(go.Scatter(x=[ref[1]], y=[float(c.eval(ref[0], ref[1]))], mode="markers",
                                 marker=dict(symbol="diamond", size=12, color="black", line=dict(color="white", width=1.5)),
                                 name=f"額定點（冰水 {ref[0]:g}°C、冷卻水 {ref[1]:g}°C）",
                                 hovertemplate="額定點<br>%{y:.4f}<extra></extra>"))
    if op_tcond:
        for x in op_tcond:
            fig.add_vline(x=x, line=dict(color="#888", dash="dash", width=1))
    name = "CAPFT（能力修正）" if which == "capft" else "EIRFT（耗電比修正）"
    fig.add_hline(y=1.0, line=dict(color="#bbb", width=1))
    _layout(fig, name, "冷卻水進水溫度 °C", name)
    return fig


def eirfplr_plot(fit: Optional[EIRFPLRFit], curve: Curve, example_curve: Curve) -> go.Figure:
    p = np.linspace(0.05, 1.05, 200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p, y=curve.eval(p), mode="lines", line=dict(color=PALETTE[0], width=3),
                             name="寫進 IDF 的 EIRFPLR"))
    ex = example_curve.scaled(example_curve.eval(1.0))
    fig.add_trace(go.Scatter(x=p, y=ex.eval(p), mode="lines", line=dict(color="#999", width=1.5, dash="dash"),
                             name="範例冰機原本的形狀"))
    if fit is not None:
        fig.add_trace(go.Scatter(x=p, y=fit.naive_curve.eval(p), mode="lines",
                                 line=dict(color=PALETTE[1], width=1.5, dash="dot"), name="沒扣水溫直接擬合（錯誤示範）"))
        fig.add_trace(go.Scatter(x=[r.get("x_fit", r["plr"]) for r in fit.rows], y=[r["corrected"] for r in fit.rows], mode="markers",
                                 marker=dict(size=11, color=PALETTE[0], line=dict(color="white", width=1.5)),
                                 name="IPLV 點（已扣水溫影響）",
                                 text=[r["label"] for r in fit.rows], hovertemplate="%{text}<br>PLR %{x:.3f}<br>%{y:.3f}"))
        fig.add_trace(go.Scatter(x=[r["naive_plr"] for r in fit.rows], y=[r["naive"] for r in fit.rows], mode="markers",
                                 marker=dict(size=9, color=PALETTE[1], symbol="x"), name="IPLV 原始耗電比",
                                 text=[r["label"] for r in fit.rows], hovertemplate="%{text}<br>負載 %{x:.3f}<br>%{y:.3f}"))
    if curve.xmin is not None:
        fig.add_vrect(x0=curve.xmin, x1=curve.xmax, fillcolor="#2a6f97", opacity=0.05, line_width=0)
    _layout(fig, "EIRFPLR（部分負載耗電比）", "PLR（部分負載率）", "耗電 ÷ 同水溫滿載耗電", height=420)
    return fig


def cop_vs_plr(cs: CurveSet, tchw: float, tconds: List[float], points: List[IPLVPoint]) -> go.Figure:
    m = cs.model
    loads = np.linspace(0.1, 1.0, 120)
    fig = go.Figure()
    for i, tc in enumerate(tconds):
        cap = m.ref_cap_w * m.capft.eval(tchw, tc)
        cops = [m.power(l * cap, tchw, tc)["cop"] for l in loads]
        fig.add_trace(go.Scatter(x=loads, y=cops, mode="lines", line=dict(color=PALETTE[i % 6], width=2.5),
                                 name=f"冷卻水 {tc:g}°C"))
    if points:
        xs, ys, txt = [], [], []
        for p in points:
            cap = m.ref_cap_w * m.capft.eval(p.tchw, p.tcond)
            xs.append(p.cap_kw * 1000 / cap)
            ys.append(p.cap_kw / p.power_kw)
            txt.append(f"{p.label}：冷卻水 {p.tcond:g}°C")
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=12, color="black", symbol="diamond"),
                                 name="送審資料 IPLV 點", text=txt, hovertemplate="%{text}<br>PLR %{x:.2f}<br>COP %{y:.2f}"))
    _layout(fig, f"模型的 COP 對負載（冰水 {tchw:g}°C）", "PLR（部分負載率）", "COP", height=420)
    return fig


def pump_curve(coeffs: List[float]) -> go.Figure:
    x = np.linspace(0, 1, 101)
    y = coeffs[0] + coeffs[1] * x + coeffs[2] * x ** 2 + coeffs[3] * x ** 3
    fig = go.Figure(go.Scatter(x=x * 100, y=y * 100, mode="lines", line=dict(color=PALETTE[0], width=3), name="設定"))
    fig.add_trace(go.Scatter(x=x * 100, y=x * 100, mode="lines", line=dict(color="#bbb", dash="dash"), name="一次方"))
    _layout(fig, "泵浦耗電 vs 流量", "流量（% 最大流量）", "耗電（% 設計耗電）", height=300)
    return fig


def sim_cop_scatter(on: pd.DataFrame) -> go.Figure:
    cop = on["chiller_q_w"] / on["chiller_power_w"]
    fig = go.Figure(go.Scattergl(x=on["chiller_plr"], y=cop, mode="markers",
                                 marker=dict(size=5, color=on["cw_in_c"], colorscale="Viridis", showscale=True,
                                             colorbar=dict(title="冷卻水°C")),
                                 hovertemplate="PLR %{x:.2f}<br>COP %{y:.2f}"))
    _layout(fig, "模擬結果：COP vs PLR", "PLR", "COP")
    return fig


def sim_handcheck(on: pd.DataFrame) -> go.Figure:
    x = on["chiller_power_w"] / 1000
    y = on["my_power_w"] / 1000
    mx = float(np.nanmax([x.max(), y.max()])) * 1.05
    fig = go.Figure(go.Scattergl(x=x, y=y, mode="markers", marker=dict(size=5, color=PALETTE[0]), name="時間步"))
    fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color="#c44e52", dash="dash"), name="完全一致"))
    _layout(fig, "抽樣驗算：EnergyPlus 耗電 vs 系統公式重算", "EnergyPlus 冰機耗電 kW", "系統重算 kW")
    return fig


def sim_tcond_hist(on: pd.DataFrame, lo: float, hi: float) -> go.Figure:
    fig = go.Figure(go.Histogram(x=on["cw_in_c"], nbinsx=40, marker_color=PALETTE[0], name="時間步"))
    for v, t in ((lo, "曲線下限"), (hi, "曲線上限")):
        fig.add_vline(x=v, line=dict(color="#c44e52", dash="dash"), annotation_text=t)
    _layout(fig, "冷卻水進水溫度分布（冰機運轉時）", "冷卻水進水溫度 °C", "時間步數")
    return fig


def sim_timeseries(on: pd.DataFrame) -> go.Figure:
    # EnergyPlus 的分鐘是時間步「結束」的時間，60 分代表下一個整點
    h = on["hour"].astype(int) + (on["minute"].astype(int) >= 60).astype(int)
    mm = on["minute"].astype(int) % 60
    idx = on["month"].astype(int).astype(str) + "/" + on["day"].astype(int).astype(str) + " " + \
        h.astype(str).str.zfill(2) + ":" + mm.astype(str).str.zfill(2)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=idx, y=on["chiller_q_w"] / 1000, name="冷量 kW", line=dict(color=PALETTE[0])))
    fig.add_trace(go.Scatter(x=idx, y=on["chiller_power_w"] / 1000, name="耗電 kW", line=dict(color=PALETTE[1]), yaxis="y2"))
    _layout(fig, "冰機冷量與耗電（運轉時間步）", "時間", "冷量 kW")
    fig.update_layout(yaxis2=dict(title="耗電 kW", overlaying="y", side="right", showgrid=False))
    fig.update_xaxes(type="category", nticks=12)
    return fig
