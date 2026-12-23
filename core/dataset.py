"""
讀取 EnergyPlus 內附的範例冰機資料集（DataSets/Chillers.idf）。

每台範例冰機前面都有一段註解，寫了廠牌、壓縮機種類、容量調節方式，例如：
    ! ElectricEIRChiller Carrier 19XR 1407kW/6.04COP/VSD
    ! Manufacturer = Carrier, Model Line = 19XR
    ! Compressor Type = Centrifugal, Condenser Type = Water
    ! Unloading Mechanism = VSD
這裡把註解和冰機物件、三條曲線一起讀進來。只讀 Chiller:Electric:EIR（一般版）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .curves import ChillerModel, Curve
from .idd import IDD
from .idf import IDFDocument, as_float

# 容量調節方式：資料集的英文 → 系統統一用的代號
UNLOADING_MAP = {
    "vsd": "VSD",
    "inlet vanes": "Vanes",
    "inlet guide vanes": "Vanes",
    "slide valve": "Valve",
    "none": "None",
    "na": "None",
}
UNLOADING_ZH = {"VSD": "變頻（VSD）", "Vanes": "定速＋入口導葉（Vanes）", "Valve": "滑閥（Slide Valve）", "None": "無／段數控制"}
COMPRESSOR_ZH = {"Centrifugal": "離心式", "Screw": "螺旋式", "Scroll": "渦卷式", "Reciprocating": "往復式"}


@dataclass
class ExampleChiller:
    name: str
    manufacturer: str
    model_line: str
    compressor: str          # Centrifugal / Screw / Scroll / Reciprocating
    unloading: str           # VSD / Vanes / Valve / None
    ref_cap_w: Optional[float]
    ref_cop: float
    ref_tchw: float
    ref_tcond: float
    chw_flow: Optional[float]
    cw_flow: Optional[float]
    min_plr: float
    max_plr: float
    opt_plr: float
    min_unload: float
    capft: Curve
    eirft: Curve
    eirfplr: Curve

    @property
    def ref_cap_kw(self) -> Optional[float]:
        return None if self.ref_cap_w is None else self.ref_cap_w / 1000

    def model(self) -> ChillerModel:
        return ChillerModel(ref_cap_w=self.ref_cap_w or 1.0, ref_cop=self.ref_cop, capft=self.capft,
                            eirft=self.eirft, eirfplr=self.eirfplr, min_plr=self.min_plr,
                            max_plr=self.max_plr, min_unload=self.min_unload)


def _meta_from_comment(pre: str, name: str) -> Dict[str, str]:
    meta = {}
    for key in ("Manufacturer", "Model Line", "Compressor Type", "Condenser Type", "Unloading Mechanism"):
        m = re.search(rf"{key}\s*=\s*([^,\n]+)", pre)
        if m:
            meta[key] = m.group(1).strip()
    # DOE-2 的兩台通用冰機沒有寫在註解裡，從名稱判斷
    low = name.lower()
    if "Compressor Type" not in meta:
        for c in ("Centrifugal", "Reciprocating", "Screw", "Scroll"):
            if c.lower() in low:
                meta["Compressor Type"] = c
    if "Unloading Mechanism" not in meta:
        tail = name.split("/")[-1].strip().lower()
        meta["Unloading Mechanism"] = {"vsd": "VSD", "vanes": "Inlet Vanes", "valve": "Slide Valve"}.get(tail, "None")
    if "Manufacturer" not in meta:
        meta["Manufacturer"] = name.split()[0] if name else ""
    return meta


def load_dataset(path: str | Path, idd: IDD) -> List[ExampleChiller]:
    doc = IDFDocument.load(path, idd)
    curves = {}
    for o in doc.all("Curve:Biquadratic", "Curve:Quadratic", "Curve:Cubic"):
        curves[o.name.lower()] = Curve.from_idf(doc, o)
    out: List[ExampleChiller] = []
    for o in doc.all("Chiller:Electric:EIR"):
        g = lambda f: doc.get_field(o, f)
        meta = _meta_from_comment(o.pre, o.name)
        try:
            capft = curves[g("Cooling Capacity Function of Temperature Curve Name").lower()]
            eirft = curves[g("Electric Input to Cooling Output Ratio Function of Temperature Curve Name").lower()]
            eirfplr = curves[g("Electric Input to Cooling Output Ratio Function of Part Load Ratio Curve Name").lower()]
        except KeyError:
            continue
        unl = UNLOADING_MAP.get(meta.get("Unloading Mechanism", "none").lower(), "None")
        out.append(ExampleChiller(
            name=o.name,
            manufacturer=meta.get("Manufacturer", ""),
            model_line=meta.get("Model Line", ""),
            compressor=meta.get("Compressor Type", ""),
            unloading=unl,
            ref_cap_w=as_float(g("Reference Capacity")),
            ref_cop=as_float(g("Reference COP")) or 0.0,
            ref_tchw=as_float(g("Reference Leaving Chilled Water Temperature")) or 6.67,
            ref_tcond=as_float(g("Reference Entering Condenser Fluid Temperature")) or 29.4,
            chw_flow=as_float(g("Reference Chilled Water Flow Rate")),
            cw_flow=as_float(g("Reference Condenser Fluid Flow Rate")),
            min_plr=as_float(g("Minimum Part Load Ratio")) or 0.1,
            max_plr=as_float(g("Maximum Part Load Ratio")) or 1.0,
            opt_plr=as_float(g("Optimum Part Load Ratio")) or 1.0,
            min_unload=as_float(g("Minimum Unloading Ratio")) or 0.2,
            capft=capft, eirft=eirft, eirfplr=eirfplr,
        ))
    return out
