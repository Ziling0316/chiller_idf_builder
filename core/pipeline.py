"""
把使用者的設定（ProjectConfig）變成：
1. 修正後的三條曲線（compute_curves）
2. 修改好的建築 IDF（build_idf）
每一個改動都記錄在 change log，輸出時讓使用者知道改了哪些地方。
"""
from __future__ import annotations

import copy

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .curves import eirfplr_ok, eirfplr_shape, ChillerModel, Curve, EIRFPLRFit, Renormalization, fit_eirfplr, renormalize
from .dataset import ExampleChiller
from .idf import IDFDocument, IDFObject, as_float
from .spec import ProjectConfig, PumpSettings, pump_power_w
from .designday import apply_design_days
from .schedules import apply_oa_lockout, apply_schedules
from .plant_edit import (apply_cw_setpoint, apply_primary_secondary, apply_common_pump_ems,
                         remove_secondary_pump_ems, is_shared_pump, apply_tower_spec, clone_chiller, merge_towers,
                         remove_other_chillers, rename_object, set_operation, undo_primary_secondary, is_primary_pump)
from .topology import CHILLER_TYPES, PUMP_TYPES, Topology, analyze


# ====================================================================== 曲線
@dataclass
class CurveSet:
    capft: Renormalization
    eirft: Renormalization
    eirfplr: Optional[EIRFPLRFit]
    eirfplr_curve: Curve                  # 最後寫進 IDF 的 EIRFPLR
    model: ChillerModel
    notes: List[str] = field(default_factory=list)


def curve_names(chiller_name: str) -> Dict[str, str]:
    return {"capft": f"{chiller_name} CAPFT", "eirft": f"{chiller_name} EIRFT", "eirfplr": f"{chiller_name} EIRFPLR"}


def _unit(c):
    """ProjectConfig 就取目前編輯的那台；ChillerUnit 直接用。"""
    return c.unit if hasattr(c, "units") else c


def compute_curves(cfg, ex: ExampleChiller) -> CurveSet:
    """cfg 可以是 ProjectConfig（用目前編輯的冰機）或 ChillerUnit。"""
    c = _unit(cfg)
    sync_fields(c)
    f, r, u = c.fields, c.ranges, c.user
    names = curve_names(c.name or "Chiller")
    cap = renormalize(ex.capft, f.ref_tchw, f.ref_tcond, names["capft"], r.tchw_min, r.tchw_max, r.tcond_min, r.tcond_max)
    eir = renormalize(ex.eirft, f.ref_tchw, f.ref_tcond, names["eirft"], r.tchw_min, r.tchw_max, r.tcond_min, r.tcond_max)
    notes = []
    pts = u.iplv_points()
    fit = None
    if len(pts) >= 2 and u.cap_kw and u.power_kw:
        # 形式由系統決定：4 點以上先試三次式（通過每一點）；形狀不合理改用查表（也通過每一點）；
        # 修正後的點本身就不是一路上升時（多半是資料或溫度曲線不合），才用二次式取最接近的平滑曲線
        common = dict(force_full_load=True, name=names["eirfplr"], xmin=f.eirfplr_xmin, xmax=f.eirfplr_xmax,
                      min_unload=f.min_unload, min_plr=f.min_plr)
        tries = ("cubic", "table", "quadratic") if len(pts) >= 4 else (("table", "quadratic") if len(pts) == 3 else ("quadratic",))
        for form in tries:
            fit = fit_eirfplr(pts, u.cap_kw, u.power_kw, cap.curve_after, eir.curve_after,
                              degree=3 if form == "cubic" else 2, form=form, **common)
            if form == "quadratic":
                break
            if form == "cubic" and eirfplr_ok(fit.curve):
                break
            if form == "table" and _monotone_points(fit.curve):
                break
        f.eirfplr_form = form
        f.eirfplr_degree = {"cubic": 3, "quadratic": 2, "table": 1}[form]
        if f.eirfplr_xmin is None:
            _extend_down(fit.curve, f.min_unload)
        sh = eirfplr_shape(fit.curve)
        if form == "cubic":
            notes.append("EIRFPLR 用三次式：IPLV 有 4 點，三次式剛好通過每一點，而且曲線形狀合理（負載越大耗電越多"
                         + (f"；有一段 {sh['drop'] * 100:.1f}% 的小起伏，在容許的 2% 以內" if sh["drop"] > 1e-4 else "") + "）。")
        elif form == "table":
            notes.append("EIRFPLR 用查表（Table:Lookup）：" +
                         ("三次式會轉彎超過 2%（負載變大耗電反而變小），所以" if len(pts) >= 4 else "IPLV 只有 3 點，") +
                         "把扣掉水溫影響後的點直接連成折線，每一點都準確，而且一路上升。")
        elif len(pts) >= 3:
            notes.append("EIRFPLR 用二次式：扣掉水溫影響後的點本身不是「負載越大耗電越多」，"
                         "三次式和查表都會轉彎，所以取最接近的平滑曲線。請檢查 IPLV 資料，或範例冰機的溫度曲線是否不適合這台冰機。")
        else:
            notes.append(f"EIRFPLR 用二次式：IPLV 只有 {len(pts)} 點。")
        moved = [r for r in fit.rows if r["x_fit"] > r["plr"] + 1e-9]
        if moved:
            notes.append("、".join(r["label"] for r in moved) + f" 在 EnergyPlus 眼中的 PLR 低於最低卸載比例 {f.min_unload:g}"
                         "（熱氣旁通區），EnergyPlus 會用最低卸載比例查 EIRFPLR，所以擬合時也放在最低卸載比例上。")
        eirfplr = fit.curve
    else:
        # IPLV 點不夠：沿用範例的 EIRFPLR（先調成 PLR=1 時等於 1）
        base = ex.eirfplr
        eirfplr = base.scaled(base.eval(1.0), name=names["eirfplr"])
        eirfplr.xmin = f.eirfplr_xmin if f.eirfplr_xmin is not None else base.xmin
        eirfplr.xmax = f.eirfplr_xmax if f.eirfplr_xmax is not None else base.xmax
        notes.append("IPLV 點數不足，部分負載曲線沿用範例冰機的形狀（只調成 PLR=1 時等於 1）。")
    # Maximum PLR 固定 1（送審資料只到 100%）；Optimum PLR 取額定水溫下 COP 最高的負載比例（Optimal 分配方式會用到）
    f.max_plr = 1.0
    f.opt_plr = optimum_plr(eirfplr, f.min_unload)
    model = ChillerModel(ref_cap_w=f.ref_cap_w, ref_cop=f.ref_cop, capft=cap.curve_after, eirft=eir.curve_after,
                         eirfplr=eirfplr, min_plr=f.min_plr, max_plr=f.max_plr, min_unload=f.min_unload)
    return CurveSet(capft=cap, eirft=eir, eirfplr=fit, eirfplr_curve=eirfplr, model=model, notes=notes)


# ====================================================================== IDF
@dataclass
class Change:
    object_type: str
    object_name: str
    field: str
    old: str
    new: str
    note: str = ""


class _Editor:
    def __init__(self, doc: IDFDocument):
        self.doc = doc
        self.changes: List[Change] = []

    def set(self, obj: IDFObject, fname: str, value, note: str = ""):
        if not self.doc.has_field(obj.type, fname):
            return
        old = self.doc.get_field(obj, fname)
        self.doc.set_field(obj, fname, value)
        new = self.doc.get_field(obj, fname)
        if old.strip().lower() != new.strip().lower():
            self.changes.append(Change(obj.type, obj.name, fname, old, new, note))

    def log(self, obj_type, name, field_, old, new, note=""):
        self.changes.append(Change(obj_type, name, field_, old, new, note))


_COMMON_CHILLER_FIELDS = ["Name", "Chilled Water Inlet Node Name", "Chilled Water Outlet Node Name",
                          "Condenser Inlet Node Name", "Condenser Outlet Node Name",
                          "Heat Recovery Inlet Node Name", "Heat Recovery Outlet Node Name"]
_COMMON_PUMP_FIELDS = ["Name", "Inlet Node Name", "Outlet Node Name", "Design Pump Head", "Design Power Consumption",
                       "Motor Efficiency", "Fraction of Motor Inefficiencies to Fluid Stream", "Pump Control Type",
                       "Pump Flow Rate Schedule Name", "Zone Name"]


def _convert(doc: IDFDocument, ed: _Editor, old: IDFObject, new_type: str, common: List[str]) -> IDFObject:
    """把物件換成另一種型式：同名欄位照抄，再把 Branch 等地方的型式參照一起換掉。"""
    values = {}
    for fname in common:
        if doc.has_field(old.type, fname) and doc.has_field(new_type, fname):
            values[fname] = doc.get_field(old, fname)
    new = doc.new_object(new_type, values, after=old)
    doc.remove(old)
    refs = doc.replace_type_references(old.type, new.type, old.name)
    ed.log(old.type, old.name, "物件型式", old.type, new.type,
           f"換成 {new.type}；同步更新 {len(refs)} 個參照（Branch、設備清單）")
    return new


def validate_units(cfg: ProjectConfig) -> List[str]:
    """冰機名稱與資料的基本檢查，回傳錯誤訊息（空的表示可以產生 IDF）。"""
    errs = []
    names = [u.name.strip() for u in cfg.units]
    if not cfg.units:
        errs.append("至少要有一台冰機。")
    if any(not n for n in names):
        errs.append("每一台冰機都要有名稱（步驟 0）。")
    dup = {n for n in names if n and names.count(n) > 1}
    if dup:
        errs.append("冰機名稱重複：" + "、".join(sorted(dup)))
    for u in cfg.units:
        if not u.example_name:
            errs.append(f"「{u.name or '未命名'}」還沒選範例冰機（步驟 2）。")
        if not u.user.cap_kw or not u.user.power_kw:
            errs.append(f"「{u.name or '未命名'}」還沒填額定能力與耗電（步驟 1）。")
    return errs


def _apply_chiller(doc: IDFDocument, ed: _Editor, chiller: IDFObject, unit, cs: CurveSet, ex: ExampleChiller) -> None:
    f = unit.fields
    chiller.tag = f"冰機建置系統：{unit.name}（{unit.user.model_name or '使用者冰機'}；範例曲線：{ex.name}）"
    names = curve_names(chiller.name)
    old_curves = [doc.get_field(chiller, fn) for fn in (
        "Cooling Capacity Function of Temperature Curve Name",
        "Electric Input to Cooling Output Ratio Function of Temperature Curve Name",
        "Electric Input to Cooling Output Ratio Function of Part Load Ratio Curve Name")]
    ed.set(chiller, "Reference Capacity", f.ref_cap_w, "額定冷凍能力（kW × 1000）")
    ed.set(chiller, "Reference COP", round(f.ref_cop, 4), "額定能力 ÷ 額定耗電")
    ed.set(chiller, "Reference Leaving Chilled Water Temperature", f.ref_tchw, "額定冰水出水溫")
    ed.set(chiller, "Reference Entering Condenser Fluid Temperature", f.ref_tcond, "額定冷卻水進水溫")
    ed.set(chiller, "Reference Chilled Water Flow Rate", round(f.chw_flow_m3s, 6), "LPM ÷ 60000")
    ed.set(chiller, "Reference Condenser Fluid Flow Rate", round(f.cw_flow_m3s, 6), "LPM ÷ 60000")
    ed.set(chiller, "Cooling Capacity Function of Temperature Curve Name", names["capft"])
    ed.set(chiller, "Electric Input to Cooling Output Ratio Function of Temperature Curve Name", names["eirft"])
    ed.set(chiller, "Electric Input to Cooling Output Ratio Function of Part Load Ratio Curve Name", names["eirfplr"])
    ed.set(chiller, "Minimum Part Load Ratio", f.min_plr)
    ed.set(chiller, "Maximum Part Load Ratio", f.max_plr)
    ed.set(chiller, "Optimum Part Load Ratio", f.opt_plr)
    ed.set(chiller, "Minimum Unloading Ratio", f.min_unload)
    ed.set(chiller, "Condenser Type", "WaterCooled")
    ed.set(chiller, "Fraction of Compressor Electric Consumption Rejected by Condenser", f.frac_to_condenser)
    ed.set(chiller, "Leaving Chilled Water Lower Temperature Limit", f.chw_lower_limit)
    ed.set(chiller, "Chiller Flow Mode", f.flow_mode)
    # 曲線：同名的舊曲線先刪掉，再把新的三條曲線放在冰機後面
    anchor = chiller
    for key, curve in (("capft", cs.capft.curve_after), ("eirft", cs.eirft.curve_after), ("eirfplr", cs.eirfplr_curve)):
        curve = curve.scaled(1.0, name=names[key]) if curve.name != names[key] else curve
        _remove_curve(doc, curve.name)
        note = {"capft": "溫度對製冷容量修正（已在額定點歸一）",
                "eirft": "溫度對耗電比修正（已在額定點歸一）",
                "eirfplr": "部分負載耗電比（用 IPLV 扣除水溫影響後擬合）" if curve.kind != "table"
                else "部分負載耗電比（用 IPLV 扣除水溫影響後的點做成查表）"}[key]
        for typ, vals in curve.idf_objects():
            anchor = doc.new_object(typ, vals, after=anchor, tag=f"冰機建置系統：{unit.name} {note}")
        ed.log(curve.idf_type, curve.name, "整條曲線", "", "新增", note)
    for old in old_curves:
        if old and old.lower() not in {n.lower() for n in names.values()} and not doc.references_to(old):
            for t in _remove_curve(doc, old):
                ed.log(t, old, "整條曲線", "舊曲線", "刪除", "已經沒有物件使用")


CURVE_OBJECT_TYPES = ("Curve:Biquadratic", "Curve:Quadratic", "Curve:Cubic", "Curve:Bicubic", "Curve:Linear", "Table:Lookup")


def _remove_curve(doc: IDFDocument, name: str) -> List[str]:
    """刪掉叫這個名稱的曲線；如果是查表，連它的自變數清單、自變數（沒有別人用的話）一起刪。回傳刪掉的型式。"""
    removed = []
    for o in list(doc.all(*CURVE_OBJECT_TYPES)):
        if o.name.lower() != name.lower():
            continue
        lists = [doc.get_field(o, "Independent Variable List Name")] if o.is_type("Table:Lookup") else []
        doc.remove(o)
        removed.append(o.type)
        for ln in lists:
            for lo in list(doc.all("Table:IndependentVariableList")):
                if lo.name.lower() == ln.lower() and not doc.references_to(lo.name):
                    vars_ = [v for v in lo.fields[1:] if v.strip()]
                    doc.remove(lo)
                    for vn in vars_:
                        for vo in list(doc.all("Table:IndependentVariable")):
                            if vo.name.lower() == vn.lower() and not doc.references_to(vo.name):
                                doc.remove(vo)
    # 系統自己產生的查表附屬物件（名稱固定），舊的先清掉，避免重新上傳時重複
    from .curves import table_object_names
    n = table_object_names(name)
    for t, nm in (("Table:IndependentVariableList", n["list"]), ("Table:IndependentVariable", n["var"])):
        for o in list(doc.all(t)):
            if o.name.lower() == nm.lower():
                doc.remove(o)
    return removed


def build_idf(doc: IDFDocument, cfg: ProjectConfig, examples, weather: Optional[dict] = None) -> List[Change]:
    """
    依設定修改建築 IDF。examples：範例冰機名稱 → ExampleChiller（dict），或 ExampleChiller 清單。
    步驟：移除迴路上其他冰機 → 冷卻水塔合併成一座 → 範本冰機換成 EIR、改成第一台的名稱 →
         複製出其他冰機 → 每台寫入欄位與曲線 → 重建運轉策略 → 共用泵浦 → 冷卻水塔 autosize。
    """
    exmap = examples if isinstance(examples, dict) else {e.name: e for e in examples}
    errs = validate_units(cfg)
    if errs:
        raise ValueError(" ".join(errs))
    ed = _Editor(doc)
    for t, n, what in undo_primary_secondary(doc):      # 重新上傳系統輸出的檔案：先還原之前的一次／二次泵
        ed.log(t, n, "整個物件", "", what, "重新建立一次／二次泵")
    base = doc.find_by_name(cfg.chiller_object, CHILLER_TYPES)
    if base is None:
        raise ValueError(f"建築 IDF 裡找不到冰機「{cfg.chiller_object}」")

    # ---- 1. 冰水迴路只留範本冰機、冷卻水塔只留一座
    log, plans = remove_other_chillers(doc, base.name)
    for t, n, what in log:
        ed.log(t, n, "整個物件" if what == "刪除" else "清單內容", "", what, "冰水迴路只留範本冰機")
    blocked = [p for p in plans if not p.ok]
    if blocked:
        raise ValueError("下列冰機沒辦法自動移除：" + "；".join(f"{p.name}（{p.reason}）" for p in blocked))
    if cfg.fixes.autosize_tower:
        log, plans = merge_towers(doc, base.name)
        for t, n, what in log:
            ed.log(t, n, "整個物件" if what == "刪除" else "清單內容", "", what, "冷卻水塔合併成一座")

    # ---- 2. 範本冰機：換成 EIR、改成第一台冰機的名稱
    if not base.is_type("Chiller:Electric:EIR"):
        base = _convert(doc, ed, base, "Chiller:Electric:EIR", _COMMON_CHILLER_FIELDS)
    first = cfg.units[0].name.strip()
    if base.name != first:
        old = base.name
        n = rename_object(doc, base, first)
        ed.log(base.type, first, "Name", old, first, f"改成使用者定義的名稱（同步更新 {n} 個參照）")

    # ---- 3. 其他冰機：從範本複製
    for u in cfg.units[1:]:
        for t, n, what in clone_chiller(doc, first, u.name.strip()):
            ed.log(t, n, "整個物件" if what.startswith("新增") else "清單內容", "", what, f"新增冰機 {u.name}")

    # ---- 4. 每台冰機的欄位與曲線（Chiller Flow Mode 跟著冰水泵）
    types = {}
    mode = chw_flow_mode(cfg, doc, analyze(doc, first))
    for u in cfg.units:
        sync_fields(u)
        u.fields.flow_mode = mode
        ch = doc.find_by_name(u.name.strip(), CHILLER_TYPES)
        ex = exmap.get(u.example_name)
        if ch is None or ex is None:
            raise ValueError(f"找不到冰機「{u.name}」或它的範例冰機")
        _apply_chiller(doc, ed, ch, u, compute_curves(u, ex), ex)
        types[u.name.strip()] = ch.type

    # ---- 5. 運轉策略
    stages = [(s.upper_kw, [n.strip() for n in s.chillers]) for s in cfg.stage_plan()]
    for t, n, what in set_operation(doc, first, stages, cfg.operation.distribution, types):
        ed.log(t, n, "運轉策略", "", what, "多台冰機的運轉策略")

    # ---- 6. 共用泵浦與迴路流量
    topo = analyze(doc, first)
    ps_mode = cfg.pump_system == "primary_secondary"
    for ps in effective_pumps(cfg):
        if ps.object_name and not (ps_mode and ps.role == "chw"):
            _apply_pump(doc, ed, ps)
    if ps_mode:
        sec = _pump_for(cfg, "chw")
        if sec is None:      # 沒選：用冰水迴路供應端原本的泵浦
            sp = analyze(doc, first).chw_loop
            sp = sp.pumps() if sp else []
            sec = PumpSettings(role="chw", object_name=sp[0].name) if len(sp) == 1 else None
        if sec is None:
            raise ValueError("一次／二次泵需要冰水迴路供應端有一台冰水泵（會改成水路用的共用變頻泵）")
        _apply_pump(doc, ed, shared_pump_settings(cfg, sec))
        sec_eff = next((p for p in effective_pumps(cfg) if p.role == "chw"), None)
        for t, n, fld, v in apply_primary_secondary(doc, cfg, first, sec.object_name, sec_eff):
            ed.log(t, n, fld, "", v, "一次／二次泵：水路用共用變頻泵")
        remove_secondary_pump_ems(doc)
    if cfg.fixes.fix_loop_max_flow:
        for lp, ps in ((topo.chw_loop, _pump_for(cfg, "chw")), (topo.cw_loop, _pump_for(cfg, "cw"))):
            if lp is None or ps is None:
                continue
            need = ps.max_flow_m3s
            if lp is topo.chw_loop and cfg.pump_system == "primary_secondary":
                need = max(need, cfg.total_chw_m3s())       # 一次側流量 = 各台冰機冰水量加總
            v = as_float(doc.get_field(lp.obj, "Maximum Loop Flow Rate"))
            if v is not None and v < need * 0.999:
                ed.set(lp.obj, "Maximum Loop Flow Rate", round(need, 6), "迴路最大流量不能小於泵浦流量")

    # ---- 7. 排程與溫度（冰水出水溫度、室內溫度、運轉時間）
    for t, n, fld, old_v, new_v, note in apply_schedules(doc, cfg, first):
        ed.log(t, n, fld, old_v, new_v, note)
    for t, n, fld, old_v, new_v, note in apply_oa_lockout(doc, cfg, first):
        ed.log(t, n, fld, old_v, new_v, note)

    # ---- 8. 設計日換成氣象檔的設計日
    if cfg.design_days.use_weather and weather and weather.get("epw"):
        for t, n, fld, old_v, new_v, note in apply_design_days(doc, weather["epw"], weather.get("ddy"), cfg.design_days.names)[0]:
            ed.log(t, n, fld, old_v, new_v, note)

    # ---- 9. 冰水迴路的設計條件（Sizing:Plant）跟冰機一致：建築裡 autosize 的盤管水量照這組條件算
    topo9 = analyze(doc, first)
    if topo9.chw_loop is not None:
        exit_c, dt_c = cfg.chw_design()
        sps = [o for o in doc.all("Sizing:Plant")
               if doc.get_field(o, "Plant or Condenser Loop Name").strip().lower() == topo9.chw_loop.name.lower()]
        for sp in sps:
            ed.set(sp, "Design Loop Exit Temperature", exit_c, "冰水迴路設計出水溫度 = 各台額定冰水出水溫度取最低")
            ed.set(sp, "Loop Design Temperature Difference", dt_c, "冰水迴路設計溫差 = 各台額定溫差依冰水量加權平均")

    # ---- 10. 冷卻水塔照設備表（變頻冷卻水塔），冷卻水出水溫度跟著濕球
    if cfg.fixes.autosize_tower:
        for t, n, fld, v in apply_tower_spec(doc, first, cfg.towers):
            ed.log(t, n, fld, "", v, "冷卻水塔照設備表（變頻冷卻水塔）")
    for t, n, fld, v in apply_cw_setpoint(doc, first, cfg.towers):
        ed.log(t, n, fld, "", v, "冷卻水出水溫度跟著室外濕球")

    # ---- 11. 一次／二次泵：共用泵 EMS 放在 IDF 最後面
    if ps_mode:
        sec_eff = next((p for p in effective_pumps(cfg) if p.role == "chw"), None)
        for t, n, fld, v in apply_common_pump_ems(doc, cfg, first, sec_eff):
            ed.log(t, n, fld, "", v, "共用泵的耗電與熱 = 原系統一次泵 + 二次泵")
    return ed.changes


def _pump_for(cfg: ProjectConfig, role: str) -> Optional[PumpSettings]:
    for p in effective_pumps(cfg):
        if p.role == role and p.object_name:
            return p
    return None


def shared_pump_settings(cfg: ProjectConfig, sec: PumpSettings) -> PumpSettings:
    """一次／二次泵時，冰水迴路入口那台共用變頻泵（讓水路算對）：
    最大流量 = 各台冰機冰水量加總、最低流量 0（盤管要多少就送多少）。
    設計揚程、設計耗電只用來定這台泵的總效率（= 泵浦總效率），實際揚程由 EMS 每次疊代改，
    讓耗電 = 一次泵 + 二次泵公式；馬達效率 0.9、損失熱進水比例 0 → 加進冰水的熱 = 0.9 × 耗電。"""
    from .plant_edit import MOTOR_EFF
    out = PumpSettings(**{**vars(sec)})
    out.speed = "variable"
    out.max_flow_m3s = cfg.total_chw_m3s()
    if not out.head_m:
        out.head_m = SECONDARY_HEAD_M
    out.power_w = round(out.max_flow_m3s * out.head_pa / cfg.pump_eff, 1)     # 總效率剛好 = 泵浦總效率
    out.min_flow_frac = 0.0
    out.curve_order = "linear"
    out.control_type = "Intermittent"
    out.motor_eff = MOTOR_EFF
    out.frac_to_fluid = 0.0
    return out


def condenser_pump_from_units(cfg: ProjectConfig, ps: PumpSettings) -> PumpSettings:
    """一次／二次泵時的冷卻水泵：每台冰機一台定頻冷卻水泵，EnergyPlus 的冷凝器接在冷卻水迴路需求端、
    沒辦法每台各掛一台，所以用一台變頻泵浦、耗電跟流量成正比（線性曲線）來代表「開幾台冰機就開幾台冷卻水泵」：
    最大流量 = 各台冷卻水量加總，設計耗電 = 各台冷卻水泵耗電加總，揚程 = 依水量加權平均。"""
    out = PumpSettings(**{**vars(ps)})
    flows = [u.user.cw_m3s for u in cfg.units]
    tot = sum(flows)
    out.speed = "variable"
    out.max_flow_m3s = tot
    out.head_m = round(sum(f * u.cwp_head_m for f, u in zip(flows, cfg.units)) / tot, 3) if tot > 0 else None
    out.power_w = round(sum(pump_power_w(f, u.cwp_head_m, cfg.pump_eff) for f, u in zip(flows, cfg.units)), 1)
    out.curve_order = "linear"
    out.min_flow_frac = 0.0
    out.control_type = "Intermittent"
    return out


def effective_pumps(cfg: ProjectConfig) -> List[PumpSettings]:
    """實際寫進 IDF 的泵浦設定。
    最大流量一律 = 步驟 1 各台冰機水量加總；設計耗電 = 水量 × 揚程 × ρg ÷ 泵浦總效率（沒填揚程時交給 EnergyPlus autosize）。
    一次／二次泵：冰水泵 = 二次冰水泵（一定變頻），冷卻水泵由每台冰機的冷卻水泵換算。"""
    out = []
    for p in cfg.pumps:
        if cfg.pump_system == "primary_secondary" and p.role == "cw":
            out.append(condenser_pump_from_units(cfg, p))
            continue
        q = PumpSettings(**{**vars(p)})
        if cfg.pump_system == "primary_secondary" and p.role == "chw":
            q.speed = "variable"
        q.max_flow_m3s = cfg.total_chw_m3s() if p.role == "chw" else cfg.total_cw_m3s()
        q.power_w = round(pump_power_w(q.max_flow_m3s, q.head_m, cfg.pump_eff), 1) if q.head_m else None
        out.append(q)
    return out


def _apply_pump(doc: IDFDocument, ed: _Editor, ps: PumpSettings) -> None:
    pump = doc.find_by_name(ps.object_name, PUMP_TYPES)
    if pump is None:
        raise ValueError(f"建築 IDF 裡找不到泵浦「{ps.object_name}」")
    if pump.type.lower().startswith("headeredpumps"):
        raise ValueError(f"「{ps.object_name}」是多台並聯泵組（{pump.type}），這個系統目前只支援單台泵浦")
    want = "Pump:VariableSpeed" if ps.speed == "variable" else "Pump:ConstantSpeed"
    if pump.type.lower() != want.lower():
        pump = _convert(doc, ed, pump, want, _COMMON_PUMP_FIELDS)
    role = "冰水泵" if ps.role == "chw" else "冷卻水泵"
    pump.tag = f"冰機建置系統：{role}（{'變頻' if ps.speed == 'variable' else '定頻'}）"
    flow_field = "Design Maximum Flow Rate" if ps.speed == "variable" else "Design Flow Rate"
    ed.set(pump, flow_field, round(ps.max_flow_m3s, 6), "LPM ÷ 60000")
    ed.set(pump, "Design Pump Head", "" if ps.head_pa is None else round(ps.head_pa),
           "揚程（公尺水柱 × 9806.65）；空白 = EnergyPlus 預設 179352 Pa")
    ed.set(pump, "Design Power Consumption", "autosize" if ps.power_w is None else round(ps.power_w, 1))
    ed.set(pump, "Motor Efficiency", ps.motor_eff)
    ed.set(pump, "Fraction of Motor Inefficiencies to Fluid Stream", ps.frac_to_fluid)
    ed.set(pump, "Pump Control Type", ps.control_type)
    if ps.speed == "variable":
        for i, c in enumerate(ps.coeffs, start=1):
            ed.set(pump, f"Coefficient {i} of the Part Load Performance Curve", c)
        ed.set(pump, "Design Minimum Flow Rate", round(ps.min_flow_frac * ps.max_flow_m3s, 6), "最低流量比例 × 最大流量")
        ed.set(pump, "Design Minimum Flow Rate Fraction", ps.min_flow_frac)


# ====================================================================== 預設值
def sync_fields(unit) -> None:
    """冰機的額定欄位一律跟步驟一的資料一致（步驟三不再讓使用者改）。"""
    u, f = unit.user, unit.fields
    f.ref_cap_w = round(u.cap_kw * 1000, 1)
    f.ref_cop = round(u.cop, 4)
    f.ref_tchw = u.chw_supply
    f.ref_tcond = u.cw_in
    f.chw_flow_m3s = round(u.chw_m3s, 6)
    f.cw_flow_m3s = round(u.cw_m3s, 6)
    f.frac_to_condenser = 1.0 if u.motor in ("半密閉", "全密閉") else min(max(float(u.heat_to_condenser), 0.0), 1.0)
    # EIRFPLR 擬合的固定做法：滿載點強制等於 1、最小 x 取資料最低 PLR、最大 x = 1
    f.force_full_load = True
    f.eirfplr_xmin = None
    f.eirfplr_xmax = 1.0


def optimum_plr(eirfplr: Curve, min_unload: float) -> float:
    """額定水溫下 COP 最高的負載比例：COP ∝ PLR ÷ EIRFPLR(max(PLR, 最低卸載比例))，在最低卸載比例～1 之間找最大值。"""
    lo = max(min_unload, eirfplr.xmin if eirfplr.xmin is not None else 0.0, 0.01)
    p = np.linspace(lo, 1.0, 100)
    cop = p / eirfplr.eval(np.maximum(p, min_unload))
    return round(float(p[int(np.argmax(cop))]), 2)


def _reasonable_eirfplr(curve: Curve) -> bool:
    """部分負載耗電曲線要合理：有效範圍內都大於 0，負載變大時耗電比回落不超過 2%。"""
    return eirfplr_ok(curve)


def _monotone_points(curve: Curve) -> bool:
    """查表的點要「負載越大耗電越多」且都大於 0。"""
    ys = curve.ys or []
    return bool(ys) and min(ys) > 0 and all(b > a for a, b in zip(ys, ys[1:]))


def _extend_down(curve: Curve, min_unload: float) -> None:
    """有效範圍的下限自動往下延伸到最低卸載比例（曲線在延伸段仍然合理才延伸），
    這樣 PLR 在最低卸載比例～最低資料點之間時，EnergyPlus 不會卡在邊界。"""
    if curve.xmin is None or min_unload >= curve.xmin - 1e-9 or min_unload <= 0:
        return
    old = curve.xmin
    curve.xmin = round(float(min_unload), 4)
    if not eirfplr_ok(curve):
        curve.xmin = old


def chw_flow_mode(cfg: ProjectConfig, doc: IDFDocument, topo: Optional[Topology]) -> str:
    """冰機的 Chiller Flow Mode 跟著冰水泵：變頻 → LeavingSetpointModulated，定頻 → ConstantFlow。
    步驟六沒有指定冰水泵時，看建築檔冰水迴路上原本的泵浦。
    一次／二次泵：一次冰水泵是定頻，冰機吃到的冰水量固定 → ConstantFlow。"""
    if cfg.pump_system == "primary_secondary":
        return "ConstantFlow"
    ps = _pump_for(cfg, "chw")
    if ps is not None and ps.object_name:
        variable = ps.speed == "variable"
    else:
        pumps = topo.chw_loop.pumps() if topo and topo.chw_loop else []
        obj = doc.find_by_name(pumps[0].name, PUMP_TYPES) if pumps else None
        variable = obj is None or obj.is_type("Pump:VariableSpeed", "HeaderedPumps:VariableSpeed")
    return "LeavingSetpointModulated" if variable else "ConstantFlow"


def default_fields(cfg: ProjectConfig, ex: Optional[ExampleChiller] = None):
    """依步驟一的資料，帶入步驟三的欄位預設值。"""
    u, f = cfg.user, cfg.fields
    sync_fields(_unit(cfg))
    if u.min_unload_hint:
        f.min_unload = f.min_plr = float(u.min_unload_hint)
    return f


def default_ranges(cfg: ProjectConfig, ex: ExampleChiller):
    c = ex.capft
    r = cfg.ranges
    r.tchw_min, r.tchw_max = c.xmin, c.xmax
    r.tcond_min, r.tcond_max = c.ymin, c.ymax
    return r


SECONDARY_HEAD_M = 33.4     # 二次冰水泵揚程預設：海科館 SCP-D1～D5


def default_pumps(cfg: ProjectConfig, doc: IDFDocument, topo: Topology) -> List[PumpSettings]:
    """從建築 IDF 找到冰水泵、冷卻水泵，帶入最大流量（= 冰機額定水量）、揚程等預設值。"""
    if any(is_primary_pump(o.name) or is_shared_pump(o.name) for o in doc.all(*PUMP_TYPES)) or \
            any(o.name.startswith("冰機建置系統 冰水一次側入口管") for o in doc.all("Pipe:Adiabatic")):
        doc = copy.deepcopy(doc)              # 系統之前輸出的檔案：先還原一次／二次泵再找泵浦
        undo_primary_secondary(doc)
        names = [n for _, n in topo.chillers] if topo.chillers else []
        key = cfg.chiller_object if cfg.chiller_object in names else (names[0] if names else cfg.chiller_object)
        topo = analyze(doc, key)
    out = []
    u = cfg.units[0].user
    for role, lp, flow, dp in (("chw", topo.chw_loop, cfg.total_chw_m3s(), u.evap_dp_maq),
                               ("cw", topo.cw_loop, cfg.total_cw_m3s(), u.cond_dp_maq)):
        ps = PumpSettings(role=role, max_flow_m3s=flow)
        pumps = lp.pumps() if lp else []
        if pumps:
            ps.object_name = pumps[0].name
            obj = doc.find_by_name(pumps[0].name, PUMP_TYPES)
            if obj is not None:
                ps.speed = "variable" if obj.is_type("Pump:VariableSpeed", "HeaderedPumps:VariableSpeed") else "constant"
                head = as_float(doc.get_field(obj, "Design Pump Head")) if doc.has_field(obj.type, "Design Pump Head") else None
                ps.head_m = round(head / 9806.65, 4) if head else None
                eff = as_float(doc.get_field(obj, "Motor Efficiency")) if doc.has_field(obj.type, "Motor Efficiency") else None
                ps.motor_eff = eff or 0.9
                ctl = doc.get_field(obj, "Pump Control Type") if doc.has_field(obj.type, "Pump Control Type") else ""
                ps.control_type = "Continuous" if ctl.lower() == "continuous" else "Intermittent"
        if role == "chw" and u.min_chw_flow_frac:
            ps.min_flow_frac = u.min_chw_flow_frac
        if role == "cw" and u.min_cw_flow_frac:
            ps.min_flow_frac = u.min_cw_flow_frac
        ps.curve_order = "cubic" if ps.speed == "variable" else "linear"
        if cfg.pump_system == "primary_secondary" and role == "chw":
            ps.speed, ps.curve_order = "variable", "cubic"
            ps.head_m = SECONDARY_HEAD_M
            ps.power_w = None
            ps.min_flow_frac = u.min_chw_flow_frac or 0.3
        out.append(ps)
    return out
