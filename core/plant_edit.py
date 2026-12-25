"""
移除冰水迴路上「使用者冰機以外」的其他冰機。

範例建築常常一個冰水迴路有兩台以上的冰機（例如 Big Chiller + Little Chiller），
但案場可能只有一台。移除一台冰機要一起處理這些地方，不然 EnergyPlus 會找不到東西而停止：

  1. 冰機所在的 Branch（冰水側、冷卻水側、熱回收側）整條刪掉；Branch 上如果還有這台冰機專用的泵浦，一起刪掉
  2. BranchList、Connector:Splitter、Connector:Mixer 裡的這條 Branch 名稱拿掉
  3. PlantEquipmentList（設備運轉清單）：
       清單裡已經有使用者冰機 → 直接拿掉這台
       清單裡沒有使用者冰機   → 換成使用者冰機（不然某個負載區間會沒有冰機可以開）
  4. 只設定這台冰機出水節點的 SetpointManager、NodeList 裡的節點、OutdoorAir:Node（氣冷冷凝器）
  5. 只給這台冰機用的曲線、Output:Variable、FaultModel

有任何系統不認得的參照（例如 EMS 程式、ComponentSetpoint 運轉策略、跟冰蓄冷串聯）就不動這台冰機，
並說明原因，讓使用者決定要保留或自己改建築檔。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from .idf import IDFDocument, IDFObject, comment_blocks, commented_object, strip_system_comments
from .spec import RHO_G, pump_power_w
from .topology import CHILLER_TYPES, PUMP_TYPES, analyze

_PUMPS = {p.lower() for p in PUMP_TYPES}
# 負載區間式的運轉策略：欄位是 名稱, (下限, 上限, 設備清單名稱) × N
_RANGE_SCHEMES = {"plantequipmentoperation:coolingload", "plantequipmentoperation:heatingload",
                  "plantequipmentoperation:outdoordrybulb", "plantequipmentoperation:outdoorwetbulb",
                  "plantequipmentoperation:outdoorrelativehumidity", "plantequipmentoperation:outdoordewpoint",
                  "plantequipmentoperation:outdoordrybulbdifference", "plantequipmentoperation:outdoorwetbulbdifference",
                  "plantequipmentoperation:outdoordewpointdifference"}


@dataclass
class Removal:
    """一台冰機的移除計畫。ok = False 時 reason 說明為什麼不能自動移除。"""
    type: str
    name: str
    ok: bool = True
    reason: str = ""
    delete: List[IDFObject] = field(default_factory=list)            # 整個刪掉的物件
    edits: List[Tuple[IDFObject, List[str], str]] = field(default_factory=list)  # (物件, 新欄位, 說明)
    notes: List[str] = field(default_factory=list)

    def block(self, why: str):
        if self.ok:
            self.ok, self.reason = False, why


def other_chillers(doc: IDFDocument, keep: str) -> List[Tuple[str, str]]:
    """跟使用者冰機接在同一個冰水迴路（供應端）的其他冰機：[(型式, 名稱)]。"""
    topo = analyze(doc, keep)
    if topo.chw_loop is None:
        return []
    out, seen = [], set()
    for c in topo.chw_loop.supply_components:
        if c.type.lower().startswith("chiller") and c.name.lower() != keep.lower() and c.name.lower() not in seen:
            out.append((c.type, c.name))
            seen.add(c.name.lower())
    return out


def _groups(b: IDFObject) -> List[Tuple[str, str, str, str]]:
    """Branch 的元件：每 4 個欄位一組（型式、名稱、入口節點、出口節點），從第 3 個欄位開始。"""
    f = b.fields
    return [(f[i], f[i + 1], f[i + 2] if i + 2 < len(f) else "", f[i + 3] if i + 3 < len(f) else "")
            for i in range(2, len(f) - 1, 4) if f[i]]


def _loop_equipment_lists(doc: IDFDocument, loop_obj: IDFObject) -> Set[str]:
    """迴路的運轉策略用到哪些設備清單（PlantEquipmentList / CondenserEquipmentList 名稱，小寫）。"""
    out: Set[str] = set()
    plant = loop_obj.type.lower() == "plantloop"
    try:
        schemes_name = doc.get_field(loop_obj, "Plant Equipment Operation Scheme Name" if plant
                                     else "Condenser Equipment Operation Scheme Name")
    except KeyError:
        return out
    for s in doc.all("PlantEquipmentOperationSchemes" if plant else "CondenserEquipmentOperationSchemes"):
        if s.name.lower() != schemes_name.lower():
            continue
        f = s.fields
        for i in range(1, len(f) - 1, 3):          # (策略型式, 策略名稱, 時間表) × N
            stype, sname = f[i].lower(), f[i + 1].lower()
            for o in doc.all():
                if o.type.lower() != stype or o.name.lower() != sname:
                    continue
                if stype in _RANGE_SCHEMES:
                    start = 4 if stype.endswith("difference") else 3     # 溫差型多一個參考節點欄位
                    out |= {o.fields[k].lower() for k in range(start, len(o.fields), 3) if o.fields[k]}
                elif stype == "plantequipmentoperation:uncontrolled" and len(o.fields) > 1:
                    out.add(o.fields[1].lower())
    return out


def plan_removal(doc: IDFDocument, ctype: str, cname: str, keep: str, loop=None) -> Removal:
    """
    移除 cname（冰機或冷卻水塔）的計畫。keep 是同一個迴路上要保留的那台（設備清單變空時用它補上）。
    loop 是兩者所在的迴路（LoopInfo）；沒給時當作冰機，用 keep 所在的冰水迴路。
    """
    r = Removal(ctype, cname)
    low = cname.lower()
    if ctype.lower().startswith("chillerheater"):
        r.block("這是冷暖兩用機組（同時供應熱水），移除會影響熱水迴路")
        return r
    chiller = doc.find_by_name(cname, [ctype])
    family = "coolingtower" if ctype.lower().startswith("coolingtower") else "chiller"
    keep_obj = next((o for o in doc.all() if o.type.lower().startswith(family) and o.name.lower() == keep.lower()), None)
    if chiller is None or keep_obj is None:
        r.block("建築檔裡找不到這台設備")
        return r
    if loop is None:
        loop = analyze(doc, keep).chw_loop
    list_type = "plantequipmentlist" if loop.obj.type.lower() == "plantloop" else "condenserequipmentlist"
    deleted: Set[int] = {id(chiller)}
    r.delete.append(chiller)

    # ---- 1. Branch：只能有這台冰機和它專用的泵浦
    branch_names: Set[str] = set()
    nodes: Set[str] = set()
    removed_pumps: List[Tuple[str, str]] = []
    edited: Set[int] = set()
    for b in doc.all("Branch"):
        comps = _groups(b)
        idx = [k for k, (_, n, _, _) in enumerate(comps) if n.lower() == low]
        if not idx:
            continue
        extra = [(t, n) for t, n, _, _ in comps if n.lower() != low and t.lower() not in _PUMPS]
        if extra and family == "coolingtower" and len(idx) == 1 and \
                all(t.lower().startswith("coolingtower") for t, _ in extra) and len(extra) == len(comps) - 1:
            # 串聯的冷卻水塔：只拿掉這一座，把相鄰那座接到原本的進出口節點
            k = idx[0]
            groups = [list(g) for g in comps]
            _, _, i_node, o_node = groups[k]
            if k > 0:
                nb, nb_field, new_node, dead = groups[k - 1], "Water Outlet Node Name", o_node, i_node
                nb[3] = o_node
            else:
                nb, nb_field, new_node, dead = groups[k + 1], "Water Inlet Node Name", i_node, o_node
                nb[2] = i_node
            nobj = doc.find_by_name(nb[1], [nb[0]])
            if nobj is None or not doc.has_field(nobj.type, nb_field):
                r.block(f"串聯的冷卻水塔「{nb[1]}」沒辦法重新接管")
                return r
            nf = list(nobj.fields)
            ix = doc.idd.obj(nobj.type).index(nb_field)
            while len(nf) <= ix:
                nf.append("")
            nf[ix] = new_node
            del groups[k]
            r.edits.append((b, b.fields[:2] + [x for g in groups for x in g], f"拿掉串聯的 {cname}"))
            r.edits.append((nobj, nf, f"{nb_field} 改接 {new_node}"))
            edited |= {id(b), id(nobj)}
            nodes.add(dead.lower())
            continue
        if extra:
            r.block(f"Branch「{b.name}」上還串著其他設備（{'、'.join(n for _, n in extra)}），不能整條刪掉")
            return r
        branch_names.add(b.name.lower())
        r.delete.append(b)
        deleted.add(id(b))
        for t, n, i_node, o_node in comps:
            nodes |= {x.lower() for x in (i_node, o_node) if x}
            if t.lower() in _PUMPS:
                p = doc.find_by_name(n, [t])
                if p is not None:
                    removed_pumps.append((t, n))
                    r.delete.append(p)
                    deleted.add(id(p))
    if not branch_names and not edited:
        r.block("找不到這台設備接在哪條 Branch")
        return r
    # 冰機自己的節點欄位（氣冷冰機的冷凝器入口節點不在 Branch 上）
    idd_def = doc.idd.obj(chiller.type) if doc.idd else None
    if idd_def is not None:
        for k, fd in enumerate(idd_def.fields):
            if "node name" in fd.name.lower() and k < len(chiller.fields) and chiller.fields[k]:
                nodes.add(chiller.fields[k].lower())

    # ---- 2～5. 掃過所有物件，看誰還參照到冰機名稱、泵浦名稱、Branch 名稱、節點
    chw_lists = _loop_equipment_lists(doc, loop.obj)
    pump_names = {n.lower() for _, n in removed_pumps}
    curve_refs = [v for v in chiller.fields[1:] if v]
    for o in doc.all():
        if id(o) in deleted or id(o) in edited:
            continue
        t = o.type.lower()
        vals = [v.strip().lower() for v in o.fields]
        hit_name = low in vals[1:] or (t.startswith("output:") and vals and vals[0] == low)
        hit_pump = any(v in pump_names for v in vals)
        hit_branch = any(v in branch_names for v in vals[1:])
        hit_node = any(v in nodes for v in vals)
        if not (hit_name or hit_pump or hit_branch or hit_node):
            continue
        if t.startswith("output:") or t.startswith("faultmodel:"):
            r.delete.append(o)
            deleted.add(id(o))
            continue
        if t in ("plantequipmentlist", "condenserequipmentlist") and hit_name and not (hit_pump or hit_branch or hit_node):
            new = [o.fields[0]]
            pairs = [(o.fields[k], o.fields[k + 1]) for k in range(1, len(o.fields) - 1, 2) if o.fields[k + 1]]
            has_keep = any(n.lower() == keep.lower() for _, n in pairs)
            for pt, pn in pairs:
                if pn.lower() != low:
                    new += [pt, pn]
                elif not has_keep and t == list_type and o.name.lower() in chw_lists:
                    new += [keep_obj.type, keep_obj.name]
                    has_keep = True
                    r.notes.append(f"設備清單「{o.name}」原本只開 {cname}，改成開 {keep}")
            if len(new) == 1:
                if [x for x in doc.references_to(o.name, exclude=o) if id(x) not in deleted]:
                    r.block(f"設備清單「{o.name}」移除後會變成空的，而且它不屬於同一個迴路")
                    return r
                r.delete.append(o)            # 沒有任何運轉策略用到的空清單，直接刪掉
                deleted.add(id(o))
                continue
            r.edits.append((o, new, f"拿掉 {cname}"))
            continue
        if t in ("branchlist", "connector:splitter", "connector:mixer") and hit_branch and not (hit_name or hit_node):
            new = [o.fields[0]]
            for k, v in enumerate(o.fields[1:], start=1):
                if v.strip().lower() in branch_names:
                    if t != "branchlist" and k == 1:
                        r.block(f"{o.type}「{o.name}」的入口／出口就是這台設備的 Branch，不能移除")
                        return r
                    continue
                new.append(v)
            if t == "branchlist" and (o.fields[1].strip().lower() in branch_names or
                                      o.fields[-1].strip().lower() in branch_names):
                r.block(f"這台冰機在 BranchList「{o.name}」的第一條或最後一條（串聯在迴路進出口），不能直接移除")
                return r
            r.edits.append((o, new, "拿掉冰機的 Branch"))
            continue
        if t.startswith("setpointmanager:") and hit_node and not (hit_name or hit_pump or hit_branch):
            last = next((v for v in reversed(vals) if v), "")
            others = [v for v in vals[1:-1] if v in nodes]
            if last in nodes and not others:
                r.delete.append(o)
                deleted.add(id(o))
                continue
        if t in ("nodelist", "outdoorair:nodelist") and hit_node and not (hit_name or hit_pump or hit_branch):
            start = 1 if t == "nodelist" else 0
            keep_vals = [v for v in o.fields[start:] if v and v.strip().lower() not in nodes]
            if keep_vals:
                r.edits.append((o, o.fields[:start] + keep_vals, "拿掉冰機的節點"))
                continue
            if t == "outdoorair:nodelist":
                r.delete.append(o)
                deleted.add(id(o))
                continue
        if t == "outdoorair:node" and vals and vals[0] in nodes:
            r.delete.append(o)
            deleted.add(id(o))
            continue
        what = "" if hit_name else "的專用泵浦" if hit_pump else "的 Branch" if hit_branch else "的節點"
        r.block(f"{o.type}「{o.name}」用到這台設備{what}，系統不會自動修改這種物件")
        return r

    # ---- 曲線：只有這台冰機在用的才刪
    for v in curve_refs:
        for o in doc.all():
            t = o.type.lower()
            if (t.startswith("curve:") or t.startswith("table:")) and o.name.lower() == v.lower() and id(o) not in deleted:
                users = [x for x in doc.references_to(o.name, exclude=o) if id(x) not in deleted]
                if not users:
                    r.delete.append(o)
                    deleted.add(id(o))
    if removed_pumps:
        r.notes.append("一起刪除專用泵浦：" + "、".join(n for _, n in removed_pumps))
    return r


def apply_removal(doc: IDFDocument, r: Removal) -> List[Tuple[str, str, str]]:
    """套用移除計畫，回傳 (物件型式, 物件名稱, 做了什麼) 清單。"""
    out = []
    for o in r.delete:
        doc.remove(o)
        out.append((o.type, o.name, "刪除"))
    for o, new, note in r.edits:
        o.fields = list(new)
        o.modified = True
        out.append((o.type, o.name, note))
    return out


def remove_other_chillers(doc: IDFDocument, keep: str) -> Tuple[List[Tuple[str, str, str]], List[Removal]]:
    """
    把冰水迴路上 keep 以外的冰機都移除（能移除的才移除）。
    回傳 (修改紀錄, 每台冰機的計畫)。一台一台處理，每處理完一台就重新分析，互不影響。
    """
    log: List[Tuple[str, str, str]] = []
    plans: List[Removal] = []
    done: Set[str] = set()
    while True:
        todo = [(t, n) for t, n in other_chillers(doc, keep) if n.lower() not in done]
        if not todo:
            break
        t, n = todo[0]
        done.add(n.lower())
        r = plan_removal(doc, t, n, keep)
        plans.append(r)
        if r.ok:
            log += apply_removal(doc, r)
    return log, plans


def describe(plans: List[Removal]) -> Dict[str, List[str]]:
    return {"removed": [p.name for p in plans if p.ok], "kept": [f"{p.name}（{p.reason}）" for p in plans if not p.ok]}


# ====================================================================== 冷卻水塔：多座合併成一座
def merge_towers(doc: IDFDocument, keep_chiller: str) -> Tuple[List[Tuple[str, str, str]], List[Removal]]:
    """冷卻水迴路上有兩座以上冷卻水塔時，只留第一座（之後改成 autosize，依總水量決定大小）。"""
    log: List[Tuple[str, str, str]] = []
    plans: List[Removal] = []
    done: Set[str] = set()
    while True:
        cw = analyze(doc, keep_chiller).cw_loop
        towers = cw.towers() if cw else []
        if len(towers) <= 1:
            break
        keep = towers[0]
        todo = [t for t in towers[1:] if t.name.lower() not in done]
        if not todo:
            break
        t = todo[0]
        done.add(t.name.lower())
        r = plan_removal(doc, t.type, t.name, keep.name, cw)
        plans.append(r)
        if r.ok:
            log += apply_removal(doc, r)
    return log, plans


TOWER_INFO_FIELDS = ["Design Water Flow Rate", "Design Air Flow Rate", "High Fan Speed Air Flow Rate", "Design Fan Power",
                     "High Fan Speed Fan Power", "Design U-Factor Times Area Value", "Nominal Capacity", "Performance Input Method"]


def tower_info(doc: IDFDocument, tower: IDFObject) -> Dict[str, str]:
    return {f: doc.get_field(tower, f) for f in TOWER_INFO_FIELDS if doc.has_field(tower.type, f)}


TOWER_WB_DEFAULT = 25.6      # EnergyPlus 的預設設計濕球溫度


def tower_wetbulb(doc: IDFDocument, tower: IDFObject) -> float:
    """冷卻水塔目前的設計濕球溫度（空白 = EnergyPlus 預設 25.6°C）。"""
    if not doc.has_field(tower.type, "Design Inlet Air Wet-Bulb Temperature"):
        return TOWER_WB_DEFAULT
    v = doc.get_field(tower, "Design Inlet Air Wet-Bulb Temperature")
    try:
        return float(v) if v and float(v) != 0 else TOWER_WB_DEFAULT
    except ValueError:
        return TOWER_WB_DEFAULT


TOWER_TAG = "冰機建置系統"
# 變頻冷卻水塔（Merkel）需要的四條曲線，係數取自 EnergyPlus 範例 CoolingTower_MerkelVariableSpeed.idf
TOWER_CURVES = {
    "fan": ("Curve:Cubic", f"{TOWER_TAG} 冷卻水塔風扇耗電比 vs 風量比",
            {"Coefficient1 Constant": 0.02, "Coefficient2 x": 0.0, "Coefficient3 x**2": 0.0, "Coefficient4 x**3": 0.98,
             "Minimum Value of x": 0.2, "Maximum Value of x": 1.0, "Minimum Curve Output": 0.0, "Maximum Curve Output": 1.0}),
    "ua_air": ("Curve:Quadratic", f"{TOWER_TAG} 冷卻水塔 UA vs 風量比",
               {"Coefficient1 Constant": 0.0, "Coefficient2 x": 1.3, "Coefficient3 x**2": -0.3,
                "Minimum Value of x": 0.2, "Maximum Value of x": 1.0, "Minimum Curve Output": 0.0, "Maximum Curve Output": 1.0}),
    "ua_wb": ("Curve:Linear", f"{TOWER_TAG} 冷卻水塔 UA vs 濕球溫差",
              {"Coefficient1 Constant": 1.0, "Coefficient2 x": 0.0081, "Minimum Value of x": -10.0, "Maximum Value of x": 25.0,
               "Minimum Curve Output": 0.85, "Maximum Curve Output": 1.3}),
    "ua_water": ("Curve:Quadratic", f"{TOWER_TAG} 冷卻水塔 UA vs 水量比",
                 {"Coefficient1 Constant": 0.1082, "Coefficient2 x": 1.667, "Coefficient3 x**2": -0.7713,
                  "Minimum Value of x": 0.3, "Maximum Value of x": 1.0, "Minimum Curve Output": 0.5, "Maximum Curve Output": 1.1}),
}
_TOWER_KEEP = ["Name", "Water Inlet Node Name", "Water Outlet Node Name", "Outdoor Air Inlet Node Name",
               "Evaporation Loss Mode", "Evaporation Loss Factor", "Drift Loss Percent", "Blowdown Calculation Mode",
               "Blowdown Concentration Ratio", "Blowdown Makeup Water Usage Schedule Name", "Supply Water Storage Tank Name",
               "End-Use Subcategory"]
MERKEL = "CoolingTower:VariableSpeed:Merkel"


def apply_tower_spec(doc: IDFDocument, keep_chiller: str, spec) -> List[Tuple[str, str, str, str]]:
    """
    冷卻水塔照設備表設定（所有座已合併成一座）：
      換成變頻冷卻水塔 CoolingTower:VariableSpeed:Merkel；設計水量、風扇耗電、風扇數（cell）照設備表加總；
      設計濕球、接近溫度（出水 − 濕球）、溫差（進水 − 出水）照設備表；UA 由 EnergyPlus 依這組設計條件 autosize。
      冷卻水迴路如果有 Sizing:Plant，改成跟設備表的設計出水溫度與溫差一致。
    spec 是 TowerSpec。回傳 (物件型式, 名稱, 欄位, 新值)。
    """
    out: List[Tuple[str, str, str, str]] = []
    cw = analyze(doc, keep_chiller).cw_loop
    if cw is None or not cw.towers():
        return out
    t = cw.towers()[0]
    old = doc.find_by_name(t.name, [t.type])
    if old is None:
        return out
    # 曲線（同名先刪，避免重新上傳系統輸出的 IDF 時重複）
    for typ, name, vals in TOWER_CURVES.values():
        for o in doc.all("Curve:Cubic", "Curve:Quadratic", "Curve:Linear"):
            if o.name.lower() == name.lower():
                doc.remove(o)
        doc.new_object(typ, {"Name": name, **vals}, after=old, tag=f"{TOWER_TAG}：變頻冷卻水塔用的曲線")
    values = {f: doc.get_field(old, f) for f in _TOWER_KEEP if doc.has_field(old.type, f) and doc.has_field(MERKEL, f)}
    approach = round(spec.t_out - spec.wetbulb, 3)
    rng = round(spec.t_in - spec.t_out, 3)
    values.update({
        "Performance Input Method": "UFactorTimesAreaAndDesignWaterFlowRate",
        "Heat Rejection Capacity and Nominal Capacity Sizing Ratio": 1.25,
        "Free Convection Nominal Capacity": "autocalculate",
        "Free Convection Nominal Capacity Sizing Factor": 0.1,
        "Design Water Flow Rate": round(spec.total_flow_lpm() / 60000, 6),
        "Design Air Flow Rate": "autosize",
        "Minimum Air Flow Rate Ratio": spec.min_air_ratio,
        "Design Fan Power": round(spec.total_fan_kw() * 1000, 1),
        "Fan Power Modifier Function of Air Flow Rate Ratio Curve Name": TOWER_CURVES["fan"][1],
        "Free Convection Regime Air Flow Rate": "autocalculate",
        "Free Convection Regime Air Flow Rate Sizing Factor": 0.1,
        "Design Air Flow Rate U-Factor Times Area Value": "autosize",
        "Free Convection Regime U-Factor Times Area Value": "autocalculate",
        "Free Convection U-Factor Times Area Value Sizing Factor": 0.1,
        "U-Factor Times Area Modifier Function of Air Flow Ratio Curve Name": TOWER_CURVES["ua_air"][1],
        "U-Factor Times Area Modifier Function of Wetbulb Temperature Difference Curve Name": TOWER_CURVES["ua_wb"][1],
        "U-Factor Times Area Modifier Function of Water Flow Ratio Curve Name": TOWER_CURVES["ua_water"][1],
        "Design Inlet Air Wet-Bulb Temperature": spec.wetbulb,
        "Design Approach Temperature": approach,
        "Design Range Temperature": rng,
        "Number of Cells": max(1, spec.total_cells()),
        "Cell Control": "MaximalCell",
        "Sizing Factor": 1.0,
    })
    new = doc.new_object(MERKEL, values, after=old,
                         tag=f"{TOWER_TAG}：冷卻水塔照設備表（{spec.total_count()} 座合併、{spec.total_cells()} 個風扇、變頻）")
    doc.remove(old)
    if old.type.lower() != MERKEL.lower():
        doc.replace_type_references(old.type, MERKEL, old.name)
        out.append((old.type, old.name, "物件型式", f"{MERKEL}（變頻冷卻水塔）"))
    for f, v in (("Design Water Flow Rate", f"{spec.total_flow_lpm():,.0f} LPM"), ("Design Fan Power", f"{spec.total_fan_kw():g} kW"),
                 ("Number of Cells", str(spec.total_cells())), ("Design Inlet Air Wet-Bulb Temperature", f"{spec.wetbulb:g}"),
                 ("Design Approach Temperature", f"{approach:g}"), ("Design Range Temperature", f"{rng:g}"),
                 ("Design Air Flow Rate U-Factor Times Area Value", "autosize")):
        out.append((MERKEL, new.name, f, v))
    # 冷卻水迴路如果有 Sizing:Plant，改成跟設備表一致（EnergyPlus 會檢查兩者是否一致）；
    # 沒有的話不用新增：設計條件都寫在冷卻水塔上，EnergyPlus 直接用冷卻水塔自己的設計條件算 UA
    for sp in doc.all("Sizing:Plant"):
        if doc.get_field(sp, "Plant or Condenser Loop Name").lower() == cw.name.lower():
            for f, v in (("Design Loop Exit Temperature", spec.t_out), ("Loop Design Temperature Difference", rng)):
                doc.set_field(sp, f, v)
                out.append(("Sizing:Plant", cw.name, f, f"{v:g}"))
    return out


def apply_cw_setpoint(doc: IDFDocument, keep_chiller: str, spec) -> List[Tuple[str, str, str, str]]:
    """
    冷卻水出水溫度控制：水塔出水溫度 = 室外濕球溫度 + 接近溫度，但不低於下限。
    冷卻水迴路設定點節點上原本的 SetpointManager 全部換成 SetpointManager:FollowOutdoorAirTemperature（OutdoorAirWetBulb）。
    """
    out: List[Tuple[str, str, str, str]] = []
    cw = analyze(doc, keep_chiller).cw_loop
    if cw is None:
        return out
    node = doc.get_field(cw.obj, "Condenser Loop Temperature Setpoint Node Name").strip()
    if not node:
        return out
    name = f"{TOWER_TAG} 冷卻水出水溫度設定"
    lists = {o.name.lower() for o in doc.all("NodeList") if node.lower() in [v.strip().lower() for v in o.fields[1:]]}
    anchor = None
    for o in list(doc.all()):
        if not o.type.lower().startswith("setpointmanager:") or not o.fields:
            continue
        target = o.fields[-1].strip().lower()
        if target == node.lower() or target in lists or o.name.lower() == name.lower():
            anchor = doc.objects[max(0, doc.objects.index(o) - 1)]
            doc.remove(o)
            if o.name.lower() != name.lower():
                out.append((o.type, o.name, "整個物件", "刪除（改用跟著濕球的冷卻水出水溫度控制）"))
    doc.new_object("SetpointManager:FollowOutdoorAirTemperature",
                   {"Name": name, "Control Variable": "Temperature", "Reference Temperature Type": "OutdoorAirWetBulb",
                    "Offset Temperature Difference": spec.cw_approach, "Maximum Setpoint Temperature": spec.cw_max,
                    "Minimum Setpoint Temperature": spec.cw_min, "Setpoint Node or NodeList Name": node},
                   after=anchor, tag=f"{TOWER_TAG}：水塔出水溫度 = 室外濕球 + {spec.cw_approach:g}°C，不低於 {spec.cw_min:g}°C")
    out.append(("SetpointManager:FollowOutdoorAirTemperature", name, "整個物件",
                f"新增：出水溫度 = 室外濕球 + {spec.cw_approach:g}°C，不低於 {spec.cw_min:g}°C（節點 {node}）"))
    return out


# ====================================================================== 冰機：改名、複製
def rename_object(doc: IDFDocument, obj: IDFObject, new: str) -> int:
    """把物件改名，並把所有參照到舊名稱的欄位一起改掉。回傳改了幾個參照。"""
    old = obj.name
    if old == new:
        return 0
    n = 0
    for o in doc.all():
        if o is obj:
            continue
        hit = False
        for k, v in enumerate(o.fields):
            if k == 0 and not o.type.lower().startswith("output:"):
                continue          # 別的物件自己的名稱（剛好同名）不算參照
            if v.strip().lower() == old.lower():
                o.fields[k] = new
                hit = True
        if hit:
            o.modified = True
            n += 1
    obj.fields[0] = new
    obj.modified = True
    return n


def _node_label(field_name: str) -> str:
    return field_name.replace(" Name", "").strip()


def clone_chiller(doc: IDFDocument, base_name: str, new_name: str) -> List[Tuple[str, str, str]]:
    """
    複製一台冰機：冰機物件、冰水側與冷卻水側的 Branch（新的節點名稱），
    並加進 BranchList、Splitter、Mixer；只設定原冰機出水節點的 SetpointManager 也複製一份。
    運轉清單由 set_operation 統一重建，這裡不處理。
    """
    base = doc.find_by_name(base_name, CHILLER_TYPES)
    if base is None:
        raise ValueError(f"找不到範本冰機「{base_name}」")
    if doc.find_by_name(new_name, CHILLER_TYPES) is not None:
        raise ValueError(f"建築檔裡已經有叫「{new_name}」的冰機")
    log = []
    d = doc.idd.obj(base.type)
    node_map: Dict[str, str] = {}
    fields = list(base.fields)
    fields[0] = new_name
    for k, fd in enumerate(d.fields):
        if "node name" in fd.name.lower() and k < len(fields) and fields[k]:
            if "heat recovery" in fd.name.lower():
                raise ValueError("範本冰機有接熱回收迴路，不能直接複製")
            nn = f"{new_name} {_node_label(fd.name)}"
            node_map[fields[k].lower()] = nn
            fields[k] = nn
    new = IDFObject(type=base.type, fields=fields, pre="\n", modified=True, tag=f"冰機建置系統：新增冰機 {new_name}")
    doc.objects.insert(doc.objects.index(base) + 1, new)
    log.append((base.type, new_name, "新增（複製自範本冰機）"))

    cw = analyze(doc, base_name)
    for b in list(doc.all("Branch")):
        comps = _groups(b)
        if not any(n.lower() == base_name.lower() for _, n, _, _ in comps):
            continue
        if len(comps) != 1:
            raise ValueError(f"Branch「{b.name}」上除了冰機還有其他設備，不能直接複製")
        role = "Chilled Water" if cw.chw_loop and b.name in cw.chw_loop.supply_branches else "Condenser"
        bname = f"{new_name} {role} Branch"
        t, _, i_node, o_node = comps[0]
        nb = IDFObject(type="Branch", fields=[bname, b.fields[1] if len(b.fields) > 1 else "", t, new_name,
                                              node_map.get(i_node.lower(), f"{new_name} {i_node}"),
                                              node_map.get(o_node.lower(), f"{new_name} {o_node}")],
                       pre="\n", modified=True, tag=f"冰機建置系統：{new_name} 的 Branch")
        doc.objects.insert(doc.objects.index(b) + 1, nb)
        log.append(("Branch", bname, "新增"))
        for o in doc.all("BranchList", "Connector:Splitter", "Connector:Mixer"):
            vals = [v.strip().lower() for v in o.fields]
            if b.name.lower() in vals[1:]:
                k = vals.index(b.name.lower(), 1)
                if o.type.lower() != "branchlist" and k == 1:
                    raise ValueError(f"{o.type}「{o.name}」的入口／出口就是冰機的 Branch，不能直接複製")
                o.fields.insert(k + 1, bname)
                o.modified = True
                log.append((o.type, o.name, f"加入 {bname}"))
    # 只設定原冰機節點的 SetpointManager、NodeList
    for o in list(doc.all()):
        t = o.type.lower()
        if t.startswith("setpointmanager:") and o.fields and o.fields[-1].strip().lower() in node_map:
            f2 = list(o.fields)
            f2[0] = f"{new_name} {o.name}"
            f2[-1] = node_map[o.fields[-1].strip().lower()]
            doc.objects.insert(doc.objects.index(o) + 1,
                               IDFObject(type=o.type, fields=f2, pre="\n", modified=True, tag=f"冰機建置系統：{new_name} 出水設定"))
            log.append((o.type, f2[0], "新增"))
        elif t == "nodelist" and any(v.strip().lower() in node_map for v in o.fields[1:]):
            o.fields += [node_map[v.strip().lower()] for v in o.fields[1:] if v.strip().lower() in node_map]
            o.modified = True
            log.append((o.type, o.name, "加入新冰機的節點"))
    return log


# ====================================================================== 冰水迴路的運轉策略
ALWAYS_ON = "冰機建置系統 Always On"


def set_operation(doc: IDFDocument, keep_chiller: str, stages, distribution: str,
                  chiller_types: Dict[str, str]) -> List[Tuple[str, str, str]]:
    """
    重建冰水迴路的運轉策略：
      第一層：一個 PlantEquipmentOperation:CoolingLoad，每個負載區間一份 PlantEquipmentList（首尾相接，最後一個上限很大）
      第二層：PlantLoop 的 Load Distribution Scheme
    stages：[(上限 kW 或 None, [冰機名稱…])]。
    """
    log = []
    topo = analyze(doc, keep_chiller)
    lp = topo.chw_loop
    if lp is None:
        raise ValueError("找不到冰水迴路")
    if not doc.all("Schedule:Constant") or not any(o.name == ALWAYS_ON for o in doc.all("Schedule:Constant")):
        doc.objects.append(IDFObject(type="Schedule:Constant", fields=[ALWAYS_ON, "", "1"], pre="\n", modified=True,
                                     tag="冰機建置系統：冰機運轉策略用的時間表（全年開）"))
    scheme_name = "冰機建置系統 冰機運轉策略"
    # 建築檔如果是這個系統之前輸出的 IDF，裡面已經有同名的運轉策略與冰機清單：先拿掉舊的，避免名稱重複（EnergyPlus 會停止）
    for o in list(doc.all("PlantEquipmentOperation:CoolingLoad")):
        if o.name.strip().lower() == scheme_name.lower():
            doc.remove(o)
            log.append((o.type, o.name, "刪除（之前輸出的舊運轉策略，重新建立）"))
    for o in list(doc.all("PlantEquipmentList")):
        if o.name.strip().startswith("冰機建置系統 冰機清單 "):
            doc.remove(o)
            log.append((o.type, o.name, "刪除（之前輸出的舊冰機清單，重新建立）"))
    vals, lower = [scheme_name], 0.0
    new_lists = []
    for i, (upper_kw, names) in enumerate(stages):
        lname = f"冰機建置系統 冰機清單 {i + 1}"
        pairs = []
        for n in names:
            pairs += [chiller_types[n], n]
        new_lists.append(IDFObject(type="PlantEquipmentList", fields=[lname] + pairs, pre="\n", modified=True,
                                   tag=f"冰機建置系統：負載區間 {i + 1} 要開的冰機（依順序）"))
        upper = 1e9 if upper_kw is None else float(upper_kw) * 1000
        vals += [f"{lower:.0f}", f"{upper:.0f}", lname]
        lower = upper
    # 舊的運轉策略
    schemes_name = doc.get_field(lp.obj, "Plant Equipment Operation Scheme Name")
    so = next((o for o in doc.all("PlantEquipmentOperationSchemes") if o.name.lower() == schemes_name.lower()), None)
    old_refs = []
    if so is not None:
        old_refs = [(so.fields[k], so.fields[k + 1]) for k in range(1, len(so.fields) - 1, 3)]
        so.fields = [so.name, "PlantEquipmentOperation:CoolingLoad", scheme_name, ALWAYS_ON]
        so.modified = True
    else:
        so = IDFObject(type="PlantEquipmentOperationSchemes",
                       fields=[schemes_name or f"{lp.name} Operation", "PlantEquipmentOperation:CoolingLoad", scheme_name, ALWAYS_ON],
                       pre="\n", modified=True)
        doc.objects.append(so)
        doc.set_field(lp.obj, "Plant Equipment Operation Scheme Name", so.name)
    so.tag = "冰機建置系統：冰水迴路改用冰機運轉策略"
    anchor = so
    for o in new_lists + [IDFObject(type="PlantEquipmentOperation:CoolingLoad", fields=vals, pre="\n", modified=True,
                                    tag="冰機建置系統：第一層，負載區間（首尾相接）")]:
        doc.objects.insert(doc.objects.index(anchor) + 1, o)
        anchor = o
        log.append((o.type, o.name, "新增"))
    log.append(("PlantEquipmentOperationSchemes", so.name, "改成只用冰機運轉策略"))
    # 舊的策略與清單沒人用了就刪掉
    for stype, sname in old_refs:
        o = next((x for x in doc.all(stype) if x.name.lower() == sname.lower()), None)
        if o is None or o.name == scheme_name or doc.references_to(o.name, exclude=o):
            continue
        lists = [o.fields[k] for k in range(3, len(o.fields), 3)] if stype.lower() in _RANGE_SCHEMES else o.fields[1:2]
        doc.remove(o)
        log.append((o.type, o.name, "刪除（沒有用到了）"))
        for ln in lists:
            el = next((x for x in doc.all("PlantEquipmentList") if x.name.lower() == ln.lower()), None)
            if el is not None and not doc.references_to(el.name, exclude=el):
                doc.remove(el)
                log.append((el.type, el.name, "刪除（沒有用到了）"))
    doc.set_field(lp.obj, "Load Distribution Scheme", distribution)
    log.append((lp.obj.type, lp.name, f"Load Distribution Scheme = {distribution}"))
    return log


def building_problem(doc: IDFDocument, base: str) -> str:
    """
    檢查這個建築檔能不能用多台冰機的流程（會修改 doc，請傳一份可以丟掉的副本）。
    回傳空字串表示可以；否則是原因。
    """
    log, plans = remove_other_chillers(doc, base)
    bad = [p for p in plans if not p.ok]
    if bad:
        return f"冰水迴路上的 {bad[0].name} 沒辦法自動移除：{bad[0].reason}"
    log, plans = merge_towers(doc, base)
    bad = [p for p in plans if not p.ok]
    if bad:
        return f"冷卻水塔 {bad[0].name} 沒辦法合併：{bad[0].reason}"
    topo = analyze(doc, base)
    if topo.cw_loop is None or not topo.cw_loop.towers():
        return "冷卻水迴路上找不到冷卻水塔"
    try:
        clone_chiller(doc, base, f"{base} 複製測試")
    except ValueError as e:
        return f"冰機沒辦法複製：{e}"
    return ""


# ====================================================================== 一次／二次泵
PRIMARY_PUMP_SUFFIX = "一次冰水泵"
SECONDARY_PIPE = "冰機建置系統 冰水一次側入口管"


def primary_pump_name(chiller: str) -> str:
    return f"冰機建置系統 {chiller} {PRIMARY_PUMP_SUFFIX}"


def is_primary_pump(name: str) -> bool:
    n = name.strip()
    return n.startswith("冰機建置系統 ") and n.endswith(PRIMARY_PUMP_SUFFIX)


def _set_groups(b: IDFObject, groups: List[Tuple[str, str, str, str]]) -> None:
    b.fields = list(b.fields[:2]) + [v for g in groups for v in g]
    b.modified = True


def _replace_node(doc: IDFDocument, obj: IDFObject, old: str, new: str, kind: str = "inlet") -> bool:
    """把物件裡等於 old 的入口（或出口）節點欄位改成 new。IDD 子集沒有這個型式時，改第一個等於 old 的欄位。"""
    try:
        d = doc.idd.obj(obj.type)
    except Exception:
        d = None
    if d is None:
        for k in range(1, len(obj.fields)):
            if obj.fields[k].strip().lower() == old.strip().lower():
                obj.fields[k] = new
                obj.modified = True
                return True
        return False
    for k, fd in enumerate(d.fields):
        nm = fd.name.lower()
        if "node name" in nm and kind in nm and k < len(obj.fields) and obj.fields[k].strip().lower() == old.strip().lower():
            obj.fields[k] = new
            obj.modified = True
            return True
    return False


SECONDARY_OUT = "冰機建置系統 二次冰水泵出口節點"


def undo_primary_secondary(doc: IDFDocument) -> List[Tuple[str, str, str]]:
    """
    還原之前輸出時做的一次／二次泵（重新上傳系統輸出的 IDF 時用）：拿掉每台冰機前面的一次冰水泵，
    二次冰水泵從需求端移回供應端入口（換掉那段管子），Common Pipe Simulation 清空。
    沒有做過的檔案不會有任何改變。
    """
    log = []
    for b in doc.all("Branch"):
        gs = _groups(b)
        if not any(is_primary_pump(n) for _, n, _, _ in gs):
            continue
        new_gs = []
        carry = None          # 被拿掉的泵浦（入口, 出口），下一個元件的入口接回泵浦的入口
        for t, n, i_node, o_node in gs:
            if is_primary_pump(n):
                carry = (i_node, o_node)
                for o in doc.all("Pump:ConstantSpeed", "Pump:VariableSpeed"):
                    if o.name.strip().lower() == n.strip().lower():
                        doc.remove(o)
                log.append(("Pump:ConstantSpeed", n, "刪除（之前輸出的一次冰水泵）"))
                continue
            if carry and i_node.strip().lower() == carry[1].strip().lower():
                obj = doc.find_by_name(n, [t])
                if obj is not None:
                    _replace_node(doc, obj, i_node, carry[0], "inlet")
                i_node = carry[0]
                carry = None
            new_gs.append((t, n, i_node, o_node))
        _set_groups(b, new_gs)
    pipe = next((o for o in doc.all("Pipe:Adiabatic") if o.name.strip().lower() == SECONDARY_PIPE.lower()), None)
    if pipe is not None:
        sup_b = next((b for b in doc.all("Branch") if any(n.lower() == SECONDARY_PIPE.lower() for _, n, _, _ in _groups(b))), None)
        dem_b = next((b for b in doc.all("Branch")
                      if any(o.strip().lower() == SECONDARY_OUT.lower() for _, _, _, o in _groups(b)[:1])), None)
        if sup_b is not None and dem_b is not None:
            dg = _groups(dem_b)
            pt, pn, p_in, _ = dg[0]
            pump = doc.find_by_name(pn, PUMP_TYPES)
            if pump is not None and len(dg) > 1:
                t1, n1, _, o1 = dg[1]
                nxt = doc.find_by_name(n1, [t1])
                if nxt is not None:
                    _replace_node(doc, nxt, SECONDARY_OUT, p_in, "inlet")
                _set_groups(dem_b, [(t1, n1, p_in, o1)] + dg[2:])
                sg = _groups(sup_b)
                k = next(j for j, g in enumerate(sg) if g[1].lower() == SECONDARY_PIPE.lower())
                _, _, s_in, s_out = sg[k]
                doc.set_field(pump, "Inlet Node Name", s_in)
                doc.set_field(pump, "Outlet Node Name", s_out)
                sg[k] = (pt, pn, s_in, s_out)
                _set_groups(sup_b, sg)
                doc.remove(pipe)
                log.append((pt, pn, "移回供應端入口（之前輸出的二次冰水泵）"))
        for lp in doc.all("PlantLoop"):
            if doc.get_field(lp, "Common Pipe Simulation").strip().lower() == "commonpipe":
                doc.set_field(lp, "Common Pipe Simulation", "")
    # 新做法：二次泵被換成「冰機建置系統 冰水一次側入口管（原 xxx）」→ 換回一台變頻泵浦（設定之後照步驟 6 重寫）
    prefix = f"{SECONDARY_PIPE}（原 "
    for pipe in [o for o in doc.all("Pipe:Adiabatic") if o.name.startswith(prefix)]:
        pump_name = pipe.name[len(prefix):].rstrip("）") or "Chilled Water Pump"
        i_node, o_node = doc.get_field(pipe, "Inlet Node Name"), doc.get_field(pipe, "Outlet Node Name")
        doc.new_object("Pump:VariableSpeed", {
            "Name": pump_name, "Inlet Node Name": i_node, "Outlet Node Name": o_node,
            "Design Maximum Flow Rate": "autosize", "Design Pump Head": 179352, "Design Power Consumption": "autosize",
            "Motor Efficiency": 0.9, "Fraction of Motor Inefficiencies to Fluid Stream": 0.0,
            "Coefficient 1 of the Part Load Performance Curve": 0, "Coefficient 2 of the Part Load Performance Curve": 1,
            "Coefficient 3 of the Part Load Performance Curve": 0, "Coefficient 4 of the Part Load Performance Curve": 0,
            "Design Minimum Flow Rate": 0, "Pump Control Type": "Intermittent"}, after=pipe, tag="冰機建置系統：還原冰水泵")
        for b in doc.all("Branch"):
            gs = _groups(b)
            if any(n.lower() == pipe.name.lower() for _, n, _, _ in gs):
                _set_groups(b, [("Pump:VariableSpeed", pump_name, i, o) if n.lower() == pipe.name.lower() else (t, n, i, o)
                                for t, n, i, o in gs])
        doc.remove(pipe)
        log.append(("Pump:VariableSpeed", pump_name, "還原（之前輸出時換成管子的冰水泵）"))
    # 現在的做法：冰水共用泵（水力計算用）→ 改回原本的名稱（設定之後照步驟 6 重寫），【原泵浦配置】註解拿掉
    for pump in [o for o in doc.all(*PUMP_TYPES) if is_shared_pump(o.name)]:
        orig = _original_pump_name(pump) or "Chilled Water Pump"
        rename_object(doc, pump, orig)
        if doc.has_field(pump.type, "Design Power Consumption"):
            doc.set_field(pump, "Design Power Consumption", "autosize")
        pump.pre = strip_system_comments(pump.pre)
        pump.comment = ""
        pump.tag = ""
        log.append((pump.type, orig, "改回原本的名稱（之前輸出的冰水共用泵）"))
    remove_secondary_pump_ems(doc)
    return log


def secondary_pipe_name(pump_name: str) -> str:
    return f"{SECONDARY_PIPE}（原 {pump_name}）"


SHARED_PUMP = "冰機建置系統 冰水共用泵（水力計算用）"
_OLD_SHARED = "冰機建置系統 冰水共用變頻泵（原 "      # 上一版的名稱，重新上傳時也要能還原


def shared_pump_name(pump_name: str = "") -> str:
    return SHARED_PUMP


def is_shared_pump(name: str) -> bool:
    n = name.strip()
    return n == SHARED_PUMP or n.startswith(_OLD_SHARED)


def _original_pump_name(pump: IDFObject) -> str:
    """共用泵還原時要用的原本名稱：看它上面【原泵浦配置】裡的變頻泵（二次泵），舊版看名稱裡的（原 …）。"""
    n = pump.name.strip()
    if n.startswith(_OLD_SHARED):
        return n[len(_OLD_SHARED):].rstrip("）")
    for toks in comment_blocks(pump.pre):
        if toks[0].lower() == "pump:variablespeed" and len(toks) > 1:
            return toks[1]
    return ""


def apply_primary_secondary(doc: IDFDocument, cfg, first: str, pump_name: str, sec=None) -> List[Tuple[str, str, str, str]]:
    """
    一次／二次泵（只為了讓水路算對）：
      冰水迴路供應端入口放一台共用的變頻泵「冰機建置系統 冰水共用泵（水力計算用）」（建築檔原本的冰水泵改的），
      盤管要多少水就送多少，冰機開時至少送冰機的額定冰水量（冰機是 ConstantFlow），多的水走旁通。
      它自己的耗電不算（不是原本的系統）：耗電照原系統用公式算
      （一次泵定速，哪台冰機開就加上它那台泵的額定功率；二次泵變頻，依盤管水量算），
      再由 EMS 改共用泵的揚程，讓它的耗電剛好等於公式耗電、加進冰水的熱 = 0.9 × 公式耗電（apply_shared_pump_ems）。
      共用泵正上方用註解寫出原本的泵浦配置（每台冰機的一次冰水泵、二次冰水泵），每個前面一行 ! 【原泵浦配置】。
    呼叫之前 pump_name 這台泵浦已經照共用泵的設定寫好（變頻、最大流量 = 各台冰水量加總、最低流量 0）。
    sec：二次冰水泵的設定（effective_pumps 的冰水泵），寫進【原泵浦配置】。
    回傳 (物件型式, 名稱, 欄位, 新值)。
    """
    out: List[Tuple[str, str, str, str]] = []
    topo = analyze(doc, first)
    lp = topo.chw_loop
    if lp is None:
        return out
    if doc.get_field(lp.obj, "Common Pipe Simulation").strip():
        doc.set_field(lp.obj, "Common Pipe Simulation", "")
        out.append(("PlantLoop", lp.name, "Common Pipe Simulation", "無（只用一台共用變頻泵）"))
    pump = doc.find_by_name(pump_name, PUMP_TYPES) if pump_name else None
    if pump is None:
        return out
    orig = pump.name
    if not is_shared_pump(pump.name):
        rename_object(doc, pump, SHARED_PUMP)
        out.append((pump.type, SHARED_PUMP, "Name", f"{orig} → {SHARED_PUMP}"))
    elif pump.name != SHARED_PUMP:
        orig = _original_pump_name(pump) or orig
        rename_object(doc, pump, SHARED_PUMP)
    # ---- 【原泵浦配置】：每台冰機的一次冰水泵（定速）、二次冰水泵（變頻）
    blocks = []
    for u in cfg.units:
        ch = doc.find_by_name(u.name.strip(), CHILLER_TYPES)
        if ch is None:
            continue
        name = ch.name
        blocks.append(commented_object(doc, "Pump:ConstantSpeed", [
            f"冰機建置系統 {name} 一次冰水泵", doc.get_field(ch, "Chilled Water Inlet Node Name"), f"{name} 一次冰水泵出口節點",
            round(u.user.chw_m3s, 6), round(u.chp_head_m * RHO_G), round(pump_power_w(u.user.chw_m3s, u.chp_head_m, cfg.pump_eff), 1),
            MOTOR_EFF, 0, "Intermittent"]))
    if sec is not None and sec.max_flow_m3s:
        head_pa = sec.head_pa if sec.head_pa is not None else 179352.0
        power = sec.power_w if sec.power_w else pump_power_w(sec.max_flow_m3s, head_pa / 9806.65, cfg.pump_eff)
        blocks.append(commented_object(doc, "Pump:VariableSpeed", [
            orig, doc.get_field(lp.obj, "Demand Side Inlet Node Name"), SECONDARY_OUT,
            round(sec.max_flow_m3s, 6), round(head_pa), round(power, 1), MOTOR_EFF, 0]
            + [float(c) for c in sec.coeffs]
            + [round(sec.min_flow_frac * sec.max_flow_m3s, 6), "Intermittent"]))
    pump.comment = "\n".join(blocks)
    pump.modified = True
    pump.tag = "冰機建置系統：冰水共用泵（水力計算用；揚程由 EMS 改成耗電 = 一次泵 + 二次泵公式，熱 = 0.9 × 耗電）"
    out.append((pump.type, SHARED_PUMP, "註解", f"正上方寫出原本的泵浦配置（{len(blocks)} 台，每台前面一行 ! 【原泵浦配置】）"))
    return out


# ====================================================================== 二次泵耗電（公式）
EMS_PREFIX = "CIB_Sec"            # EMS 名稱只能用英數字
PRI_PREFIX = "CIB_Pri"
SEC_POWER_VAR = "Secondary Chilled Water Pump Electricity Rate"
SEC_FLOW_VAR = "Secondary Chilled Water Pump Mass Flow Rate"
PRI_POWER_VAR = "Primary Chilled Water Pump Electricity Rate"
PRI_COUNT_VAR = "Primary Chilled Water Pumps Running"
PUMP_PREFIX = "CIB_Pump"         # 共用泵的揚程控制
EMS_VARS = (SEC_POWER_VAR, SEC_FLOW_VAR, PRI_POWER_VAR, PRI_COUNT_VAR)
EMS_CALLING_POINT = "InsideHVACSystemIterationLoop"   # 每次 HVAC 疊代都算，共用泵在同一個時間步就用到新的揚程
EMS_TYPES = ["EnergyManagementSystem:Sensor", "EnergyManagementSystem:Actuator", "EnergyManagementSystem:Program",
             "EnergyManagementSystem:ProgramCallingManager",
             "EnergyManagementSystem:GlobalVariable", "EnergyManagementSystem:OutputVariable",
             "EnergyManagementSystem:MeteredOutputVariable"]


COMMON_PROGRAM = "CommonPump_Heat"
COMMON_MANAGER = "CommonPump Heat Manager"
COMMON_FLOW = "CommonPump_Flow"
COMMON_DP = "CommonPump_DP"
COMMON_HEADER = "! ===================== 冰機建置系統：共用泵 EMS（還原原系統一次泵＋二次泵的耗電與熱） ====================="
_FLOW_VARS = ("chiller evaporator mass flow rate", "system node mass flow rate")


def remove_secondary_pump_ems(doc: IDFDocument) -> None:
    """拿掉系統之前加的泵浦 EMS（現在的 CommonPump_*、*_ChwFlow，以及前幾版的 CIB_*）。"""
    for o in list(doc.all(*EMS_TYPES)):
        if not o.fields:
            continue
        n = o.fields[0]
        if n.startswith(("CIB_", "CommonPump")) or n in EMS_VARS:
            doc.remove(o)
        elif o.is_type("EnergyManagementSystem:Sensor") and n.endswith("_ChwFlow") and len(o.fields) > 2 \
                and o.fields[2].strip().lower() in _FLOW_VARS:
            doc.remove(o)


def demand_coil_inlets(doc: IDFDocument, first: str) -> List[Tuple[str, str]]:
    """冰水迴路需求端上，除了管子、泵浦以外的設備（盤管）的冰水入口節點：[(設備名稱, 入口節點)]。"""
    topo = analyze(doc, first)
    lp = topo.chw_loop
    out = []
    if lp is None:
        return out
    for bn in lp.demand_branches:
        b = doc.get("Branch", bn)
        if b is None:
            continue
        for t, n, i_node, _ in _groups(b):
            tl = t.lower()
            if tl.startswith("pipe:") or tl in {x.lower() for x in PUMP_TYPES}:
                continue
            out.append((n, i_node))
    return out


def _ems_name(name: str, k: int, used: Set[str]) -> str:
    """EMS 變數名稱只能用英數字和底線、不能數字開頭：冰機名稱轉成這樣，轉不出來時用 CH1、CH2…"""
    base = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    if not base or base[0].isdigit():
        base = f"CH{k}"
    out, i = base, 2
    while out.lower() in used:
        out, i = f"{base}_{i}", i + 1
    used.add(out.lower())
    return out


def _num(v: float) -> str:
    return f"{v:.6g}" if abs(v) < 1e5 else f"{v:.1f}"


def _raw_object(obj_type: str, rows: List[Tuple[str, str]]) -> str:
    """照 EnergyPlus 的寫法排一個物件：rows = [(值, 欄位說明)]，說明空白就不寫 !-。"""
    lines = [f"  {obj_type},"]
    for i, (v, note) in enumerate(rows):
        val = f"    {v}{';' if i == len(rows) - 1 else ','}"
        lines.append(val + ((" " * max(2, 30 - len(val)) + f"!- {note}") if note else ""))
    return "\n".join(lines) + "\n"


def apply_common_pump_ems(doc: IDFDocument, cfg, first: str, sec) -> List[Tuple[str, str, str, str]]:
    """
    共用泵 EMS（加在 IDF 最後面）：每個時間步開頭（BeginTimestepBeforePredictor）調整共用泵的揚程，
    讓共用泵耗電 = 一次泵（運轉中冰機的原一次泵額定功率）+ 二次泵（依盤管流量的原性能曲線）；
    共用泵馬達效率 0.9、損失熱進水比例 0 → 加進冰水的熱 = 0.9 × 耗電（同原泵浦）。數值取自【原泵浦配置】。
      揚程 DP = (P1 + P2) × 總效率 ÷ 體積流量；總效率 = 共用泵 設計流量 × 設計揚程 ÷ 設計耗電
      沒有流量時 DP = 第一台冰機的一次泵額定功率 ÷ 它的冰水量 × 總效率；DP 上限 = 10 × 設計揚程
    """
    pump = doc.find_by_name(SHARED_PUMP, PUMP_TYPES)
    if pump is None or sec is None or not sec.max_flow_m3s:
        return []
    flow = as_float_(doc.get_field(pump, "Design Maximum Flow Rate")) or 0.0
    head = as_float_(doc.get_field(pump, "Design Pump Head")) or 179352.0
    power = as_float_(doc.get_field(pump, "Design Power Consumption")) or 0.0
    if flow <= 0 or power <= 0:
        return []
    eff = round(flow * head / power, 3)
    units = [(u, doc.find_by_name(u.name.strip(), CHILLER_TYPES)) for u in cfg.units]
    units = [(u, ch) for u, ch in units if ch is not None]
    coils = demand_coil_inlets(doc, first)
    used: Set[str] = {COMMON_FLOW.lower(), COMMON_DP.lower()}
    objs: List[str] = []
    # ---- 感測：每台冰機冰水流量、每個盤管冰水流量、共用泵流量
    prog = ["SET P1 = 0"]
    for k, (u, ch) in enumerate(units, 1):
        sn = _ems_name(ch.name, k, used) + "_ChwFlow"
        objs.append(_raw_object("EnergyManagementSystem:Sensor", [
            (sn, "Name"), (ch.name, "Output:Variable or Output:Meter Index Key Name"),
            ("Chiller Evaporator Mass Flow Rate", "Output:Variable or Output:Meter Name")]))
        p_w = round(pump_power_w(u.user.chw_m3s, u.chp_head_m, cfg.pump_eff), 1)
        prog += [f"IF {sn} > 0.001", f"  SET P1 = P1 + {_num(p_w)}", "ENDIF"]
    coil_names = []
    for k, (cname, node) in enumerate(coils, 1):
        sn = "Coil_ChwFlow" if len(coils) == 1 else f"Coil{k}_ChwFlow"
        used.add(sn.lower())
        coil_names.append(sn)
        objs.append(_raw_object("EnergyManagementSystem:Sensor", [
            (sn, "Name"), (node, "Output:Variable or Output:Meter Index Key Name"),
            ("System Node Mass Flow Rate", "Output:Variable or Output:Meter Name")]))
    objs.append(_raw_object("EnergyManagementSystem:Sensor", [
        (COMMON_FLOW, "Name"), (SHARED_PUMP, "Output:Variable or Output:Meter Index Key Name"),
        ("Pump Mass Flow Rate", "Output:Variable or Output:Meter Name")]))
    objs.append(_raw_object("EnergyManagementSystem:Actuator", [
        (COMMON_DP, "Name"), (SHARED_PUMP, "Actuated Component Unique Name"), ("Pump", "Actuated Component Type"),
        ("Pump Pressure Rise", "Actuated Component Control Type")]))
    objs.append(_raw_object("EnergyManagementSystem:ProgramCallingManager", [
        (COMMON_MANAGER, "Name"), ("BeginTimestepBeforePredictor", "EnergyPlus Model Calling Point"),
        (COMMON_PROGRAM, "Program Name 1")]))
    # ---- 二次泵：盤管冰水量加總 → 原性能曲線
    prog.append("SET P2 = 0")
    if coil_names:
        if len(coil_names) == 1:
            cf = coil_names[0]
        else:
            cf = "CoilFlow"
            prog.append("SET CoilFlow = 0")
            for k in range(0, len(coil_names), 4):
                prog.append("SET CoilFlow = CoilFlow + " + " + ".join(coil_names[k:k + 4]))
        q_max = round(sec.max_flow_m3s, 6)
        q_min = round(sec.min_flow_frac * sec.max_flow_m3s, 6)
        p_des = round(sec.power_w if sec.power_w else pump_power_w(sec.max_flow_m3s, sec.head_m or 179352 / 9806.65,
                                                                     cfg.pump_eff), 1)
        c = [float(x) for x in sec.coeffs]
        terms = []
        for coef, pw in zip(c, ("", "PLR", "PLR * PLR", "PLR * PLR * PLR")):
            if abs(coef) < 1e-12:
                continue
            if not pw:
                terms.append(_num(coef))
            elif abs(coef - 1) < 1e-12:
                terms.append(pw)
            else:
                terms.append(f"{_num(coef)} * {pw}")
        curve = " + ".join(terms) or "0"
        prog += [f"IF {cf} > 0.000001", f"  SET Q2 = {cf} / 999.7", f"  SET Q2 = @Max Q2 {_num(q_min)}",
                 f"  SET PLR = Q2 / {_num(q_max)}", "  SET PLR = @Min PLR 1"]
        if len(terms) == 1:
            prog.append(f"  SET P2 = {_num(p_des)} * {curve}")
        else:
            prog += [f"  SET Curve = {curve}", f"  SET P2 = {_num(p_des)} * Curve"]
        prog.append("ENDIF")
    u0 = units[0][0] if units else None
    fallback = (pump_power_w(u0.user.chw_m3s, u0.chp_head_m, cfg.pump_eff) / u0.user.chw_m3s) if u0 and u0.user.chw_m3s else head / eff
    prog += [f"SET Q = {COMMON_FLOW} / 999.7", "IF Q > 0.0001", f"  SET DP = (P1 + P2) * {eff:g} / Q", "ELSE",
             f"  SET DP = {fallback:.1f} * {eff:g}", "ENDIF", f"SET DP = @Min DP {round(10 * head)}", f"SET {COMMON_DP} = DP"]
    objs.append(_raw_object("EnergyManagementSystem:Program", [(COMMON_PROGRAM, "Name")] + [(l, "") for l in prog]))
    header = "\n".join([
        COMMON_HEADER,
        "! 每個時間步開頭調整共用泵揚程，讓共用泵耗電 = 一次泵（運轉中冰機的原一次泵額定功率）+ 二次泵（依盤管流量的原性能曲線），",
        "! 共用泵馬達效率 0.9、馬達損失進水比例 0 → 加進冰水的熱 = 0.9 × 耗電（同原泵浦）。數值取自【原泵浦配置】。",
        f"! 共用泵耗電 = 流量 × 揚程 / 總效率，總效率 = {_num(flow)} × {round(head)} / {_num(power)}（共用泵的設計耗電）= {eff:g}",
    ]) + "\n"
    for k, raw in enumerate(objs):
        o = IDFDocument(raw, doc.idd).objects[0] if doc.idd is not None else None
        fields = o.fields if o is not None else [t.strip() for t in raw.split("\n", 1)[1].replace(";", ",").split(",")]
        typ = raw.split("\n", 1)[0].strip().rstrip(",")
        doc.objects.append(IDFObject(type=typ, fields=fields, raw=raw, pre=("\n" + header + "\n") if k == 0 else "\n",
                                     modified=False))
    return [("EnergyManagementSystem:Program", COMMON_PROGRAM, "整個物件",
             f"新增在 IDF 最後面：共用泵耗電 = 一次泵（{len(units)} 台冰機）+ 二次泵（{len(coils)} 個盤管的冰水量），"
             f"總效率 {eff:g}，熱 = 0.9 × 耗電")]


MOTOR_EFF = 0.9      # 共用泵的馬達效率：加進冰水的熱 = 耗電 × 0.9（損失熱進水比例 0），跟原本的泵浦一樣


def as_float_(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
