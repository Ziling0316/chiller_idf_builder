"""
步驟 5：季節溫度與運轉時間寫進 IDF。

  冰水出水溫度：系統產生一個依季節的時間表，冰水迴路上所有 SetpointManager（迴路出口、每台冰機出口）都改用它。
                可以設定的值限制在所有冰機曲線「冰水出水溫度有效範圍」的交集，所以不會超出範圍。
  室內溫度：    四季冷氣溫度、暖氣開啟溫度，建築檔裡的恆溫器（ThermostatSetpoint:*）都改用這兩個時間表。
  運轉時間：    冰機（冰水迴路運轉策略的時間表）、冰水泵（冰水迴路的 AvailabilityManager:Scheduled）、
                冷卻水泵與冷卻水塔（冷卻水迴路運轉策略的時間表 + 冷卻水泵流量時間表）、
                盤管（冰水盤管、風機盤管的可用時間表 + 空調箱 AirLoopHVAC 的 AvailabilityManager:Scheduled）。
"""
from __future__ import annotations

import calendar
from typing import Dict, List, Tuple

from .idf import IDFDocument, IDFObject
from .spec import CHW_MODES, DAYS, GROUPS, DayPlan, OperatingSchedule, ProjectConfig, Schedules
from .topology import CHILLER_TYPES, PUMP_TYPES, analyze

TAG = "冰機建置系統"
SCHED = {                                   # 溫度時間表
    "chw": f"{TAG} 冰水出水溫度",
    "zone_cool": f"{TAG} 室內冷氣溫度",
    "zone_heat": f"{TAG} 暖氣開啟溫度",
    "sat": f"{TAG} 空調箱送風溫度",
}
RUN = {g: f"{TAG} 運轉時間 {GROUPS[g].split('（')[0]}" for g in GROUPS}     # 運轉時間表
HEAT_OFF_C = 5.0          # 不開暖氣時，暖氣設定溫度放到這麼低，實際上不會開
COIL_TYPES = ["Coil:Cooling:Water", "Coil:Cooling:Water:DetailedGeometry"]
ZONE_UNIT_TYPES = ["ZoneHVAC:FourPipeFanCoil"]
FAN_TYPES = ["Fan:ConstantVolume", "Fan:VariableVolume", "Fan:OnOff", "Fan:SystemModel", "Fan:ComponentModel"]
TERMINAL_TYPES = ["AirTerminal:SingleDuct:ConstantVolume:Reheat", "AirTerminal:SingleDuct:ConstantVolume:NoReheat",
                  "AirTerminal:SingleDuct:VAV:Reheat", "AirTerminal:SingleDuct:VAV:NoReheat",
                  "AirTerminal:SingleDuct:VAV:Reheat:VariableSpeedFan", "AirTerminal:SingleDuct:VAV:HeatAndCool:Reheat",
                  "AirTerminal:SingleDuct:VAV:HeatAndCool:NoReheat", "AirTerminal:SingleDuct:SeriesPIU:Reheat",
                  "AirTerminal:SingleDuct:ParallelPIU:Reheat", "AirTerminal:SingleDuct:ConstantVolume:FourPipeInduction",
                  "AirTerminal:SingleDuct:ConstantVolume:CooledBeam", "AirTerminal:DualDuct:ConstantVolume",
                  "AirTerminal:DualDuct:VAV", "AirTerminal:DualDuct:VAV:OutdoorAir"]
# 會設定空調箱送風溫度的 SetpointManager（MixedAir、OutdoorAirPretreat 是跟著參考節點走，不用換）
SAT_MANAGER_SKIP = {"setpointmanager:mixedair", "setpointmanager:outdoorairpretreat"}
SAT_TAG = f"{TAG}：空調箱送風溫度固定"


# ---------------------------------------------------------------------- 時間表物件
def season_of_month(s: Schedules) -> Dict[int, str]:
    """每個月份屬於哪一季（依四季的起始月份）。"""
    starts = sorted((m, k) for k, m in s.season_start.items())
    out = {}
    for m in range(1, 13):
        cur = starts[-1][1]                      # 一月之前最後開始的那季（通常是冬天）
        for sm, k in starts:
            if m >= sm:
                cur = k
        out[m] = cur
    return out


def season_blocks(s: Schedules) -> List[Tuple[int, str]]:
    """把 12 個月合併成連續區段：[(區段最後一個月, 季節)]。"""
    som = season_of_month(s)
    blocks: List[Tuple[int, str]] = []
    for m in range(1, 13):
        if blocks and blocks[-1][1] == som[m]:
            blocks[-1] = (m, som[m])
        else:
            blocks.append((m, som[m]))
    return blocks


def seasonal_schedule(name: str, s: Schedules, values: Dict[str, float]) -> IDFObject:
    f = [name, ""]
    for m, k in season_blocks(s):
        f += [f"Through: {m}/{calendar.monthrange(2023, m)[1]}", "For: AllDays", f"Until: 24:00,{values[k]:g}"]
    return IDFObject(type="Schedule:Compact", fields=f, pre="\n", modified=True, tag=f"{TAG}：{name}（依季節）")


def constant_schedule(name: str, value: float) -> IDFObject:
    return IDFObject(type="Schedule:Compact", fields=[name, "", "Through: 12/31", "For: AllDays", f"Until: 24:00,{value:g}"],
                     pre="\n", modified=True, tag=f"{TAG}：{name}")


def _day(plan: DayPlan) -> List[str]:
    if not plan.on or plan.end <= plan.start:
        return ["Until: 24:00,0"]
    out = []
    if plan.start > 0:
        out.append(f"Until: {plan.start:02d}:00,0")
    out.append(f"Until: {plan.end:02d}:00,1")
    if plan.end < 24:
        out.append("Until: 24:00,0")
    return out


def onoff_schedule(name: str, sch: OperatingSchedule) -> IDFObject:
    """平日／週六／週日假日的開關時間表（設計日跟平日一樣，sizing 才不會被影響）。"""
    f = [name, "", "Through: 12/31",
         "For: Weekdays SummerDesignDay WinterDesignDay CustomDay1 CustomDay2", *_day(sch.weekday),
         "For: Saturday", *_day(sch.saturday),
         "For: Sunday Holidays AllOtherDays", *_day(sch.sunday)]
    return IDFObject(type="Schedule:Compact", fields=f, pre="\n", modified=True, tag=f"{TAG}：{name}")


def describe_plan(sch: OperatingSchedule) -> str:
    def one(p: DayPlan) -> str:
        if not p.on or p.end <= p.start:
            return "不開"
        return "全天" if (p.start, p.end) == (0, 24) else f"{p.start:02d}:00～{p.end:02d}:00"
    return "、".join(f"{DAYS[d]} {one(getattr(sch, d))}" for d in DAYS)


# ---------------------------------------------------------------------- 有效範圍
def chw_manager_type(s) -> str:
    return {"fixed": "SetpointManager:Scheduled", "oa_reset": "SetpointManager:OutdoorAirReset",
            "follow_wb": "SetpointManager:FollowOutdoorAirTemperature"}[s.chw_mode]


def chw_wb_limits(s, lo: float, hi: float) -> Tuple[float, float]:
    """跟著室外濕球溫度時的出水溫度上下限（不會超出冰機曲線的有效範圍）。"""
    mn = lo if s.chw_wb_min is None else min(max(float(s.chw_wb_min), lo), hi)
    mx = hi if s.chw_wb_max is None else min(max(float(s.chw_wb_max), lo), hi)
    return mn, max(mn, mx)


def chw_manager(name: str, node: str, s, lo: float, hi: float, tag: str = "") -> IDFObject:
    """依控制方式產生冰水出水溫度的 SetpointManager；溫度一律限制在冰機曲線的有效範圍 lo～hi。"""
    clamp = lambda v: f"{min(max(float(v), lo), hi):g}"   # noqa: E731
    if s.chw_mode == "oa_reset":
        fields = [name, "Temperature", clamp(s.chw_sp_at_oa_low), f"{s.chw_oa_low_c:g}",
                  clamp(s.chw_sp_at_oa_high), f"{s.chw_oa_high_c:g}", node]
    elif s.chw_mode == "follow_wb":
        mn, mx = chw_wb_limits(s, lo, hi)
        fields = [name, "Temperature", "OutdoorAirWetBulb", f"{s.chw_wb_offset:g}", f"{mx:g}", f"{mn:g}", node]
    else:
        fields = [name, "Temperature", SCHED["chw"], node]
    return IDFObject(type=chw_manager_type(s), fields=fields, pre="\n", modified=True, tag=tag)


def chw_valid_range(cfg: ProjectConfig) -> Tuple[float, float]:
    """所有冰機曲線冰水出水溫度有效範圍的交集。"""
    lo = max(u.ranges.tchw_min for u in cfg.units)
    hi = min(u.ranges.tchw_max for u in cfg.units)
    return lo, hi


# ---------------------------------------------------------------------- 寫進 IDF
def _put(doc: IDFDocument, obj: IDFObject) -> None:
    for o in doc.all(obj.type):
        if o.name.lower() == obj.name.lower():
            doc.remove(o)
    doc.objects.append(obj)


def _avail_list(doc: IDFDocument, name: str, sched: str) -> str:
    am = f"{name} 可用"
    _put(doc, IDFObject(type="AvailabilityManager:Scheduled", fields=[am, sched], pre="\n", modified=True, tag=f"{TAG}：{name}"))
    lst = f"{name} 可用清單"
    _put(doc, IDFObject(type="AvailabilityManagerAssignmentList", fields=[lst, "AvailabilityManager:Scheduled", am],
                        pre="\n", modified=True, tag=f"{TAG}：{name}"))
    return lst


def _set(doc: IDFDocument, obj: IDFObject, fieldname: str, value, log, note: str) -> None:
    if not doc.has_field(obj.type, fieldname):
        return
    old = doc.get_field(obj, fieldname)
    if str(old) != str(value):
        doc.set_field(obj, fieldname, value)
        log.append((obj.type, obj.name, fieldname, old, str(value), note))


def apply_schedules(doc: IDFDocument, cfg: ProjectConfig, first_chiller: str) -> List[tuple]:
    """回傳修改紀錄 [(型式, 名稱, 欄位, 舊值, 新值, 說明)]。"""
    s = cfg.schedules
    log: List[tuple] = []
    topo = analyze(doc, first_chiller)

    # ---- 冰水出水溫度（一律由系統設定，控制方式由使用者選）
    if topo.chw_loop is not None:
        lo, hi = chw_valid_range(cfg)
        spm_type, note = chw_manager_type(s), CHW_MODES.get(s.chw_mode, "")
        if s.chw_mode == "fixed":
            vals = {k: min(max(float(v), lo), hi) for k, v in s.chw_setpoint.items()}
            _put(doc, seasonal_schedule(SCHED["chw"], s, vals))
            log.append(("Schedule:Compact", SCHED["chw"], "整個物件", "", "新增", f"四季冰水出水溫度（限制在 {lo:g}～{hi:g}°C）"))
        nodes = {topo.chw_loop.setpoint_node.lower()} if topo.chw_loop.setpoint_node else set()
        for u in cfg.units:
            ch = doc.find_by_name(u.name, CHILLER_TYPES)
            if ch is not None:
                nodes.add(doc.get_field(ch, "Chilled Water Outlet Node Name").lower())
        nodelists = {o.name.lower() for o in doc.all("NodeList") if any(v.strip().lower() in nodes for v in o.fields[1:])}
        has_loop_spm = False
        for o in list(doc.all()):
            t = o.type.lower()
            if not t.startswith("setpointmanager:") or not o.fields:
                continue
            target = o.fields[-1].strip().lower()
            if target not in nodes and target not in nodelists:
                continue
            loop_node = (topo.chw_loop.setpoint_node or "").lower()
            if target == loop_node or any(o2.name.lower() == target and loop_node in [v.strip().lower() for v in o2.fields[1:]]
                                          for o2 in doc.all("NodeList")):
                has_loop_spm = True
            if t == "setpointmanager:scheduled" and spm_type == "SetpointManager:Scheduled":
                _set(doc, o, "Schedule Name", SCHED["chw"], log, "冰水出水溫度改用系統的時間表")
            else:
                new = chw_manager(o.name, o.fields[-1], s, lo, hi, tag=f"{TAG}：冰水出水溫度改成{note}（原本是 {o.type}）")
                doc.objects.insert(doc.objects.index(o), new)
                doc.remove(o)
                log.append((o.type, o.name, "整個物件", o.type, spm_type, f"冰水出水溫度改成{note}"))
        if not has_loop_spm and topo.chw_loop.setpoint_node:
            doc.objects.append(chw_manager(f"{TAG} 冰水出水溫度設定", topo.chw_loop.setpoint_node, s, lo, hi,
                                           tag=f"{TAG}：冰水迴路出口的設定溫度（{note}）"))
            log.append((spm_type, f"{TAG} 冰水出水溫度設定", "整個物件", "", "新增", f"冰水迴路出口的設定溫度（{note}）"))

    # ---- 室內溫度
    if s.apply_zone:
        _put(doc, seasonal_schedule(SCHED["zone_cool"], s, s.zone_cooling))
        _put(doc, constant_schedule(SCHED["zone_heat"], s.heating_on_c if s.heating else HEAT_OFF_C))
        n = 0
        for o in doc.all("ThermostatSetpoint:DualSetpoint"):
            _set(doc, o, "Heating Setpoint Temperature Schedule Name", SCHED["zone_heat"], log, "暖氣開啟溫度")
            _set(doc, o, "Cooling Setpoint Temperature Schedule Name", SCHED["zone_cool"], log, "四季冷氣溫度")
            n += 1
        for t, sch in (("ThermostatSetpoint:SingleCooling", "zone_cool"), ("ThermostatSetpoint:SingleHeating", "zone_heat"),
                       ("ThermostatSetpoint:SingleHeatingOrCooling", "zone_cool")):
            for o in doc.all(t):
                _set(doc, o, "Setpoint Temperature Schedule Name", SCHED[sch], log, "室內溫度")
                n += 1
        log.append(("Schedule:Compact", SCHED["zone_cool"], "整個物件", "", "新增", f"室內溫度時間表（{n} 個恆溫器改用）"))

    # ---- 空調箱送風溫度
    if s.apply_sat:
        log += apply_supply_air(doc, s.supply_air_c)

    # ---- 運轉時間
    g = s.groups
    for key in GROUPS:
        if g[key].apply:
            _put(doc, onoff_schedule(RUN[key], g[key]))
    if g["chiller"].apply and topo.chw_loop is not None:
        name = doc.get_field(topo.chw_loop.obj, "Plant Equipment Operation Scheme Name")
        for so in doc.all("PlantEquipmentOperationSchemes"):
            if so.name.lower() == name.lower():
                for k in range(3, len(so.fields), 3):
                    if so.fields[k] != RUN["chiller"]:
                        log.append((so.type, so.name, "Control Scheme Schedule Name", so.fields[k], RUN["chiller"], "冰機運轉時間"))
                        so.fields[k] = RUN["chiller"]
                        so.modified = True
    if g["chw"].apply and topo.chw_loop is not None:
        lst = _avail_list(doc, f"{TAG} 冰水迴路", RUN["chw"])
        _set(doc, topo.chw_loop.obj, "Availability Manager List Name", lst, log, "冰水泵運轉時間")
    if g["cw"].apply and topo.cw_loop is not None:
        name = doc.get_field(topo.cw_loop.obj, "Condenser Equipment Operation Scheme Name")
        for so in doc.all("CondenserEquipmentOperationSchemes"):
            if so.name.lower() == name.lower():
                for k in range(3, len(so.fields), 3):
                    if so.fields[k] != RUN["cw"]:
                        log.append((so.type, so.name, "Control Scheme Schedule Name", so.fields[k], RUN["cw"], "冷卻水塔運轉時間"))
                        so.fields[k] = RUN["cw"]
                        so.modified = True
        for p in topo.cw_loop.pumps():
            po = doc.find_by_name(p.name, PUMP_TYPES)
            if po is not None:
                _set(doc, po, "Pump Flow Rate Schedule Name", RUN["cw"], log, "冷卻水泵運轉時間")
    if g["coil"].apply:
        for o in doc.all(*COIL_TYPES, *ZONE_UNIT_TYPES):
            _set(doc, o, "Availability Schedule Name", RUN["coil"], log, "盤管運轉時間")
        # 送風機、末端風箱也要一起改，不然會被建築檔原本比較短的時間表擋住
        for o in doc.all(*FAN_TYPES):
            _set(doc, o, "Availability Schedule Name", RUN["coil"], log, "送風機運轉時間（跟盤管一致）")
        for o in doc.all(*TERMINAL_TYPES):
            _set(doc, o, "Availability Schedule Name", RUN["coil"], log, "末端風箱運轉時間（跟盤管一致）")
        airloops = doc.all("AirLoopHVAC")
        if airloops:
            lst = _avail_list(doc, f"{TAG} 空調箱", RUN["coil"])
            for o in airloops:
                _set(doc, o, "Availability Manager List Name", lst, log, "空調箱運轉時間")
    return log



# ---------------------------------------------------------------------- 外氣低溫停機
OA_NODE = f"{TAG} 外氣溫度節點"
OA_LOCKOUT = f"{TAG} 外氣低溫停機"


def apply_oa_lockout(doc: IDFDocument, cfg: ProjectConfig, first_chiller: str) -> List[tuple]:
    """
    外氣乾球低於設定溫度時，整個冰水迴路停機（AvailabilityManager:LowTemperatureTurnOff，感測外氣節點）。
    EnergyPlus 依清單順序，第一個不是 NoAction 的可用性管理員說了算，所以外氣停機要排在清單最前面。
    回傳修改紀錄 [(型式, 名稱, 欄位, 舊值, 新值, 說明)]。
    """
    log: List[tuple] = []
    # 先清掉之前輸出的（重新上傳系統輸出的 IDF 時才不會重複）
    for o in list(doc.all("AvailabilityManagerAssignmentList")):
        f = o.fields
        pairs = [(f[k], f[k + 1]) for k in range(1, len(f) - 1, 2)
                 if not (f[k].strip().lower() == "availabilitymanager:lowtemperatureturnoff" and f[k + 1].strip().lower() == OA_LOCKOUT.lower())]
        if len(pairs) * 2 + 1 != len(f):
            o.fields = [f[0]] + [v for pr in pairs for v in pr]
            o.modified = True
    for t, n in (("AvailabilityManager:LowTemperatureTurnOff", OA_LOCKOUT), ("OutdoorAir:Node", OA_NODE)):
        for o in doc.all(t):
            if o.name.lower() == n.lower():
                doc.remove(o)
    topo = analyze(doc, first_chiller)
    lp = topo.chw_loop
    temp = cfg.operation.oa_lockout_c
    if lp is None or temp is None:
        return log
    doc.objects.append(IDFObject(type="OutdoorAir:Node", fields=[OA_NODE], pre="\n", modified=True,
                                 tag=f"{TAG}：外氣低溫停機用的外氣溫度感測節點"))
    doc.objects.append(IDFObject(type="AvailabilityManager:LowTemperatureTurnOff", fields=[OA_LOCKOUT, OA_NODE, f"{float(temp):g}"],
                                 pre="\n", modified=True, tag=f"{TAG}：外氣乾球低於 {float(temp):g}°C 時冰水系統停機"))
    lst_name = doc.get_field(lp.obj, "Availability Manager List Name").strip()
    lst = next((o for o in doc.all("AvailabilityManagerAssignmentList") if o.name.lower() == lst_name.lower()), None) if lst_name else None
    if lst is None:
        lst_name = f"{TAG} 冰水迴路 外氣停機清單"
        for o in doc.all("AvailabilityManagerAssignmentList"):
            if o.name.lower() == lst_name.lower():
                doc.remove(o)
        doc.objects.append(IDFObject(type="AvailabilityManagerAssignmentList",
                                     fields=[lst_name, "AvailabilityManager:LowTemperatureTurnOff", OA_LOCKOUT],
                                     pre="\n", modified=True, tag=f"{TAG}：冰水迴路可用性清單"))
        _set(doc, lp.obj, "Availability Manager List Name", lst_name, log, "外氣低溫停機")
    else:
        lst.fields[1:1] = ["AvailabilityManager:LowTemperatureTurnOff", OA_LOCKOUT]
        lst.modified = True
    log.append(("AvailabilityManager:LowTemperatureTurnOff", OA_LOCKOUT, "整個物件", "", "新增",
                f"外氣乾球低於 {float(temp):g}°C 時冰水系統停機（排在 {lst_name} 最前面）"))
    return log


# ---------------------------------------------------------------------- 空調箱送風溫度
def _nodes_of(doc: IDFDocument, name: str) -> set:
    """節點名稱或 NodeList 名稱 → 節點集合（小寫）。"""
    key = name.strip().lower()
    for nl in doc.all("NodeList"):
        if nl.name.strip().lower() == key:
            return {v.strip().lower() for v in nl.fields[1:] if v.strip()}
    return {key} if key else set()


def supply_outlet_nodes(doc: IDFDocument) -> Dict[str, str]:
    """每個空調箱（AirLoopHVAC）的送風出口節點 → 空調箱名稱。"""
    out = {}
    for al in doc.all("AirLoopHVAC"):
        for n in _nodes_of(doc, doc.get_field(al, "Supply Side Outlet Node Names")):
            out[n] = al.name
    return out


def supply_air_managers(doc: IDFDocument) -> List[tuple]:
    """設定空調箱送風出口溫度的 SetpointManager：[(物件, 空調箱名稱)]。"""
    outlets = supply_outlet_nodes(doc)
    found = []
    for o in doc.all():
        t = o.type.lower()
        if not t.startswith("setpointmanager:") or t in SAT_MANAGER_SKIP or not o.fields:
            continue
        if doc.has_field(o.type, "Control Variable") and doc.get_field(o, "Control Variable").strip().lower() != "temperature":
            continue
        if not doc.has_field(o.type, "Control Variable") and "humidity" in t:
            continue
        target = (doc.get_field(o, "Setpoint Node or NodeList Name") if doc.has_field(o.type, "Setpoint Node or NodeList Name")
                  else o.fields[-1])
        hit = _nodes_of(doc, target) & set(outlets)
        if hit:
            found.append((o, outlets[sorted(hit)[0]]))
    return found


def apply_supply_air(doc: IDFDocument, temp_c: float) -> List[tuple]:
    """空調箱送風溫度固定成 temp_c：送風出口上原本的溫度設定（時間表、依區域負載、依室外溫度…）
    都換成 SetpointManager:Scheduled + 固定溫度時間表。混風（MixedAir）跟著參考節點走，不用改。"""
    log: List[tuple] = []
    _put(doc, constant_schedule(SCHED["sat"], temp_c))
    for o, al in supply_air_managers(doc):
        if o.type.lower() == "setpointmanager:scheduled":
            _set(doc, o, "Schedule Name", SCHED["sat"], log, f"空調箱 {al} 送風溫度固定 {temp_c:g}°C")
            if not o.tag:
                o.tag = f"{SAT_TAG}（原本是 {o.type}）"
            continue
        target = (doc.get_field(o, "Setpoint Node or NodeList Name") if doc.has_field(o.type, "Setpoint Node or NodeList Name")
                  else o.fields[-1])
        new = IDFObject(type="SetpointManager:Scheduled", fields=[o.name, "Temperature", SCHED["sat"], target], pre="\n",
                        modified=True, tag=f"{SAT_TAG}（原本是 {o.type}）")
        doc.objects.insert(doc.objects.index(o), new)
        doc.remove(o)
        log.append((o.type, o.name, "整個物件", o.type, "SetpointManager:Scheduled", f"空調箱 {al} 送風溫度固定 {temp_c:g}°C"))
    return log
