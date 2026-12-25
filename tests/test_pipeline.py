"""
用中興電工 LMW-200AFV 的送審資料測試整個流程。
執行：python -m pytest tests -q   （或 python tests/test_pipeline.py）
"""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.checks import (check_curves, check_inputs, check_operation, check_pumps_and_building,  # noqa: E402
                         check_schedules, summarize)
from core.curves import fit_eirfplr, reproduce_iplv  # noqa: E402
from core.dataset import load_dataset  # noqa: E402
from core.idd import IDD, OBJECTS_USED  # noqa: E402
from core.idf import IDFDocument, as_float, is_auto  # noqa: E402
from core.pipeline import build_idf, compute_curves, default_fields, default_pumps, default_ranges, sync_fields  # noqa: E402
from core.selection import rank_examples  # noqa: E402
from core.sim_analysis import analyze as analyze_sim, load_timeseries, parse_err  # noqa: E402
from core.sim_runner import check_inputs_for_topology, run_check  # noqa: E402
from core.operation import Machine, distribute  # noqa: E402
from core.weather import design_wetbulb, wetbulb  # noqa: E402
from core.spec import (pump_power_w, ChillerUnit, DayPlan, ProjectConfig, Stage, TowerRow, UserChiller,  # noqa: E402
                       preset_lmw200afv)
from core.plant_edit import other_chillers  # noqa: E402
from core.topology import analyze  # noqa: E402

IDD_ = IDD.load(ROOT / "data" / "Energy+.idd", OBJECTS_USED)
EXAMPLES = load_dataset(ROOT / "data" / "Chillers.idf", IDD_)
BUILDING = ROOT / "data" / "ElectricEIRChiller_example.idf"
CARRIER = "ElectricEIRChiller Carrier 19XR 1407kW/6.04COP/VSD"


def _cfg(name="Big Chiller"):
    cfg = ProjectConfig(chiller_object=name, units=[ChillerUnit(name=name, user=preset_lmw200afv(), example_name=CARRIER)])
    ex = next(e for e in EXAMPLES if e.name == CARRIER)
    default_fields(cfg, ex)
    default_ranges(cfg, ex)
    return cfg, ex


def _two_chillers():
    """200AFV ＋ 500AFV（500AFV 的 IPLV 沒有填，部分負載曲線沿用範例形狀）。"""
    cfg, ex = _cfg()
    cfg.units[0].name = "LMW-200AFV"
    u2 = ChillerUnit(name="LMW-500AFV", example_name=CARRIER,
                     user=UserChiller(model_name="中興電工 LMW-500AFV", cap_kw=1758, power_kw=247.6, chw_lpm=5000, cw_lpm=6250,
                                      evap_dp_maq=7.5, cond_dp_maq=8))
    default_fields(u2, ex)
    default_ranges(u2, ex)
    cfg.units.append(u2)
    return cfg, ex


def test_roundtrip():
    for p in (BUILDING, ROOT / "data" / "Chillers.idf"):
        t = p.read_text(encoding="utf-8", errors="ignore")
        assert IDFDocument(t, IDD_).render() == t


def test_dataset_and_ranking():
    assert len(EXAMPLES) == 162
    assert sum(1 for e in EXAMPLES if e.compressor == "Centrifugal" and e.unloading == "VSD") == 39
    df = rank_examples(preset_lmw200afv(), EXAMPLES)
    assert df.iloc[0]["範例冰機"] == CARRIER
    assert set(df["容量調節"]) == {"變頻（VSD）"}


def test_renormalize_and_fit():
    cfg, ex = _cfg()
    cfg.fields.force_full_load = False             # 舊設定檔的值會被系統的固定做法蓋掉
    cfg.fields.eirfplr_degree = 2
    cs = compute_curves(cfg, ex)
    assert cfg.fields.force_full_load is True and cfg.fields.eirfplr_xmax == 1.0
    assert abs(cs.capft.value_at_ref - 0.98196) < 1e-5
    assert abs(cs.eirft.value_at_ref - 1.02102) < 1e-5
    # 4 點 IPLV、三次式形狀合理 → 自動用三次式，四點都重現
    assert cfg.fields.eirfplr_degree == 3 and len(cs.eirfplr_curve.coeffs) == 4
    assert abs(cs.eirfplr_curve.eval(1.0) - 1) < 1e-12
    errs = [abs(r["err_pct"]) for r in reproduce_iplv(cs.model, cfg.user.iplv_points())]
    assert max(errs) < 0.05, errs
    # 二次式（手動呼叫）只有 3 個係數，誤差比較大
    q = fit_eirfplr(cfg.user.iplv_points(), cfg.user.cap_kw, cfg.user.power_kw, cs.capft.curve_after, cs.eirft.curve_after,
                    degree=2, force_full_load=False, name="q")
    assert [round(c, 4) for c in q.curve.coeffs] == [0.0604, 0.3882, 0.5568]
    # 三次式形狀不合理時改用二次式
    from core.pipeline import _reasonable_eirfplr
    from core.curves import Curve
    bad = Curve("bad", "cubic", [0.5, -1.5, 2.0, 0.0], xmin=0.2, xmax=1.0)
    assert not _reasonable_eirfplr(bad)
    assert _reasonable_eirfplr(cs.eirfplr_curve)
    # 最高負載比例固定 1；最佳負載比例 = 額定水溫下 COP 最高的負載比例（介於最低卸載比例和 1 之間）
    f = cfg.fields
    assert f.max_plr == 1.0 and f.min_unload <= f.opt_plr <= 1.0 and f.opt_plr == 0.34
    # 新冰機預設帶入中興電工 LMW-200AFV 送審資料
    from core.spec import ChillerUnit
    assert ChillerUnit().user.cap_kw == 703.2 and len(ChillerUnit().user.iplv) == 4


def test_build_and_checks():
    cfg, ex = _cfg()
    cfg.pump_system = "single"                    # 共用泵浦（一次／二次泵另外測）
    doc = IDFDocument.load(BUILDING, IDD_)
    topo = analyze(doc, "Big Chiller")
    cfg.pumps = default_pumps(cfg, doc, topo)
    cfg.pumps[1].speed = "constant"
    cs = compute_curves(cfg, ex)
    changes = build_idf(doc, cfg, EXAMPLES)
    assert changes
    text = doc.render()
    d2 = IDFDocument(text, IDD_)
    ch = d2.get("Chiller:Electric:EIR", "Big Chiller")
    assert as_float(d2.get_field(ch, "Reference Capacity")) == 703200
    assert d2.get_field(ch, "Cooling Capacity Function of Temperature Curve Name") == "Big Chiller CAPFT"
    assert d2.get("Curve:Biquadratic", "Big Chiller CAPFT") is not None
    assert d2.get("Curve:Biquadratic", "ChillerCentCapFT") is None          # 舊曲線已沒人用，刪掉
    assert d2.get("Chiller:ConstantCOP", "Little Chiller") is None           # 冰水迴路只留範本冰機
    assert d2.get("Pump:ConstantSpeed", "Cond Circ Pump") is not None        # 型式轉換
    br = [b for b in d2.all("Branch") if "Cond Circ Pump" in b.fields]
    assert br and "Pump:ConstantSpeed" in br[0].fields                       # Branch 參照同步更新
    pump = d2.get("Pump:VariableSpeed", "Circ Pump")
    assert [as_float(d2.get_field(pump, f"Coefficient {i} of the Part Load Performance Curve")) for i in range(1, 5)] == [0, 0, 0, 1]
    # 冰機欄位跟著步驟 1 與冰水泵：冰水泵變頻 → LeavingSetpointModulated；半密閉 → 排熱比例 1
    assert d2.get_field(ch, "Chiller Flow Mode") == "LeavingSetpointModulated"
    assert as_float(d2.get_field(ch, "Fraction of Compressor Electric Consumption Rejected by Condenser")) == 1.0
    checks = check_inputs(cfg) + check_curves(cfg, cs, ex) + check_operation(cfg) + \
        check_pumps_and_building(cfg, d2, analyze(d2, "Big Chiller"))
    s = summarize(checks)
    # 內附範例建築是開發版 27.1，跟內附 IDD 同版本 → 版本檢查通過
    assert not [c for c in checks if c.level == "fail"], [c for c in checks if c.level == "fail"]
    assert s["pass"] > 10


def test_fields_follow_step1_and_pump():
    """步驟三不顯示額定欄位：一律跟步驟 1 同步；Chiller Flow Mode 跟著冰水泵定頻／變頻。"""
    cfg, ex = _cfg()
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    chw = [p for p in cfg.pumps if p.role == "chw"][0]
    chw.speed = "constant"
    cfg.user.motor = "開放式"
    cfg.user.heat_to_condenser = 0.93
    cfg.user.cap_kw = 800.0                     # 步驟 1 改了，沒按任何按鈕也要同步
    build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    ch = d2.get("Chiller:Electric:EIR", "Big Chiller")
    assert d2.get_field(ch, "Chiller Flow Mode") == "ConstantFlow"
    assert as_float(d2.get_field(ch, "Fraction of Compressor Electric Consumption Rejected by Condenser")) == 0.93
    assert as_float(d2.get_field(ch, "Reference Capacity")) == 800000
    assert as_float(d2.get_field(ch, "Leaving Chilled Water Lower Temperature Limit")) == 2.0
    cfg.user.motor = "全密閉"
    sync_fields(cfg.unit)
    assert cfg.fields.frac_to_condenser == 1.0


def test_convert_chiller_type():
    """建築檔的冰機不是 EIR（例如 Chiller:ConstantCOP）時，要換成 EIR 並更新參照。"""
    cfg, ex = _cfg("Little Chiller")
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = []
    build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    assert d2.get("Chiller:Electric:EIR", "Little Chiller") is not None
    assert d2.get("Chiller:ConstantCOP", "Little Chiller") is None
    refs = [o for o in d2.all() if "Little Chiller" in o.fields and "Chiller:ConstantCOP" in o.fields]
    assert not refs
    # Big Chiller 被移除：原本只開 Big Chiller 的運轉清單改開 Little Chiller（型式也跟著換成 EIR）
    el = d2.get("PlantEquipmentList", "Electric Only")
    assert el.fields[1:3] == ["Chiller:Electric:EIR", "Little Chiller"], el.fields
    assert d2.get("Chiller:Electric:EIR", "Big Chiller") is None
    assert d2.get("PlantEquipmentList", "冰機建置系統 冰機清單 1").fields[1:] == ["Chiller:Electric:EIR", "Little Chiller"]


def test_multi_chiller_build():
    """兩台冰機：範本冰機改名、複製出第二台、只留一座冷卻水塔並 autosize、運轉策略兩個區間。"""
    cfg, ex = _two_chillers()
    cfg.operation.use_stages = True
    cfg.operation.stages = [Stage(600, ["LMW-200AFV"]), Stage(None, ["LMW-500AFV", "LMW-200AFV"])]
    cfg.operation.distribution = "SequentialUniformPLR"
    doc = IDFDocument.load(BUILDING, IDD_)
    assert other_chillers(doc, "Big Chiller") == [("Chiller:ConstantCOP", "Little Chiller")]
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    assert [round(p.max_flow_m3s * 60000) for p in cfg.pumps] == [7060, 8718]       # 泵浦最大流量 = 各台水量加總
    changes = build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    topo = analyze(d2, "LMW-200AFV")
    on_loop = sorted(c.name for c in topo.chw_loop.supply_components if c.type.lower().startswith("chiller"))
    assert on_loop == ["LMW-200AFV", "LMW-500AFV"]
    assert analyze(d2, "LMW-500AFV").cw_loop.name == topo.cw_loop.name               # 第二台的冷凝器也接上冷卻水迴路
    assert as_float(d2.get_field(d2.get("Chiller:Electric:EIR", "LMW-500AFV"), "Reference Capacity")) == 1758000
    assert d2.get("Curve:Biquadratic", "LMW-500AFV CAPFT") is not None
    assert not [o for o in d2.all() if any(v.lower() in ("little chiller", "big chiller") for v in o.fields)]
    # Branch 與 BranchList / Splitter / Mixer 一致
    branches = {b.name.lower() for b in d2.all("Branch")}
    for o in d2.all("BranchList", "Connector:Splitter", "Connector:Mixer"):
        for v in o.fields[1:]:
            assert not v or v.lower() in branches, (o.type, o.name, v)
    assert sum("LMW-500AFV Chilled Water Branch" in o.fields for o in d2.all("BranchList", "Connector:Splitter", "Connector:Mixer")) == 3
    # 冷卻水塔一座、照設備表（變頻 Merkel）、Sizing:Plant 跟設備表一致
    towers = topo.cw_loop.towers()
    assert len(towers) == 1 and towers[0].type == "CoolingTower:VariableSpeed:Merkel"
    tw = d2.find_by_name(towers[0].name, [towers[0].type])
    assert round(as_float(d2.get_field(tw, "Design Water Flow Rate")) * 60000) == 14308
    assert as_float(d2.get_field(tw, "Design Fan Power")) == 37500
    assert as_float(d2.get_field(tw, "Number of Cells")) == 5
    assert as_float(d2.get_field(tw, "Design Inlet Air Wet-Bulb Temperature")) == 29
    assert as_float(d2.get_field(tw, "Design Approach Temperature")) == 3
    assert as_float(d2.get_field(tw, "Design Range Temperature")) == 5
    assert is_auto(d2.get_field(tw, "Design Air Flow Rate U-Factor Times Area Value"))
    for fn in ("Fan Power Modifier Function of Air Flow Rate Ratio Curve Name",
               "U-Factor Times Area Modifier Function of Water Flow Ratio Curve Name"):
        assert d2.find_by_name(d2.get_field(tw, fn), ["Curve:Cubic", "Curve:Quadratic", "Curve:Linear"]) is not None
    assert not [o for o in d2.all() if "Big Tower" in o.fields[1:] and "CoolingTower:SingleSpeed" in o.fields]   # Branch 型式也換了
    # 建築檔沒有冷卻水迴路的 Sizing:Plant：不新增、也不強制開 plant sizing（冷卻水塔用自己的設計條件算 UA）；
    # 以前會新增 Sizing:Plant，有些建築檔（例如 EnergyPlus 範例）會因此出現 MyPlantSizingIndex 的 Severe
    assert not [o for o in d2.all("Sizing:Plant") if d2.get_field(o, "Plant or Condenser Loop Name") == topo.cw_loop.name]
    assert d2.get_field(d2.all("SimulationControl")[0], "Do Plant Sizing Calculation") == "No"
    # 冷卻水出水溫度：跟著濕球 + 3°C，不低於 21°C，冷卻水迴路設定點上只有這一個 SetpointManager
    node = d2.get_field(topo.cw_loop.obj, "Condenser Loop Temperature Setpoint Node Name").lower()
    spms = [o for o in d2.all() if o.type.lower().startswith("setpointmanager:") and o.fields[-1].lower() == node]
    assert len(spms) == 1 and spms[0].type == "SetpointManager:FollowOutdoorAirTemperature"
    assert d2.get_field(spms[0], "Reference Temperature Type") == "OutdoorAirWetBulb"
    assert as_float(d2.get_field(spms[0], "Offset Temperature Difference")) == 3
    assert as_float(d2.get_field(spms[0], "Minimum Setpoint Temperature")) == 21
    # 外氣低溫停機：排在冰水迴路可用性清單最前面
    lst = d2.get("AvailabilityManagerAssignmentList", d2.get_field(topo.chw_loop.obj, "Availability Manager List Name"))
    assert lst.fields[1:3] == ["AvailabilityManager:LowTemperatureTurnOff", "冰機建置系統 外氣低溫停機"]
    lt = d2.get("AvailabilityManager:LowTemperatureTurnOff", "冰機建置系統 外氣低溫停機")
    assert as_float(lt.fields[2]) == 12.7 and d2.get("OutdoorAir:Node", lt.fields[1]) is not None
    # 運轉策略
    op = d2.get("PlantEquipmentOperation:CoolingLoad", "冰機建置系統 冰機運轉策略")
    assert op.fields[1:] == ["0", "600000", "冰機建置系統 冰機清單 1", "600000", "1000000000", "冰機建置系統 冰機清單 2"]
    assert d2.get("PlantEquipmentList", "冰機建置系統 冰機清單 2").fields[1:] == [
        "Chiller:Electric:EIR", "LMW-500AFV", "Chiller:Electric:EIR", "LMW-200AFV"]
    assert d2.get_field(topo.chw_loop.obj, "Load Distribution Scheme") == "SequentialUniformPLR"
    so = [o for o in d2.all("PlantEquipmentOperationSchemes") if o.name == d2.get_field(topo.chw_loop.obj, "Plant Equipment Operation Scheme Name")]
    assert so[0].fields[1:] == ["PlantEquipmentOperation:CoolingLoad", "冰機建置系統 冰機運轉策略", "冰機建置系統 運轉時間 冰機"]
    assert any(c.new == "刪除" and c.object_name == "Little Chiller" for c in changes)
    checks = check_operation(cfg) + check_pumps_and_building(cfg, d2, topo)
    assert not [c for c in checks if c.level == "fail"], [c for c in checks if c.level == "fail"]
    tw_checks = {c.item: c for c in checks if c.group == "冷卻水塔"}
    assert tw_checks["設計條件"].level == "pass" and "接近溫度 3°C" in tw_checks["設計條件"].detail
    assert tw_checks["冷卻水出水溫度控制"].level == "pass"
    # 設計濕球比出水溫度高：EnergyPlus 算不出冷卻水塔大小，檢查要擋下來
    cfg.towers.wetbulb = 33
    bad = [c for c in check_pumps_and_building(cfg, d2, topo) if c.group == "冷卻水塔" and c.item == "設計條件"]
    assert bad and bad[0].level == "fail"


CHICAGO_DESIGN = ("DESIGN CONDITIONS,1,Climate Design Data 2009 ASHRAE Handbook,,Heating,1,-20,-16.6,-25.7,0.4,-19.2,-22.1,0.5,"
                  "-15.7,12.4,-3.5,11.4,-3.2,4.9,270,Cooling,7,10.5,33.3,23.7,31.6,23,30.1,22.1,25.5,31.2,24.5,29.6,23.5,28.1,"
                  "5.2,230,23.8,19.2,28.9,22.9,18,27.7,21.9,17,26.5,79.2,31.4,75.1,29.6,70.9,28.2,617,Extremes,11.1,9.4,8.6\n")


def _full_epw(path, hot=33.0, cold=8.0, design=""):
    """有完整欄位的假 EPW（全年 8760 小時）：夏天白天最熱 hot°C，冬天最冷 cold°C；design 是第二行（ASHRAE 設計條件）。"""
    import datetime
    import math
    rows = ["LOCATION,Keelung,-,TWN,TMYx,466940,25.13,121.73,8.0,26.7\n", design or "DESIGN CONDITIONS,0\n"] + ["x\n"] * 6
    for doy in range(365):
        d = datetime.date(2023, 1, 1) + datetime.timedelta(days=doy)
        season = (1 - math.cos(2 * math.pi * (doy - 15) / 365)) / 2          # 0 冬 → 1 夏
        for h in range(1, 25):
            day = (1 - math.cos(2 * math.pi * (h - 5) / 24)) / 2
            db = cold + (hot - cold) * season - 4 + 6 * day
            dp = db - 4
            x = ["2017", str(d.month), str(d.day), str(h), "60", "x", f"{db:.1f}", f"{dp:.1f}", "75", "101000"] + ["0"] * 10 + ["90", "3.0"] + ["0"] * 13
            rows.append(",".join(x) + "\n")
    path.write_text("".join(rows))


def test_schedules_and_design_days():
    """冰水出水溫度限制在曲線有效範圍、恆溫器與運轉時間改用系統時間表、設計日換成氣象檔的。"""
    cfg, ex = _two_chillers()
    for u in cfg.units:
        u.ranges.tchw_min, u.ranges.tchw_max = 6.0, 10.0
    cfg.schedules.chw_setpoint.update({"夏": 6.0, "冬": 12.0})                # 12°C 超出有效範圍 → 寫成 10
    cfg.schedules.zone_cooling.update({"夏": 25.0})
    cfg.schedules.groups["chiller"].weekday = DayPlan(True, 7, 19)
    cfg.schedules.groups["coil"].apply = True
    cfg.schedules.groups["coil"].weekday = DayPlan(True, 6, 20)
    tmp = ROOT / "runs" / "pytest"
    tmp.mkdir(parents=True, exist_ok=True)
    for header, expect_cool in ((CHICAGO_DESIGN, 33.3), ("", None)):
        epw = tmp / ("with_header.epw" if header else "no_header.epw")
        _full_epw(epw, design=header)
        doc = IDFDocument.load(BUILDING, IDD_)
        cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
        build_idf(doc, cfg, EXAMPLES, weather={"epw": str(epw)})
        d2 = IDFDocument(doc.render(), IDD_)
        chw = d2.get("Schedule:Compact", "冰機建置系統 冰水出水溫度")
        vals = [float(chw.fields[i + 1]) for i, f in enumerate(chw.fields) if f.startswith("Until")]
        assert min(vals) >= 6 and max(vals) <= 10 and 6.0 in vals and 10.0 in vals, vals
        spm = [o for o in d2.all("SetpointManager:Scheduled") if o.fields[2] == "冰機建置系統 冰水出水溫度"]
        assert spm
        cool_ts = d2.all("ThermostatSetpoint:SingleCooling")
        heat_ts = d2.all("ThermostatSetpoint:SingleHeating")
        assert cool_ts and all(d2.get_field(o, "Setpoint Temperature Schedule Name") == "冰機建置系統 室內冷氣溫度" for o in cool_ts)
        assert heat_ts and all(d2.get_field(o, "Setpoint Temperature Schedule Name") == "冰機建置系統 暖氣開啟溫度" for o in heat_ts)
        lp = analyze(d2, "LMW-200AFV")
        so = [o for o in d2.all("PlantEquipmentOperationSchemes") if o.name == d2.get_field(lp.chw_loop.obj, "Plant Equipment Operation Scheme Name")]
        assert so[0].fields[3] == "冰機建置系統 運轉時間 冰機"
        assert d2.get_field(lp.chw_loop.obj, "Availability Manager List Name") == "冰機建置系統 冰水迴路 可用清單"
        assert all(d2.get_field(o, "Availability Manager List Name") == "冰機建置系統 空調箱 可用清單" for o in d2.all("AirLoopHVAC"))
        # 送風機、末端風箱跟盤管同一個運轉時間
        fans, terms = d2.all("Fan:ConstantVolume", "Fan:VariableVolume"), d2.all("AirTerminal:SingleDuct:ConstantVolume:Reheat",
                                                                                 "AirTerminal:SingleDuct:VAV:Reheat")
        assert fans and terms
        assert all(d2.get_field(o, "Availability Schedule Name") == "冰機建置系統 運轉時間 盤管" for o in fans + terms)
        # 空調箱送風溫度固定 12.8°C（原本是季節時間表）
        sat = [o for o in d2.all("SetpointManager:Scheduled") if o.fields[2] == "冰機建置系統 空調箱送風溫度"]
        assert sat and d2.get("Schedule:Compact", "冰機建置系統 空調箱送風溫度").fields[-1] == "12.8"
        assert not [o for o in d2.all("SetpointManager:Scheduled") if o.fields[2] == "Seasonal Reset Supply Air Temp Sch"]
        from core.checks import check_supply_air
        assert {c.item: c.level for c in check_supply_air(cfg, d2)}["空調箱送風溫度固定"] == "pass"
        dd = d2.all("SizingPeriod:DesignDay")
        assert len(dd) == 2, [o.name for o in dd]
        cool = next(o for o in dd if "冷房" in o.name)
        t_cool = as_float(d2.get_field(cool, "Maximum Dry-Bulb Temperature"))
        if expect_cool:      # 檔頭有 ASHRAE 設計條件：直接用（跟 .ddy 一樣）
            assert t_cool == expect_cool and as_float(d2.get_field(cool, "Wetbulb or DewPoint at Maximum Dry-Bulb")) == 23.7
        else:                # 檔頭空白：用逐時資料估（假氣象檔最高 35°C）
            assert 34 < t_cool <= 35
        loc = d2.all("Site:Location")
        assert len(loc) == 1 and as_float(d2.get_field(loc[0], "Latitude")) == 25.13
    lv = {c.item: c.level for c in check_schedules(cfg)}
    assert lv["冰水出水溫度在曲線有效範圍內"] == "warn" and lv["暖氣開啟溫度 < 冷氣溫度"] == "pass"
    cfg.schedules.heating_on_c = 27
    assert {c.item: c.level for c in check_schedules(cfg)}["暖氣開啟溫度 < 冷氣溫度"] == "fail"
    cfg.schedules.groups["cw"].weekday = DayPlan(True, 8, 18)                  # 冰機 7 點開，冷卻水塔 8 點才開
    assert any(c.item.startswith("冰機開著但冷卻水泵") for c in check_schedules(cfg))


def test_chw_modes():
    """冰水出水溫度三種控制方式：固定／依室外乾球重設／跟著室外濕球；溫度都限制在冰機曲線有效範圍內。"""
    cfg, ex = _two_chillers()
    for u in cfg.units:
        u.ranges.tchw_min, u.ranges.tchw_max = 6.0, 10.0
    s = cfg.schedules
    s.chw_mode, s.chw_sp_at_oa_low, s.chw_sp_at_oa_high = "oa_reset", 12.0, 7.0      # 12 → 10
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    oa = d2.all("SetpointManager:OutdoorAirReset")
    lp = analyze(d2, "LMW-200AFV")
    targets = {o.fields[-1].lower() for o in oa}
    nl = {o.name.lower() for o in d2.all("NodeList") if lp.chw_loop.setpoint_node.lower() in [v.lower() for v in o.fields[1:]]}
    assert targets & ({lp.chw_loop.setpoint_node.lower()} | nl), targets
    assert all(as_float(d2.get_field(o, "Setpoint at Outdoor Low Temperature")) == 10 for o in oa)
    assert not [o for o in d2.all("SetpointManager:Scheduled") if o.fields[2] == "冰機建置系統 冰水出水溫度"]
    assert not [c for c in check_schedules(cfg) if c.level == "fail"]
    s.chw_mode, s.chw_wb_offset, s.chw_wb_min, s.chw_wb_max = "follow_wb", -16.0, 5.0, 12.0  # 5、12 → 6、10
    doc = IDFDocument.load(BUILDING, IDD_)
    build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    fw = [o for o in d2.all("SetpointManager:FollowOutdoorAirTemperature") if "冷卻水" not in o.name]
    assert fw and all(d2.get_field(o, "Reference Temperature Type") == "OutdoorAirWetBulb" for o in fw)
    assert all(as_float(d2.get_field(o, "Minimum Setpoint Temperature")) == 6 and
               as_float(d2.get_field(o, "Maximum Setpoint Temperature")) == 10 for o in fw)
    assert not d2.all("SetpointManager:OutdoorAirReset")
    # 設定檔載入時一律用四季固定出水溫度（介面目前只提供這種）
    from core.spec import Schedules
    old = Schedules.from_dict({"chw_mode": "oa_reset", "chw_setpoint": {"春": 9.0, "夏": 7.5, "秋": 9.0, "冬": 10.0}})
    assert old.chw_mode == "fixed" and old.chw_setpoint["夏"] == 7.5
    old = Schedules.from_dict({"heating": False, "heating_on_c": 18.0, "apply_zone": False})
    assert old.heating and old.apply_zone and old.heating_on_c == 5.0


def test_tower_design_from_schedule():
    """冷卻水迴路設計條件照冷卻水塔設備表；設定可以改（換案場）；水量差太多會提醒；重新上傳不重複。"""
    cfg, ex = _two_chillers()
    t = cfg.towers
    from core.spec import TowerSpec
    t.rows = TowerSpec.from_dict({"rows": [vars(TowerRow("CT-1", 3, 3000.0, 11.0, 1))]}).rows   # 舊設定檔一列 3 座 → 拆成 3 列
    assert [r.name for r in t.rows] == ["CT-1-1", "CT-1-2", "CT-1-3"] and all(r.count == 1 for r in t.rows)
    t.t_in, t.t_out, t.wetbulb, t.cw_approach, t.cw_min = 36.0, 31.0, 27.0, 4.0, 20.0
    assert cfg.tower_design() == (31.0, 5.0)
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    tw = d2.all("CoolingTower:VariableSpeed:Merkel")[0]
    assert round(as_float(d2.get_field(tw, "Design Water Flow Rate")) * 60000) == 9000
    assert as_float(d2.get_field(tw, "Design Fan Power")) == 33000 and as_float(d2.get_field(tw, "Number of Cells")) == 3
    assert as_float(d2.get_field(tw, "Design Approach Temperature")) == 4
    fw = [o for o in d2.all("SetpointManager:FollowOutdoorAirTemperature") if "冷卻水" in o.name][0]
    assert as_float(d2.get_field(fw, "Offset Temperature Difference")) == 4 and as_float(d2.get_field(fw, "Minimum Setpoint Temperature")) == 20
    topo = analyze(d2, "LMW-200AFV")
    flow = [c for c in check_pumps_and_building(cfg, d2, topo) if c.item == "冷卻水塔水量 ≈ 冰機冷卻水量"]
    assert flow and flow[0].level == "pass"               # 9000 ÷ 8750
    t.rows = t.rows[:1]
    flow = [c for c in check_pumps_and_building(cfg, d2, topo) if c.item == "冷卻水塔水量 ≈ 冰機冷卻水量"]
    assert flow and flow[0].level == "warn"
    # 重新上傳系統輸出的 IDF 再產生一次：曲線、設定點、外氣停機都不重複
    cfg.operation.oa_lockout_c = 10.0
    cfg.chiller_object = "LMW-200AFV"
    d3 = IDFDocument(d2.render(), IDD_)
    cfg.pumps = default_pumps(cfg, d3, analyze(d3, "LMW-200AFV"))
    build_idf(d3, cfg, EXAMPLES)
    d4 = IDFDocument(d3.render(), IDD_)
    names = [(o.type.lower(), o.name.lower()) for o in d4.all() if o.name]
    dup = {x for x in names if names.count(x) > 1 and x[0].startswith(("curve:", "table:", "setpointmanager:", "availabilitymanager",
                                                                       "outdoorair:node", "coolingtower"))}
    assert not dup, dup
    lst = d4.get("AvailabilityManagerAssignmentList", d4.get_field(analyze(d4, "LMW-200AFV").chw_loop.obj, "Availability Manager List Name"))
    assert sum(v == "冰機建置系統 外氣低溫停機" for v in lst.fields) == 1
    assert as_float(d4.get("AvailabilityManager:LowTemperatureTurnOff", "冰機建置系統 外氣低溫停機").fields[2]) == 10


def test_eirfplr_forms_and_min_unload():
    """500AFV：三次式在滿載附近只凸起 0.7%，可以接受（以前會退回二次式、50% 點差 22%）；
    形狀真的不合理時改用查表（每點都準）；點低於最低卸載比例時擬合位置跟 EnergyPlus 一致。"""
    from core.curves import reproduce_iplv
    cfg, ex = _two_chillers()
    u5 = cfg.units[1]
    # 中興電工 LMW-500AFV 送審資料的 IPLV（CNS 12575 測試水溫）
    u5.user.iplv = [dict(label=f"點{i + 1}", load_pct=a, cap_kw=b, power_kw=c, tchw=7.0, tcond=d) for i, (a, b, c, d) in enumerate(
        [(100.0, 1758.0, 247.6, 30.0), (74.96, 1317.85, 167.84, 24.0), (50.90, 894.87, 72.81, 19.0), (25.33, 445.35, 39.48, 19.0)])]
    cs = compute_curves(u5, ex)
    assert u5.fields.eirfplr_form == "cubic"
    assert max(abs(r["err_pct"]) for r in reproduce_iplv(cs.model, u5.user.iplv_points())) < 0.01
    # 預設最低卸載、最低運轉比例都是 0.15
    assert cfg.units[0].fields.min_unload == 0.15 and cfg.units[0].fields.min_plr == 0.15
    # 200AFV：最低卸載 0.25 高於 25% 點的 PLR（0.20）→ 擬合放在 0.25，EnergyPlus 重現誤差 0
    u2 = cfg.units[0]
    u2.fields.min_unload = 0.25
    cs = compute_curves(u2, ex)
    d = [r for r in cs.eirfplr.rows if r["label"].startswith("D")][0]
    assert d["plr"] < 0.25 and d["x_fit"] == 0.25
    assert max(abs(r["err_pct"]) for r in reproduce_iplv(cs.model, u2.user.iplv_points())) < 0.01
    from core.checks import check_curves
    mu = [c for c in check_curves(u2, cs, ex) if c.item == "最低卸載比例 ≤ IPLV 最低點"]
    assert mu and mu[0].level == "warn" and "0.203" in mu[0].detail
    u2.fields.min_unload = u2.fields.min_plr = 0.15
    cs2 = compute_curves(u2, ex)
    assert [c.level for c in check_curves(u2, cs2, ex) if c.item == "最低卸載比例 ≤ IPLV 最低點"] == ["pass"]
    u2.fields.min_unload = 0.25
    # 故意做一組三次式會大轉彎的資料 → 查表
    bad = copy.deepcopy(u2)
    bad.fields.min_unload = bad.fields.min_plr = 0.15
    bad.user.iplv[1]["power_kw"] = 95.0
    cs = compute_curves(bad, ex)
    assert bad.fields.eirfplr_form == "table" and cs.eirfplr_curve.kind == "table"
    assert max(abs(r["err_pct"]) for r in reproduce_iplv(cs.model, bad.user.iplv_points())) < 0.01
    objs = cs.eirfplr_curve.idf_objects()
    assert [t for t, _ in objs] == ["Table:IndependentVariable", "Table:IndependentVariableList", "Table:Lookup"]
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.units[0] = bad
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    ch = d2.get("Chiller:Electric:EIR", "LMW-200AFV")
    look = d2.get("Table:Lookup", d2.get_field(ch, "Electric Input to Cooling Output Ratio Function of Part Load Ratio Curve Name"))
    assert look is not None and d2.get("Table:IndependentVariableList", look.fields[1]) is not None
    # 再產生一次（重新上傳），查表的三個物件不重複
    cfg.chiller_object = "LMW-200AFV"
    d3 = IDFDocument(d2.render(), IDD_)
    cfg.pumps = default_pumps(cfg, d3, analyze(d3, "LMW-200AFV"))
    build_idf(d3, cfg, EXAMPLES)
    d4 = IDFDocument(d3.render(), IDD_)
    assert len(d4.all("Table:Lookup")) == 1 and len(d4.all("Table:IndependentVariable")) == 1


def test_chw_loop_design_from_all_chillers():
    """冰水迴路 Sizing:Plant：出水溫度取各台最低，溫差依冰水量加權。"""
    cfg, ex = _two_chillers()
    a, b = cfg.units[0].user, cfg.units[1].user
    a.chw_return, a.chw_supply, a.chw_lpm = 12.0, 7.0, 2000.0
    b.chw_return, b.chw_supply, b.chw_lpm = 13.0, 6.0, 5000.0
    exit_c, dt_c = cfg.chw_design()
    assert exit_c == 6.0 and abs(dt_c - (2000 * 5 + 5000 * 7) / 7000) < 1e-3, (exit_c, dt_c)
    doc = IDFDocument.load(BUILDING, IDD_)
    t0 = analyze(doc, "Big Chiller")
    if not [o for o in doc.all("Sizing:Plant") if doc.get_field(o, "Loop Type").lower() == "cooling"]:
        doc.new_object("Sizing:Plant", {"Plant or Condenser Loop Name": t0.chw_loop.name, "Loop Type": "Cooling",
                                        "Design Loop Exit Temperature": 7.22, "Loop Design Temperature Difference": 6.67})
    cfg.pumps = default_pumps(cfg, doc, t0)
    build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    topo = analyze(d2, "LMW-200AFV")
    sp = [o for o in d2.all("Sizing:Plant")
          if d2.get_field(o, "Plant or Condenser Loop Name").lower() == topo.chw_loop.name.lower()]
    assert sp, "範例建築應該有冰水迴路的 Sizing:Plant"
    assert as_float(d2.get_field(sp[0], "Design Loop Exit Temperature")) == 6.0
    assert abs(as_float(d2.get_field(sp[0], "Loop Design Temperature Difference")) - 6.429) < 1e-3
    assert [c for c in check_pumps_and_building(cfg, d2, topo) if c.item == "各台冰機額定冰水出水溫度不同"]
    # 額定一樣（12→7）→ 7°C、5°C
    b.chw_return, b.chw_supply = 12.0, 7.0
    assert cfg.chw_design() == (7.0, 5.0)


def test_coil_flow_check():
    """建築裡寫死的冰水盤管設計水量加總 vs 冰機額定冰水量：差太多提醒，接近就通過。"""
    from core.checks import COIL_FLOW_FIELDS, check_coil_flow
    cfg, ex = _cfg()
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    build_idf(doc, cfg, EXAMPLES)
    d2 = IDFDocument(doc.render(), IDD_)
    topo = analyze(d2, "Big Chiller")
    cs = check_coil_flow(cfg, d2, topo)
    assert cs, "測試建築應該有冰水盤管"
    coils = [c for c in topo.chw_loop.demand_components if c.type.lower() in COIL_FLOW_FIELDS]
    coil_lpm = sum(as_float(d2.get_field(d2.find_by_name(c.name, [c.type]), COIL_FLOW_FIELDS[c.type.lower()])) or 0
                   for c in coils) * 60000
    assert coil_lpm > 0
    if cs[0].item.startswith("冰水盤管設計水量 ≈"):
        cfg.user.chw_lpm = coil_lpm * 20                       # 冰機水量是盤管的 20 倍 → 提醒
        assert check_coil_flow(cfg, d2, topo)[0].level == "warn"
        cfg.user.chw_lpm = coil_lpm                            # 一樣 → 通過
        assert check_coil_flow(cfg, d2, topo)[0].level == "pass"


def test_rebuild_from_own_output():
    """把這個系統輸出的 IDF 當建築檔再上傳一次：不能產生重複名稱（EnergyPlus 會 Severe／Fatal）。"""
    import collections
    cfg, ex = _two_chillers()
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    build_idf(doc, cfg, EXAMPLES)
    out1 = doc.render()
    cfg2, _ = _two_chillers()
    cfg2.chiller_object = "LMW-200AFV"
    doc2 = IDFDocument(out1, IDD_)
    cfg2.pumps = default_pumps(cfg2, doc2, analyze(doc2, "LMW-200AFV"))
    build_idf(doc2, cfg2, EXAMPLES)
    d2 = IDFDocument(doc2.render(), IDD_)
    named = collections.Counter((o.type.lower(), o.name.lower()) for o in d2.all()
                                if o.name and not o.type.lower().startswith("output:"))
    dup = [k for k, v in named.items() if v > 1]
    assert not dup, dup
    assert len(d2.all("PlantEquipmentOperation:CoolingLoad")) >= 1


def test_design_wetbulb():
    """濕球溫度反算：30°C、相對濕度 50%（露點 18.44°C）→ 約 22.0°C；EPW 取 0.4% 設計值。"""
    assert abs(float(wetbulb(30, 18.44, 101325)) - 22.0) < 0.1
    assert abs(float(wetbulb(20, 20, 101325)) - 20.0) < 0.01               # 飽和時濕球 = 乾球
    tmp = ROOT / "runs" / "pytest"
    tmp.mkdir(parents=True, exist_ok=True)
    epw = tmp / "wb.epw"
    epw.write_text("\n" * 8 + "".join(f"2017,7,1,{h},60,x,{25 + (h == 24) * 10},{20 + (h == 24) * 5},50,101325\n"
                                     for h in range(1, 25)) + "2017,7,2,1,60,x,99.9,99.9,999,999999\n")
    r = design_wetbulb(epw)
    assert r["hours"] == 24 and abs(r["max"] - float(wetbulb(35, 25, 101325))) < 1e-6


def test_distribution_rules():
    """跟 EnergyPlus 原始碼一樣的分配規則（200AFV 排第一、500AFV 排第二）。"""
    m = [Machine("A", 703.2, 0.2), Machine("B", 1758.0, 0.2)]
    r = lambda load, k: [round(v, 1) for v in distribute(load, m, k).values()]
    assert r(1000, "SequentialLoad") == [703.2, 296.8]
    assert r(1000, "UniformLoad") == [500.0, 500.0]
    assert r(1000, "UniformPLR") == [285.7, 714.3]
    assert r(1000, "SequentialUniformPLR") == [285.7, 714.3]
    assert r(600, "SequentialUniformPLR") == [600.0, 0.0]
    assert r(600, "UniformPLR") == [171.4, 428.6]
    assert r(1000, "Optimal") == r(1000, "SequentialLoad")              # 最佳負載率 1.0 時一樣


def test_old_config_json():
    """舊版（只有一台冰機）的設定檔也要能載入。"""
    old = '{"chiller_object": "Big Chiller", "example_name": "X", "user": {"cap_kw": 703.2}, "fixes": {"scale_cooling_tower": true}}'
    cfg = ProjectConfig.from_json(old)
    assert cfg.names() == ["Big Chiller"] and cfg.example_name == "X" and cfg.user.cap_kw == 703.2
    cfg2 = ProjectConfig.from_json(cfg.to_json())
    assert cfg2.names() == ["Big Chiller"]


def test_mock_simulation(tmp_path=None):
    tmp = Path(tmp_path or (ROOT / "runs" / "pytest"))
    cfg, ex = _two_chillers()
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    build_idf(doc, cfg, EXAMPLES)
    topo = analyze(doc, "LMW-200AFV")
    pumps, towers, nodes = check_inputs_for_topology(topo)
    chs = [(u.name, doc.get_field(doc.get("Chiller:Electric:EIR", u.name), "Chilled Water Outlet Node Name")) for u in cfg.units]
    epw = tmp / "fake.epw"
    tmp.mkdir(parents=True, exist_ok=True)
    epw.write_text("\n" * 8 + "".join(f"2017,7,{d},{h},60,x\n" for d in range(1, 10) for h in range(1, 25)))
    res = run_check(str(ROOT / "tests" / "mock_eplus"), doc.render(), IDD_, str(epw), (7, 3, 7, 9), chs, pumps, towers, nodes, tmp)
    assert res.ok, res.stdout
    d3 = IDFDocument((res.out_dir / "check.idf").read_text(), IDD_)
    rp = d3.all("RunPeriod")
    assert len(rp) == 1 and d3.get_field(rp[0], "Day of Week for Start Day") == "Monday"   # 2017/7/3 是星期一
    sc = d3.all("SimulationControl")[0]
    assert d3.get_field(sc, "Run Simulation for Weather File Run Periods") == "Yes"
    assert d3.get_field(sc, "Do Plant Sizing Calculation") == "No"                       # 不再強制開 plant sizing
    df = load_timeseries(res.csv_path)
    assert len(df) == 7 * 24 * 6
    cs_map = {u.name: compute_curves(u, ex) for u in cfg.units}
    ana = analyze_sim(df, cfg, cs_map, pumps, [n for n, _ in chs])
    hc = [c for c in ana["checks"] if c.item.startswith("抽樣驗算：公式")]
    assert len(hc) == 2 and all(c.level == "pass" for c in hc), hc
    assert set(ana["on"]) == {"LMW-200AFV", "LMW-500AFV"}
    assert any(c.item.startswith("同時運轉的冰機台數") for c in ana["checks"])
    m = [c for c in ana["checks"] if c.item == "冰機總能力跟建築負載是否匹配"]
    assert m and m[0].level == "pass", m
    # 假造「冰機一直滿載、出水溫度壓不下來」：要判成不匹配（紅色）
    df2 = df.copy()
    for i in range(2):
        on_ = df2[f"c{i}_chiller_q_w"] > 1
        df2.loc[on_, f"c{i}_chiller_plr"] = 1.0
        df2.loc[on_, f"c{i}_chw_out_c"] = 9.0
    m2 = [c for c in analyze_sim(df2, cfg, cs_map, pumps, [n for n, _ in chs])["checks"]
          if c.item == "冰機總能力跟建築負載是否匹配"]
    assert m2 and m2[0].level == "fail", m2
    er = parse_err(res.err_path, ["LMW-200AFV"])
    assert er.completed and er.warnings == 1 and er.severe == 0
    assert res.meta["missing_variables"] == ["c0_false_load_w", "c1_false_load_w"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_primary_secondary_pumps():
    """一次／二次泵（預設）：水路用冰水迴路入口一台「冰機建置系統 冰水共用泵（水力計算用）」（原本的冰水泵改的，最低流量 0），
    正上方註解寫出原本的泵浦配置（每台前面一行 ! 【原泵浦配置】），冰機 ConstantFlow；
    一次泵耗電（冰機開就加它那台泵的額定功率）、二次泵耗電（盤管水量）都用 EMS 公式算；冷卻水泵 = 各台冷卻水泵合併；
    重新上傳輸出檔再做一次結果不變。"""
    from core.plant_edit import undo_primary_secondary
    from core.pipeline import effective_pumps
    cfg, ex = _two_chillers()
    assert cfg.pump_system == "primary_secondary"
    cfg.units[1].chp_head_m, cfg.units[1].cwp_head_m = 12.7, 19.1
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    assert cfg.pumps[0].head_m == 33.4 and cfg.pumps[0].min_flow_frac == 0.3
    cw = [p for p in effective_pumps(cfg) if p.role == "cw"][0]
    assert cw.curve_order == "linear" and cw.coeffs == [0.0, 1.0, 0.0, 0.0] and cw.min_flow_frac == 0
    build_idf(doc, cfg, EXAMPLES)
    text = doc.render()
    d2 = IDFDocument(text, IDD_)
    assert not [o for o in d2.all("PlantLoop") if d2.get_field(o, "Common Pipe Simulation") == "CommonPipe"]
    assert not d2.all("Pump:ConstantSpeed") or not [o for o in d2.all("Pump:ConstantSpeed") if "一次冰水泵" in o.name]
    assert not [o for o in d2.all("Pipe:Adiabatic") if o.name.startswith("冰機建置系統")]
    SH = "冰機建置系統 冰水共用泵（水力計算用）"
    shared = d2.get("Pump:VariableSpeed", SH)
    assert shared is not None and d2.get("Pump:VariableSpeed", "Circ Pump") is None
    assert as_float(d2.get_field(shared, "Design Minimum Flow Rate")) == 0
    assert as_float(d2.get_field(shared, "Motor Efficiency")) == 0.9
    assert as_float(d2.get_field(shared, "Fraction of Motor Inefficiencies to Fluid Stream")) == 0
    exp_shared = cfg.total_chw_m3s() * 33.4 * 9806.65 / cfg.pump_eff               # 只用來定總效率（= 泵浦總效率）
    assert abs(as_float(d2.get_field(shared, "Design Power Consumption")) - exp_shared) < 1
    assert abs(as_float(d2.get_field(shared, "Design Maximum Flow Rate")) - cfg.total_chw_m3s()) < 1e-6
    assert any(SH in b.fields for b in d2.all("Branch"))                              # 參照一起改
    # 【原泵浦配置】：標記下一行就是被註解的物件，每行前面加 !，到 ; 結束
    from core.idf import comment_blocks
    lines = text.splitlines()
    marks = [i for i, l in enumerate(lines) if l == "! 【原泵浦配置】"]
    assert len(marks) == len(cfg.units) + 1
    for i in marks:
        assert lines[i + 1] in ("!   Pump:ConstantSpeed,", "!   Pump:VariableSpeed,")
        j = i + 1
        while ";" not in lines[j].split("!-")[0]:
            assert lines[j].startswith("!")
            j += 1
        assert lines[j].startswith("!")
    k = next(i for i, l in enumerate(lines) if l.strip().startswith(SH + ",") and l.rstrip().endswith("!- Name"))
    assert lines[k - 1] == "  Pump:VariableSpeed," and lines[k - 2] == "" and lines[k - 3].startswith("!     Intermittent;")
    blocks = comment_blocks(shared.pre)
    assert [b[0] for b in blocks] == ["Pump:ConstantSpeed"] * len(cfg.units) + ["Pump:VariableSpeed"]
    for u, b in zip(cfg.units, blocks):
        ch = d2.get("Chiller:Electric:EIR", u.name)
        assert b[1:4] == [f"冰機建置系統 {u.name} 一次冰水泵", d2.get_field(ch, "Chilled Water Inlet Node Name"),
                          f"{u.name} 一次冰水泵出口節點"]
        assert abs(float(b[6]) - pump_power_w(u.user.chw_m3s, u.chp_head_m, cfg.pump_eff)) < 0.1
        assert b[7:] == ["0.9", "0", "Intermittent"] and len(b) == 10
    sb = blocks[-1]
    assert sb[1:4] == ["Circ Pump", d2.get_field(d2.all("PlantLoop")[0], "Demand Side Inlet Node Name"),
                       "冰機建置系統 二次冰水泵出口節點"]
    assert sb[9:13] == ["0", "0", "0", "1"] and sb[-1] == "Intermittent" and len(sb) == 15
    assert abs(float(sb[13]) - 0.3 * cfg.total_chw_m3s()) < 1e-5
    for u in cfg.units:
        ch = d2.get("Chiller:Electric:EIR", u.name)
        assert d2.get_field(ch, "Chiller Flow Mode") == "ConstantFlow"
    # 共用泵 EMS：放在 IDF 最後面，標題註解 + 每台冰機、盤管、共用泵的感測、揚程致動、一個程式
    ems_types = ["EnergyManagementSystem:Sensor", "EnergyManagementSystem:Actuator",
                 "EnergyManagementSystem:ProgramCallingManager", "EnergyManagementSystem:Program"]
    tail_types = [o.type for o in d2.objects[-(len(cfg.units) + 5):]]
    assert tail_types == ["EnergyManagementSystem:Sensor"] * (len(cfg.units) + 2) + ems_types[1:]
    first_ems = d2.objects[-(len(cfg.units) + 5)]
    assert "! ===================== 冰機建置系統：共用泵 EMS（還原原系統一次泵＋二次泵的耗電與熱） =====================" in first_ems.pre
    assert f"總效率 = {round(cfg.total_chw_m3s(), 6):g} × 327542 / " in first_ems.pre and "= 0.78\n" in first_ems.pre
    sens = {o.fields[0]: o.fields[1:] for o in d2.all("EnergyManagementSystem:Sensor")}
    for u in cfg.units:
        n = u.name.replace("-", "_").replace(" ", "_")
        assert sens[f"{n}_ChwFlow"] == [u.name, "Chiller Evaporator Mass Flow Rate"]
    assert sens["Coil_ChwFlow"][1] == "System Node Mass Flow Rate"
    assert sens["CommonPump_Flow"] == [SH, "Pump Mass Flow Rate"]
    act = d2.all("EnergyManagementSystem:Actuator")
    assert len(act) == 1 and act[0].fields == ["CommonPump_DP", SH, "Pump", "Pump Pressure Rise"]
    mgr = d2.all("EnergyManagementSystem:ProgramCallingManager")
    assert len(mgr) == 1 and mgr[0].fields == ["CommonPump Heat Manager", "BeginTimestepBeforePredictor", "CommonPump_Heat"]
    prog = d2.get("EnergyManagementSystem:Program", "CommonPump_Heat")
    lines = [l.strip() for l in prog.fields[1:]]
    assert all(len(l) <= 100 for l in prog.fields)
    for u in cfg.units:
        assert f"SET P1 = P1 + {pump_power_w(u.user.chw_m3s, u.chp_head_m, cfg.pump_eff):.1f}".rstrip("0").rstrip(".") in lines
    exp_sec = round(pump_power_w(cfg.total_chw_m3s(), 33.4, cfg.pump_eff), 1)
    assert f"SET P2 = {exp_sec:g} * PLR * PLR * PLR" in lines
    assert f"SET Q2 = @Max Q2 {round(0.3 * cfg.total_chw_m3s(), 6):g}" in lines
    assert f"SET PLR = Q2 / {round(cfg.total_chw_m3s(), 6):g}" in lines
    assert lines[-1] == "SET CommonPump_DP = DP" and "SET DP = (P1 + P2) * 0.78 / Q" in lines
    assert not d2.all("EnergyManagementSystem:MeteredOutputVariable", "EnergyManagementSystem:OutputVariable",
                      "EnergyManagementSystem:GlobalVariable")
    assert "CIB_" not in text
    cp = d2.get("Pump:VariableSpeed", "Cond Circ Pump")
    expect_w = sum(pump_power_w(u.user.cw_m3s, u.cwp_head_m, cfg.pump_eff) for u in cfg.units)
    assert abs(as_float(d2.get_field(cp, "Design Power Consumption")) - expect_w) < 1
    # 重新上傳：還原後再做一次，結果一樣
    d3 = IDFDocument(text, IDD_)
    undo_primary_secondary(d3)
    assert d3.get("Pump:VariableSpeed", "Circ Pump") is not None                      # 改回原本的名稱
    assert not [o for o in d3.all("Pump:VariableSpeed") if "共用" in o.name]
    assert not d3.all("EnergyManagementSystem:Program")
    d4 = IDFDocument(text, IDD_)
    cfg.chiller_object = cfg.units[0].name
    cfg.pumps = default_pumps(cfg, d4, analyze(d4, cfg.chiller_object))
    assert cfg.pumps[0].object_name == "Circ Pump"
    build_idf(d4, cfg, EXAMPLES)
    assert d4.render() == text                                                      # 註解也不會疊加
    # 單台泵浦：名稱不含「水力計算用」、沒有【原泵浦配置】、不用 EMS
    d5 = IDFDocument(text, IDD_)
    cfg.pump_system = "single"
    cfg.pumps = default_pumps(cfg, d5, analyze(d5, cfg.chiller_object))
    build_idf(d5, cfg, EXAMPLES)
    t5 = d5.render()
    assert "水力計算用" not in t5 and "原泵浦配置" not in t5 and "EnergyManagementSystem" not in t5
    assert d5.get("Pump:VariableSpeed", "Circ Pump") is not None
    cfg.pump_system = "primary_secondary"
    # 檢查：揚程 0 → fail；共用泵、兩個公式都有 → pass
    from core.checks import check_primary_secondary, check_pumps_and_building
    chk = check_pumps_and_building(cfg, d2, analyze(d2, cfg.units[0].name))
    for item in ("水路：冰水迴路入口一台共用變頻泵", "共用泵 EMS：耗電與熱照原本的系統算"):
        assert any(c.item == item and c.level == "pass" for c in chk), item
    cfg.units[0].chp_head_m = 0
    assert any(c.level == "fail" and "一次冰水泵揚程" in c.item for c in check_primary_secondary(cfg))


def test_cw_op_range_auto():
    """冷卻水進水操作範圍 = 冷卻水出水溫度下限 ～ 最高濕球 + 接近溫度；沒有氣象檔用設計濕球。"""
    cfg, _ = _two_chillers()
    assert cfg.sync_cw_op_range(None) == (21.0, 32.0)                  # 設計濕球 29 + 3
    assert all((u.user.op_tcond_min, u.user.op_tcond_max) == (21.0, 32.0) for u in cfg.units)
    assert cfg.sync_cw_op_range(16.0) == (21.0, 21.0)                  # 很冷的地方：被下限擋住
    cfg.towers.cw_min, cfg.towers.cw_approach = 20.0, 4.0
    assert cfg.sync_cw_op_range(28.2) == (20.0, 32.2)


def test_supply_air_singlezone_replaced():
    """送風出口用 SetpointManager:SingleZone:Reheat 的空調箱：換成固定溫度，檢查提醒原本跟著區域負載變；取消時不動。"""
    from core.schedules import apply_supply_air, supply_air_managers
    from core.checks import check_supply_air
    doc = IDFDocument.load(BUILDING, IDD_)
    old = [o for o, al in supply_air_managers(doc)][0]
    target = old.fields[-1]
    i = doc.objects.index(old)
    doc.remove(old)
    from core.idf import IDFObject
    doc.objects.insert(i, IDFObject(type="SetpointManager:SingleZone:Reheat",
                                    fields=["SZ SAT", "Temperature", "10", "50", "West Zone", "Zone 1 Node", "Zone 1 Inlet Node", target]))
    assert [o.type for o, _ in supply_air_managers(doc)] == ["SetpointManager:SingleZone:Reheat"]
    cfg, _ = _two_chillers()
    log = apply_supply_air(doc, 13.5)
    assert log and [o.type for o, _ in supply_air_managers(doc)] == ["SetpointManager:Scheduled"]
    lv = {c.item: c.level for c in check_supply_air(cfg, doc)}
    assert lv["原本送風溫度跟著區域負載變"] == "warn"
    cfg.schedules.apply_sat = False
    assert check_supply_air(cfg, doc)[0].detail.startswith("沿用")
    # 送風溫度跟冰水溫度差太少 → 提醒
    cfg.schedules.apply_sat, cfg.schedules.supply_air_c = True, 12.0
    cfg.schedules.chw_setpoint["夏"] = 10.0
    assert {c.item: c.level for c in check_schedules(cfg)}["送風溫度比冰水出水溫度高 5°C 以上"] == "warn"



def test_secondary_ems_many_coils():
    """盤管很多時，盤管流量加總分好幾行，每行都不超過 100 字元；感測名稱 Coil1_ChwFlow…"""
    import core.plant_edit as pe
    cfg, _ = _two_chillers()
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    orig = pe.demand_coil_inlets
    pe.demand_coil_inlets = lambda d, f: [(f"Coil {k}", f"Coil {k} Water Inlet Node") for k in range(23)]
    try:
        build_idf(doc, cfg, EXAMPLES)
    finally:
        pe.demand_coil_inlets = orig
    prog = doc.get("EnergyManagementSystem:Program", "CommonPump_Heat")
    sens = [o for o in doc.all("EnergyManagementSystem:Sensor") if o.fields[0].startswith("Coil")]
    assert [o.fields[0] for o in sens] == [f"Coil{k}_ChwFlow" for k in range(1, 24)]
    assert all(len(l) <= 100 for l in prog.fields)
    adds = [l.strip() for l in prog.fields if l.strip().startswith("SET CoilFlow = CoilFlow + ")]
    assert len(adds) == 6 and sum(l.count("_ChwFlow") for l in adds) == 23
    assert any(l.strip() == "IF CoilFlow > 0.000001" for l in prog.fields)

def test_tower_free_convection_ua(tmp_path):
    """自然對流 UA：跑一次短模擬讀滿速 UA，× 0.1 填進去（其他欄位不動）；設定沒變用存下來的值；檢查會提醒 autocalculate。"""
    import core.sim_runner as sr
    from core.sim_runner import SimResult
    from core.tower_ua import FREE_UA, TOWER_TYPE, fix_free_convection_ua, read_full_ua, towers_to_fix
    from core.checks import check_towers
    cfg, ex = _two_chillers()
    doc = IDFDocument.load(BUILDING, IDD_)
    cfg.pumps = default_pumps(cfg, doc, analyze(doc, "Big Chiller"))
    build_idf(doc, cfg, EXAMPLES)
    tw = doc.all(TOWER_TYPE)[0]
    assert towers_to_fix(doc) == [tw]
    lv = {c.item: c.level for c in check_towers(cfg, doc, analyze(doc, cfg.units[0].name))}
    assert lv[f"{tw.name} 自然對流 UA"] == "warn"
    eio = (" Component Sizing Information, CoolingTower:VariableSpeed:Merkel, BIG TOWER, "
           "U-Factor Times Area Value at Full Speed Air Flow Rate [W/C], 476529.52920\n"
           " Component Sizing Information, CoolingTower:VariableSpeed:Merkel, BIG TOWER, "
           "U-Factor Times Area Value at Free Convection Air Flow Rate [W/C], -99999.00000\n")
    assert read_full_ua(eio) == {"BIG TOWER": 476529.5292}
    calls = []

    def fake_run(eplus_dir, text, epw, variables, work_dir, kinds, tag, cb, timeout):
        calls.append(text)
        out = tmp_path / f"run{len(calls)}" / "eplus"
        out.mkdir(parents=True)
        (out / "eplusout.eio").write_text(eio)
        return SimResult(ok=True, message="ok", out_dir=out.parent, csv_path=out / "x.csv", err_path=out / "eplusout.err",
                         meta={}, stdout="")
    orig = sr.run_job
    sr.run_job = fake_run
    epw = tmp_path / "w.epw"
    epw.write_text("x")
    try:
        before = [list(o.fields) for o in doc.all(TOWER_TYPE)]
        r = fix_free_convection_ua(doc, IDD_, "/fake/EnergyPlus-24.1", str(epw), tmp_path, tmp_path / "ua.json")
        assert r["error"] == "" and r["towers"][tw.name]["free_ua"] == round(476529.5292 * 0.1, 2)
        after = doc.all(TOWER_TYPE)[0].fields
        k = IDD_.obj(TOWER_TYPE).index(FREE_UA)
        assert [i for i, (a, b) in enumerate(zip(before[0], after)) if a != b] == [k]          # 只改自然對流 UA
        lv = {c.item: c.level for c in check_towers(cfg, doc, analyze(doc, cfg.units[0].name))}
        assert lv[f"{tw.name} 自然對流 UA"] == "pass"
        # 同樣的冷卻水塔設定：用存下來的值，不再跑模擬
        doc2 = IDFDocument.load(BUILDING, IDD_)
        build_idf(doc2, cfg, EXAMPLES)
        r2 = fix_free_convection_ua(doc2, IDD_, "/fake/EnergyPlus-24.1", str(epw), tmp_path, tmp_path / "ua.json")
        assert len(calls) == 1 and r2["towers"][tw.name]["cached"]
        # 冷卻水塔設定改了：重跑
        cfg.towers.wetbulb = 28.0
        doc3 = IDFDocument.load(BUILDING, IDD_)
        build_idf(doc3, cfg, EXAMPLES)
        fix_free_convection_ua(doc3, IDD_, "/fake/EnergyPlus-24.1", str(epw), tmp_path, tmp_path / "ua.json")
        assert len(calls) == 2
        # 沒有氣象檔：不改，回報原因
        doc4 = IDFDocument.load(BUILDING, IDD_)
        cfg.towers.wetbulb = 27.0
        build_idf(doc4, cfg, EXAMPLES)
        r4 = fix_free_convection_ua(doc4, IDD_, "/fake/EnergyPlus-24.1", "", tmp_path, tmp_path / "ua.json")
        assert "氣象檔" in r4["error"] and towers_to_fix(doc4)
    finally:
        sr.run_job = orig
