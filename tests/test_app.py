import copy
"""
介面冒煙測試：用 Streamlit 的 AppTest 把每一頁跑一遍，確認沒有程式錯誤。
模擬檢查用 tests/mock_eplus（假的 pyenergyplus）代替真的 EnergyPlus。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from core.dataset import load_dataset  # noqa: E402
from core.idd import IDD, OBJECTS_USED  # noqa: E402
from core.idf import IDFDocument  # noqa: E402
from core.pipeline import build_idf, default_fields, default_ranges  # noqa: E402
from core.spec import ChillerUnit, preset_lmw200afv  # noqa: E402

PAGES = ["0 專案設定", "1 冰機資料", "2 挑選範例冰機", "3 修正曲線", "4 運轉策略", "5 排程與溫度", "6 泵浦與冷卻水塔", "7 檢查",
         "8 輸出 IDF"]
CARRIER = "ElectricEIRChiller Carrier 19XR 1407kW/6.04COP/VSD"


def _ok(at, where):
    assert not at.exception, f"{where}: {[e.value for e in at.exception]}"
    errs = [e.value for e in at.error]
    return errs


def test_walkthrough():
    (ROOT / ".cache" / "building_loads.json").unlink(missing_ok=True)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    _ok(at, "start")
    # 0 專案設定：用假的 EnergyPlus
    at.text_input[0].set_value(str(ROOT / "tests" / "mock_eplus")).run()
    _ok(at, "page0")
    assert not [r for r in at.radio if r.label == "使用哪一份"]           # 資料集不用選
    assert not [r for r in at.radio if r.label == "氣象檔來源"]          # 只能上傳
    assert not [s for s in at.selectbox if s.label == "選擇氣象檔"]
    assert not [c for c in at.checkbox if "設計日" in c.label]           # 設計日不讓使用者勾
    assert at.session_state["settings"]["epw"] == ""
    # AppTest 沒辦法操作上傳元件，直接放進 session state（等同上傳完成）
    s = copy.deepcopy(at.session_state["settings"])
    s["epw_upload"] = str(ROOT / "tests" / "mock_eplus" / "WeatherData" / "FAKE_Keelung_TMYx.epw")
    at.session_state["settings"] = s
    at.run()
    assert at.session_state["settings"]["epw"].endswith("FAKE_Keelung_TMYx.epw")
    assert any(c.value.startswith("使用：FAKE_Keelung") for c in at.caption)
    # 測試用的假 EPW 只有 7 月一週的資料、沒有檔頭，所以會顯示「沒辦法產生設計日」
    assert (any("設計日來源" in c.value for c in at.caption)
            or any("沒辦法產生設計日" in w.value for w in at.warning))
    assert not [t for t in at.text_input if "氣象檔路徑" in t.label]
    at.text_input[1].set_value(str(ROOT / "runs" / "apptest")).run()
    _ok(at, "page0-epw")
    assert not [r for r in at.radio if r.label == "建築檔來源"]          # 只能上傳
    assert not [x for x in at.selectbox if x.label.startswith("選擇範例建築")]
    assert not [b for b in at.button if b.label.startswith("▶ 計算熱負載")]
    # AppTest 沒辦法操作上傳元件：直接放進 session state，等同上傳 ElectricEIRChiller.idf 後只留 Big Chiller 一台
    at.session_state["building_text"] = (ROOT / "tests" / "mock_eplus" / "ExampleFiles" / "ElectricEIRChiller.idf").read_text(
        encoding="utf-8", errors="ignore")
    at.session_state["building_label"] = "ElectricEIRChiller.idf"
    cfg = at.session_state["cfg"]
    cfg.chiller_object = "Big Chiller"
    cfg.units = [ChillerUnit(name="Big Chiller")]
    at.session_state["ver"] += 1
    at.run()
    _ok(at, "page0-eir")
    cfg = at.session_state["cfg"]
    assert cfg.chiller_object == "Big Chiller", cfg.chiller_object
    assert cfg.names() == ["Big Chiller"]
    cap = [c.value for c in at.caption if c.value.startswith("先把案場有幾台冰機")]
    assert cap and "RL 程式" not in cap[0], cap
    # 新增第二台冰機、兩台都改名
    [b for b in at.button if b.label == "＋ 新增冰機"][0].click().run()
    _ok(at, "page0-add")
    assert len(at.session_state["cfg"].units) == 2
    [t for t in at.text_input if t.label == "冰機 1 名稱"][0].set_value("LMW-200AFV").run()
    [t for t in at.text_input if t.label == "冰機 2 名稱"][0].set_value("LMW-200AFV-2").run()
    _ok(at, "page0-names")
    assert at.session_state["cfg"].names() == ["LMW-200AFV", "LMW-200AFV-2"]
    # 1 冰機資料：第 1 台載入 LMW-200AFV
    at.sidebar.radio[0].set_value(PAGES[1]).run()
    _ok(at, "page1")
    # 模擬使用者填完送審資料（ver 加一，輸入框才會重新帶入）
    at.session_state["cfg"].units[0].user = preset_lmw200afv()
    at.session_state["ver"] += 1
    at.run()
    _ok(at, "page1-filled")
    assert at.session_state["cfg"].units[0].user.cap_kw == 703.2
    # 操作範圍：冰水自己填；冷卻水自動 = 下限 21 ～ 氣象檔最高濕球 27.9 + 3
    labels = [n.label for n in at.number_input]
    assert "冰水設定 最低 °C" in labels and "冰水設定 最高 °C" in labels
    assert not [l for l in labels if l.startswith("冷卻水進水 最")]
    u0 = at.session_state["cfg"].units[0].user
    assert (u0.op_tcond_min, u0.op_tcond_max) == (21.0, 30.9)
    assert any(m.label == "冷卻水進水 最高 °C（自動）" and m.value == "30.9" for m in at.metric)
    # 馬達選開放式才出現排熱比例（0～1）
    assert not [n for n in at.number_input if n.label.startswith("壓縮機耗電排進冷卻水的比例")]
    [x for x in at.selectbox if x.label == "馬達型式"][0].set_value("開放式").run()
    h2c = [n for n in at.number_input if n.label.startswith("壓縮機耗電排進冷卻水的比例")]
    assert h2c and h2c[0].min == 0.0 and h2c[0].max == 1.0
    [x for x in at.selectbox if x.label == "馬達型式"][0].set_value("半密閉").run()
    # IPLV 編輯器的來源表格在重畫之間不能被換掉（換掉的話，使用者剛打的數字會被清掉）
    src = f"tbl_iplv_src__{at.session_state['ver']}__0__{at.session_state['_visit']}"
    first = at.session_state[src]
    at.run()
    assert at.session_state[src] is first
    assert len(at.session_state["cfg"].units[0].user.iplv_points()) == 4
    # 去別的步驟再回來：表格要照目前的設定重建，不能顯示（並寫回）第一次進來時的舊值
    page1 = at.sidebar.radio[0].value
    at.sidebar.radio[0].set_value(PAGES[3]).run()
    at.session_state["cfg"].units[0].user.iplv[1]["power_kw"] = 60.0      # 等同之前在步驟 1 改過
    at.sidebar.radio[0].set_value(page1).run()
    assert at.session_state["cfg"].units[0].user.iplv[1]["power_kw"] == 60.0
    at.session_state["cfg"].units[0].user.iplv[1]["power_kw"] = 62.53
    # 切換到另一台冰機再切回來：一樣要照目前的設定重建
    sel = lambda: [x for x in at.sidebar.selectbox if x.label == "步驟 1～3 目前編輯的冰機"][0]
    sel().set_value(1).run()
    at.session_state["cfg"].units[1].user.iplv[2]["power_kw"] = 31.0
    sel().set_value(0).run()
    sel().set_value(1).run()
    assert at.session_state["cfg"].units[1].user.iplv[2]["power_kw"] == 31.0
    at.session_state["cfg"].units[1].user.iplv[2]["power_kw"] = 30.24
    sel().set_value(0).run()
    at.session_state["ver"] += 1
    at.run()
    # 2 挑選（直接寫入選擇，模擬使用者勾選）
    at.sidebar.radio[0].set_value(PAGES[2]).run()
    _ok(at, "page2")
    assert not [c for c in at.checkbox if "要一樣" in c.label]           # 壓縮機、容量調節固定要一樣
    assert any("w1 × A" in m.value for m in at.markdown)
    cfg = at.session_state["cfg"]
    idd = IDD.load(ROOT / "data" / "Energy+.idd", OBJECTS_USED)
    ex = next(e for e in load_dataset(ROOT / "data" / "Chillers.idf", idd) if e.name == CARRIER)
    cfg.example_name = CARRIER
    default_fields(cfg, ex)
    default_ranges(cfg, ex)
    at.run()
    _ok(at, "page2-selected")
    # 第 2 台還沒選範例冰機 → 步驟 4 先不能設定
    at.sidebar.radio[0].set_value(PAGES[4]).run()
    _ok(at, "page4-blocked")
    assert any("還沒完成" in w.value and "LMW-200AFV-2" in w.value for w in at.warning), [w.value for w in at.warning]
    # 3 修正曲線
    at.sidebar.radio[0].set_value(PAGES[3]).run()
    _ok(at, "page3")
    md = " ".join(m.value for m in at.markdown)
    assert "Reference Capacity" not in md and "Chiller Flow Mode" not in md   # 額定欄位不在步驟 3 顯示
    labels = [n.label for n in at.number_input]
    assert "最低卸載比例（Minimum Unloading Ratio）" in labels and "最低運轉比例（Minimum Part Load Ratio）" in labels
    assert [n.value for n in at.number_input if n.label.startswith("最低卸載比例（Minimum")][0] == 0.15
    assert not [x for x in labels if "Maximum Part Load" in x or "Optimum Part Load" in x]
    assert not [b for b in at.button if b.label == "重新從步驟 1 帶入"]
    assert not [r for r in at.radio if r.label == "EIRFPLR 形式"] and not [c for c in at.checkbox if "EIRFPLR" in c.label]
    assert [h.value for h in at.subheader if h.value.startswith("3-")] == [
        "3-1　曲線有效範圍", "3-2　系統計算：溫度曲線歸一與 EIRFPLR 重擬", "3-3　部分負載相關欄位（PLR）"]
    # 切到第 2 台，填同樣的資料
    at.sidebar.selectbox[0].set_value(1).run()
    _ok(at, "switch")
    assert at.session_state["cfg"].active == 1
    c_ = at.session_state["cfg"]
    c_.units[1].user = copy.deepcopy(c_.units[0].user)
    c_.units[1].example_name = c_.units[0].example_name
    c_.units[1].ranges = copy.deepcopy(c_.units[0].ranges)
    c_.units[1].fields = copy.deepcopy(c_.units[0].fields)
    at.session_state["ver"] += 1
    at.sidebar.radio[0].set_value(PAGES[1]).run()
    _ok(at, "page1-unit2")
    u2 = at.session_state["cfg"].units[1]
    assert u2.user.cap_kw == 703.2 and u2.example_name == CARRIER and u2.name == "LMW-200AFV-2"
    at.sidebar.radio[0].set_value(PAGES[3]).run()
    _ok(at, "page3-unit2")
    # 回到步驟 0：沒有範例建築的選單；上傳的建築檔也能算冰水迴路尖峰，跟冰機總能力比
    at.sidebar.radio[0].set_value(PAGES[0]).run()
    _ok(at, "page0-again")
    assert any("冰機總能力 1,406 kW" in c.value for c in at.caption)
    assert not [b for b in at.button if b.label == "▶ 計算建築的冰水迴路尖峰負載"]   # 移到步驟 7
    # 4 運轉策略：預設 SequentialUniformPLR，說明表格要列出五種方式
    at.sidebar.radio[0].set_value(PAGES[4]).run()
    _ok(at, "page4")
    assert at.session_state["cfg"].operation.distribution == "SequentialUniformPLR"
    lock = [n for n in at.number_input if n.label == "外氣溫度低於幾 °C 時冰水系統停機"]
    assert lock and lock[0].value == 12.7
    tables = [d.value for d in at.dataframe]
    assert any(len(t) == 5 and "方式" in t.columns for t in tables), [t.columns.tolist() for t in tables]
    at.toggle[0].set_value(True).run()                                  # 第一層：依負載區間
    _ok(at, "page4-stages")
    plan = at.session_state["cfg"].stage_plan()
    assert len(plan) == 2 and plan[0].chillers == ["LMW-200AFV"] and plan[-1].upper_kw is None
    # 5 排程與溫度：冰水出水溫度的輸入框限制在曲線有效範圍內
    at.sidebar.radio[0].set_value(PAGES[5]).run()
    _ok(at, "page5-sched")
    assert any(h.value == "空調箱送風溫度" for h in at.subheader)
    sat_in = [n for n in at.number_input if n.label == "送風溫度 °C（全年固定）"]
    assert sat_in and sat_in[0].value == 12.8
    sat_in[0].set_value(13.0).run()
    assert at.session_state["cfg"].schedules.supply_air_c == 13.0
    assert any("盤管（空調箱、風機盤管、送風機、末端風箱）" in str(df) for df in [at.session_state[k] for k in at.session_state
                                                                if isinstance(k, str) and k.startswith("tbl_sched_src")])
    lo_ = max(u.ranges.tchw_min for u in at.session_state["cfg"].units)
    hi_ = min(u.ranges.tchw_max for u in at.session_state["cfg"].units)
    assert not [c for c in at.checkbox if "由系統設定冰水出水溫度" in c.label]     # 一律由系統設定
    assert not [x for x in at.selectbox if x.label == "控制方式"]
    chw_inputs = [n for n in at.number_input if n.label.endswith("季 °C")]
    assert len(chw_inputs) == 4 and all(n.min == lo_ and n.max == hi_ for n in chw_inputs), [(n.min, n.max) for n in chw_inputs]
    assert any(h.value == "室內舒適溫度" for h in at.subheader)
    assert len([n for n in at.number_input if "冷氣 °C" in n.label]) == 4
    assert not [c for c in at.checkbox if c.label in ("建築有暖氣",) or "由系統設定室內溫度" in c.label]
    assert [n for n in at.number_input if n.label == "暖氣開啟溫度 °C"][0].min == 0.0
    assert not [b for b in at.button if b.label in ("← 上一步", "下一步 →")]      # 上一步／下一步按鈕已拿掉
    # 6 泵浦與冷卻水塔
    at.sidebar.radio[0].set_value(PAGES[6]).run()
    _ok(at, "page6-pumps")
    pumps = at.session_state["cfg"].pumps
    assert pumps and round(pumps[0].max_flow_m3s * 60000) == 4120      # 兩台 2060 LPM（現場泵浦水量）加總
    cfg_ = at.session_state["cfg"]
    assert cfg_.pump_system == "primary_secondary" and pumps[0].head_m == 33.4          # 預設一次／二次泵、二次泵揚程 = 海科館 SCP
    assert [r for r in at.radio if r.label == "泵浦系統"]
    assert any(h.value == "每台冰機的一次冰水泵、冷卻水泵" for h in at.subheader)
    assert any(h.value == "二次冰水泵" for h in at.subheader)
    assert all(u.chp_head_m == 10.0 and u.cwp_head_m == 17.2 for u in cfg_.units)
    assert not [b for b in at.button if "帶入泵浦預設值" in b.label]                      # 水量直接用步驟 1，不用按鈕
    assert not [n for n in at.number_input if n.label in ("最大流量 LPM", "設計耗電 kW")]   # 水量、耗電都自動
    assert any(m.label == "最大流量 LPM（步驟 1 各台加總）" and m.value == "4,120" for m in at.metric)
    assert not [x for x in at.selectbox if x.label == "建築檔裡的泵浦"]                    # 泵浦依管路自動找，不用選
    assert any("**建築檔裡的泵浦**：Circ Pump" in m.value for m in at.markdown)
    assert any("**建築檔裡的泵浦**：Cond Circ Pump" in m.value for m in at.markdown)
    assert any("這裡沒有要填的" in c.value for c in at.caption)
    assert [p.object_name for p in cfg_.pumps] == ["Circ Pump", "Cond Circ Pump"]
    tw_ = at.session_state["cfg"].towers                                # 冷卻水塔設備表預設 = 海科館
    assert tw_.total_flow_lpm() == 14308 and tw_.total_fan_kw() == 37.5 and tw_.wetbulb == 29
    assert [r.name for r in tw_.rows] == ["CT-D1", "CT-D2", "CT-D3"] and all(r.count == 1 for r in tw_.rows)   # 一座一列
    assert any(h.value == "冷卻水出水溫度控制" for h in at.subheader)
    [n for n in at.number_input if n.label == "設計外氣濕球溫度 °C"][0].set_value(28.0).run()
    [n for n in at.number_input if n.label == "下限 °C"][0].set_value(22.0).run()
    _ok(at, "page6-tower")
    assert at.session_state["cfg"].towers.wetbulb == 28.0 and at.session_state["cfg"].towers.cw_min == 22.0
    # 7 檢查（含假模擬）
    at.sidebar.radio[0].set_value(PAGES[7]).run()
    _ok(at, "page6")
    md = " ".join(m.value for m in at.markdown)
    assert "還沒算建築的冰水迴路尖峰負載" in md
    [b for b in at.button if b.label == "▶ 計算建築的冰水迴路尖峰負載"][0].click().run()   # 用系統產生的 IDF 算
    _ok(at, "page7-load")
    md = " ".join(m.value for m in at.markdown)
    assert "÷ 冰機總能力 1,406 kW" in md, md[:3000]
    near = [x.value for x in list(at.error) + list(at.warning) + list(at.success) if "冰水迴路尖峰" in x.value]
    assert near and "÷ 冰機總能力 1,406 kW" in near[0]                       # 結果直接顯示在按鈕下面
    # 步驟 5 改了（室內溫度）→ 要重算；步驟 6 改了 → 不用重算
    cfg_ = at.session_state["cfg"]
    cfg_.towers.cw_approach = 4.0
    at.run()
    assert "÷ 冰機總能力 1,406 kW" in " ".join(m.value for m in at.markdown)
    old_t = dict(cfg_.schedules.zone_cooling)
    cfg_.schedules.zone_cooling["夏"] = 25.0
    at.run()
    assert "還沒算建築的冰水迴路尖峰負載" in " ".join(m.value for m in at.markdown)
    cfg_.schedules.zone_cooling.update(old_t)
    cfg_.towers.cw_approach = 3.0
    at.run()
    run_btn = [b for b in at.button if "執行模擬檢查" in b.label][0]
    run_btn.click().run()
    errs = _ok(at, "page6-sim")
    sim = at.session_state["sim"]
    assert sim and sim["result"].ok, (errs, sim["result"].stdout if sim else None)
    assert sim["chillers"] == ["LMW-200AFV", "LMW-200AFV-2"]
    md = " ".join(m.value for m in at.markdown)
    assert "建築負載跟冰機總能力" in md and "÷ 冰機總能力 1,406 kW" in md     # 步驟 7 的數值檢查有這一項
    # 8 輸出
    at.sidebar.radio[0].set_value(PAGES[8]).run()
    _ok(at, "page7")
    print("page7 errors:", [e.value for e in at.error])
    cfg = at.session_state["cfg"]
    d = IDFDocument(at.session_state["building_text"], idd)
    build_idf(d, cfg, {CARRIER: ex})
    chillers = sorted(o.name for o in d.all("Chiller:Electric:EIR", "Chiller:ConstantCOP"))
    assert chillers == ["LMW-200AFV", "LMW-200AFV-2"], chillers
    (ROOT / ".cache" / "building_loads.json").unlink(missing_ok=True)
    tw = d.all("CoolingTower:VariableSpeed:Merkel")[0]                  # 冷卻水塔照設備表（步驟 6 改成濕球 28°C）
    assert d.get_field(tw, "Design Inlet Air Wet-Bulb Temperature") == "28"
    assert d.get_field(tw, "Design Approach Temperature") == "4"
    fw = [o for o in d.all("SetpointManager:FollowOutdoorAirTemperature") if "冷卻水" in o.name][0]
    assert d.get_field(fw, "Minimum Setpoint Temperature") == "22"


if __name__ == "__main__":
    test_walkthrough()
    print("ok")
