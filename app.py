"""
冰機 IDF 建置系統（Streamlit 圖形介面）

執行方式：
    streamlit run app.py

流程（左側選單）：
  0 專案設定：EnergyPlus 路徑、建築檔、氣象檔、要替換哪台冰機
  1 冰機資料：輸入冰機規格（步驟一）
  2 挑選範例冰機：系統排序，使用者勾選
  3 修正曲線：有效範圍 → 冰機欄位（A）→ 系統計算溫度曲線與 EIRFPLR（含圖）→ PLR 欄位（D）
  4 運轉策略：多台冰機的加卸載（負載區間）與負載分配方式
  5 排程與溫度：四季冰水出水溫度、室內溫度、暖氣、設備運轉時間
  6 泵浦與冷卻水塔
  7 檢查：數值檢查 + EnergyPlus 模擬檢查
  8 輸出 IDF
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from core import notes as N
from core import plots
from core.checks import (Check, check_curves, check_inputs, check_operation, check_pumps_and_building, check_schedules,
                         summarize)
from core.curves import reproduce_iplv, table_object_names
from core.dataset import COMPRESSOR_ZH, UNLOADING_ZH, load_dataset
from core.idd import IDD, OBJECTS_USED, find_idd
from core.idf import IDFDocument
from core.operation import SCHEMES, Machine, dispatch
from core.plant_edit import building_problem, merge_towers, other_chillers, remove_other_chillers, undo_primary_secondary
from core.buildings import LoadCache, compute_load, inspect_building
from core.weather import design_wetbulb
from core.designday import weather_design_days
from core.schedules import chw_valid_range, describe_plan, season_of_month
from core.pipeline import (build_idf, compute_curves, curve_names, default_fields, default_pumps, sync_fields,
                           default_ranges, validate_units, effective_pumps)
from core.selection import Weights, rank_examples
from core.sim_analysis import analyze as analyze_sim
from core.sim_analysis import load_timeseries, parse_err
from core.sim_runner import candidate_eplus_dirs, check_inputs_for_topology, eplus_ok, run_check
from core.spec import (preset_lmw200afv, DAYS, GROUPS, DayPlan, DISTRIBUTIONS, LPM_TO_M3S, ChillerUnit, Operation, ProjectConfig, Stage, TowerRow,
                       UserChiller, PUMP_SYSTEMS, pump_power_w)
from core.topology import CHILLER_TYPES, PUMP_TYPES, analyze

APP_DIR = Path(__file__).parent
DATA = APP_DIR / "data"
BUNDLED_IDD = DATA / "Energy+.idd"
BUNDLED_DATASET = DATA / "Chillers.idf"
BUNDLED_BUILDING = DATA / "ElectricEIRChiller_example.idf"

st.set_page_config(page_title="冰機 IDF 建置系統", page_icon="❄️", layout="wide")

PAGES = ["0 專案設定", "1 冰機資料", "2 挑選範例冰機", "3 修正曲線", "4 運轉策略", "5 排程與溫度", "6 泵浦與冷卻水塔", "7 檢查",
         "8 輸出 IDF"]
ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️"}

# ====================================================================== 狀態
ss = st.session_state
if "cfg" not in ss:
    ss.cfg = ProjectConfig()
    ss.ver = 0                       # 載入預設值 / 設定檔時 +1，讓輸入框重新帶入預設值
    ss.settings = {}
    ss.building_text = None
    ss.building_label = ""
    ss.sim = None
cfg: ProjectConfig = ss.cfg


def bump():
    ss.ver += 1


def K(name: str) -> str:
    """輸入框的 key：載入設定或切換冰機時換一個，輸入框才會重新帶入這台冰機的值。"""
    return f"{name}__{ss.ver}__{cfg.active}"


def TK(name: str) -> str:
    """表格編輯器（st.data_editor）的 key：另外每次換頁也換一個，回到這頁時才會用目前的設定重建表格。"""
    return f"tbl_{name}__{ss.ver}__{cfg.active}__{ss.get('_visit', 0)}"


@st.cache_resource(show_spinner=False)
def load_idd_cached(path: str) -> IDD:
    return IDD.load(path, OBJECTS_USED)


@st.cache_resource(show_spinner="讀取範例冰機資料集…")
def load_dataset_cached(path: str, idd_path: str):
    return load_dataset(path, load_idd_cached(idd_path))


def get_idd():
    p = find_idd(ss.settings.get("eplus_dir"), BUNDLED_IDD)
    return load_idd_cached(str(p)) if p else None


def get_examples():
    idd = get_idd()
    path = ss.settings.get("dataset_path") or str(BUNDLED_DATASET)
    return load_dataset_cached(path, idd.source) if idd else []


def get_example(name: str):
    for e in get_examples():
        if e.name == name:
            return e
    return None


def fresh_doc():
    if not ss.building_text:
        return None
    doc = IDFDocument(ss.building_text, get_idd())
    undo_primary_secondary(doc)       # 上傳的是系統之前輸出的檔案：先還原一次／二次泵，再照目前的設定重做
    return doc


def working_doc():
    """建築檔先只留範本冰機與一座冷卻水塔。泵浦、迴路的分析都用這份，才不會列到被移除設備的專用泵浦。"""
    doc = fresh_doc()
    if doc is not None and cfg.chiller_object:
        remove_other_chillers(doc, cfg.chiller_object)
        if cfg.fixes.autosize_tower:
            merge_towers(doc, cfg.chiller_object)
    return doc


def unique_name(base: str) -> str:
    names = set(cfg.names())
    i = len(cfg.units) + 1
    while f"{base} {i}" in names:
        i += 1
    return f"{base} {i}"


def init_units(doc, base: str, from_example: bool):
    """新載入建築檔時，使用者還沒填任何冰機資料的話，就依建築檔建立冰機清單。"""
    if all(u.user == preset_lmw200afv() and not u.example_name for u in cfg.units):     # 使用者還沒動過冰機資料
        names = [base] if from_example else [base] + [n for _, n in other_chillers(doc, base)]
        cfg.units = [ChillerUnit(name=n) for n in names]
        cfg.active = 0
        cfg.operation = Operation()
    elif not cfg.units[0].name:
        cfg.units[0].name = base


def build_current():
    """依目前設定產生（修改後的）IDF；回傳 dict，有錯誤時 error 欄位不是空的。"""
    out = {"error": "", "doc": None, "changes": [], "cs_map": {}, "exmap": {}, "topo": None}
    doc = fresh_doc()
    if doc is None:
        out["error"] = "還沒有載入建築 IDF（步驟 0）。"
        return out
    if not cfg.chiller_object:
        out["error"] = "建築檔裡還沒有選範本冰機（步驟 0）。"
        return out
    errs = validate_units(cfg)
    if errs:
        out["error"] = " ".join(errs)
        return out
    try:
        if not cfg.pumps:
            # 使用者沒進步驟 6 時，用建築檔找到的泵浦與所有冰機的水量加總當預設值
            wd = working_doc()
            cfg.pumps = default_pumps(cfg, wd, analyze(wd, cfg.chiller_object))
        exmap = {u.example_name: get_example(u.example_name) for u in cfg.units}
        cs_map = {u.name: compute_curves(u, exmap[u.example_name]) for u in cfg.units}
        changes = build_idf(doc, cfg, exmap, weather={"epw": ss.settings.get("epw", "")})
        topo = analyze(doc, cfg.units[0].name)
        out.update(doc=doc, changes=changes, cs_map=cs_map, exmap=exmap, topo=topo)
    except Exception as e:  # noqa: BLE001 - 顯示給使用者看
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def all_checks(res) -> list:
    """所有數值檢查：每台冰機（輸入、曲線）＋運轉策略＋泵浦與建築檔。"""
    out = []
    for u in cfg.units:
        ex = res["exmap"].get(u.example_name)
        cks = check_inputs(u) + (check_curves(u, res["cs_map"][u.name], ex) if ex is not None else [])
        if len(cfg.units) > 1:
            for c_ in cks:
                c_.group = f"{u.name}｜{c_.group}"
        out += cks
    return out + check_operation(cfg) + check_schedules(cfg) + check_pumps_and_building(cfg, res["doc"], res["topo"]) + \
        check_building_match()


LOAD_CACHE = APP_DIR / ".cache" / "building_loads.json"
LOAD_MODES = {"summer": "氣象檔 6/1～9/30（整個夏天）", "design": "設計日（用氣象檔的設計日，比較快）"}


def building_file() -> str:
    """把上傳的建築檔存一份到 .cache/buildings（檔名帶內容雜湊），熱負載計算和快取都用這個路徑。"""
    if not ss.building_text:
        return ""
    h = hashlib.sha1(ss.building_text.encode("utf-8", errors="ignore")).hexdigest()[:10]
    p = APP_DIR / ".cache" / "buildings" / f"{h}_{Path(ss.building_label).name}"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(ss.building_text, encoding="utf-8")
    return str(p)


def load_key() -> str:
    """建築負載的快取鍵：上傳的建築檔 ＋ 步驟 5 的設定（室內溫度、運轉時間、冰水出水溫度會改變建築要的冷量）。
    步驟 1～4、6 是供冷端，不影響建築要多少冷量，改了不用重算。"""
    path = building_file()
    if not path:
        return ""
    sched = hashlib.sha1(json.dumps(asdict(cfg.schedules), sort_keys=True, ensure_ascii=False, default=str)
                         .encode("utf-8")).hexdigest()[:10]
    return f"{path}#步驟5:{sched}"


def building_load():
    """已經算好的建築冰水迴路尖峰（優先用氣象檔模式）；還沒算、或步驟 5 改過之後還沒重算，回傳 None。"""
    key = load_key()
    if not key:
        return None
    epw = ss.settings.get("epw", "")
    cache = LoadCache(LOAD_CACHE)
    for mode in (("summer", "design") if epw else ("design",)):
        r = cache.get(key, mode, epw)
        if r and r.get("ok") and r.get("plant_peak_kw"):
            return r
    return None


def building_load_section(res) -> None:
    """步驟 7：用系統產生的 IDF（已套用步驟 5 的溫度與運轉時間）算冰水迴路尖峰，跟冰機總能力比。"""
    st.markdown("**建築負載跟冰機總能力**")
    st.caption("用 EnergyPlus 跑一次系統產生的 IDF（已套用步驟 5 的室內溫度、運轉時間與冰水出水溫度），"
               "取冰水迴路尖峰負載（冰機真正要處理的冷量，包含新風、除濕和風扇熱），跟冰機額定能力加總比較。"
               "超過 100% 冰機會追不上，低於 50% 冰機偏大。步驟 5 改過要重新計算；步驟 1～4、6 是供冷端，改了不用重算。")
    ok_, _ = eplus_ok(ss.settings.get("eplus_dir", ""))
    epw0 = ss.settings.get("epw", "")
    lm_opts = ["summer", "design"] if epw0 else ["design"]
    c_ = st.columns([3, 2])
    lmode = c_[0].radio("計算方式", lm_opts, horizontal=True, format_func=lambda k: LOAD_MODES[k], key=f"lmode_{bool(epw0)}",
                        help="氣象檔：跑 6/1～9/30 整個夏天的實際天氣，從中挑冰水迴路負載最大的時刻（要跑比較久）。"
                             "設計日：只跑兩個設計日，比較快。")
    key = load_key()
    r0 = LoadCache(LOAD_CACHE).get(key, lmode, epw0) if key else None
    if c_[1].button("▶ 計算建築的冰水迴路尖峰負載", disabled=not (ok_ and key)):
        text = res["doc"].render()
        path = APP_DIR / ".cache" / "buildings" / f"load_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:10]}.idf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        idd = get_idd()
        info = inspect_building(path, idd)
        if info is None:
            st.warning("產生的 IDF 裡找不到能分析的水冷式冰機，沒辦法計算。")
        else:
            with st.spinner("EnergyPlus 計算中…"):
                r0 = compute_load(ss.settings["eplus_dir"], idd, info, lmode, epw0,
                                  Path(ss.settings.get("work_dir") or APP_DIR / "runs") / "building_loads",
                                  chiller=cfg.units[0].name)
            LoadCache(LOAD_CACHE).put(key, lmode, epw0, r0)
    if not ok_:
        st.caption("要先在步驟 0 設定 EnergyPlus 安裝目錄才能計算。")
    elif r0 is None:
        st.caption("還沒算（或步驟 5 改過之後還沒重算）。按右邊的按鈕開始計算；選「氣象檔」要跑四個月，會花一點時間。")
    if r0 and not r0.get("ok"):
        st.warning(f"計算失敗：{r0.get('message')}")
    elif r0 and not r0.get("plant_peak_kw"):
        st.warning("模擬跑完了，但沒有讀到冰水迴路的負載（Plant Supply Side Cooling Demand Rate）。"
                   f"{r0.get('message', '')}")
    elif r0:
        peak, total0 = r0["plant_peak_kw"], cfg.total_cap_kw()
        when0 = f"（尖峰出現在 {r0['plant_peak_when']}）" if r0.get("plant_peak_when") else ""
        if total0:
            ratio = peak / total0 * 100
            lvl = match_level(ratio)
            {"fail": st.error, "warn": st.warning, "pass": st.success}[lvl](
                f"冰水迴路尖峰 {peak:,.0f} kW{when0} ÷ 冰機總能力 {total0:,.0f} kW = {ratio:.0f}%。" + MATCH_ADVICE[lvl])
        else:
            st.info(f"冰水迴路尖峰 {peak:,.0f} kW{when0}。")


def match_level(ratio: float) -> str:
    return "fail" if ratio > 100 else ("warn" if ratio < 50 else "pass")


MATCH_ADVICE = {"fail": "建築負載超過冰機總能力，冰機會一直滿載還追不上。請增加冰機或確認建築檔。",
                "warn": "冰機遠大於建築負載，大部分時間都在低負載甚至開開停停。請確認冰機台數或建築檔。",
                "pass": ""}


def check_building_match() -> list:
    """用步驟 0 算好的建築冰水迴路尖峰負載跟冰機總能力比；還沒算就提醒。"""
    total = cfg.total_cap_kw()
    if not total or not ss.building_text:
        return []
    r = building_load()
    if r is None:
        return [Check("info", "建築檔", "建築負載跟冰機總能力",
                      "還沒算建築的冰水迴路尖峰負載（或步驟 5 改過之後還沒重算），沒辦法比較。",
                      "按上方的「計算建築的冰水迴路尖峰負載」。")]
    ratio = r["plant_peak_kw"] / total * 100
    lvl = match_level(ratio)
    return [Check(lvl, "建築檔", "建築負載跟冰機總能力",
                  f"冰水迴路尖峰 {r['plant_peak_kw']:,.0f} kW ÷ 冰機總能力 {total:,.0f} kW = {ratio:.0f}%"
                  f"（{LOAD_MODES.get(r.get('mode'), '')}" + (f"，尖峰在 {r['plant_peak_when']}" if r.get("plant_peak_when") else "")
                  + "）", MATCH_ADVICE[lvl])]


def show_checks(checks, key):
    """依分類列出檢查結果：有錯誤或要注意的分類預設展開，文字太長也看得完整。"""
    if not checks:
        st.info("沒有檢查項目。")
        return
    s = summarize(checks)
    c = st.columns(4)
    c[0].metric("✅ 通過", s["pass"])
    c[1].metric("⚠️ 注意", s["warn"])
    c[2].metric("❌ 要修正", s["fail"])
    c[3].metric("ℹ️ 提醒", s["info"])
    order = {"fail": 0, "warn": 1, "info": 2, "pass": 3}
    groups = []
    for x in checks:
        if x.group not in groups:
            groups.append(x.group)
    for g in groups:
        items = sorted([x for x in checks if x.group == g], key=lambda x: order[x.level])
        worst = min(order[x.level] for x in items)
        head = f"{ICON[items[0].level]} {g}（" + "、".join(
            f"{ICON[k]} {sum(1 for x in items if x.level == k)}" for k in ("fail", "warn", "info", "pass")
            if any(x.level == k for x in items)) + "）"
        with st.expander(head, expanded=worst <= 1):
            for x in items:
                st.markdown(f"{ICON[x.level]} **{x.item}**：{x.detail}")
                if x.advice and x.level != "pass":
                    st.caption(f"　　建議：{x.advice}")





@st.cache_data(show_spinner=False)
def epw_design_wetbulb(path: str, mtime: float):
    return design_wetbulb(path)


@st.cache_data(show_spinner=False)
def epw_design_days_cached(path: str, mtime: float):
    return weather_design_days(path)


def epw_max_wetbulb():
    """氣象檔全年最高濕球溫度；沒有氣象檔時回傳 None。"""
    epw = ss.settings.get("epw", "")
    if not epw or not Path(epw).exists():
        return None
    r = epw_design_wetbulb(epw, Path(epw).stat().st_mtime)
    return r["max"] if r else None


def sync_cw_op_range():
    """冷卻水進水操作範圍 = 冷卻水出水溫度下限 ～ 氣象檔最高濕球 + 接近溫度（每次重新整理都重算）。"""
    return cfg.sync_cw_op_range(epw_max_wetbulb())


def cw_op_range_text() -> str:
    tw = cfg.towers
    wb = epw_max_wetbulb()
    lo, hi = tw.cw_op_range(wb)
    src = (f"氣象檔最高濕球 {wb:.1f}°C" if wb is not None
           else f"還沒有氣象檔，先用步驟 6 冷卻水塔設備表的設計濕球 {tw.wetbulb:g}°C")
    return (f"冷卻水進水溫度由系統自動算：最低 = 步驟 6 冷卻水出水溫度下限 {lo:g}°C；"
            f"最高 = {src} + 接近溫度 {tw.cw_approach:g}°C = {hi:g}°C。改步驟 0 的氣象檔或步驟 6 的設定會跟著變。")


# ====================================================================== 側邊欄
with st.sidebar:
    st.markdown("### ❄️ 冰機 IDF 建置系統")
    page = st.radio("步驟", PAGES, key="page", label_visibility="collapsed")
    # 每次換頁或切換冰機算一次「造訪」：表格編輯器離開畫面時 Streamlit 會丟掉它記住的修改，
    # 回來時要用目前的設定重建來源表格，不然會顯示（並寫回）上次建立表格時的舊值
    view_ = (page, cfg.active, ss.ver)
    if ss.get("_last_page") != view_:
        ss["_last_page"] = view_
        ss["_visit"] = ss.get("_visit", 0) + 1
        for k_ in [k_ for k_ in ss.keys() if isinstance(k_, str) and k_.startswith("tbl_")]:
            del ss[k_]
    st.divider()
    done = {
        "建築檔": bool(ss.building_text and cfg.chiller_object),
        f"冰機資料（{len(cfg.units)} 台）": all(u.user.cap_kw > 0 and u.user.power_kw > 0 for u in cfg.units),
        "範例冰機": all(u.example_name for u in cfg.units),
        "運轉策略": not any(c_.level == "fail" for c_ in check_operation(cfg)),
        "泵浦": any(p.object_name for p in cfg.pumps),
    }
    for k, v in done.items():
        st.caption(f"{'✅' if v else '⬜'} {k}")
    if len(cfg.units) > 1:
        st.divider()
        pick_i = st.selectbox("步驟 1～3 目前編輯的冰機", list(range(len(cfg.units))), index=cfg.active,
                              format_func=lambda i: cfg.units[i].name or f"冰機 {i + 1}",
                              key=f"active_{ss.ver}_{'|'.join(cfg.names())}")
        if pick_i != cfg.active:
            cfg.active = pick_i
            st.rerun()
    st.divider()
    st.download_button("💾 儲存設定（JSON）", cfg.to_json().encode("utf-8"),
                       file_name=f"{(cfg.user.model_name or 'chiller').replace(' ', '_')}_設定.json",
                       mime="application/json", width="stretch")
    up = st.file_uploader("載入設定（JSON）", type=["json"], key="cfg_upload")
    if up is not None and ss.get("cfg_loaded_name") != up.name + str(up.size):
        try:
            ss.cfg = ProjectConfig.from_json(up.getvalue().decode("utf-8"))
            ss.cfg_loaded_name = up.name + str(up.size)
            bump()
            st.success("已載入設定")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"設定檔格式錯誤：{e}")

sync_cw_op_range()      # 冷卻水進水操作範圍跟著氣象檔與步驟 6 自動更新（步驟 2、3、7 會用到）

# ====================================================================== 0 專案設定
if page == PAGES[0]:
    st.header("0　專案設定")
    st.subheader("EnergyPlus 安裝目錄")
    cands = candidate_eplus_dirs()
    default_dir = ss.settings.get("eplus_dir") or (cands[0] if cands else "")
    eplus_dir = st.text_input("EnergyPlus 安裝目錄（裡面要有 pyenergyplus 資料夾與 Energy+.idd）", value=default_dir,
                              help="Windows 通常是 C:\\EnergyPlusV25-2-0；macOS 是 /Applications/EnergyPlus-25-2-0。")
    ss.settings["eplus_dir"] = eplus_dir.strip()
    ok, msg = eplus_ok(ss.settings["eplus_dir"])
    idd = get_idd()
    if ok:
        st.success(f"EnergyPlus 可以使用：IDD 版本 {idd.version}")
    else:
        st.warning(f"{msg} 沒有 EnergyPlus 時，系統會用內附的備用 IDD（版本 {load_idd_cached(str(BUNDLED_IDD)).version}）"
                   "產生 IDF，但不能跑模擬檢查，版本也可能跟你的 EnergyPlus 不同。")
    if cands:
        st.caption("偵測到的安裝目錄：" + "、".join(cands))

    ds_eplus = Path(ss.settings["eplus_dir"], "DataSets", "Chillers.idf") if ss.settings["eplus_dir"] else None
    if ds_eplus and ds_eplus.exists():
        ss.settings["dataset_path"] = str(ds_eplus)
        st.caption(f"範例冰機資料集：EnergyPlus 安裝目錄的 DataSets/Chillers.idf（{len(get_examples())} 台 Chiller:Electric:EIR）。")
    else:
        # 還沒裝 EnergyPlus 時先用系統內附的同一份資料，讓步驟 1～3 可以先操作
        ss.settings["dataset_path"] = str(BUNDLED_DATASET)
        st.caption(f"找不到 EnergyPlus 的 DataSets/Chillers.idf，先用系統內附的同一份資料（{len(get_examples())} 台）。")

    st.subheader("氣象檔")
    st.caption("模擬檢查會用到。")
    upe = st.file_uploader("上傳 EPW 氣象檔（例如基隆 TWN_NOR_Keelung TMYx）", type=["epw"])
    if upe is not None:
        wdir = APP_DIR / ".cache" / "weather"
        wdir.mkdir(parents=True, exist_ok=True)
        tmp = wdir / Path(upe.name).name
        tmp.write_bytes(upe.getvalue())
        ss.settings["epw_upload"] = str(tmp)
    up = ss.settings.get("epw_upload", "")
    ss.settings["epw"] = up if up and Path(up).exists() else ""
    epw = ss.settings["epw"]

    # 設計日與地點一律用氣象檔的（直接讀 EPW），不讓使用者關掉
    cfg.design_days.use_weather = True
    if epw:
        st.caption(f"使用：{Path(epw).name}")
        gen, why = epw_design_days_cached(epw, Path(epw).stat().st_mtime)
        if gen:
            st.caption(f"建築檔的設計日與地點（Site:Location）會換成這個氣象檔的。設計日來源：{why}。"
                       + "；".join(str(g["Name"]).replace("冰機建置系統 ", "").split("，")[0] + "）" for g in gen))
        else:
            st.warning("這個氣象檔沒有設計條件，也讀不到完整的逐時資料，沒辦法產生設計日，會保留建築檔原本的設計日。")
    else:
        st.caption("還沒上傳氣象檔。上傳後，建築檔的設計日與地點會自動換成氣象檔的。")
    ss.settings["work_dir"] = st.text_input("模擬輸出資料夾", value=ss.settings.get("work_dir", str(APP_DIR / "runs")))

    st.subheader("建築 IDF")
    st.caption("建築部分之後會由另一個系統建置；系統只會改冰機、曲線和泵浦（以及勾選的迴路流量）。")
    upb = st.file_uploader("上傳建築 IDF", type=["idf"])
    if upb is not None and ss.building_label != upb.name:
        ss.building_text = upb.getvalue().decode("utf-8", errors="ignore")
        ss.building_label = upb.name
        d0 = fresh_doc()
        cands = [o.name for o in d0.all(*CHILLER_TYPES)
                 if analyze(d0, o.name).chw_loop is not None and analyze(d0, o.name).cw_loop is not None]
        cfg.chiller_object = cands[0] if cands else ""
        if cfg.chiller_object:
            init_units(d0, cfg.chiller_object, False)
        cfg.pumps = []
        bump()

    doc = fresh_doc()
    if doc is not None:
        st.success(f"已載入：{Path(ss.building_label).name}（IDF 版本 {doc.version or '未標示'}，{len(doc.objects)} 個物件）")
        if idd and doc.version and not doc.version.startswith(idd.major_minor):
            st.error(f"建築 IDF 版本 {doc.version} 跟 EnergyPlus {idd.version} 不同，EnergyPlus 會直接停止。"
                     "請用 EnergyPlus 內附的 IDFVersionUpdater 轉換，或上傳同版本的建築檔。")
        cands = [o for o in doc.all(*CHILLER_TYPES)
                 if analyze(doc, o.name).chw_loop is not None and analyze(doc, o.name).cw_loop is not None]
        if not cands:
            st.error("建築檔裡沒有接在冰水迴路與冷卻水迴路上的冰機（Chiller:Electric:EIR / Chiller:Electric / Chiller:ConstantCOP）。")
            st.stop()
        names = [o.name for o in cands]
        if cfg.chiller_object not in names:
            cfg.chiller_object = names[0]
        topo0 = analyze(doc, cfg.chiller_object)
        n_ch = len([c_ for c_ in topo0.chw_loop.supply_components if c_.type.lower().startswith("chiller")])
        n_tw = len(topo0.cw_loop.towers())
        if len(names) > 1:
            labels = [f"{o.name}（{o.type}）" for o in cands]
            sel = st.selectbox("建築檔裡當作範本的冰機（其他冰機都由它複製接管方式）", labels, index=names.index(cfg.chiller_object),
                               key=f"chsel_{ss.building_label}")
            if names[labels.index(sel)] != cfg.chiller_object:
                cfg.chiller_object = names[labels.index(sel)]
                cfg.pumps = []
        st.caption(f"範本冰機：{cfg.chiller_object}。原本冰水迴路上有 {n_ch} 台冰機、冷卻水塔 {n_tw} 座；"
                   "產生 IDF 時會先只保留範本冰機和一座冷卻水塔，下面清單裡的每一台冰機都用範本冰機的接管方式建立，"
                   "冷卻水塔換成變頻冷卻水塔，規格照步驟 6 的冷卻水塔設備表。")
        problem = building_problem(fresh_doc(), cfg.chiller_object)
        if problem:
            st.error(f"這個建築檔沒辦法用多台冰機的流程：{problem}。請上傳修改過的建築檔。")
            st.stop()

        # ---------------- 冰機清單
        st.subheader("冰機台數與名稱")
        st.caption("先把案場有幾台冰機、各叫什麼名稱建好，步驟 1～3 再一台一台填資料（左側選單可以切換目前編輯的冰機）。")
        for i, u_ in enumerate(list(cfg.units)):
            c = st.columns([3, 4, 1])
            new = c[0].text_input(f"冰機 {i + 1} 名稱", value=u_.name, key=f"uname_{i}_{ss.ver}_{len(cfg.units)}")
            if new != u_.name:
                old = u_.name
                u_.name = new
                if old and old not in cfg.names():
                    cfg.operation.order = [new if n == old else n for n in cfg.operation.order]
                    for stg in cfg.operation.stages:
                        stg.chillers = [new if n == old else n for n in stg.chillers]
                st.rerun()           # 左側選單等地方也要換成新名稱
            info = []
            info.append(u_.user.model_name or "還沒填送審資料")
            if u_.user.cap_kw:
                info.append(f"{u_.user.cap_kw:,.0f} kW（{u_.user.rt:,.0f} RT）")
            info.append("✅ 已選範例冰機" if u_.example_name else "⬜ 還沒選範例冰機")
            c[1].caption("　" + "｜".join(info))
            if c[2].button("刪除", key=f"udel_{i}_{ss.ver}_{len(cfg.units)}", disabled=len(cfg.units) == 1):
                cfg.remove_unit(i)
                cfg.pumps = []
                bump()
                st.rerun()
        if st.button("＋ 新增冰機"):
            cfg.units.append(ChillerUnit(name=unique_name("Chiller")))
            cfg.pumps = []
            bump()
            st.rerun()
        for e in validate_units(cfg):
            if "名稱" in e:
                st.error(e)
        if len(cfg.units) > 1 and cfg.total_cap_kw():
            st.caption(f"冰機總能力 {cfg.total_cap_kw():,.0f} kW（{cfg.total_cap_kw() / 3.516:,.0f} RT）。")

        # ---------------- 迴路（只留範本冰機、一座冷卻水塔之後）
        doc = working_doc()
        topo = analyze(doc, cfg.chiller_object)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**冰水迴路**")
            if topo.chw_loop:
                st.write(f"{topo.chw_loop.name}（設定節點：{topo.chw_loop.setpoint_node}）")
                st.write("共用泵浦：" + ("、".join(f"{p.name}（{p.type}）" for p in topo.chw_loop.pumps()) or "—"))
                st.write("冰機：" + "、".join(n or "（未命名）" for n in cfg.names()))
        with c2:
            st.markdown("**冷卻水迴路**")
            if topo.cw_loop:
                st.write(topo.cw_loop.name)
                st.write("共用泵浦：" + ("、".join(f"{p.name}（{p.type}）" for p in topo.cw_loop.pumps()) or "—"))
                st.write("冷卻水塔：" + ("、".join(f"{t.name}（{t.type}）" for t in topo.cw_loop.towers()) or "—"))
        for m in topo.messages:
            st.error(m)

# ====================================================================== 1 冰機資料
elif page == PAGES[1]:
    st.header(f"1　冰機資料｜{cfg.unit.name or '未命名'}")
    u: UserChiller = cfg.user

    st.subheader("冰機型式")
    c = st.columns(4)
    u.model_name = c[0].text_input("型號", value=u.model_name, key=K("model"), help=N.STEP1["model_name"])
    u.cooling_type = c[1].selectbox("冷卻方式", ["水冷式", "氣冷式"], index=["水冷式", "氣冷式"].index(u.cooling_type),
                                    key=K("ct"), help=N.STEP1["cooling_type"])
    comps = list(COMPRESSOR_ZH)
    u.compressor = c[2].selectbox("壓縮機種類", comps, index=comps.index(u.compressor), format_func=lambda k: COMPRESSOR_ZH[k],
                                  key=K("comp"), help=N.STEP1["compressor"])
    unls = list(UNLOADING_ZH)
    u.unloading = c[3].selectbox("容量調節方式", unls, index=unls.index(u.unloading), format_func=lambda k: UNLOADING_ZH[k],
                                 key=K("unl"), help=N.STEP1["unloading"])
    c = st.columns(4)
    motors = ["半密閉", "全密閉", "開放式"]
    u.motor = c[0].selectbox("馬達型式", motors, index=motors.index(u.motor), key=K("motor"), help=N.STEP1["motor"])
    ctrls = ["出水控制", "回水控制"]
    u.control = c[1].selectbox("冰水溫度控制", ctrls, index=ctrls.index(u.control), key=K("ctrl"), help=N.STEP1["control"])
    if u.motor == "開放式":
        u.heat_to_condenser = c[2].number_input("壓縮機耗電排進冷卻水的比例（0～1）", value=float(u.heat_to_condenser),
                                                min_value=0.0, max_value=1.0, step=0.01, format="%.2f", key=K("h2c"),
                                                help=N.STEP1["heat_to_condenser"])
    st.caption("冷卻方式看「冷凝器」那一列；壓縮機與容量調節看「壓縮機」那一列（例如「半密閉變頻磁浮離心式」→ 離心式＋變頻）。")

    st.subheader("額定點")
    c = st.columns(4)
    u.cap_kw = c[0].number_input("額定冷凍能力 kW", value=float(u.cap_kw), min_value=0.0, step=1.0, key=K("cap"), help=N.STEP1["cap_kw"])
    u.power_kw = c[1].number_input("額定耗電 kW", value=float(u.power_kw), min_value=0.0, step=0.1, key=K("pow"), help=N.STEP1["power_kw"])
    c[2].metric("額定 COP（自動計算）", f"{u.cop:.3f}" if u.power_kw else "—")
    c[3].metric("冷凍噸", f"{u.rt:.1f} RT" if u.cap_kw else "—")
    c = st.columns(4)
    u.chw_return = c[0].number_input("冰水進水（回水）°C", value=float(u.chw_return), step=0.5, key=K("chwr"), help=N.STEP1["chw"])
    u.chw_supply = c[1].number_input("冰水出水 °C（參考條件）", value=float(u.chw_supply), step=0.5, key=K("chws"), help=N.STEP1["chw"])
    u.cw_in = c[2].number_input("冷卻水進水 °C（參考條件）", value=float(u.cw_in), step=0.5, key=K("cwi"), help=N.STEP1["cw"])
    u.cw_out = c[3].number_input("冷卻水出水 °C", value=float(u.cw_out), step=0.5, key=K("cwo"), help=N.STEP1["cw"])
    c = st.columns(4)
    u.chw_lpm = c[0].number_input("冰水量 LPM", value=float(u.chw_lpm), min_value=0.0, step=10.0, key=K("chwl"), help=N.STEP1["chw_lpm"])
    u.cw_lpm = c[1].number_input("冷卻水量 LPM", value=float(u.cw_lpm), min_value=0.0, step=10.0, key=K("cwl"), help=N.STEP1["cw_lpm"])
    c[2].metric("冰水量 m³/s", f"{u.chw_m3s:.5f}")
    c[3].metric("冷卻水量 m³/s", f"{u.cw_m3s:.5f}")
    st.caption("冰水量、冷卻水量請填現場泵浦的水量（泵浦設備表：一次冰水泵、冷卻水泵），不是送審資料的 CNS 測試水量。"
               "原因：冰機運轉時吃到的是泵浦送來的水量；EnergyPlus 也用這兩個水量當冰機的設計水量，"
               "跟泵浦、冷卻水塔一致，模擬的水溫差和泵浦耗電才會對。預設值是海科館 CH-D3 的泵浦水量（CHP-D4～D5 2,060 LPM、"
               "CWP-D4～D5 2,468 LPM）；送審資料的 CNS 測試水量是 2,000 和 2,500 LPM。"
               "流量換算：LPM ÷ 1000（公升→立方公尺）÷ 60（分→秒）＝ m³/s。")

    st.subheader("IPLV 四點（部分負載資料）")
    st.caption(N.STEP1["iplv"])
    # 編輯器的來源表格只建立一次（每台冰機、每次載入設定各一份）。不能每次重畫都用 u.iplv 重建，
    # 否則還沒填完的那一列被過濾掉、來源表格改變，Streamlit 會把編輯器重設，剛打的數字就不見了。
    src_key = TK("iplv_src")
    if src_key not in ss:
        ss[src_key] = pd.DataFrame(
            u.iplv or [dict(label=f"點{i + 1}", load_pct=float(v), cap_kw=None, power_kw=None, tchw=float(u.chw_supply), tcond=float(t))
                       for i, (v, t) in enumerate([(100, 30), (75, 24), (50, 19), (25, 19)])],
            columns=["label", "load_pct", "cap_kw", "power_kw", "tchw", "tcond"]).astype(
            {"load_pct": float, "cap_kw": float, "power_kw": float, "tchw": float, "tcond": float})
    edited = st.data_editor(
        ss[src_key], num_rows="dynamic", key=TK("iplv"), width="stretch",
        column_config={
            "label": st.column_config.TextColumn("點"),
            "load_pct": st.column_config.NumberColumn("實際負載 %", format="%.2f"),
            "cap_kw": st.column_config.NumberColumn("能力 kW", format="%.2f"),
            "power_kw": st.column_config.NumberColumn("耗電 kW", format="%.2f"),
            "tchw": st.column_config.NumberColumn("冰水出水 °C", format="%.1f"),
            "tcond": st.column_config.NumberColumn("冷卻水進水 °C", format="%.1f"),
        })
    u.iplv = [r for r in edited.to_dict("records")
              if pd.notna(r.get("cap_kw")) and pd.notna(r.get("power_kw")) and r.get("cap_kw")]
    pts = u.iplv_points()
    if pts:
        st.caption("各點 COP：" + "、".join(f"{p.label} {p.cap_kw / p.power_kw:.2f}" for p in pts if p.power_kw))
    if st.button("套用 CNS 12575 表 4 測試水溫（冰水 7°C；冷卻水 30／24／19／19°C）"):
        temps = {100: 30.0, 75: 24.0, 50: 19.0, 25: 19.0}
        for r in u.iplv:
            near = min(temps, key=lambda k: abs(k - float(r["load_pct"])))
            r["tchw"], r["tcond"] = 7.0, temps[near]
        bump()
        st.rerun()

    st.subheader("模擬時預計的操作範圍（檢查曲線有效範圍用）")
    st.caption(N.STEP1["op_range"])
    c = st.columns(4)
    u.op_tchw_min = c[0].number_input("冰水設定 最低 °C", value=float(u.op_tchw_min), step=0.5, key=K("otl"))
    u.op_tchw_max = c[1].number_input("冰水設定 最高 °C", value=float(u.op_tchw_max), step=0.5, key=K("oth"))
    lo_, hi_ = sync_cw_op_range()
    c[2].metric("冷卻水進水 最低 °C（自動）", f"{lo_:g}")
    c[3].metric("冷卻水進水 最高 °C（自動）", f"{hi_:g}")
    st.caption(cw_op_range_text())

    st.subheader("原廠補充資料（選填）")
    c = st.columns(3)
    u.min_unload_hint = c[0].number_input("最低卸載比例（0～1）", value=u.min_unload_hint, min_value=0.0, max_value=1.0,
                                          step=0.05, key=K("mu"), help=N.STEP1["min_unload_hint"], placeholder="不知道就留空")
    u.min_chw_flow_frac = c[1].number_input("冰水最低流量比例（0～1）", value=u.min_chw_flow_frac, min_value=0.0, max_value=1.0,
                                            step=0.05, key=K("mcf"), help=N.STEP1["min_flow"], placeholder="不知道就留空")
    u.min_cw_flow_frac = c[2].number_input("冷卻水最低流量比例（0～1）", value=u.min_cw_flow_frac, min_value=0.0, max_value=1.0,
                                           step=0.05, key=K("mwf"), help=N.STEP1["min_flow"], placeholder="不知道就留空")

# ====================================================================== 2 挑選範例冰機
elif page == PAGES[2]:
    st.header(f"2　挑選範例冰機｜{cfg.unit.name or '未命名'}")
    st.caption(N.STEP2)
    u = cfg.user
    if not (u.cap_kw and u.power_kw):
        st.warning("請先在步驟 1 填額定能力與耗電。")
        st.stop()
    st.info(f"只比較壓縮機與容量調節都跟你一樣的範例冰機：{COMPRESSOR_ZH[u.compressor]}、{UNLOADING_ZH[u.unloading]}。"
            "符合這兩個條件的，才用下面的公式算差異分數排序。")
    top_n = st.columns([1, 3])[0].number_input("顯示前幾名", min_value=3, max_value=200, value=10, step=1)
    with st.expander("排序公式（差異分數越小越接近）"):
        st.markdown("**差異分數 ＝ w1 × A ＋ w2 × B ＋ w3 × C ÷ T ＋ w4 × D ÷ T**\n\n"
                    "- A：能力差比例 ＝ |範例額定能力 − 你的額定能力| ÷ 你的額定能力（差 50% 記 0.5）\n"
                    "- B：COP 差比例 ＝ |範例額定 COP − 你的額定 COP| ÷ 你的額定 COP\n"
                    "- C：冰水溫差 ＝ |範例額定冰水出水溫度 − 你的冰水出水溫度|（°C）\n"
                    "- D：冷卻水溫差 ＝ |範例額定冷卻水進水溫度 − 你的冷卻水進水溫度|（°C）\n"
                    "- T：溫度尺度（°C），把溫差換成跟比例同一個量級；預設 2，表示溫差 2°C 跟能力差 100% 一樣重\n"
                    "- w1～w4：A～D 各自的權重，預設都是 1")
        wc = st.columns(5)
        w = Weights(cap=wc[0].number_input("w1（能力）", value=1.0, step=0.1),
                    cop=wc[1].number_input("w2（COP）", value=1.0, step=0.1),
                    tchw=wc[2].number_input("w3（冰水溫）", value=1.0, step=0.1),
                    tcond=wc[3].number_input("w4（冷卻水溫）", value=1.0, step=0.1),
                    temp_scale=wc[4].number_input("T（溫度尺度 °C）", value=2.0, min_value=0.1, step=0.5))
    df = rank_examples(u, get_examples(), w, True, True)
    if df.empty:
        have = sorted({f"{COMPRESSOR_ZH.get(e.compressor, e.compressor)}＋{UNLOADING_ZH.get(e.unloading, e.unloading)}"
                       for e in get_examples()})
        st.error(f"範例冰機資料集裡沒有「{COMPRESSOR_ZH[u.compressor]}＋{UNLOADING_ZH[u.unloading]}」的冰機。"
                 f"資料集有的組合：{'、'.join(have)}。")
        st.stop()
    show = df.head(int(top_n)).copy()
    if cfg.example_name and cfg.example_name not in set(show["範例冰機"]):
        show = pd.concat([show, df[df["範例冰機"] == cfg.example_name]])
    show.insert(0, "選擇", show["範例冰機"] == cfg.example_name)
    st.caption("勾選一台範例冰機（只能選一台）。「涵蓋…操作範圍」是對照步驟 1 填的操作範圍；"
               "「原始曲線 IPLV 誤差」是範例原本的部分負載形狀跟你的 IPLV 差多少，步驟 3 會用你的 IPLV 重擬，所以只供參考。")
    edited = st.data_editor(
        show, hide_index=True, width="stretch", key=f"pick_{cfg.example_name}_{top_n}",
        disabled=[c_ for c_ in show.columns if c_ != "選擇"],
        column_config={"選擇": st.column_config.CheckboxColumn(width="small"),
                       "範例冰機": st.column_config.TextColumn(width="large"),
                       "涵蓋冰水操作範圍": st.column_config.CheckboxColumn(),
                       "涵蓋冷卻水操作範圍": st.column_config.CheckboxColumn(),
                       "額定點在範圍內": st.column_config.CheckboxColumn()})
    checked = list(edited.loc[edited["選擇"], "範例冰機"])
    new = [n for n in checked if n != cfg.example_name]
    if new or (not checked and cfg.example_name):
        cfg.example_name = new[0] if new else ""
        ex = get_example(cfg.example_name)
        if ex is not None:
            default_fields(cfg, ex)
            default_ranges(cfg, ex)
        bump()
        st.rerun()
    ex = get_example(cfg.example_name)
    if ex is not None:
        st.success(f"已選擇：{ex.name}")
        with st.expander("這台範例冰機的原始資料"):
            st.write(f"廠牌型號：{ex.manufacturer} {ex.model_line}；壓縮機：{COMPRESSOR_ZH.get(ex.compressor, ex.compressor)}；"
                     f"容量調節：{UNLOADING_ZH.get(ex.unloading)}；參考能力 {ex.ref_cap_kw} kW、COP {ex.ref_cop}；"
                     f"參考條件 冰水 {ex.ref_tchw}°C / 冷卻水 {ex.ref_tcond}°C；PLR 欄位 min {ex.min_plr} / max {ex.max_plr} / 最低卸載 {ex.min_unload}")
            st.dataframe(pd.DataFrame([
                {"曲線": c_.name, "型式": c_.idf_type, **{f"C{i + 1}": v for i, v in enumerate(c_.coeffs)},
                 "x 範圍": f"{c_.xmin} – {c_.xmax}", "y 範圍": "—" if c_.ymin is None else f"{c_.ymin} – {c_.ymax}"}
                for c_ in (ex.capft, ex.eirft, ex.eirfplr)]), hide_index=True, width="stretch")

# ====================================================================== 3 修正曲線
elif page == PAGES[3]:
    st.header(f"3　修正曲線｜{cfg.unit.name or '未命名'}")
    ex = get_example(cfg.example_name)
    if ex is None:
        st.warning("請先在步驟 2 選一台範例冰機。")
        st.stop()
    u, f, r = cfg.user, cfg.fields, cfg.ranges
    if f.ref_cap_w == 0:
        default_fields(cfg, ex)
        default_ranges(cfg, ex)

    # ---------------- 3-1 有效範圍
    st.subheader("3-1　曲線有效範圍")
    st.caption(N.RANGES["tchw"] + " " + N.RANGES["tcond"])
    o = ex.capft
    st.write(f"範例原本：冰水 {o.xmin:g}～{o.xmax:g}°C、冷卻水 {o.ymin:g}～{o.ymax:g}°C；"
             f"你的操作範圍（步驟 1）：冰水 {u.op_tchw_min:g}～{u.op_tchw_max:g}°C、冷卻水 {u.op_tcond_min:g}～{u.op_tcond_max:g}°C")
    c = st.columns(5)
    r.tchw_min = c[0].number_input("冰水出水溫度 最小值（x 最小）", value=float(r.tchw_min), step=0.5, key=K("rxl"))
    r.tchw_max = c[1].number_input("冰水出水溫度 最大值（x 最大）", value=float(r.tchw_max), step=0.5, key=K("rxh"))
    r.tcond_min = c[2].number_input("冷卻水進水溫度 最小值（y 最小）", value=float(r.tcond_min), step=0.5, key=K("ryl"))
    r.tcond_max = c[3].number_input("冷卻水進水溫度 最大值（y 最大）", value=float(r.tcond_max), step=0.5, key=K("ryh"))
    if c[4].button("恢復範例原始範圍"):
        default_ranges(cfg, ex)
        bump()
        st.rerun()
    if r.tchw_min >= r.tchw_max or r.tcond_min >= r.tcond_max:
        st.error("最小值要小於最大值。")
        st.stop()

    # 額定欄位（能力、COP、水溫、水量）一律跟步驟 1 同步，不在這頁顯示
    sync_fields(cfg.unit)

    # ---------------- 3-2 系統計算
    st.subheader("3-2　系統計算：溫度曲線歸一與 EIRFPLR 重擬")
    st.caption("系統固定這樣算：兩條溫度曲線在你的額定點調成 1；EIRFPLR 滿載點強制等於 1（滿載耗電跟銘牌一致），"
               "有效範圍從 IPLV 最低負載到 1；有 4 點 IPLV 時用三次式（通過每一點），形狀不合理才改用二次式。")
    cs = compute_curves(cfg, ex)
    for n in cs.notes:
        st.info(n)

    # 修正有沒有用：用 EnergyPlus 的公式重算 IPLV 四點的耗電，跟送審資料比
    pts_ = u.iplv_points()
    if pts_:
        rep = reproduce_iplv(cs.model, pts_)
        worst = max(abs(x["err_pct"]) for x in rep)
        msg = (f"修正結果檢查：用 EnergyPlus 的公式重算 IPLV {len(rep)} 點的耗電，跟送審資料最大差 {worst:.1f}%"
               "（每一點的數字在「EIRFPLR 重擬」分頁，圖在「COP 對負載」分頁）。")
        (st.success if worst <= 5 else st.warning)(msg + ("" if worst <= 5 else "超過 5%，請確認 IPLV 四點有沒有抄錯。"))
    tab_b, tab_c, tab_cop = st.tabs(["溫度曲線歸一", "EIRFPLR 重擬", "COP 對負載（整體檢查）"])
    with tab_b:
        st.markdown(f"把 x = {f.ref_tchw:g}（冰水出水）、y = {f.ref_tcond:g}（冷卻水進水）代進原曲線，"
                    f"算出曲線在你的參考點的值，再把六個係數都除以這個值，曲線在參考點就剛好等於 1。")
        mult = ["1", "x", "x²", "y", "y²", "x·y"]
        trows = []
        for nm, rn in (("CAPFT", cs.capft), ("EIRFT", cs.eirft)):
            trows.append({"曲線": nm, **{f"C{i + 1}×{m}": round(v, 5) for i, (m, v) in enumerate(zip(mult, rn.terms))},
                          "加總（要除的數）": round(rn.value_at_ref, 5)})
        st.dataframe(pd.DataFrame(trows), hide_index=True, width="stretch")
        crows = []
        for nm, rn in (("CAPFT", cs.capft), ("EIRFT", cs.eirft)):
            for i in range(6):
                crows.append({"曲線": nm, "係數": f"Coefficient{i + 1}", "原值": f"{rn.curve_before.coeffs[i]:.6E}",
                              "新值": f"{rn.curve_after.coeffs[i]:.6E}"})
        st.dataframe(pd.DataFrame(crows), hide_index=True, width="stretch", height=300)
        if not cs.capft.ref_inside_range:
            st.warning("參考點不在有效範圍內，EnergyPlus 會卡在邊界計算；請回 3-1 延伸範圍。")
        tl = sorted({u.op_tchw_min, f.ref_tchw, u.op_tchw_max})
        g1, g2 = st.columns(2)
        g1.plotly_chart(plots.temperature_curves(cs, ex.capft, "capft", tl, (u.op_tcond_min, u.op_tcond_max), (f.ref_tchw, f.ref_tcond)),
                        width="stretch")
        g2.plotly_chart(plots.temperature_curves(cs, ex.eirft, "eirft", tl, (u.op_tcond_min, u.op_tcond_max), (f.ref_tchw, f.ref_tcond)),
                        width="stretch")
        st.caption("黑色菱形 = 你的額定點，修正後兩條曲線在這裡都要剛好等於 1。"
                   "實線 = 範例原本的有效範圍；點線 = 延伸或卡邊界的區域；藍底 = 目前有效範圍；灰色虛直線 = 步驟 1 的冷卻水操作範圍。"
                   "冷卻水越熱 EIRFT 要越大、CAPFT 要持平或變小，趨勢不合理就縮小範圍。")
    with tab_c:
        if cs.eirfplr is not None:
            st.markdown("IPLV 的低負載點是在比較涼的冷卻水下測的，耗電降低有一部分是「水比較涼」的功勞。"
                        "EIRFPLR 只能放「負載變小」的部分，所以每一點先除掉水溫影響（÷ CAPFT ÷ EIRFT），"
                        "負載比也用水溫修正後的能力重算，再擬合曲線。")
            st.dataframe(pd.DataFrame([{
                "點": rr["label"], "冷卻水 °C": rr["tcond"], "CAPFT": round(rr["capft"], 3), "EIRFT": round(rr["eirft"], 3),
                "文件負載比": round(rr["naive_plr"], 3), "E+ 的 PLR": round(rr["plr"], 3),
                "擬合位置": round(rr.get("x_fit", rr["plr"]), 3),
                "直接耗電比": round(rr["naive"], 3), "扣掉水溫後": round(rr["corrected"], 3), "擬合值": round(rr["fitted"], 3)}
                for rr in cs.eirfplr.rows]), hide_index=True, width="stretch")
        cv = cs.eirfplr_curve
        if cs.eirfplr is not None:
            st.caption("擬合位置：EnergyPlus 實際拿來查 EIRFPLR 的 PLR。低於最低卸載比例的點（熱氣旁通區），"
                       "EnergyPlus 會用最低卸載比例來查，所以擬合時也放在那裡。")
        form_name = {"cubic": "三次式", "table": "查表（Table:Lookup）", "quadratic": "二次式"}.get(cv.kind, cv.kind)
        st.markdown(f"**寫進 IDF 的 EIRFPLR（{form_name}）：** " + cv.description + f"；x 範圍 {cv.xmin:g}～{cv.xmax:g}")
        st.plotly_chart(plots.eirfplr_plot(cs.eirfplr, cv, ex.eirfplr), width="stretch")
        st.caption("藍色實線是寫進 IDF 的曲線，藍點是扣掉水溫影響後的 IPLV 點；紅色點線是「沒扣水溫直接擬合」的錯誤示範，"
                   "它會讓夏天（冷卻水熱）時的部分負載耗電被低估。藍底是有效範圍，範圍外 EnergyPlus 卡在邊界。")
        pts = u.iplv_points()
        if pts:
            st.markdown("**用 EnergyPlus 的公式重現 IPLV 四點**")
            st.dataframe(pd.DataFrame([{"點": x["label"], "文件耗電 kW": round(x["power_doc_kw"], 2),
                                        "模型耗電 kW": round(x["power_model_kw"], 2), "誤差 %": round(x["err_pct"], 1),
                                        "文件 COP": round(x["cop_doc"], 2), "模型 COP": round(x["cop_model"], 2)}
                                       for x in reproduce_iplv(cs.model, pts)]), hide_index=True, width="stretch")
    with tab_cop:
        tconds = sorted({p.tcond for p in u.iplv_points()} | {f.ref_tcond}) or [f.ref_tcond]
        st.plotly_chart(plots.cop_vs_plr(cs, f.ref_tchw, tconds, u.iplv_points()), width="stretch")
        st.caption("黑色菱形是送審資料的 IPLV 點，應該落在同一個冷卻水溫的線附近；低負載時 COP 不能突然暴衝。")

    # ---------------- 3-3 部分負載
    st.subheader("3-3　部分負載相關欄位（PLR）")
    st.caption("只要填兩個比例（0～1）。預設都是 0.15，原廠有提供最低負載時改成原廠的值。"
               "最高負載比例固定 1.0（送審資料只到 100%）；最佳負載比例由系統從曲線算出 COP 最高的負載比例。")
    c = st.columns(2)
    f.min_unload = c[0].number_input("最低卸載比例（Minimum Unloading Ratio）", value=float(f.min_unload), min_value=0.0,
                                     max_value=1.0, step=0.05, format="%.2f", key=K("f_min_unload"), help=N.PLR["min_unload"])
    f.min_plr = c[1].number_input("最低運轉比例（Minimum Part Load Ratio）", value=float(min(f.min_plr, f.min_unload)),
                                  min_value=0.0, max_value=float(f.min_unload), step=0.05, format="%.2f", key=K("f_min_plr"),
                                  help=N.PLR["min_plr"])
    cs = compute_curves(cfg, ex)
    st.markdown(f"負載低於 {f.min_unload:.2f}：壓縮機降到底，開熱氣旁通。  \n"
                f"負載低於 {f.min_plr:.2f}：冰機開開停停。冰機最小只能開到額定能力的 {f.min_plr:.2f} 倍；實際負載比這還小時，"
                "做出來的冷比建築要的多，出水溫度會降到設定溫度以下，所以停機，等水溫回升到設定溫度以上再開機。")

# ====================================================================== 4 泵浦
elif page == PAGES[4]:
    st.header("4　運轉策略（多台冰機怎麼開）")
    st.caption("EnergyPlus 分兩層決定多台冰機怎麼分負載：第一層看冰水迴路當下的負載落在哪個區間，決定「可以開哪幾台」；"
               "第二層決定「開著的冰機怎麼分負載」。")
    # 每台冰機都要先完成步驟 1～3（有額定能力、耗電，並選好範例冰機），才算得出各台的能力與部分負載表現
    todo_ = [f"{u_.name or '未命名'}（" + ("步驟 1 額定能力與耗電" if not (u_.user.cap_kw and u_.user.power_kw) else "步驟 2 範例冰機")
             + "）" for u_ in cfg.units if not (u_.user.cap_kw and u_.user.power_kw and get_example(u_.example_name))]
    if todo_:
        st.warning("每台冰機都完成步驟 1～3 之後才能設定運轉策略。還沒完成：" + "、".join(todo_) + "。左側選單可以切換冰機。")
        st.stop()
    for u_ in cfg.units:                       # 用最新的曲線更新各台的最佳負載比例
        compute_curves(u_, get_example(u_.example_name))
    op = cfg.operation
    names = cfg.names()
    if len(cfg.units) == 1:
        st.info("目前只有一台冰機，全部負載都給這台，不需要設定運轉策略。要新增冰機請回步驟 0。")

    # ---------------- 第一層
    st.subheader("第一層：負載多少時開哪幾台")
    st.caption("EnergyPlus 每個時間步重新看負載落在哪個區間，直接用那個區間的冰機，沒有緩衝區間（不會記得上一步開了哪幾台），"
               "負載在切換點附近上下跳時，冰機會跟著一開一關。系統會讓區間首尾相接，最後一個區間沒有上限，"
               "避免出現「負載落在空隙裡一台都不開」或「總出力被上限卡住」。")
    op.use_stages = st.toggle("依負載區間指定開哪幾台（不開的話：所有冰機都在同一份清單，由第二層決定開幾台）",
                              value=op.use_stages, key=K("use_stages"))
    if not op.use_stages:
        odf = pd.DataFrame([{"順序": i + 1, "冰機": n, "額定能力 kW": next(u_.user.cap_kw for u_ in cfg.units if u_.name == n)}
                            for i, n in enumerate(cfg.order())])
        ed_ = st.data_editor(odf, hide_index=True, disabled=["冰機", "額定能力 kW"], key=K(f"order_{len(names)}"),
                             column_config={"順序": st.column_config.NumberColumn(min_value=1, step=1, width="small")})
        op.order = list(ed_.sort_values("順序", kind="stable")["冰機"])
        st.caption("加機順序：數字小的排前面。依序加機的方式（SequentialUniformPLR、SequentialLoad、Optimal）會先開排前面的冰機。")
    else:
        if not op.stages:
            first = cfg.order()[0]
            cap0 = next(u_.user.cap_kw for u_ in cfg.units if u_.name == first)
            op.stages = [Stage(round(cap0 * 0.9), [first]), Stage(None, cfg.order())]
        n_st = st.number_input("區間數", min_value=1, max_value=6, value=len(op.stages), step=1, key=K("n_stages"))
        while len(op.stages) < n_st:
            op.stages.insert(-1, Stage((op.stages[-2].upper_kw or 0) + 300 if len(op.stages) > 1 else 300, list(cfg.order())))
        del op.stages[int(n_st):]
        prev = 0.0
        for i, stg in enumerate(op.stages):
            c = st.columns([2, 5])
            if i < len(op.stages) - 1:
                stg.upper_kw = c[0].number_input(f"區間 {i + 1}：{prev:,.0f} kW 到（kW）", value=float(stg.upper_kw or prev + 100),
                                                 min_value=0.0, step=10.0, key=K(f"stg_up{i}"))
                prev = stg.upper_kw
            else:
                stg.upper_kw = None
                c[0].markdown(f"**區間 {i + 1}：{prev:,.0f} kW 以上**")
            stg.chillers = c[1].multiselect(f"區間 {i + 1} 要開的冰機（照選的順序）", names,
                                            default=[x for x in stg.chillers if x in names], key=K(f"stg_ch{i}"))
    plan = cfg.stage_plan()
    lo_ = 0.0
    rows = []
    for i, stg in enumerate(plan):
        cap_ = sum(u_.user.cap_kw * u_.fields.max_plr for u_ in cfg.units if u_.name in stg.chillers)
        rows.append({"區間": i + 1, "負載範圍": f"{lo_:,.0f} ～ " + ("以上" if stg.upper_kw is None else f"{stg.upper_kw:,.0f} kW"),
                     "開的冰機（依順序）": "、".join(stg.chillers) or "（沒有）", "這些冰機的總能力 kW": round(cap_)})
        lo_ = stg.upper_kw or lo_
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ---------------- 第二層
    st.subheader("第二層：開著的冰機怎麼分負載")
    op.distribution = st.radio("負載分配方式（冰水迴路 PlantLoop 的 Load Distribution Scheme）", DISTRIBUTIONS,
                               index=DISTRIBUTIONS.index(op.distribution) if op.distribution in DISTRIBUTIONS else 0,
                               format_func=lambda k: f"{k}：{SCHEMES[k][0]}" + ("（預設）" if k == "SequentialUniformPLR" else ""),
                               key=K("dist"))
    st.info(SCHEMES[op.distribution][1])
    total = cfg.total_cap_kw()
    with st.expander("五種方式的差別：用你的冰機算給你看", expanded=len(cfg.units) > 1):
        for k in DISTRIBUTIONS:
            st.markdown(f"**{k}（{SCHEMES[k][0]}）**：{SCHEMES[k][1]}")
        if total:
            load = st.number_input("假設冰水迴路負載 kW", min_value=0.0, value=float(round(total * 0.4)), step=10.0, key=K("demo_load"))
            mach = {u_.name: Machine(u_.name, u_.user.cap_kw or 1.0, u_.fields.min_plr, u_.fields.max_plr, u_.fields.opt_plr)
                    for u_ in cfg.units}
            stages_ = [(s_.upper_kw, s_.chillers) for s_ in plan]
            rows = []
            for k in DISTRIBUTIONS:
                got = dispatch(load, stages_, mach, k)
                row = {"方式": k}
                for n in names:
                    kw = got.get(n, 0.0)
                    row[n] = f"{kw:,.0f} kW（PLR {kw / mach[n].cap_kw:.2f}）" if kw > 1e-6 else "不開"
                short = load - sum(got.values())
                row["供冷不足"] = f"{short:,.0f} kW" if short > 1 else "—"
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("用額定能力計算（實際能力會隨冷卻水溫變）。負載率低於最低負載率時，EnergyPlus 會算成開開停停。"
                       "第一層的負載區間也一起算進去了。")
            xs = [total * 1.1 * i / 100 for i in range(101)]
            fig = plots.go.Figure()
            for n in names:
                fig.add_trace(plots.go.Scatter(x=xs, y=[dispatch(x, stages_, mach, op.distribution)[n] / mach[n].cap_kw for x in xs],
                                               name=n, mode="lines"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="冰水迴路負載 kW",
                              yaxis_title="負載率 PLR", title=f"{op.distribution}：負載從 0 到總能力時，每台冰機的負載率")
            st.plotly_chart(fig, width="stretch", key="op_plr")

    st.subheader("外氣低溫停機")
    op.oa_lockout_c = st.columns(4)[0].number_input("外氣溫度低於幾 °C 時冰水系統停機", value=float(op.oa_lockout_c),
                                                     min_value=-50.0, max_value=30.0, step=0.1, format="%.1f", key=K("oa_lock"))
    st.caption("外氣乾球溫度低於這個值時，整個冰水迴路（冰機、冰水泵）停機；回到這個溫度以上再依運轉時間開機。"
               "預設 12.7°C 是海科館控制程序（外氣升到 12.7°C 才開主機）。不想用這個功能就設很低（例如 −30°C）。"
               "寫成冰水迴路的 AvailabilityManager:LowTemperatureTurnOff，排在可用性清單最前面。")

# ====================================================================== 5 排程與溫度
elif page == PAGES[5]:
    st.header("5　排程與溫度")
    sch = cfg.schedules
    st.caption("這一頁的設定會取代建築檔原本的時間表。每一區都可以取消勾選「由系統設定」，改成沿用建築檔原本的設定。")

    st.subheader("四季")
    cs_ = st.columns(4)
    for i, k in enumerate(["春", "夏", "秋", "冬"]):
        sch.season_start[k] = cs_[i].selectbox(f"{k}季從幾月開始", list(range(1, 13)), index=sch.season_start[k] - 1, key=K(f"ss_{k}"))
    som = season_of_month(sch)
    st.caption("　".join(f"{k}：{'、'.join(str(m) for m in range(1, 13) if som[m] == k) or '（沒有月份）'} 月" for k in ["春", "夏", "秋", "冬"]))

    st.subheader("冰水出水溫度")
    lo, hi = chw_valid_range(cfg)
    if lo > hi:
        st.error(f"各冰機曲線的冰水出水溫度有效範圍沒有交集（{lo:g}～{hi:g}°C），請回步驟 3-1 調整。")
    else:
        st.caption(f"每一季固定一個出水溫度，冰水迴路上所有設定溫度都改用這裡的值。出水溫度限制在 {lo:g}～{hi:g}°C："
                   "所有冰機曲線「冰水出水溫度有效範圍」的交集（步驟 3-1）。超出這個範圍，EnergyPlus 會把溫度卡在邊界計算，效率會失真。")
        sch.chw_mode = "fixed"
        cs_ = st.columns(4)
        for i, k in enumerate(["春", "夏", "秋", "冬"]):
            v = min(max(float(sch.chw_setpoint[k]), lo), hi)
            sch.chw_setpoint[k] = cs_[i].number_input(f"{k}季 °C", min_value=float(lo), max_value=float(hi), value=v, step=0.5,
                                                      key=K(f"chw_{k}"))

    st.subheader("空調箱送風溫度")
    sch.apply_sat = st.checkbox("由系統設定", value=sch.apply_sat, key=K("sat_apply"), help=N.STEP5["sat_apply"])
    if sch.apply_sat:
        sch.supply_air_c = st.columns(4)[0].number_input("送風溫度 °C（全年固定）", min_value=8.0, max_value=20.0,
                                                         value=float(sch.supply_air_c), step=0.1, format="%.1f", key=K("sat_c"))
        st.caption(N.STEP5["sat"])
        chw_hi_ = max(sch.chw_setpoint.values())
        st.caption(f"例如冰水 {chw_hi_:g}°C 時，盤管出風大約能冷到 {chw_hi_ + 3:g}～{chw_hi_ + 6:g}°C；"
                   f"冰水 10°C 時大約只能到 13～16°C，做不到 {sch.supply_air_c:g}°C 時實際送風溫度會自然浮高。")
    else:
        st.caption("沿用建築檔原本的送風溫度控制。")

    st.subheader("室內舒適溫度")
    sch.apply_zone, sch.heating = True, True
    st.caption("建築檔裡所有恆溫器都改用這裡的值。冷氣溫度：室溫高於這個溫度時開冷氣。")
    cs_ = st.columns(4)
    for i, k in enumerate(["春", "夏", "秋", "冬"]):
        sch.zone_cooling[k] = cs_[i].number_input(f"{k}季冷氣 °C", min_value=18.0, max_value=32.0, value=float(sch.zone_cooling[k]),
                                                  step=0.5, key=K(f"zc_{k}"))
    sch.heating_on_c = st.columns(4)[0].number_input("暖氣開啟溫度 °C", min_value=0.0, max_value=26.0,
                                                     value=float(sch.heating_on_c), step=0.5, key=K("heat_c"))
    st.caption("室溫低於這個溫度時開暖氣，全年同一個值。不想開暖氣的話，設很低就好（例如 5°C），室溫幾乎不會低到這裡。")

    st.subheader("運轉時間")
    st.caption("每一列填開機、關機的整點時間（0～24）。開 0、關 24 是全天；開跟關填一樣是整天不開。"
               "取消「由系統設定」的列，沿用建築檔原本的設定。"
               "「盤管」這列同時套用到冰水盤管、風機盤管、空調箱（AirLoopHVAC）、送風機與末端風箱："
               "送風機和末端風箱也有自己的可用時間表，只改盤管的話，空調箱還是會被建築檔原本比較短的時間擋住。")
    src_key = TK("sched_src")
    if src_key not in ss:
        ss[src_key] = pd.DataFrame([{"設備": GROUPS[g], "由系統設定": sch.groups[g].apply,
                                     **{f"{DAYS[d]}開": getattr(sch.groups[g], d).start if getattr(sch.groups[g], d).on else 0
                                        for d in DAYS},
                                     **{f"{DAYS[d]}關": getattr(sch.groups[g], d).end if getattr(sch.groups[g], d).on else 0
                                        for d in DAYS}} for g in GROUPS])[
            ["設備", "由系統設定"] + [f"{DAYS[d]}{x}" for d in DAYS for x in ("開", "關")]]
    hour_col = st.column_config.NumberColumn(min_value=0, max_value=24, step=1, width="small")
    ed_ = st.data_editor(ss[src_key], hide_index=True, disabled=["設備"], key=TK("sched_ed"), width="stretch",
                         column_config={**{f"{DAYS[d]}{x}": hour_col for d in DAYS for x in ("開", "關")},
                                        "由系統設定": st.column_config.CheckboxColumn()})
    for g, row in zip(GROUPS, ed_.to_dict("records")):
        og = sch.groups[g]
        og.apply = bool(row["由系統設定"])
        for d in DAYS:
            a, b = int(row[f"{DAYS[d]}開"] or 0), int(row[f"{DAYS[d]}關"] or 0)
            setattr(og, d, DayPlan(on=b > a, start=a, end=b))
    for g in GROUPS:
        st.caption(f"{GROUPS[g]}：" + (describe_plan(sch.groups[g]) if sch.groups[g].apply else "沿用建築檔原本的設定"))

# ====================================================================== 6 泵浦與冷卻水塔
elif page == PAGES[6]:
    st.header("6　泵浦與冷卻水塔")
    doc = working_doc()
    if doc is None or not cfg.chiller_object:
        st.warning("請先在步驟 0 載入建築檔並選冰機。")
        st.stop()
    topo = analyze(doc, cfg.chiller_object)
    sys_keys = list(PUMP_SYSTEMS)
    pick_sys = st.radio("泵浦系統", sys_keys, index=sys_keys.index(cfg.pump_system) if cfg.pump_system in sys_keys else 0,
                        format_func=lambda k: PUMP_SYSTEMS[k], key=K("pump_sys"), help=N.PUMP["system"])
    if pick_sys != cfg.pump_system:
        cfg.pump_system = pick_sys
        cfg.pumps = default_pumps(cfg, doc, topo)
        bump()
        st.rerun()
    ps_mode = cfg.pump_system == "primary_secondary"
    if not cfg.pumps or any(p.max_flow_m3s == 0 for p in cfg.pumps):
        cfg.pumps = default_pumps(cfg, doc, topo)
        bump()
    if ps_mode:
        st.caption("一次／二次泵（海科館的接法）：  \n"
                   "Ø 一次冰水泵、冷卻水泵：每台冰機各一台，定頻，跟著冰機開關。  \n"
                   "Ø 二次冰水泵：變頻，依建築需要的水量把冰水送出去。  \n"
                   "Ø 兩邊水量不一樣時，多出來的水從旁通管繞回去。  \n"
                   "產生 IDF 時系統會自動接好這些泵浦，不用另外設定。  \n"
                   "**注意：EnergyPlus 裡只模擬一次泵；二次泵不放進模擬，耗電用公式算，盤管的冰水量由盤管自己決定。**")
        st.subheader("每台冰機的一次冰水泵、冷卻水泵")
        st.caption("只要填揚程。水量直接用步驟 1 的冰水量、冷卻水量；耗電由系統自動算（水量 × 揚程 × 9.79 ÷ 泵浦總效率），"
                   "不用填。設備表上的馬達 kW 是額定值，實際耗電通常比較低，所以不直接用。預設揚程是海科館泵浦設備表："
                   "200RT 用 CHP-D4～D5 10 m、CWP-D4～D5 17.2 m；500RT 是 CHP-D1～D3 12.7 m、CWP-D1～D3 19.1 m。")
        src_key = TK("unit_pumps_src")
        if src_key not in ss:
            ss[src_key] = pd.DataFrame([dict(name=u.name, chw_lpm=u.user.chw_lpm, chp_head_m=u.chp_head_m,
                                             cw_lpm=u.user.cw_lpm, cwp_head_m=u.cwp_head_m) for u in cfg.units])
        ed_pumps = st.data_editor(
            ss[src_key], key=TK("unit_pumps"), width="stretch", num_rows="fixed", disabled=["name", "chw_lpm", "cw_lpm"],
            column_config={
                "name": st.column_config.TextColumn("冰機"),
                "chw_lpm": st.column_config.NumberColumn("冰水量 LPM（步驟 1）", format="%.0f"),
                "chp_head_m": st.column_config.NumberColumn("一次冰水泵揚程 m", min_value=0.0, format="%.1f"),
                "cw_lpm": st.column_config.NumberColumn("冷卻水量 LPM（步驟 1）", format="%.0f"),
                "cwp_head_m": st.column_config.NumberColumn("冷卻水泵揚程 m", min_value=0.0, format="%.1f"),
            })
        for u, r in zip(cfg.units, ed_pumps.to_dict("records")):
            u.chp_head_m = float(r["chp_head_m"]) if pd.notna(r["chp_head_m"]) else 0.0
            u.cwp_head_m = float(r["cwp_head_m"]) if pd.notna(r["cwp_head_m"]) else 0.0
        st.caption("耗電（自動算，不用填）")
        st.dataframe(pd.DataFrame([{
            "冰機": u.name,
            "一次冰水泵耗電 kW": round(pump_power_w(u.user.chw_m3s, u.chp_head_m, cfg.pump_eff) / 1000, 2),
            "冷卻水泵耗電 kW": round(pump_power_w(u.user.cw_m3s, u.cwp_head_m, cfg.pump_eff) / 1000, 2)} for u in cfg.units]),
            hide_index=True, width="stretch")
    else:
        st.caption("冰水泵、冷卻水泵都用「共用泵浦」：所有冰機共用迴路上的一台泵浦，最大流量 = 步驟 1 所有冰機水量的加總。")
    cfg.pump_eff = st.number_input("泵浦總效率（泵浦效率 × 馬達效率）", value=float(cfg.pump_eff), min_value=0.1, max_value=1.0,
                                   step=0.01, key=K("pump_eff"), help=N.PUMP["total_eff"])
    cols = st.columns(2)
    for col, ps in zip(cols, cfg.pumps):
        role = ("二次冰水泵" if ps_mode else "冰水泵") if ps.role == "chw" else "冷卻水泵"
        with col:
            st.subheader(role)
            loop_ = topo.chw_loop if ps.role == "chw" else topo.cw_loop
            found_ = [c.name for c in loop_.pumps()] if loop_ else []
            ps.object_name = found_[0] if found_ else ""          # 依管路自動找，不讓使用者選
            loop_name_ = "冰水迴路" if ps.role == "chw" else "冷卻水迴路"
            if not ps.object_name:
                st.error(f"建築檔的{loop_name_}供應端找不到泵浦，這台泵浦沒辦法設定。請換一個有{loop_name_}泵浦的建築檔。")
                continue
            st.markdown(f"**建築檔裡的泵浦**：{ps.object_name}")
            st.caption(f"系統依管路自動找到{loop_name_}上的泵浦，不用選。" +
                       ("產生 IDF 時它會移到需求端，變成二次冰水泵。" if ps_mode and ps.role == "chw" else ""))
            if len(found_) > 1:
                st.warning(f"{loop_name_}供應端有 {len(found_)} 台泵浦，只會修改 {found_[0]}；"
                           f"{'、'.join(found_[1:])} 維持建築檔原本的設定。")
            obj = doc.find_by_name(ps.object_name, PUMP_TYPES)
            st.caption(f"目前型式：{obj.type if obj else '?'}")
            if ps_mode and ps.role == "cw":
                eff = next(p for p in effective_pumps(cfg) if p.role == "cw")
                st.caption("這裡沒有要填的：冷卻水泵是每台冰機各一台的定頻泵浦，唯一要填的揚程已經在上面每台冰機的表格填了，"
                           "其他設定由系統依定頻泵浦的特性決定。")
                st.markdown(f"- 最大流量 **{eff.max_flow_m3s / LPM_TO_M3S:,.0f} LPM**（各台冷卻水量加總）\n"
                            f"- 揚程 **{eff.head_m:g} m**（各台依水量加權平均）\n"
                            f"- 設計耗電 **{eff.power_w / 1000:.1f} kW**（各台冷卻水泵耗電加總）\n"
                            "- 耗電跟流量成正比（一次方）、最低流量 0、Intermittent")
                st.caption("為什麼這樣設：EnergyPlus 的冷凝器接在冷卻水迴路的需求端，沒辦法每台冰機各掛一台泵浦，"
                           "所以合併成一台。開幾台冰機，流量就是那幾台的冷卻水量，耗電約等於那幾台定頻冷卻水泵相加；"
                           "定頻泵浦不會降轉速，所以不需要耗電曲線和最低流量。")
                continue
            if ps_mode and ps.role == "chw":
                ps.speed = "variable"
                st.info("二次冰水泵不放進 EnergyPlus 模擬，耗電用公式算：  \n"
                        "Ø 流量 = 所有盤管的冰水量加總（盤管自己決定要多少水）  \n"
                        "Ø 流量比例 = 流量 ÷ 最大流量，低於最低流量比例時用最低流量比例  \n"
                        "Ø 耗電 = 設計耗電 × 耗電曲線（流量比例）  \n"
                        "結果在輸出變數 Secondary Chilled Water Pump Electricity Rate，也記進 Pumps 電表。")
                st.caption("為什麼不放進模擬：EnergyPlus 的一次／二次泵（CommonPipe）會把二次泵的流量硬塞給盤管節點，"
                           "盤管水側用很大的流量乘上溫差，熱量會多算好幾倍；冬天二次泵常打到最大流量、盤管只需要一點冷量時特別嚴重。")
            else:
                ps.speed = "variable" if st.radio("定頻／變頻", ["變頻（Pump:VariableSpeed）", "定頻（Pump:ConstantSpeed）"],
                                                  index=0 if ps.speed == "variable" else 1, key=K(f"{ps.role}_sp"),
                                                  horizontal=True, help=N.PUMP["speed"]).startswith("變頻") else "constant"
            if ps.role == "chw" and ps_mode:
                st.caption("最大流量 = 步驟 1 各台冰水量加總；預設揚程 33.4 m 是海科館 SCP-D1～D5。")
            elif ps.role == "chw":
                st.caption("所有冰機的 Chiller Flow Mode 會跟著設成 " +
                           ("LeavingSetpointModulated（冰水量跟著負載變）。" if ps.speed == "variable"
                            else "ConstantFlow（冰水量固定）。"))
            ps.max_flow_m3s = cfg.total_chw_m3s() if ps.role == "chw" else cfg.total_cw_m3s()
            st.metric("最大流量 LPM（步驟 1 各台加總）", f"{ps.max_flow_m3s / LPM_TO_M3S:,.0f}")
            ps.head_m = st.number_input("揚程 m（公尺水柱）", value=ps.head_m, min_value=0.0, step=1.0,
                                        key=K(f"{ps.role}_head"), help=N.PUMP["head"], placeholder="留空 = EnergyPlus 預設")
            eff_ps = effective_pumps(cfg)
            pw = next(p for p in eff_ps if p.role == ps.role).power_w
            st.caption((f"設計耗電（自動算）= {pw / 1000:.1f} kW" if pw else "設計耗電：沒填揚程，交給 EnergyPlus 自動算") +
                       "。水量 × 揚程 × 9.79 ÷ 泵浦總效率。")
            if not (ps_mode and ps.role == "chw"):          # 公式算的二次泵用不到這三個 EnergyPlus 欄位
                c2 = st.columns(2)
                ps.motor_eff = c2[0].number_input("馬達效率", value=float(ps.motor_eff), min_value=0.1, max_value=1.0,
                                                  step=0.01, key=K(f"{ps.role}_eff"), help=N.PUMP["eff"])
                ps.frac_to_fluid = c2[1].number_input("損失熱進水比例", value=float(ps.frac_to_fluid), min_value=0.0,
                                                      max_value=1.0, step=0.05, key=K(f"{ps.role}_ff"), help=N.PUMP["frac_fluid"])
                cts = list(N.CONTROL_TYPES)
                ps.control_type = st.selectbox("Pump Control Type", cts, index=cts.index(ps.control_type),
                                               format_func=lambda k: N.CONTROL_TYPES[k], key=K(f"{ps.role}_ct"))
            if ps.speed == "variable":
                orders = list(N.CURVE_ORDERS)
                ps.curve_order = st.selectbox("耗電曲線（流量變小時耗電怎麼降）", orders,
                                              index=orders.index(ps.curve_order) if ps.curve_order in orders else 2,
                                              format_func=lambda k: N.CURVE_ORDERS[k], key=K(f"{ps.role}_co"),
                                              help=N.PUMP["curve"])
                if ps.curve_order == "custom":
                    cc = st.columns(4)
                    ps.custom_coeffs = [cc[i].number_input(f"C{i + 1}", value=float(ps.custom_coeffs[i]), step=0.01,
                                                           format="%.4f", key=K(f"{ps.role}_c{i}")) for i in range(4)]
                st.caption("耗電比例 = C1 + C2·流量比 + C3·流量比² + C4·流量比³　目前：" +
                           "、".join(f"{v:g}" for v in ps.coeffs))
                ps.min_flow_frac = st.number_input("最低流量比例（0～1）", value=float(ps.min_flow_frac), min_value=0.0,
                                                   max_value=1.0, step=0.05, key=K(f"{ps.role}_mf"), help=N.PUMP["min_flow"])
                st.plotly_chart(plots.pump_curve(ps.coeffs), width="stretch", key=f"pc_{ps.role}")

    st.subheader("冷卻水塔（照設備表）")
    st.caption("填冷卻水塔設備表。產生 IDF 時，所有冷卻水塔合併成一座變頻冷卻水塔（CoolingTower:VariableSpeed:Merkel）："
               "水量、風扇耗電、風扇數用下表加總，設計濕球、進出水溫度照設備表，冷卻水塔的 UA 由 EnergyPlus 依這組設計條件算出來。"
               "預設值是海科館的設備表（CT-D1、CT-D2、CT-D3），換案場時改成新案場的設備表。")
    tw_spec = cfg.towers
    d0 = fresh_doc()
    t0 = analyze(d0, cfg.chiller_object)
    old_towers = t0.cw_loop.towers() if t0.cw_loop else []
    if old_towers:
        st.caption("建築檔原本的冷卻水塔：" + "、".join(f"{t.name}（{t.type}）" for t in old_towers) +
                   ("；第一座保留並換成變頻冷卻水塔，其他合併（移除）。" if len(old_towers) > 1 else "；換成變頻冷卻水塔。"))
    src_key = TK("tower_src")
    if src_key not in ss:
        ss[src_key] = pd.DataFrame([vars(r) for r in tw_spec.rows],
                                   columns=["name", "flow_lpm", "fan_kw", "fans"]).astype(
            {"flow_lpm": float, "fan_kw": float, "fans": int})
    st.caption("一座冷卻水塔一列（跟冰機、泵浦一樣）。設備表把同型號寫在一起時（例如「CT-D1～D2，2 台」），請拆成兩列。")
    edited = st.data_editor(
        ss[src_key], num_rows="dynamic", key=TK("tower_rows"), width="stretch",
        column_config={
            "name": st.column_config.TextColumn("編號／型號"),
            "flow_lpm": st.column_config.NumberColumn("水量 LPM", min_value=0.0, format="%.0f"),
            "fan_kw": st.column_config.NumberColumn("風扇耗電合計 kW", min_value=0.0, format="%.2f"),
            "fans": st.column_config.NumberColumn("風扇數", min_value=1, step=1),
        })
    tw_spec.rows = [TowerRow(name=str(r.get("name") or ""), count=1, flow_lpm=float(r["flow_lpm"] or 0),
                             fan_kw=float(r.get("fan_kw") or 0), fans=int(r.get("fans") or 1))
                    for r in edited.to_dict("records") if pd.notna(r.get("flow_lpm"))]
    c = st.columns(4)
    tw_spec.t_in = c[0].number_input("設計進水溫度 °C", value=float(tw_spec.t_in), step=0.5, key=K("tw_in"), help=N.TOWER["t_in"])
    tw_spec.t_out = c[1].number_input("設計出水溫度 °C", value=float(tw_spec.t_out), step=0.5, key=K("tw_out"), help=N.TOWER["t_out"])
    tw_spec.wetbulb = c[2].number_input("設計外氣濕球溫度 °C", value=float(tw_spec.wetbulb), step=0.1, format="%.1f",
                                        key=K("tw_wb"), help=N.TOWER["wetbulb"])
    tw_spec.min_air_ratio = c[3].number_input("風扇最低風量比例", value=float(tw_spec.min_air_ratio), min_value=0.05, max_value=1.0,
                                              step=0.05, key=K("tw_minair"), help=N.TOWER["min_air"])
    st.caption("這四個是設備表的「選型條件」：室外濕球 29°C 時，冷卻水塔要能把 37°C 的水冷到 32°C。"
               "EnergyPlus 用這組條件算出冷卻水塔有多大，不是運轉時的設定；運轉時冷卻水溫度怎麼控制看下面的「冷卻水出水溫度控制」。")
    appr = tw_spec.t_out - tw_spec.wetbulb
    msg = (f"合計 {tw_spec.total_count()} 座、水量 {tw_spec.total_flow_lpm():,.0f} LPM、風扇 {tw_spec.total_cells()} 個共 "
           f"{tw_spec.total_fan_kw():g} kW；接近溫度 = {tw_spec.t_out:g} − {tw_spec.wetbulb:g} = {appr:.1f}°C；"
           f"設計散熱量 {tw_spec.heat_rejection_kw():,.0f} kW（冰機冷卻水量合計 {sum(u.user.cw_lpm for u in cfg.units):,.0f} LPM）。")
    (st.error if appr <= 0 or tw_spec.t_in <= tw_spec.t_out else st.caption)(msg)
    epw = ss.settings.get("epw", "")
    sug = epw_design_wetbulb(epw, Path(epw).stat().st_mtime) if epw and Path(epw).exists() else None
    if sug:
        st.caption(f"參考：氣象檔 {Path(epw).name} 全年逐時濕球溫度只有 0.4% 的時數高於 {sug['wetbulb']:.1f}°C"
                   f"（ASHRAE 給冷卻水塔選用的設計濕球）。設備表有寫設計濕球的話，以設備表為準。")

    st.subheader("冷卻水出水溫度控制")
    st.markdown("**水塔出水溫度 ＝ 室外濕球溫度 ＋ 接近溫度，但不低於下限**")
    c = st.columns(4)
    tw_spec.cw_approach = c[0].number_input("接近溫度 °C", value=float(tw_spec.cw_approach), min_value=0.5, max_value=10.0,
                                            step=0.5, key=K("cw_appr"), help=N.TOWER["cw_approach"])
    tw_spec.cw_min = c[1].number_input("下限 °C", value=float(tw_spec.cw_min), min_value=5.0, max_value=35.0, step=0.5,
                                       key=K("cw_min"), help=N.TOWER["cw_min"])
    st.caption(f"例如室外濕球 24°C → 出水溫度 {max(24 + tw_spec.cw_approach, tw_spec.cw_min):g}°C；"
               f"濕球 15°C → {max(15 + tw_spec.cw_approach, tw_spec.cw_min):g}°C（被下限擋住）。"
               "寫成冷卻水迴路的 SetpointManager:FollowOutdoorAirTemperature（OutdoorAirWetBulb），"
               "建築檔原本冷卻水迴路的設定溫度控制會被取代。冷卻水塔做不到時（太熱），出水溫度會比設定高。")
    sync_cw_op_range()
    st.caption("檢查曲線有效範圍用的冷卻水進水溫度範圍（步驟 1 的操作範圍）也跟著這裡算：" + cw_op_range_text())

    st.subheader("建築檔一致性")
    cfg.fixes.fix_loop_max_flow = st.checkbox("迴路最大流量小於泵浦流量時，自動調整成泵浦流量（建議）",
                                              value=cfg.fixes.fix_loop_max_flow, key=K("fx1"))

# ====================================================================== 5 檢查
elif page == PAGES[7]:
    st.header("7　檢查")
    res = build_current()
    if res["error"]:
        st.error(res["error"])
        st.stop()
    tab1, tab2 = st.tabs(["數值檢查（跑模擬前）", "模擬檢查（EnergyPlus）"])
    with tab1:
        building_load_section(res)
        st.divider()
        show_checks(all_checks(res), key="chk_all")
    with tab2:
        ok, msg = eplus_ok(ss.settings.get("eplus_dir", ""))
        epw = ss.settings.get("epw", "")
        if not ok:
            st.warning(f"不能跑模擬：{msg}（步驟 0 設定 EnergyPlus 安裝目錄）")
        elif not epw:
            st.warning("不能跑模擬：還沒選氣象檔（步驟 0）。")
        else:
            st.caption("系統會另存一份檢查用 IDF：把模擬控制改成「跑氣象檔」、只保留一段模擬期間，其他內容跟要輸出的 IDF 完全一樣。"
                       "模擬在獨立的 process 執行，用 EnergyPlus Python API 每個時間步記錄冰機與泵浦的輸出。")
            presets = {"夏季一週（7/1～7/7）": (7, 1, 7, 7), "七月整月": (7, 1, 7, 31), "全年": (1, 1, 12, 31), "自訂": None}
            pk = st.radio("模擬期間", list(presets), horizontal=True)
            period = presets[pk]
            if period is None:
                c = st.columns(4)
                period = (c[0].number_input("起 月", 1, 12, 7), c[1].number_input("起 日", 1, 31, 1),
                          c[2].number_input("迄 月", 1, 12, 7), c[3].number_input("迄 日", 1, 31, 7))
            if st.button("▶ 執行模擬檢查", type="primary"):
                topo = res["topo"]
                pumps, towers, nodes = check_inputs_for_topology(topo)
                chs = []
                for u_ in cfg.units:
                    ch = res["doc"].find_by_name(u_.name, CHILLER_TYPES)
                    chs.append((u_.name, res["doc"].get_field(ch, "Chilled Water Outlet Node Name") if ch is not None else ""))
                bar = st.progress(0, text="EnergyPlus 模擬中…")
                sim = run_check(ss.settings["eplus_dir"], res["doc"].render(), get_idd(), epw, tuple(int(x) for x in period),
                                chs, pumps, towers, nodes, Path(ss.settings.get("work_dir") or APP_DIR / "runs"),
                                on_progress=lambda p: bar.progress(min(max(p, 0), 100) / 100, text=f"EnergyPlus 模擬中… {p}%"))
                bar.empty()
                ss.sim = {"result": sim, "pumps": pumps, "cfg": copy.deepcopy(cfg), "cs_map": res["cs_map"],
                          "chillers": [n for n, _ in chs]}
            if ss.sim:
                sim = ss.sim["result"]
                (st.success if sim.ok else st.error)(sim.message)
                st.caption(f"輸出資料夾：{sim.out_dir}")
                kw = ss.sim["chillers"] + ss.sim["pumps"] + [c_ for n in ss.sim["chillers"] for c_ in curve_names(n).values()]
                er = parse_err(sim.err_path, kw)
                c = st.columns(4)
                c[0].metric("完成", "是" if er.completed else "否")
                c[1].metric("Warning", er.warnings)
                c[2].metric("Severe", er.severe)
                c[3].metric("Fatal", er.fatal)
                err_checks = []
                err_checks.append(Check("pass" if er.completed and er.severe == 0 and er.fatal == 0 else "fail", "err 檔",
                                        ".err 檔沒有 Severe / Fatal", f"Severe {er.severe}、Fatal {er.fatal}"))
                ref_warn = [x for x in er.relevant if "reference conditions" in x.lower() or "not equal to 1" in x.lower()]
                err_checks.append(Check("pass" if not ref_warn else "fail", "err 檔", "沒有「曲線在參考條件不等於 1」的警告",
                                        "沒有" if not ref_warn else f"{len(ref_warn)} 則"))
                if sim.meta.get("missing_variables"):
                    err_checks.append(Check("info", "err 檔", "這個 EnergyPlus 版本沒有的輸出變數",
                                            "、".join(sim.meta["missing_variables"])))
                if er.severe_lines:
                    with st.expander("Severe / Fatal 訊息"):
                        st.code("\n\n".join(er.severe_lines[:30]))
                if er.relevant:
                    with st.expander(f"跟冰機、泵浦、曲線有關的警告（{len(er.relevant)} 則）"):
                        st.code("\n\n".join(er.relevant[:50]))
                if sim.csv_path.exists():
                    df = load_timeseries(sim.csv_path)
                    ana = analyze_sim(df, ss.sim["cfg"], ss.sim["cs_map"], ss.sim["pumps"], ss.sim["chillers"])
                    show_checks(err_checks + ana["checks"], key="chk_sim")
                    per = {k: v for k, v in ana["stats"].items() if k in ana["on"]}
                    if per:
                        st.dataframe(pd.DataFrame.from_dict(per, orient="index").rename_axis("冰機").reset_index(),
                                     hide_index=True, width="stretch")
                    if ana["on"]:
                        who = st.selectbox("看哪一台冰機的圖", list(ana["on"]), key="sim_pick") if len(ana["on"]) > 1 \
                            else list(ana["on"])[0]
                        on = ana["on"][who]
                        rg = next((u_.ranges for u_ in ss.sim["cfg"].units if u_.name == who), cfg.ranges)
                        if len(on):
                            g1, g2 = st.columns(2)
                            g1.plotly_chart(plots.sim_cop_scatter(on), width="stretch", key=f"g1_{who}")
                            if "my_power_w" in on:
                                g2.plotly_chart(plots.sim_handcheck(on), width="stretch", key=f"g2_{who}")
                            g3, g4 = st.columns(2)
                            g3.plotly_chart(plots.sim_tcond_hist(on, rg.tcond_min, rg.tcond_max), width="stretch", key=f"g3_{who}")
                            g4.plotly_chart(plots.sim_timeseries(on), width="stretch", key=f"g4_{who}")
                        st.download_button("下載時間步資料（CSV）", sim.csv_path.read_bytes(), file_name="timeseries.csv")
                else:
                    show_checks(err_checks, key="chk_sim_err")
                if sim.stdout.strip():
                    with st.expander("模擬程式輸出訊息"):
                        st.code(sim.stdout[-5000:])

# ====================================================================== 8 輸出
elif page == PAGES[8]:
    st.header("8　輸出 IDF")
    res = build_current()
    if res["error"]:
        st.error(res["error"])
        st.stop()
    checks = all_checks(res)
    s = summarize(checks)
    if s["fail"]:
        st.error(f"數值檢查還有 {s['fail']} 項要修正（步驟 7），IDF 仍可下載，但 EnergyPlus 可能會報錯或結果不可信。")
    elif s["warn"]:
        st.warning(f"數值檢查有 {s['warn']} 項要注意（步驟 7）。")
    else:
        st.success("數值檢查全部通過。")
    if ss.sim and ss.sim["result"].ok:
        st.info("已經跑過模擬檢查；如果之後又改了設定，建議重跑一次。")
    text = res["doc"].render()
    base = Path(ss.building_label).stem if ss.building_label else "building"
    model = (cfg.user.model_name or "chiller").replace(" ", "_")
    st.download_button("⬇ 下載 IDF", text.encode("utf-8"), file_name=f"{base}_{model}.idf", mime="text/plain",
                       type="primary")
    st.download_button("下載設定（JSON，下次可以直接載入）", cfg.to_json().encode("utf-8"),
                       file_name=f"{model}_設定.json", mime="application/json")
    st.subheader("這次改了哪些地方")
    st.dataframe(pd.DataFrame([{"物件型式": c.object_type, "物件名稱": c.object_name, "欄位": c.field,
                                "原值": c.old, "新值": c.new, "說明": c.note} for c in res["changes"]]),
                 hide_index=True, width="stretch", height=min(35 * (len(res["changes"]) + 1) + 3, 900))
    with st.expander("預覽 IDF 裡的冰機、曲線與運轉策略"):
        doc = res["doc"]
        objs = []
        for u_ in cfg.units:
            objs.append(doc.find_by_name(u_.name, CHILLER_TYPES))
            for n in curve_names(u_.name).values():
                tn = table_object_names(n)
                objs.append(doc.find_by_name(tn["var"], ["Table:IndependentVariable"]))
                objs.append(doc.find_by_name(tn["list"], ["Table:IndependentVariableList"]))
                objs.append(doc.find_by_name(n, ["Curve:Biquadratic", "Curve:Quadratic", "Curve:Cubic", "Table:Lookup"]))
        objs += [o for o in doc.all("PlantEquipmentOperation:CoolingLoad", "PlantEquipmentList",
                                    "AvailabilityManager:LowTemperatureTurnOff", "SetpointManager:FollowOutdoorAirTemperature",
                                    "CoolingTower:VariableSpeed:Merkel", "Pump:ConstantSpeed", "Pipe:Adiabatic",
                                    "SetpointManager:Scheduled", "EnergyManagementSystem:Program")
                 if o.name.startswith(("冰機建置系統", "CIB_Sec")) or o.type.lower() == "coolingtower:variablespeed:merkel"
                 or (o.tag or "").startswith("冰機建置系統：空調箱送風溫度")]
        for p in effective_pumps(cfg):
            if p.object_name:
                objs.append(doc.find_by_name(p.object_name, PUMP_TYPES))
        st.code("\n".join(doc.format_object(o) for o in objs if o is not None), language="text")
