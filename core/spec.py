"""
使用者在步驟一輸入的冰機資料（送審資料），以及步驟三、四要寫進 IDF 的設定。
全部用 dataclass 存，方便存成 JSON（下次可以直接載入，不用重打）。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from .curves import IPLVPoint

M_AQ_TO_PA = 9806.65          # 1 公尺水柱 = 9806.65 Pa
LPM_TO_M3S = 1 / 60000.0      # 1 L/min = 1/60000 m³/s
RT_TO_KW = 3.516              # 1 冷凍噸 = 3.516 kW（CNS 12575 3.10）


@dataclass
class UserChiller:
    """步驟一：從送審資料抄下來的冰機資訊。"""
    model_name: str = ""
    cooling_type: str = "水冷式"          # 水冷式 / 氣冷式（EnergyPlus 範例冰機只有水冷式）
    compressor: str = "Centrifugal"       # Centrifugal / Screw / Scroll / Reciprocating
    unloading: str = "VSD"                # VSD / Vanes / Valve / None
    motor: str = "半密閉"                  # 半密閉 / 全密閉 / 開放式
    heat_to_condenser: float = 0.95       # 開放式馬達：壓縮機耗電排進冷卻水的比例（0～1）；半密閉、全密閉固定 1
    cap_kw: float = 0.0                   # 額定冷凍能力
    power_kw: float = 0.0                 # 額定耗電
    chw_return: float = 12.0              # 冰水回水（進冰機）溫度
    chw_supply: float = 7.0               # 冰水出水溫度（= 參考條件）
    cw_in: float = 30.0                   # 冷卻水進水溫度（= 參考條件）
    cw_out: float = 35.0                  # 冷卻水出水溫度
    chw_lpm: float = 0.0                  # 冰水量
    cw_lpm: float = 0.0                   # 冷卻水量
    evap_dp_maq: float = 0.0              # 冰水器水側壓降
    cond_dp_maq: float = 0.0              # 冷凝器水側壓降
    evap_fouling: float = 0.018           # 冰水器污垢係數 m²°C/kW（只記錄，E+ 沒有欄位）
    cond_fouling: float = 0.044           # 冷凝器污垢係數
    control: str = "出水控制"              # 出水控制 / 回水控制
    iplv: List[dict] = field(default_factory=list)   # [{label, load_pct, cap_kw, power_kw, tchw, tcond}]
    # 模擬時預計會跑到的範圍（拿來檢查範例曲線的有效範圍夠不夠）
    op_tchw_min: float = 6.0
    op_tchw_max: float = 10.0
    op_tcond_min: float = 21.0          # 冷卻水的兩個值由系統自動算（ProjectConfig.sync_cw_op_range）
    op_tcond_max: float = 32.0
    # 選填：原廠提供的最低負載與最低流量
    min_unload_hint: Optional[float] = None
    min_chw_flow_frac: Optional[float] = None
    min_cw_flow_frac: Optional[float] = None
    note: str = ""

    @property
    def cop(self) -> float:
        return self.cap_kw / self.power_kw if self.power_kw else 0.0

    @property
    def rt(self) -> float:
        return self.cap_kw / RT_TO_KW if self.cap_kw else 0.0

    @property
    def chw_m3s(self) -> float:
        return self.chw_lpm * LPM_TO_M3S

    @property
    def cw_m3s(self) -> float:
        return self.cw_lpm * LPM_TO_M3S

    def iplv_points(self) -> List[IPLVPoint]:
        pts = []
        for i, r in enumerate(self.iplv):
            try:
                pts.append(IPLVPoint(label=str(r.get("label") or f"點{i + 1}"), load_pct=float(r["load_pct"]),
                                     cap_kw=float(r["cap_kw"]), power_kw=float(r["power_kw"]),
                                     tchw=float(r["tchw"]), tcond=float(r["tcond"])))
            except (KeyError, TypeError, ValueError):
                continue
        return pts


@dataclass
class CurveRanges:
    """步驟三之一：曲線有效範圍（使用者可以修改）。"""
    tchw_min: float = 4.44
    tchw_max: float = 10.0
    tcond_min: float = 12.78
    tcond_max: float = 32.22


@dataclass
class ChillerFields:
    """步驟三之二（A）與 D：直接寫進 Chiller:Electric:EIR 的欄位。"""
    ref_cap_w: float = 0.0
    ref_cop: float = 0.0
    ref_tchw: float = 7.0
    ref_tcond: float = 30.0
    chw_flow_m3s: float = 0.0
    cw_flow_m3s: float = 0.0
    frac_to_condenser: float = 1.0
    chw_lower_limit: float = 2.0
    flow_mode: str = "LeavingSetpointModulated"
    min_plr: float = 0.15                 # 預設 0.15（可以修改）；原廠有提供最低負載時改成原廠的值
    max_plr: float = 1.0
    opt_plr: float = 1.0
    min_unload: float = 0.15
    eirfplr_degree: int = 2               # 舊欄位（3 = 三次式、2 = 二次式、1 = 查表），保留讓舊的 JSON 能載入
    eirfplr_form: str = "cubic"           # 系統選的 EIRFPLR 形式：cubic / table / quadratic
    force_full_load: bool = True
    eirfplr_xmin: Optional[float] = None
    eirfplr_xmax: Optional[float] = 1.0


@dataclass
class PumpSettings:
    """步驟四：一台泵浦的設定。"""
    role: str = "chw"                     # chw = 冰水泵、cw = 冷卻水泵
    object_name: str = ""                 # 建築 IDF 裡要修改的泵浦名稱
    speed: str = "variable"               # variable = 變頻（Pump:VariableSpeed）、constant = 定頻
    max_flow_m3s: float = 0.0
    head_m: Optional[float] = None        # 揚程（公尺水柱）；None 表示沿用 EnergyPlus 預設 179352 Pa
    power_w: Optional[float] = None       # 設計耗電；None 表示 autosize
    motor_eff: float = 0.9
    frac_to_fluid: float = 0.0
    control_type: str = "Intermittent"
    curve_order: str = "cubic"            # linear / quadratic / cubic / custom
    custom_coeffs: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])
    min_flow_frac: float = 0.0

    @property
    def coeffs(self) -> List[float]:
        return {
            "linear": [0.0, 1.0, 0.0, 0.0],
            "quadratic": [0.0, 0.0, 1.0, 0.0],
            "cubic": [0.0, 0.0, 0.0, 1.0],
        }.get(self.curve_order, list(self.custom_coeffs))

    @property
    def head_pa(self) -> Optional[float]:
        return None if self.head_m is None else self.head_m * M_AQ_TO_PA


@dataclass
class BuildingFixes:
    """建築檔一致性的選擇性修正（不屬於冰機本身，但不改的話模擬檢查會失真）。"""
    fix_loop_max_flow: bool = True
    scale_cooling_tower: bool = False     # 舊版設定（已改成冷卻水塔 autosize），保留讓舊的 JSON 能載入
    remove_other_chillers: bool = True    # 舊版設定，保留讓舊的 JSON 能載入
    autosize_tower: bool = True           # 冷卻水塔改成一座並 autosize（依冷卻水迴路的總水量）
    tower_wetbulb_c: Optional[float] = None   # 冷卻水塔 autosize 用的設計濕球溫度；None = 沿用建築檔（沒有就是 EnergyPlus 預設 25.6°C）
    tower_min_approach_c: float = 3.0         # 防呆：接近溫度（冷卻水出水 − 設計濕球）小於這個值時，自動調低設計濕球


@dataclass
class ChillerUnit:
    """一台使用者冰機：名稱、送審資料、選的範例冰機、曲線範圍與 IDF 欄位。"""
    name: str = ""
    user: UserChiller = field(default_factory=lambda: preset_lmw200afv())   # 新冰機先帶入中興電工 LMW-200AFV 送審資料
    example_name: str = ""
    ranges: CurveRanges = field(default_factory=CurveRanges)
    fields: ChillerFields = field(default_factory=ChillerFields)
    chp_head_m: float = 10.0       # 這台冰機的一次冰水泵揚程（m）；水量 = 步驟 1 的冰水量。預設：海科館 CHP-D4～D5
    cwp_head_m: float = 17.2       # 這台冰機的冷卻水泵揚程（m）；水量 = 步驟 1 的冷卻水量。預設：海科館 CWP-D4～D5


PUMP_SYSTEMS = {
    "primary_secondary": "一次／二次泵：每台冰機一台定速一次冰水泵、一台定速冷卻水泵，跟著冰機開關；二次冰水泵變頻送到建築（冰水泵耗電用公式算）",
    "single": "共用泵浦：冰水迴路、冷卻水迴路各一台泵浦，所有冰機共用",
}
RHO_G = 998.0 * 9.81     # 水的密度 × 重力加速度：揚程（m）× 這個 = 壓力（Pa）


def pump_power_w(flow_m3s: float, head_m: float, total_eff: float) -> float:
    """泵浦耗電 = 水量 × 揚程 × ρg ÷ 總效率（泵浦效率 × 馬達效率）。"""
    return flow_m3s * head_m * RHO_G / max(total_eff, 0.05)


DISTRIBUTIONS = ["SequentialUniformPLR", "SequentialLoad", "Optimal", "UniformLoad", "UniformPLR"]


@dataclass
class Stage:
    """運轉策略的一個負載區間：負載到 upper_kw 為止，開 chillers（依順序）。最後一個區間沒有上限。"""
    upper_kw: Optional[float] = None
    chillers: List[str] = field(default_factory=list)


@dataclass
class Operation:
    """多台冰機的運轉策略。"""
    distribution: str = "SequentialUniformPLR"       # 第二層：清單裡的冰機怎麼分負載
    use_stages: bool = False                         # 第一層：是否依負載區間指定開哪幾台
    order: List[str] = field(default_factory=list)   # 不分區間時，冰機的加機順序
    stages: List[Stage] = field(default_factory=list)
    oa_lockout_c: float = 12.7                       # 外氣乾球低於這個溫度時冰水系統停機（預設：海科館控制程序 12.7°C）


@dataclass
class TowerRow:
    """冷卻水塔設備表的一列 = 一座冷卻水塔（跟冰機、泵浦一樣一台一列）。"""
    name: str = ""
    count: int = 1                   # 座數：一列一座，固定 1（舊設定檔的「同型號幾座」載入時會拆成好幾列）
    flow_lpm: float = 0.0            # 每座設計水量 LPM
    fan_kw: float = 0.0              # 每座風扇耗電合計 kW
    fans: int = 1                    # 每座風扇數（EnergyPlus 的 cell 數）


def default_tower_rows() -> List[TowerRow]:
    """海科館冷卻水塔設備表（CT-D1、CT-D2、CT-D3），當作預設值。"""
    return [TowerRow("CT-D1", 1, 5920.0, 15.0, 2), TowerRow("CT-D2", 1, 5920.0, 15.0, 2), TowerRow("CT-D3", 1, 2468.0, 7.5, 1)]


def split_tower_rows(rows: List["TowerRow"]) -> List["TowerRow"]:
    """同一列寫好幾座的（舊設定檔）拆成一座一列。"""
    out = []
    for r in rows:
        n = int(r.count or 0)
        if n <= 1:
            out.append(TowerRow(r.name, 1, r.flow_lpm, r.fan_kw, r.fans) if n == 1 else r)
            continue
        for i in range(n):
            out.append(TowerRow(f"{r.name}-{i + 1}" if r.name else "", 1, r.flow_lpm, r.fan_kw, r.fans))
    return [r for r in out if r.count > 0]


@dataclass
class TowerSpec:
    """冷卻水塔（依設備表）與冷卻水出水溫度控制。所有座合併成一座變頻冷卻水塔（CoolingTower:VariableSpeed:Merkel）。"""
    rows: List[TowerRow] = field(default_factory=default_tower_rows)
    t_in: float = 37.0               # 設計進水溫度 °C
    t_out: float = 32.0              # 設計出水溫度 °C
    wetbulb: float = 29.0            # 設計外氣濕球溫度 °C
    min_air_ratio: float = 0.2       # 風扇最低風量比例（變頻下限）
    cw_approach: float = 3.0         # 冷卻水出水溫度 = 室外濕球 + 這個值
    cw_min: float = 21.0             # 冷卻水出水溫度下限
    cw_max: float = 40.0             # 冷卻水出水溫度上限（給 EnergyPlus 的必填欄位，實際上不會碰到）

    def total_flow_lpm(self) -> float:
        return sum(r.count * r.flow_lpm for r in self.rows)

    def total_fan_kw(self) -> float:
        return sum(r.count * r.fan_kw for r in self.rows)

    def total_cells(self) -> int:
        return int(sum(r.count * r.fans for r in self.rows))

    def total_count(self) -> int:
        return int(sum(r.count for r in self.rows))

    def heat_rejection_kw(self) -> float:
        """設計散熱量 = 水量 × 水的比熱 × 進出水溫差。"""
        return self.total_flow_lpm() / 60000 * 995.0 * 4.18 * (self.t_in - self.t_out)

    def cw_op_range(self, max_wetbulb: Optional[float]) -> tuple:
        """模擬時冷卻水進水溫度的範圍：下限 = 冷卻水出水溫度下限；上限 = 氣象檔最高濕球 + 接近溫度
        （沒有氣象檔時用設備表的設計濕球）。冷卻水塔出水就是冰機的冷卻水進水。"""
        wb = self.wetbulb if max_wetbulb is None else max_wetbulb
        hi = min(max(wb + self.cw_approach, self.cw_min), self.cw_max)
        return round(self.cw_min, 2), round(hi, 2)

    @staticmethod
    def from_dict(d: dict) -> "TowerSpec":
        d = dict(d or {})
        raw = d.pop("rows", None)
        rows = split_tower_rows([TowerRow(**r) for r in raw]) if raw is not None else default_tower_rows()
        known = {k: v for k, v in d.items() if k in TowerSpec.__dataclass_fields__}
        return TowerSpec(rows=rows, **known)


SEASONS = ["春", "夏", "秋", "冬"]
GROUPS = {"chiller": "冰機", "chw": "冰水泵（冰水迴路）", "cw": "冷卻水泵與冷卻水塔",
          "coil": "盤管（空調箱、風機盤管、送風機、末端風箱）"}
DAYS = {"weekday": "平日", "saturday": "週六", "sunday": "週日假日"}


@dataclass
class DayPlan:
    """一天的運轉時間：on=False 整天不開；start～end 是開的時段（0～24 就是全天）。"""
    on: bool = True
    start: int = 0
    end: int = 24


@dataclass
class OperatingSchedule:
    apply: bool = True                 # False = 沿用建築檔原本的設定
    weekday: DayPlan = field(default_factory=DayPlan)
    saturday: DayPlan = field(default_factory=DayPlan)
    sunday: DayPlan = field(default_factory=DayPlan)


CHW_MODES = {"fixed": "固定出水溫度",
             "oa_reset": "依室外乾球溫度重設（室外越熱，出水越冷）",
             "follow_wb": "跟著室外濕球溫度（出水溫度 = 室外濕球 + 差值）"}


@dataclass
class Schedules:
    """步驟 5：季節、溫度與運轉時間。"""
    season_start: Dict[str, int] = field(default_factory=lambda: {"春": 3, "夏": 6, "秋": 9, "冬": 12})
    chw_setpoint: Dict[str, float] = field(default_factory=lambda: {"春": 7.0, "夏": 7.0, "秋": 7.0, "冬": 7.0})
    zone_cooling: Dict[str, float] = field(default_factory=lambda: {"春": 26.0, "夏": 26.0, "秋": 26.0, "冬": 26.0})
    heating: bool = True                # 固定 True；不想開暖氣就把 heating_on_c 設很低
    heating_on_c: float = 18.0          # 室溫低於這個溫度就開暖氣
    apply_chw: bool = True              # 固定為 True（冰水出水溫度一律由系統設定）
    # 冰水出水溫度的控制方式：介面目前只用 fixed（四季各一個固定溫度，存在 chw_setpoint）；
    # oa_reset（依室外乾球重設）、follow_wb（跟著室外濕球）程式還保留，之後要再開放可以直接用
    chw_mode: str = "fixed"
    chw_fixed_c: float = 7.0
    chw_oa_low_c: float = 20.0          # 室外乾球低於這個溫度 → 用 chw_sp_at_oa_low
    chw_sp_at_oa_low: float = 10.0
    chw_oa_high_c: float = 32.0         # 室外乾球高於這個溫度 → 用 chw_sp_at_oa_high
    chw_sp_at_oa_high: float = 7.0
    chw_wb_offset: float = -16.0        # 出水溫度 = 室外濕球 + 這個差值
    chw_wb_min: Optional[float] = None  # None = 用冰機曲線有效範圍的下限
    chw_wb_max: Optional[float] = None  # None = 用冰機曲線有效範圍的上限
    apply_zone: bool = True
    apply_sat: bool = True              # 空調箱送風溫度由系統設定（固定一個溫度）
    supply_air_c: float = 12.8          # 空調箱送風溫度；預設 = 海科館空調箱設備表的設計出風乾球溫度
    groups: Dict[str, OperatingSchedule] = field(default_factory=lambda: {
        k: OperatingSchedule(apply=(k != "coil")) for k in GROUPS})

    @staticmethod
    def from_dict(d: dict) -> "Schedules":
        s = Schedules()
        for k in ("season_start", "chw_setpoint", "zone_cooling"):
            getattr(s, k).update(d.get(k, {}))
        for k in ("heating", "heating_on_c", "apply_zone", "chw_mode", "chw_fixed_c", "chw_oa_low_c", "chw_sp_at_oa_low",
                  "chw_oa_high_c", "chw_sp_at_oa_high", "chw_wb_offset", "chw_wb_min", "chw_wb_max", "apply_sat", "supply_air_c"):
            if k in d:
                setattr(s, k, d[k])
        if d.get("heating") is False:                       # 舊設定檔：不開暖氣 → 暖氣開啟溫度 5°C
            s.heating_on_c = 5.0
        s.heating, s.apply_zone = True, True
        s.chw_mode = "fixed"                                  # 介面目前只提供四季固定出水溫度
        for g, x in d.get("groups", {}).items():
            if g in s.groups:
                s.groups[g] = OperatingSchedule(apply=x.get("apply", True),
                                                **{day: DayPlan(**x.get(day, {})) for day in DAYS})
        return s


@dataclass
class DesignDaySettings:
    """設計日：use_weather=True 時把範例檔的設計日換成氣象檔的；names 是從 .ddy 選的設計日（空 = 預設那兩個）。"""
    use_weather: bool = True
    names: List[str] = field(default_factory=list)


@dataclass
class ProjectConfig:
    chiller_object: str = ""              # 建築 IDF 裡當作範本的冰機（其他冰機都由它複製）
    units: List[ChillerUnit] = field(default_factory=lambda: [ChillerUnit()])
    active: int = 0                       # 步驟 1～3 目前編輯第幾台
    operation: Operation = field(default_factory=Operation)
    pumps: List[PumpSettings] = field(default_factory=list)
    fixes: BuildingFixes = field(default_factory=BuildingFixes)
    schedules: Schedules = field(default_factory=Schedules)
    design_days: DesignDaySettings = field(default_factory=DesignDaySettings)
    towers: TowerSpec = field(default_factory=TowerSpec)
    pump_system: str = "primary_secondary"   # primary_secondary / single（見 PUMP_SYSTEMS）
    pump_eff: float = 0.78                   # 一次泵、冷卻水泵的總效率（設備表沒寫時用 EnergyPlus 預設 78%）

    def sync_cw_op_range(self, max_wetbulb: Optional[float]) -> tuple:
        """所有冰機的冷卻水進水操作範圍改成依步驟 6 的冷卻水出水溫度控制與氣象檔算出來的值。"""
        lo, hi = self.towers.cw_op_range(max_wetbulb)
        for u in self.units:
            u.user.op_tcond_min, u.user.op_tcond_max = lo, hi
        return lo, hi

    # ---- 目前編輯中的那台冰機（步驟 1～3 用 cfg.user / cfg.fields… 直接存取）
    @property
    def unit(self) -> ChillerUnit:
        if not self.units:
            self.units.append(ChillerUnit())
        self.active = max(0, min(self.active, len(self.units) - 1))
        return self.units[self.active]

    @property
    def user(self) -> UserChiller:
        return self.unit.user

    @user.setter
    def user(self, v: UserChiller):
        self.unit.user = v

    @property
    def fields(self) -> ChillerFields:
        return self.unit.fields

    @fields.setter
    def fields(self, v: ChillerFields):
        self.unit.fields = v

    @property
    def ranges(self) -> CurveRanges:
        return self.unit.ranges

    @ranges.setter
    def ranges(self, v: CurveRanges):
        self.unit.ranges = v

    @property
    def example_name(self) -> str:
        return self.unit.example_name

    @example_name.setter
    def example_name(self, v: str):
        self.unit.example_name = v

    # ---- 多台冰機
    def names(self) -> List[str]:
        return [u.name for u in self.units]

    def total_cap_kw(self) -> float:
        return sum(u.user.cap_kw for u in self.units)

    def total_chw_m3s(self) -> float:
        return sum(u.user.chw_m3s for u in self.units)

    def total_cw_m3s(self) -> float:
        return sum(u.user.cw_m3s for u in self.units)

    def chw_design(self) -> Tuple[float, float]:
        """冰水迴路的設計條件（寫進 Sizing:Plant，決定建築裡 autosize 的盤管水量）：
        出水溫度 = 各台額定冰水出水溫度中最低的；溫差 = 各台額定溫差依冰水量加權平均。"""
        us = [u.user for u in self.units]
        exit_c = min(u.chw_supply for u in us)
        w = sum(u.chw_m3s for u in us)
        dt = (sum(u.chw_m3s * (u.chw_return - u.chw_supply) for u in us) / w) if w > 0 else us[0].chw_return - us[0].chw_supply
        return exit_c, round(dt, 3)

    def tower_design(self) -> Tuple[float, float]:
        """冷卻水迴路的設計條件（寫進 Sizing:Plant）：照冷卻水塔設備表的設計出水溫度與進出水溫差。"""
        t = self.towers
        return t.t_out, round(t.t_in - t.t_out, 3)

    def order(self) -> List[str]:
        """加機順序：使用者排過的順序，加上還沒排到的冰機。"""
        names = self.names()
        out = [n for n in self.operation.order if n in names]
        return out + [n for n in names if n not in out]

    def stage_plan(self) -> List[Stage]:
        """實際寫進 IDF 的負載區間（不分區間時就是一個區間、全部冰機）。"""
        if not self.operation.use_stages or not self.operation.stages:
            return [Stage(None, self.order())]
        names = set(self.names())
        out = [Stage(s.upper_kw, [n for n in s.chillers if n in names]) for s in self.operation.stages]
        out[-1].upper_kw = None
        return out

    def rename_unit(self, old: str, new: str):
        for u in self.units:
            if u.name == old:
                u.name = new
        self.operation.order = [new if n == old else n for n in self.operation.order]
        for s in self.operation.stages:
            s.chillers = [new if n == old else n for n in s.chillers]

    def remove_unit(self, idx: int):
        name = self.units[idx].name
        del self.units[idx]
        self.operation.order = [n for n in self.operation.order if n != name]
        for s in self.operation.stages:
            s.chillers = [n for n in s.chillers if n != name]
        self.active = max(0, min(self.active, len(self.units) - 1))

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "ProjectConfig":
        d = json.loads(text)

        def unit(x: dict) -> ChillerUnit:
            return ChillerUnit(name=x.get("name", ""), user=UserChiller(**x.get("user", {})),
                               example_name=x.get("example_name", ""), ranges=CurveRanges(**x.get("ranges", {})),
                               fields=ChillerFields(**x.get("fields", {})),
                               chp_head_m=float(x.get("chp_head_m", 10.0)), cwp_head_m=float(x.get("cwp_head_m", 17.2)))

        if "units" in d:
            units = [unit(x) for x in d["units"]] or [ChillerUnit()]
        else:   # 舊版（只有一台冰機）的設定檔
            units = [unit({**d, "name": d.get("chiller_object", "")})]
        op = d.get("operation", {})
        return cls(
            chiller_object=d.get("chiller_object", ""),
            units=units,
            active=int(d.get("active", 0)),
            operation=Operation(distribution=op.get("distribution", "SequentialUniformPLR"),
                                use_stages=bool(op.get("use_stages", False)), order=list(op.get("order", [])),
                                stages=[Stage(**s) for s in op.get("stages", [])],
                                oa_lockout_c=float(op.get("oa_lockout_c", 12.7))),
            pumps=[PumpSettings(**p) for p in d.get("pumps", [])],
            fixes=BuildingFixes(**d.get("fixes", {})),
            schedules=Schedules.from_dict(d.get("schedules", {})),
            design_days=DesignDaySettings(**d.get("design_days", {})),
            towers=TowerSpec.from_dict(d.get("towers", {})),
            pump_system=d.get("pump_system", "single"),          # 舊的設定檔沒有這一項：維持當時的共用泵浦
            pump_eff=float(d.get("pump_eff", 0.78)),
        )


def preset_lmw200afv() -> UserChiller:
    """中興電工 LMW-200AFV 送審資料（p.1–3、CNS 12575 表 4），當作範例。"""
    return UserChiller(
        model_name="中興電工 LMW-200AFV",
        cooling_type="水冷式", compressor="Centrifugal", unloading="VSD", motor="半密閉",
        cap_kw=703.2, power_kw=110.0,
        chw_return=12.0, chw_supply=7.0, cw_in=30.0, cw_out=35.0,
        chw_lpm=2060, cw_lpm=2468,          # 現場泵浦水量：CHP-D4～D5、CWP-D4～D5（CNS 測試水量是 2000、2500）
        evap_dp_maq=6.5, cond_dp_maq=6.0, evap_fouling=0.018, cond_fouling=0.044,
        control="出水控制",
        iplv=[
            dict(label="A（100%）", load_pct=100.00, cap_kw=703.20, power_kw=110.00, tchw=7.0, tcond=30.0),
            dict(label="B（75%）", load_pct=75.10, cap_kw=528.13, power_kw=62.53, tchw=7.0, tcond=24.0),
            dict(label="C（50%）", load_pct=50.11, cap_kw=352.38, power_kw=30.24, tchw=7.0, tcond=19.0),
            dict(label="D（25%）", load_pct=23.93, cap_kw=168.27, power_kw=17.41, tchw=7.0, tcond=19.0),
        ],
        note="送審資料 p.1、p.2（壓降、污垢）、p.3（IPLV）；IPLV 測試水溫依 CNS 12575 表 4（p.34）",
    )


def effective_wetbulb(wetbulb_c: float, exit_temp_c: float, min_approach_c: float):
    """
    防呆：接近溫度（冷卻水出水溫度 − 設計濕球溫度）小於 min_approach_c 時，把設計濕球調低到剛好等於這個接近溫度。
    回傳 (實際使用的設計濕球, 有沒有調整)。
    """
    if min_approach_c and exit_temp_c - wetbulb_c < min_approach_c:
        return round(exit_temp_c - min_approach_c, 3), True
    return wetbulb_c, False
