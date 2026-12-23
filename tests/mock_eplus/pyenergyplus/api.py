"""
測試用的假 pyenergyplus：介面跟 EnergyPlus 的 Python API 一樣，
但不是真的跑 EnergyPlus，而是讀 IDF 裡的冰機曲線，用 EnergyPlus 的公式產生時間步資料。
只用來測試 sim_worker / sim_runner / sim_analysis 的流程，不代表真實模擬結果。
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


class _State:
    def __init__(self):
        self.vars = []
        self.cb_warm = []
        self.cb_end = []
        self.cb_prog = []
        self.values = {}
        self.t = dict(env=0, kind=0, warmup=False, month=7, day=1, hour=0, minute=10)


class _SM:
    def new_state(self):
        return _State()

    def delete_state(self, s):
        pass


class _Exchange:
    MISSING = {"Chiller False Load Heat Transfer Rate"}

    def request_variable(self, s, var, key):
        s.vars.append((var, key))

    def get_variable_handle(self, s, var, key):
        if var in self.MISSING or (var, key) not in s.vars:
            return -1
        return s.vars.index((var, key))

    def get_variable_value(self, s, h):
        return s.values.get(s.vars[h], 0.0)

    def warmup_flag(self, s): return s.t["warmup"]
    def kind_of_sim(self, s): return s.t["kind"]
    def current_environment_num(self, s): return s.t["env"]
    def month(self, s): return s.t["month"]
    def day_of_month(self, s): return s.t["day"]
    def hour(self, s): return s.t["hour"]
    def minutes(self, s): return s.t["minute"]
    def system_time_step(self, s): return 1 / 6


class _Runtime:
    def callback_after_new_environment_warmup_complete(self, s, f): s.cb_warm.append(f)
    def callback_end_system_timestep_after_hvac_reporting(self, s, f): s.cb_end.append(f)
    def callback_progress(self, s, f): s.cb_prog.append(f)
    def set_console_output_status(self, s, b): pass

    def run_energyplus(self, s, args):
        from core.curves import ChillerModel, Curve
        from core.idd import IDD, OBJECTS_USED
        from core.idf import IDFDocument, as_float
        out = Path(args[args.index("-d") + 1]); out.mkdir(parents=True, exist_ok=True)
        if "-w" not in args or any(v.startswith("Zone Predicted") for v, _ in s.vars):
            return self._design_days(s, out, kind=1 if "-w" not in args else 3)
        idd = IDD.load(Path(__file__).resolve().parents[1] / "Energy+.idd", OBJECTS_USED)
        doc = IDFDocument.load(args[-1], idd)
        from core.operation import Machine, distribute
        cur = lambda n: Curve.from_idf(doc, doc.find_by_name(n, ["Curve:Biquadratic", "Curve:Quadratic", "Curve:Cubic"]))
        models = {}
        for ch in doc.all("Chiller:Electric:EIR"):
            g = lambda n: doc.get_field(ch, n)
            models[ch.name] = ChillerModel(as_float(g("Reference Capacity")), as_float(g("Reference COP")),
                                           cur(g("Cooling Capacity Function of Temperature Curve Name")),
                                           cur(g("Electric Input to Cooling Output Ratio Function of Temperature Curve Name")),
                                           cur(g("Electric Input to Cooling Output Ratio Function of Part Load Ratio Curve Name")),
                                           as_float(g("Minimum Part Load Ratio")), as_float(g("Maximum Part Load Ratio")),
                                           as_float(g("Minimum Unloading Ratio")))
        total = sum(m.ref_cap_w for m in models.values())
        machines = [Machine(n, m.ref_cap_w / 1000, m.min_plr, m.max_plr) for n, m in models.items()]
        rp = doc.all("RunPeriod")[0]
        m1, d1 = int(doc.get_field(rp, "Begin Month")), int(doc.get_field(rp, "Begin Day of Month"))
        days = 7
        # 設計日（不應該被記錄）
        s.t.update(env=1, kind=1, warmup=False)
        for f in s.cb_warm: f(s)
        for f in s.cb_end: f(s)
        s.t.update(env=2, kind=3)
        for f in s.cb_warm: f(s)
        n = days * 24 * 6
        off = dict(capft=0, eirft=0, eirfplr=0, power_w=0, q_w=0, plr=0, frac=0)
        for i in range(n):
            day, rem = divmod(i, 144)
            hour, step = divmod(rem, 6)
            s.t.update(month=m1, day=d1 + day, hour=hour, minute=(step + 1) * 10)
            occ = 9 <= hour < 18 and day % 7 < 5
            q = (0.25 + 0.6 * math.sin(math.pi * (hour - 8) / 11) ** 2) * total * 0.8 if occ else 0.0
            tcond = 24 + 6 * math.sin(math.pi * hour / 24)
            sp = 7.0
            split = distribute(q / 1000, machines, "SequentialUniformPLR")
            per = {}
            for name, m in models.items():
                qi = split.get(name, 0.0) * 1000
                r = m.power(qi, sp, tcond) if qi > 0 else off
                per[name] = {
                    "Chiller Electricity Rate": r["power_w"], "Chiller Evaporator Cooling Rate": r["q_w"],
                    "Chiller Part Load Ratio": r["plr"], "Chiller Cycling Ratio": r["frac"], "Chiller COP": r.get("cop", 0),
                    "Chiller Capacity Temperature Modifier Multiplier": r["capft"],
                    "Chiller EIR Temperature Modifier Multiplier": r["eirft"],
                    "Chiller EIR Part Load Modifier Multiplier": r["eirfplr"],
                    "Chiller Evaporator Inlet Temperature": 12.0, "Chiller Evaporator Outlet Temperature": sp,
                    "Chiller Condenser Inlet Temperature": tcond, "Chiller Condenser Outlet Temperature": tcond + 4,
                    "Chiller Evaporator Mass Flow Rate": 33.3 * (qi / m.ref_cap_w if qi else 0),
                    "Chiller Condenser Mass Flow Rate": 41.6 if qi else 0,
                }
            common = {
                "Site Outdoor Air Wetbulb Temperature": tcond - 4,
                "Pump Electricity Rate": 5000.0 if q else 0, "Pump Mass Flow Rate": 33.3 * max(q / total, 0.5) if q else 0,
                "Cooling Tower Fan Electricity Rate": 3000.0 if q else 0, "System Node Setpoint Temperature": sp,
            }
            s.values = {(v, k): per[k].get(v, 0.0) if k in per else common.get(v, 0.0) for v, k in s.vars}
            for f in s.cb_end: f(s)
            if i % 100 == 0:
                for f in s.cb_prog: f(int(i / n * 100))
        (out / "eplusout.err").write_text(
            "Program Version,EnergyPlus (MOCK)\n   ** Warning ** Mock warning about something\n"
            " EnergyPlus Completed Successfully-- 1 Warning; 0 Severe Errors; Elapsed Time=00hr 00min  1.00sec\n")
        return 0


    def _design_days(self, s, out, kind=1):
        """設計日模式：每個區域給一個假的冷房負載曲線（負值 = 需要冷房），冰水迴路負載 = 加總 × 1.3。"""
        zones = [k for v, k in s.vars if v.startswith("Zone Predicted")]
        for env, kind, peak in ((1, kind, 0.0), (2, kind, 1.0)):
            s.t.update(env=env, kind=kind)
            for f in s.cb_warm: f(s)
            for i in range(144):
                hour, step = divmod(i, 6)
                s.t.update(month=7 if env == 2 else 1, day=21, hour=hour, minute=(step + 1) * 10)
                prof = max(0.0, math.sin(math.pi * (hour - 6) / 14)) * peak
                zl = {z: -8000.0 * prof * (1 + j % 3) for j, z in enumerate(zones)}
                vals = {("Zone Predicted Sensible Load to Setpoint Heat Transfer Rate", z): v for z, v in zl.items()}
                for v, k in s.vars:
                    if v == "Plant Supply Side Cooling Demand Rate":
                        vals[(v, k)] = -1.3 * sum(zl.values())
                s.values = vals
                for f in s.cb_end: f(s)
        (out / "eplusout.err").write_text(" EnergyPlus Completed Successfully-- 0 Warning; 0 Severe Errors\n")
        return 0


class EnergyPlusAPI:
    def __init__(self):
        self.state_manager = _SM()
        self.exchange = _Exchange()
        self.runtime = _Runtime()
