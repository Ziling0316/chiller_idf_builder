"""
讀取 EnergyPlus 的 IDD（Energy+.idd），取得每個物件「第幾個欄位叫什麼名字」。

為什麼需要 IDD：
不同版本的 EnergyPlus，同一個物件的欄位順序可能不一樣（例如新版的 Chiller:Electric:EIR
在後面多了好幾個欄位）。用欄位「名稱」去改 IDF，而不是寫死「第幾個欄位」，
才不會因為版本不同改錯格子。IDD 就放在 EnergyPlus 安裝目錄裡（Energy+.idd）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class FieldDef:
    code: str                      # A1、N3 這種代號（A = 文字欄位，N = 數字欄位）
    name: str                      # 欄位名稱，例如 "Reference Capacity"
    units: str = ""
    default: str = ""
    keys: List[str] = field(default_factory=list)   # 下拉選項（\key）
    autosizable: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def is_numeric(self) -> bool:
        return self.code.startswith("N")


@dataclass
class ObjectDef:
    name: str
    fields: List[FieldDef] = field(default_factory=list)
    min_fields: int = 0
    extensible: int = 0            # 可延伸欄位一組幾個（例如 Branch 是 4 個一組）
    first_extensible: int = -1     # 可延伸欄位從第幾個欄位開始（0 起算）

    def index(self, field_name: str) -> int:
        """回傳欄位位置（0 起算，不含物件型式本身）；找不到回傳 -1。不分大小寫。"""
        key = _norm(field_name)
        for i, f in enumerate(self.fields):
            if _norm(f.name) == key:
                return i
        # 可延伸欄位：IDD 只列出前幾組（例如 Value 1、Value 2），第 N 組依第一組的位置往後推
        if self.extensible and self.first_extensible >= 0:
            import re
            m = re.match(r"^(.*?)(\d+)(\D*)$", field_name.strip())
            if m:
                n = int(m.group(2))
                for i in range(self.first_extensible, min(len(self.fields), self.first_extensible + self.extensible)):
                    m1 = re.match(r"^(.*?)(\d+)(\D*)$", self.fields[i].name.strip())
                    if m1 and _norm(m1.group(1) + m1.group(3)) == _norm(m.group(1) + m.group(3)):
                        return i + (n - int(m1.group(2))) * self.extensible
        return -1

    def field_names(self) -> List[str]:
        return [f.name for f in self.fields]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


class IDD:
    """解析好的 IDD。用 idd.obj("Pump:VariableSpeed") 取得物件定義。"""

    def __init__(self, objects: Dict[str, ObjectDef], version: str, source: str):
        self._objects = objects
        self.version = version          # 例如 "25.2.0"，讀不到時是 ""
        self.source = source            # IDD 檔案路徑（顯示給使用者看用）

    def obj(self, object_type: str) -> Optional[ObjectDef]:
        return self._objects.get(object_type.lower())

    def has(self, object_type: str) -> bool:
        return object_type.lower() in self._objects

    @property
    def major_minor(self) -> str:
        """版本號只取前兩段（25.2），用來跟 IDF 的 Version 物件比對。"""
        parts = self.version.split(".")
        return ".".join(parts[:2]) if len(parts) >= 2 else self.version

    @classmethod
    def load(cls, path: str | Path, only: Optional[List[str]] = None) -> "IDD":
        """
        讀取 IDD 檔。only 可以只解析需要的物件，加快速度（整份 IDD 有好幾萬行）。
        """
        path = Path(path)
        text = path.read_text(encoding="latin-1")
        version = ""
        m = re.search(r"^!IDD_Version\s+([0-9][0-9.]*)", text, re.M)
        if m:
            version = m.group(1).strip(".")
        wanted = {o.lower() for o in only} if only else None

        objects: Dict[str, ObjectDef] = {}
        current: Optional[ObjectDef] = None
        current_field: Optional[FieldDef] = None
        header_re = re.compile(r"^([A-Za-z][A-Za-z0-9:\-_ ]*)\s*[,;]\s*(!.*)?$")
        field_re = re.compile(r"^\s*([AN]\d+)\s*[,;]\s*(?:\\field\s+(.*))?$")

        for raw in text.splitlines():
            line = raw.rstrip()
            if not line or line.lstrip().startswith("!"):
                continue
            if not line[0].isspace() and not line.startswith("\\"):
                hm = header_re.match(line)
                if hm:
                    name = hm.group(1).strip()
                    if wanted is None or name.lower() in wanted:
                        current = ObjectDef(name=name)
                        objects[name.lower()] = current
                    else:
                        current = None
                    current_field = None
                    continue
            if current is None:
                continue
            fm = field_re.match(line)
            if fm:
                current_field = FieldDef(code=fm.group(1), name=(fm.group(2) or fm.group(1)).strip())
                current.fields.append(current_field)
                continue
            stripped = line.strip()
            if not stripped.startswith("\\"):
                continue
            tag, _, value = stripped[1:].partition(" ")
            value = value.strip()
            tag = tag.lower()
            if tag.startswith("min-fields"):
                try:
                    current.min_fields = int(value or tag.split()[-1])
                except ValueError:
                    pass
            elif tag.startswith("extensible:"):
                try:
                    current.extensible = int(tag.split(":")[1])
                except ValueError:
                    pass
            elif current_field is not None:
                if tag == "field" and value:
                    current_field.name = value
                elif tag == "units":
                    current_field.units = value
                elif tag == "default":
                    current_field.default = value
                elif tag == "key":
                    current_field.keys.append(value)
                elif tag in ("autosizable", "autocalculatable"):
                    current_field.autosizable = True
                elif tag == "note":
                    current_field.notes.append(value)
                elif tag == "begin-extensible":
                    current.first_extensible = len(current.fields) - 1
        return cls(objects, version, str(path))


# 這個系統會用到的物件（只解析這些，速度比較快）
OBJECTS_USED = [
    "Version", "SimulationControl", "RunPeriod", "Timestep",
    "Chiller:Electric:EIR", "Chiller:Electric", "Chiller:ConstantCOP", "Chiller:Electric:ReformulatedEIR",
    "Curve:Biquadratic", "Curve:Quadratic", "Curve:Cubic", "Curve:Bicubic", "Curve:Linear",
    "Table:IndependentVariable", "Table:IndependentVariableList", "Table:Lookup",
    "AvailabilityManager:LowTemperatureTurnOff", "OutdoorAir:Node",
    "Pump:VariableSpeed", "Pump:ConstantSpeed", "HeaderedPumps:VariableSpeed", "HeaderedPumps:ConstantSpeed",
    "Branch", "BranchList", "PlantLoop", "CondenserLoop", "Pipe:Adiabatic",
    "EnergyManagementSystem:Sensor", "EnergyManagementSystem:Actuator", "EnergyManagementSystem:Program", "EnergyManagementSystem:ProgramCallingManager",
    "EnergyManagementSystem:GlobalVariable", "EnergyManagementSystem:OutputVariable", "EnergyManagementSystem:MeteredOutputVariable",
    "PlantEquipmentList", "CondenserEquipmentList",
    "CoolingTower:SingleSpeed", "CoolingTower:TwoSpeed", "CoolingTower:VariableSpeed",
    "CoolingTower:VariableSpeed:Merkel",
    "Sizing:Plant", "Output:Variable",
    "PlantEquipmentOperationSchemes", "CondenserEquipmentOperationSchemes", "PlantEquipmentOperation:CoolingLoad",
    "Schedule:Constant", "Connector:Splitter", "Connector:Mixer", "SetpointManager:Scheduled", "SetpointManager:OutdoorAirReset", "SetpointManager:FollowOutdoorAirTemperature", "NodeList",
    "Schedule:Compact", "ThermostatSetpoint:DualSetpoint", "ThermostatSetpoint:SingleCooling", "ThermostatSetpoint:SingleHeating",
    "ThermostatSetpoint:SingleHeatingOrCooling", "AvailabilityManager:Scheduled", "AvailabilityManagerAssignmentList",
    "Fan:ConstantVolume", "Fan:VariableVolume", "Fan:OnOff", "Fan:SystemModel", "Fan:ComponentModel",
    "AirTerminal:SingleDuct:ConstantVolume:Reheat", "AirTerminal:SingleDuct:ConstantVolume:NoReheat",
    "AirTerminal:SingleDuct:VAV:Reheat", "AirTerminal:SingleDuct:VAV:NoReheat", "AirTerminal:SingleDuct:VAV:Reheat:VariableSpeedFan",
    "AirTerminal:SingleDuct:VAV:HeatAndCool:Reheat", "AirTerminal:SingleDuct:VAV:HeatAndCool:NoReheat",
    "AirTerminal:SingleDuct:SeriesPIU:Reheat", "AirTerminal:SingleDuct:ParallelPIU:Reheat",
    "AirTerminal:SingleDuct:ConstantVolume:FourPipeInduction", "AirTerminal:SingleDuct:ConstantVolume:CooledBeam",
    "AirTerminal:DualDuct:ConstantVolume", "AirTerminal:DualDuct:VAV", "AirTerminal:DualDuct:VAV:OutdoorAir",
    "SetpointManager:SingleZone:Reheat", "SetpointManager:SingleZone:Cooling", "SetpointManager:SingleZone:Heating",
    "SetpointManager:Warmest", "SetpointManager:Coldest", "SetpointManager:WarmestTemperatureFlow",
    "SetpointManager:MultiZone:Cooling:Average", "SetpointManager:MultiZone:Heating:Average",
    "SetpointManager:FollowSystemNodeTemperature", "SetpointManager:MixedAir",
    "AirLoopHVAC", "Coil:Cooling:Water", "Coil:Cooling:Water:DetailedGeometry", "ZoneHVAC:FourPipeFanCoil", "Site:Location",
    # 範例建築掃描（樓地板面積、溫控區域、設計日）
    "Zone", "ZoneList", "ZoneGroup", "ZoneControl:Thermostat", "BuildingSurface:Detailed", "Floor:Detailed",
    "Floor:Adiabatic", "Floor:GroundContact", "Floor:Interzone", "SizingPeriod:DesignDay",
    "SizingPeriod:WeatherFileDays", "SizingPeriod:WeatherFileConditionType",
]


def find_idd(eplus_dir: str | Path | None, bundled: str | Path | None = None) -> Optional[Path]:
    """先找 EnergyPlus 安裝目錄裡的 Energy+.idd，找不到再用系統內附的備用 IDD。"""
    if eplus_dir:
        p = Path(eplus_dir) / "Energy+.idd"
        if p.exists():
            return p
    if bundled and Path(bundled).exists():
        return Path(bundled)
    return None
