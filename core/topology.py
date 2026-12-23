"""
從建築 IDF 找出冰機接在哪個迴路、哪台是冰水泵、哪台是冷卻水泵、冷卻水塔是哪台。

EnergyPlus 的接法：
  PlantLoop（冰水迴路）供應端的 BranchList → 裡面的 Branch → Branch 裡列出元件（泵浦、冰機…）
  CondenserLoop（冷卻水迴路）：冰機的冷凝器接在「需求端」，泵浦和冷卻水塔接在「供應端」
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .idf import IDFDocument, IDFObject

CHILLER_TYPES = ["Chiller:Electric:EIR", "Chiller:Electric", "Chiller:ConstantCOP", "Chiller:Electric:ReformulatedEIR"]
PUMP_TYPES = ["Pump:VariableSpeed", "Pump:ConstantSpeed", "HeaderedPumps:VariableSpeed", "HeaderedPumps:ConstantSpeed"]
TOWER_PREFIX = "coolingtower:"


@dataclass
class Component:
    type: str
    name: str
    branch: str


@dataclass
class LoopInfo:
    kind: str                     # PlantLoop / CondenserLoop
    name: str
    obj: IDFObject
    supply_branches: List[str] = field(default_factory=list)
    demand_branches: List[str] = field(default_factory=list)
    supply_components: List[Component] = field(default_factory=list)
    demand_components: List[Component] = field(default_factory=list)
    setpoint_node: str = ""

    def pumps(self) -> List[Component]:
        return [c for c in self.supply_components if c.type.lower() in {p.lower() for p in PUMP_TYPES}]

    def demand_pumps(self) -> List[Component]:
        return [c for c in self.demand_components if c.type.lower() in {p.lower() for p in PUMP_TYPES}]

    def towers(self) -> List[Component]:
        return [c for c in self.supply_components if c.type.lower().startswith(TOWER_PREFIX)]


@dataclass
class Topology:
    chillers: List[Tuple[str, str]]               # (型式, 名稱)
    loops: List[LoopInfo]
    chw_loop: Optional[LoopInfo] = None
    cw_loop: Optional[LoopInfo] = None
    messages: List[str] = field(default_factory=list)

    def all_pumps(self) -> List[Tuple[str, str, str]]:
        out = []
        for lp in self.loops:
            for c in lp.pumps():
                out.append((c.type, c.name, lp.name))
        return out


def _branch_components(doc: IDFDocument) -> Dict[str, List[Component]]:
    out: Dict[str, List[Component]] = {}
    for b in doc.all("Branch"):
        comps = []
        f = b.fields
        # Branch：Name, Pressure Drop Curve Name, 之後每 4 個一組（型式、名稱、入口節點、出口節點）
        i = 2
        while i + 1 < len(f):
            if f[i]:
                comps.append(Component(type=f[i], name=f[i + 1], branch=b.name))
            i += 4
        out[b.name.lower()] = comps
    return out


def _branch_list(doc: IDFDocument, name: str) -> List[str]:
    bl = doc.get("BranchList", name)
    return [x for x in bl.fields[1:] if x] if bl else []


def analyze(doc: IDFDocument, chiller_name: Optional[str] = None) -> Topology:
    branches = _branch_components(doc)
    chillers = [(o.type, o.name) for o in doc.all(*CHILLER_TYPES)]
    loops: List[LoopInfo] = []
    for kind, sup_f, dem_f, sp_f in (
        ("PlantLoop", "Plant Side Branch List Name", "Demand Side Branch List Name", "Loop Temperature Setpoint Node Name"),
        ("CondenserLoop", "Condenser Side Branch List Name", "Condenser Demand Side Branch List Name",
         "Condenser Loop Temperature Setpoint Node Name"),
    ):
        for o in doc.all(kind):
            lp = LoopInfo(kind=kind, name=o.name, obj=o)
            lp.supply_branches = _branch_list(doc, doc.get_field(o, sup_f))
            lp.demand_branches = _branch_list(doc, doc.get_field(o, dem_f))
            lp.setpoint_node = doc.get_field(o, sp_f)
            for b in lp.supply_branches:
                lp.supply_components += branches.get(b.lower(), [])
            for b in lp.demand_branches:
                lp.demand_components += branches.get(b.lower(), [])
            loops.append(lp)
    topo = Topology(chillers=chillers, loops=loops)
    if chiller_name:
        key = chiller_name.lower()
        for lp in loops:
            if lp.kind == "PlantLoop" and any(c.name.lower() == key for c in lp.supply_components):
                topo.chw_loop = lp
            if any(c.name.lower() == key for c in lp.demand_components):
                topo.cw_loop = lp
        if topo.chw_loop is None:
            topo.messages.append(f"找不到冰機「{chiller_name}」接在哪個冰水迴路（PlantLoop 供應端）")
        if topo.cw_loop is None:
            topo.messages.append(f"找不到冰機「{chiller_name}」的冷凝器接在哪個冷卻水迴路（CondenserLoop 需求端）")
    return topo
