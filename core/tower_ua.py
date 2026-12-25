"""
冷卻水塔自然對流 UA 修正。

EnergyPlus（24.1、25.2 都有）的 CoolingTower:VariableSpeed:Merkel：滿速 UA 和自然對流 UA 都設 autosize／autocalculate 時，
算好的自然對流 UA 沒有存回去，報表顯示 −99999，模擬時也真的拿 −99999 去算（風扇不開也很會散熱），
風扇耗電、冰機耗電都偏低，冰機 COP 偏高。

修正（跟手動做法一樣）：先跑一次很短的模擬，從 .eio 讀出「U-Factor Times Area Value at Full Speed Air Flow Rate」，
乘上自然對流 UA 的 Sizing Factor（預設 0.1），填進「Free Convection Regime U-Factor Times Area Value」，其他欄位不動。
滿速 UA 只由冷卻水塔自己的設定決定（跟建築無關），所以結果依冷卻水塔物件與曲線的內容存起來，設定沒變就不用重跑。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

from .idd import IDD
from .idf import IDFDocument, IDFObject

TOWER_TYPE = "CoolingTower:VariableSpeed:Merkel"
FREE_UA = "Free Convection Regime U-Factor Times Area Value"
FREE_UA_FACTOR = "Free Convection U-Factor Times Area Value Sizing Factor"
FULL_UA_LABEL = "U-Factor Times Area Value at Full Speed Air Flow Rate [W/C]"


def _is_auto(v: str) -> bool:
    return v.strip().lower() in ("", "autocalculate", "autosize")


def towers_to_fix(doc: IDFDocument) -> List[IDFObject]:
    """自然對流 UA 還是 autocalculate 的 Merkel 冷卻水塔。"""
    return [o for o in doc.all(TOWER_TYPE) if _is_auto(doc.get_field(o, FREE_UA))]


def tower_key(doc: IDFDocument, tower: IDFObject, eplus_dir: str) -> str:
    """冷卻水塔物件（不含自然對流 UA 欄位）＋它用到的曲線＋EnergyPlus 版本 → 雜湊。"""
    names = {f.strip().lower() for f in tower.fields if f.strip()}
    curves = sorted("|".join(o.fields) for o in doc.objects
                    if o.type.lower().startswith("curve:") and o.fields and o.fields[0].strip().lower() in names)
    fields = list(tower.fields)
    if doc.has_field(tower.type, FREE_UA):
        fields[doc.idd.obj(tower.type).index(FREE_UA)] = ""
    raw = json.dumps([str(Path(eplus_dir).name), fields, curves], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def read_full_ua(eio_text: str) -> Dict[str, float]:
    """從 eplusout.eio 讀出每座 Merkel 冷卻水塔的滿速 UA（名稱用大寫）。"""
    out = {}
    for line in eio_text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and parts[0] == "Component Sizing Information" and parts[1].lower() == TOWER_TYPE.lower() \
                and parts[3] == FULL_UA_LABEL:
            try:
                out[parts[2].upper()] = float(parts[4])
            except ValueError:
                pass
    return out


def _load_cache(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def fix_free_convection_ua(doc: IDFDocument, idd: IDD, eplus_dir: str, epw: str, work_dir: Path,
                           cache_path: Path, timeout_s: int = 1800) -> dict:
    """
    把 doc 裡自然對流 UA 還是 autocalculate 的 Merkel 冷卻水塔改成數字。
    回傳 {"towers": {名稱: {"full_ua", "free_ua", "factor", "cached"}}, "error": ""}。
    沒有 EnergyPlus 或氣象檔、模擬失敗時 error 有說明，doc 不改。
    """
    from .sim_runner import prepare_check_idf, run_job      # 避免循環 import
    result = {"towers": {}, "error": ""}
    towers = towers_to_fix(doc)
    if not towers:
        return result
    cache = _load_cache(cache_path)
    keys = {t.name: tower_key(doc, t, eplus_dir) for t in towers}
    need = [t for t in towers if keys[t.name] not in cache]
    if need:
        if not eplus_dir:
            result["error"] = "沒有設定 EnergyPlus 安裝位置（步驟 0），沒辦法取得冷卻水塔滿速 UA。"
            return result
        if not epw or not Path(epw).exists():
            result["error"] = "還沒有上傳氣象檔（步驟 0），沒辦法跑模擬取得冷卻水塔滿速 UA。"
            return result
        text = prepare_check_idf(doc.render(), idd, epw, (1, 1, 1, 1))     # 只跑 1 天：冷卻水塔在模擬開始前就會算好 UA
        res = run_job(eplus_dir, text, epw, [], Path(work_dir), [3], "tower_ua", None, timeout_s)
        eio = res.err_path.with_name("eplusout.eio")
        uas = read_full_ua(eio.read_text(encoding="utf-8", errors="replace")) if eio.exists() else {}
        for t in need:
            ua = uas.get(t.name.upper())
            if ua is None or ua <= 0:
                result["error"] = (f"模擬沒有算出 {t.name} 的滿速 UA（{res.message}）。"
                                   "自然對流 UA 維持 autocalculate，EnergyPlus 會用 −99999 計算。")
                return result
            cache[keys[t.name]] = ua
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    for t in towers:
        full = float(cache[keys[t.name]])
        f_raw = doc.get_field(t, FREE_UA_FACTOR)
        factor = float(f_raw) if f_raw.strip() and not _is_auto(f_raw) else 0.1
        free = round(full * factor, 2)
        doc.set_field(t, FREE_UA, free)
        result["towers"][t.name] = {"full_ua": full, "free_ua": free, "factor": factor, "cached": t not in need}
    return result
