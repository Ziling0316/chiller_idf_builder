"""
輕量的 IDF 讀寫工具。

設計重點：
1. 沒改到的物件「原封不動」保留（包含原本的註解、排版），輸出的 IDF 跟原檔比對時只會看到真的有改的地方。
2. 改欄位時用 IDD 的欄位「名稱」找位置（見 idd.py），不寫死第幾個欄位。
3. 新增或修改過的物件會重新排版，每一行後面加上 "!- 欄位名稱 {單位}" 註解，方便人工閱讀。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from .idd import IDD


@dataclass
class IDFObject:
    type: str                          # 物件型式，例如 "Chiller:Electric:EIR"
    fields: List[str]                  # 欄位值（不含物件型式本身）
    pre: str = ""                      # 這個物件前面的文字（註解、空行）
    raw: str = ""                      # 原始文字（沒修改時原樣輸出）
    modified: bool = False
    removed: bool = False
    tag: str = ""                      # 系統自己加的標記（例如「冰機系統新增」）
    comment: str = ""                  # 系統加在物件正上方的註解區塊（例如【原泵浦配置】），每一行都以 ! 開頭

    @property
    def name(self) -> str:
        return self.fields[0] if self.fields else ""

    def is_type(self, *types: str) -> bool:
        return self.type.lower() in {t.lower() for t in types}


def _tokenize(text: str):
    """
    把 IDF 文字切成物件。回傳 (pre_text, object_raw_text, [type, field1, field2, ...]) 的清單，以及最後剩下的尾巴文字。
    規則：'!' 到行尾是註解；',' 分隔欄位；';' 結束物件。
    """
    objects = []
    i, n = 0, len(text)
    seg_start = 0              # 上一個物件結束之後的位置（pre 文字從這裡開始）
    obj_start = None           # 目前物件的第一個字元（含所在行的縮排）
    tokens: List[str] = []
    buf: List[str] = []
    while i < n:
        c = text[i]
        if c == "!":
            j = text.find("\n", i)
            j = n if j == -1 else j
            i = j
            continue
        if obj_start is None:
            if c.isspace():
                i += 1
                continue
            # 物件從這一行的行首開始算（保留縮排）
            line_start = text.rfind("\n", seg_start, i) + 1
            obj_start = max(line_start, seg_start)
            tokens, buf = [], []
        if c == ",":
            tokens.append("".join(buf).strip())
            buf = []
        elif c == ";":
            tokens.append("".join(buf).strip())
            # 物件結尾包含同一行的註解與換行（同一行後面如果還有下一個物件，就只切到分號）
            j = text.find("\n", i)
            j = n if j == -1 else j
            rest = text[i + 1:j].split("!")[0]
            end = (j + 1 if j < n else n) if rest.strip() == "" else i + 1
            pre = text[seg_start:obj_start]
            raw = text[obj_start:end]
            objects.append((pre, raw, tokens))
            seg_start = end
            obj_start = None
            i = end
            continue
        else:
            buf.append(c)
        i += 1
    tail = text[seg_start:]
    return objects, tail


class IDFDocument:
    def __init__(self, text: str, idd: Optional[IDD] = None, source: str = ""):
        self.idd = idd
        self.source = source
        parsed, self.tail = _tokenize(text)
        self.objects: List[IDFObject] = []
        for pre, raw, tokens in parsed:
            if not tokens:
                continue
            self.objects.append(IDFObject(type=tokens[0], fields=tokens[1:], pre=pre, raw=raw))

    # ------------------------------------------------------------------ 讀取
    @classmethod
    def load(cls, path: str | Path, idd: Optional[IDD] = None) -> "IDFDocument":
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        return cls(text, idd, str(path))

    def all(self, *types: str) -> List[IDFObject]:
        t = {x.lower() for x in types}
        return [o for o in self.objects if not o.removed and (not t or o.type.lower() in t)]

    def get(self, object_type: str, name: str) -> Optional[IDFObject]:
        for o in self.all(object_type):
            if o.name.lower() == name.lower():
                return o
        return None

    def find_by_name(self, name: str, types: Iterable[str]) -> Optional[IDFObject]:
        for o in self.all(*types):
            if o.name.lower() == name.lower():
                return o
        return None

    @property
    def version(self) -> str:
        v = self.all("Version")
        return v[0].fields[0] if v and v[0].fields else ""

    # ------------------------------------------------------------------ 欄位存取
    def _index(self, obj: IDFObject, field_name: str) -> int:
        if self.idd is None:
            raise RuntimeError("需要 IDD 才能用欄位名稱改 IDF")
        d = self.idd.obj(obj.type)
        if d is None:
            raise KeyError(f"IDD 裡沒有 {obj.type}")
        idx = d.index(field_name)
        if idx < 0:
            raise KeyError(f"{obj.type} 沒有欄位「{field_name}」（EnergyPlus {self.idd.version}）")
        return idx

    def has_field(self, obj_type: str, field_name: str) -> bool:
        d = self.idd.obj(obj_type) if self.idd else None
        return d is not None and d.index(field_name) >= 0

    def get_field(self, obj: IDFObject, field_name: str, default: str = "") -> str:
        idx = self._index(obj, field_name)
        return obj.fields[idx] if idx < len(obj.fields) else default

    def set_field(self, obj: IDFObject, field_name: str, value) -> None:
        idx = self._index(obj, field_name)
        while len(obj.fields) <= idx:
            obj.fields.append("")
        obj.fields[idx] = _fmt_value(value)
        obj.modified = True

    # ------------------------------------------------------------------ 新增 / 刪除
    def new_object(self, object_type: str, values: dict, after: Optional[IDFObject] = None,
                   tag: str = "") -> IDFObject:
        """用欄位名稱 → 值 建立新物件。after 有給的話放在那個物件後面，沒給就放在檔案最後。"""
        d = self.idd.obj(object_type) if self.idd else None
        if d is None:
            raise KeyError(f"IDD 裡沒有 {object_type}")
        obj = IDFObject(type=d.name, fields=[], pre="\n", modified=True, tag=tag)
        for k, v in values.items():
            self.set_field(obj, k, v)
        if after is not None and after in self.objects:
            self.objects.insert(self.objects.index(after) + 1, obj)
        else:
            self.objects.append(obj)
        return obj

    def remove(self, obj: IDFObject) -> None:
        obj.removed = True

    def references_to(self, name: str, exclude: Optional[IDFObject] = None) -> List[IDFObject]:
        """哪些物件的欄位裡出現這個名稱（不分大小寫）。用來判斷舊曲線還有沒有人在用。"""
        key = name.strip().lower()
        out = []
        for o in self.all():
            if o is exclude:
                continue
            if any(f.strip().lower() == key for f in o.fields[1:] if f):
                out.append(o)
            elif o.fields and o.fields[0].strip().lower() == key and o is not exclude and o.type.lower().startswith("output:"):
                out.append(o)
        return out

    def replace_type_references(self, old_type: str, new_type: str, name: str) -> List[IDFObject]:
        """
        把「物件型式, 物件名稱」這種成對出現的參照（Branch、PlantEquipmentList…）裡的舊型式換成新型式。
        換泵浦（定頻 ↔ 變頻）或換冰機物件型式時一定要做，不然 Branch 會找不到元件。
        """
        changed = []
        for o in self.all():
            hit = False
            for i in range(len(o.fields) - 1):
                if o.fields[i].strip().lower() == old_type.lower() and o.fields[i + 1].strip().lower() == name.lower():
                    o.fields[i] = new_type
                    hit = True
            if hit:
                o.modified = True
                changed.append(o)
        return changed

    # ------------------------------------------------------------------ 輸出
    def format_object(self, obj: IDFObject) -> str:
        d = self.idd.obj(obj.type) if self.idd else None
        fields = list(obj.fields)
        # 去掉尾端空白欄位，但至少保留 IDD 規定的最少欄位數
        min_fields = d.min_fields if d else 0
        while len(fields) > max(1, min_fields) and fields[-1] == "":
            fields.pop()
        lines = [f"  {obj.type},"]
        for i, v in enumerate(fields):
            last = i == len(fields) - 1
            sep = ";" if last else ","
            fname = ""
            if d is not None:
                if i < len(d.fields):
                    fd = d.fields[i]
                    fname = fd.name + (f" {{{fd.units}}}" if fd.units else "")
                elif d.extensible and d.first_extensible >= 0:
                    fname = ""
            value = f"    {v}{sep}"
            pad = max(1, 30 - len(value))
            lines.append(value + (" " * pad + f"!- {fname}" if fname else ""))
        return "\n".join(lines) + "\n"

    def render(self) -> str:
        parts = []
        for o in self.objects:
            if o.removed:
                # 保留物件前面的文字（可能是其他物件的說明註解），只拿掉物件本身與系統加的註解
                parts.append(strip_system_comments(o.pre))
                continue
            if o.modified:
                parts.append(strip_system_comments(o.pre) if (o.tag or o.comment) else o.pre)
                if o.tag:
                    parts.append(f"! {o.tag}\n")
                if o.comment:          # 註解區塊在物件正上方，中間空一行
                    parts.append(o.comment.rstrip("\n") + "\n\n")
                parts.append(self.format_object(o))
                continue
            parts.append(o.pre)
            parts.append(o.raw)
        parts.append(self.tail)
        # 刪掉或新增物件會留下空行，重新上傳好幾次會一直疊加：連續空行壓成一行
        return re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", "".join(parts))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.render(), encoding="utf-8")


ORIGINAL_PUMP_MARK = "! 【原泵浦配置】"
SYSTEM_COMMENT = "! 冰機建置系統"


def comment_blocks(pre: str, mark: str = ORIGINAL_PUMP_MARK) -> List[List[str]]:
    """pre 文字裡，每個 mark 標記下面那個被註解的物件：回傳 [[物件型式, 欄位1, 欄位2, ...], ...]（去掉 ! 與 !- 說明）。"""
    out = []
    lines = pre.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == mark.strip():
            text = []
            j = i + 1
            while j < len(lines) and lines[j].lstrip().startswith("!"):
                body = lines[j].lstrip()[1:].split("!-")[0]
                text.append(body)
                j += 1
                if ";" in body:
                    break
            toks = [t.strip() for t in " ".join(text).replace(";", ",").split(",")]
            while toks and toks[-1] == "":
                toks.pop()
            if toks:
                out.append(toks)
            i = j
        else:
            i += 1
    return out


def strip_system_comments(pre: str) -> str:
    """拿掉系統之前加的註解（! 冰機建置系統… 標記，以及【原泵浦配置】區塊），重新輸出時才不會一直疊加。"""
    lines = pre.splitlines(keepends=True)
    out = []
    i = 0
    while i < len(lines):
        t = lines[i].strip()
        if t.startswith(SYSTEM_COMMENT):
            i += 1
            continue
        if t.startswith("! ===") and "冰機建置系統" in t:        # 系統加的說明區塊：標題 + 後面連續的註解行
            i += 1
            while i < len(lines) and lines[i].strip().startswith("!") and lines[i].strip() != ORIGINAL_PUMP_MARK:
                i += 1
            continue
        if t == ORIGINAL_PUMP_MARK:
            i += 1
            while i < len(lines) and lines[i].lstrip().startswith("!"):
                done = ";" in lines[i].lstrip()[1:].split("!-")[0]
                i += 1
                if done:
                    break
            if i < len(lines) and not lines[i].strip():      # 區塊後面的空行也拿掉
                i += 1
            continue
        out.append(lines[i])
        i += 1
    return "".join(out)


def commented_object(doc: "IDFDocument", obj_type: str, fields: list) -> str:
    """把一個物件寫成被註解的樣子：正上方一行【原泵浦配置】，物件每一行前面加 !，欄位順序照 EnergyPlus。"""
    text = doc.format_object(IDFObject(type=obj_type, fields=[_fmt_value(v) for v in fields]))
    return ORIGINAL_PUMP_MARK + "\n" + "".join(f"! {l}\n" for l in text.splitlines())


def _fmt_value(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v == 0:
            return "0"
        a = abs(v)
        if a >= 1e5:
            return str(int(round(v))) if abs(v - round(v)) < 1e-6 * a else f"{v:.2f}"
        if a < 1e-3:
            return f"{v:.6E}"
        return f"{v:.7g}"
    return str(v)


def as_float(s: str) -> Optional[float]:
    """IDF 欄位文字轉數字；autosize、空白等非數字回傳 None。"""
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def is_auto(s: str) -> bool:
    return (s or "").strip().lower() in ("autosize", "autocalculate")


_ver_re = re.compile(r"(\d+)\.(\d+)")


def version_major_minor(v: str) -> str:
    m = _ver_re.search(v or "")
    return f"{m.group(1)}.{m.group(2)}" if m else ""
