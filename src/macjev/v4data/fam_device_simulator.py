"""S family ``device_simulator``: replay a smart-home log and answer about the final device states
(component di_tools; code labels).

Output: ``data/synth-v4/v4fam/device_simulator/{train,dev}.jsonl`` + ``manifest.json``.

Contract: V4_DATA_CONTRACT_2026-09-25.md §6 di_tools row "device state simulator". ``data_class = S``,
``component = di_tools``, ``label_method = code``, ``teacher = []``, ``lb_tags.overlap = benchmark_informed`` with
``lb_tags.di`` = the targeted home-device benchmark id (read from the export manifest via ``rowspec.di_ids()`` only),
``generator = {name, version, seed}``. No benchmark generator, kit, seed or item was opened while writing this module:
the device catalogue, rule kinds, JSON field names, sentences and instructions are this module's own.

Source. None. Homes, rooms, devices, people, groups, scenes, house rules, automations, schedules and command logs are
sampled by code from this module's pools (en and zh written from scratch). Licence ``generated``.

World (one request = one home = one cluster):

* 4-13 devices of 16 kinds (lights, plugs, speakers, TVs, fans, air purifiers, thermostats, air conditioners, blinds,
  door locks, washing machines, dryers, dishwashers, ovens, water heaters, humidifiers) placed in rooms, each with an
  initial setting (power, brightness, volume, opening, set temperature, mode, speed, lock state, cycle status and
  programme); people with roles (owner / adult / guest / child); groups (possibly mixed device types); scenes.
* House rules: numeric limits on a device, a device type in a room, or a device type (clamp or reject), quiet hours
  (speaker/TV volume cap from a time on, louder devices turned down at that time), a power budget for high-power
  appliances (active = switched on or mid-cycle), and role restrictions (a role's commands to some device types are
  rejected, also through groups and scenes).
* Schedules (timed actions, can be paused/resumed), automations (on a change to a stated value -> one action; they
  do not trigger other automations), devices going offline / coming back, home mode changes.
* A timestamped command log (10-16 commands; 4-6 in compact homes) is replayed by ``simulate`` under explicit
  conventions that are written into every state (only the conventions relevant to the home are listed).

Questions (about 18 per request, 8-10 for compact self-contained requests; all about the state at the check time):
noul claims (power, lock, value, cycle still running / finished, comparisons, exact counts, "every device in a group
is off/on", "ends as it started", schedule still enabled, home mode) and choice questions (numeric value with
distractors, categorical setting, which device is on/off, how many devices are on, which device has the
highest/lowest value). Distractors and noul claims come from counterfactual replays of the same log with one
mechanism switched off (``ABLATIONS``: limits, clamp/reject swap, quiet hours, power budget, role rules, schedules,
automations, offline events, device ranges, cycle ending) plus the initial state; ``meta.traps`` lists the
mechanisms whose omission would change the answer. Every home must have at least ``MIN_TRAPS`` such facts. Labels
follow the generator's natural distribution (noul value claims use the gold value with probability 0.5).

Layouts. Three JSON state layouts with our own field names (structured objects, line tables, rooms + text log);
``EMPTY_SHARE`` of homes are compact and self-contained (``state = {}``, the home is written into each question).
``ZH_SHARE`` of homes are rendered in Chinese directly (``lang = zh``).

Splits. ``group_id`` = the home. ``DEV_FRACTION`` of homes (seeded hash rank within each language) form the dev slice
(``meta.dev_pool = "DIS"``). No teacher is used, so there are no teacher jobs.

Run: ``PYTHONPATH=src:. python -m macjev.v4data.fam_device_simulator [--no-token-check] [--no-exclusions]``.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import random
import re
import statistics
from pathlib import Path
from typing import Any, Callable

from ..paths import DATA_V3, ROOT
from ..schema import content_hash, make_record
from . import rowspec

BUILDER_VERSION = "fam_device_simulator-v1"
MODULE = "macjev.v4data.fam_device_simulator"
NAME = "device_simulator"
FAMILY = "device_simulator"
COMPONENT = "di_tools"
CATEGORY = "sfam_device_simulator"
SOURCE = "macjev-synth:device_simulator"
LICENSE = "generated"
SEED = 20260925
OUT_DIR = ROOT / "data" / "synth-v4" / "v4fam" / NAME
EXCLUSIONS = DATA_V3 / "exclusions"
TOKENIZER_DIR = ROOT / "models" / "bases" / "Qwen--Qwen3.5-2B" / "15852e8c16360a2fea060d615a32b45270f8a8fc"
DI_BENCHMARK_NAME = "Home appliances"

N_REQUESTS = 1800                 # v4 10-25: x3 (Home appliances = largest weighted gap)
DEV_FRACTION = 0.08
ZH_SHARE = 0.15
EMPTY_SHARE = 0.06
Q_NORMAL = (16, 20)
Q_COMPACT = (8, 10)
MIN_TRAPS = 3
MIN_TRAPS_COMPACT = 1
MAX_ATTEMPT_FACTOR = 5
NOUL_CRIT_SHARE = 0.3
RESERVED_NAME = re.compile(r"\bjev\b|jevbench|decision\s+index|home\s+appliances", re.I)

ABLATIONS = ("limits", "limit_mode", "quiet", "budget", "roles", "schedules", "automations", "offline", "range",
             "cycle_end")


# ---------------------------------------------------------------------------------------------
# Deterministic randomness (independent of PYTHONHASHSEED)
# ---------------------------------------------------------------------------------------------
def _h(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:8], "big")


def row_rng(*parts: Any) -> random.Random:
    return random.Random(_h(SEED, *parts))


def wchoice(rng: random.Random, pairs) -> Any:
    items = list(pairs)
    x = rng.random() * sum(w for _, w in items)
    for k, w in items:
        x -= w
        if x < 0:
            return k
    return items[-1][0]


def hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


# ---------------------------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------------------------
# numeric attributes: (lo, hi, step, unit)
NUM = {"brightness": (1, 100, 5, "%"), "volume": (0, 100, 5, ""), "position": (0, 100, 10, "%"),
       "target_temp": (16, 30, 1, " °C"), "oven_temp": (50, 250, 10, " °C"), "water_temp": (35, 75, 5, " °C"),
       "humidity": (30, 70, 5, "%")}
SPEEDS = ("low", "medium", "high")
MODES = {"thermostat": ("heat", "cool", "auto", "eco"), "ac": ("cool", "heat", "dry", "fan")}
CYCLE_KINDS = ("washer", "dryer", "dishwasher")
PROGRAMS = {"washer": (("quick", 30), ("cotton", 95), ("delicate", 50), ("eco", 160)),
            "dryer": (("timed", 45), ("cotton", 85), ("low heat", 110)),
            "dishwasher": (("quick", 35), ("eco", 170), ("intensive", 120), ("glass", 60))}
# kind: attrs, en labels, zh labels, room keys (None = any living room), high power, weight, max count
KINDS = {
    "light": (("power", "brightness"), ("ceiling light", "lamp", "light strip", "pendant light", "floor lamp"),
              ("吸顶灯", "台灯", "灯带", "吊灯", "落地灯"), None, False, 5.0, 6),
    "plug": (("power",), ("smart plug",), ("智能插座",), None, False, 1.2, 2),
    "speaker": (("power", "volume"), ("speaker",), ("音箱",), None, False, 1.5, 2),
    "tv": (("power", "volume"), ("TV",), ("电视",), ("living", "main_bed", "kids", "study"), False, 1.0, 2),
    "fan": (("power", "speed"), ("fan",), ("风扇",), None, False, 1.0, 2),
    "purifier": (("power", "speed"), ("air purifier",), ("空气净化器",), None, False, 0.7, 1),
    "thermostat": (("power", "mode", "target_temp"), ("thermostat",), ("温控器",), ("living", "hallway"), False, 0.9, 1),
    "ac": (("power", "mode", "target_temp"), ("air conditioner",), ("空调",), ("main_bed", "kids", "study", "guest"),
           False, 1.0, 2),
    "blinds": (("position",), ("blinds", "curtains"), ("百叶窗", "窗帘"), None, False, 1.5, 2),
    "lock": (("lock_state",), ("door lock",), ("门锁",), ("entry", "garage", "back"), False, 1.2, 2),
    "washer": (("status", "program"), ("washing machine",), ("洗衣机",), ("laundry", "balcony"), True, 1.1, 1),
    "dryer": (("status", "program"), ("dryer",), ("烘干机",), ("laundry", "balcony"), True, 0.7, 1),
    "dishwasher": (("status", "program"), ("dishwasher",), ("洗碗机",), ("kitchen",), True, 1.0, 1),
    "oven": (("power", "oven_temp"), ("oven",), ("烤箱",), ("kitchen",), True, 1.0, 1),
    "water_heater": (("power", "water_temp"), ("water heater",), ("热水器",), ("bathroom", "laundry"), True, 0.8, 1),
    "humidifier": (("power", "humidity"), ("humidifier",), ("加湿器",), ("main_bed", "kids", "study", "living"),
                   False, 0.6, 1),
}
KIND_EN = {"light": "light", "plug": "smart plug", "speaker": "speaker", "tv": "TV", "fan": "fan",
           "purifier": "air purifier", "thermostat": "thermostat", "ac": "air conditioner", "blinds": "blinds",
           "lock": "door lock", "washer": "washing machine", "dryer": "dryer", "dishwasher": "dishwasher",
           "oven": "oven", "water_heater": "water heater", "humidifier": "humidifier"}
KIND_EN_PL = {"light": "lights", "plug": "smart plugs", "speaker": "speakers", "tv": "TVs", "fan": "fans",
              "purifier": "air purifiers", "thermostat": "thermostats", "ac": "air conditioners", "blinds": "blinds",
              "lock": "door locks", "washer": "washing machines", "dryer": "dryers", "dishwasher": "dishwashers",
              "oven": "ovens", "water_heater": "water heaters", "humidifier": "humidifiers"}
KIND_ZH = {"light": "灯", "plug": "智能插座", "speaker": "音箱", "tv": "电视", "fan": "风扇", "purifier": "空气净化器",
           "thermostat": "温控器", "ac": "空调", "blinds": "窗帘/百叶窗", "lock": "门锁", "washer": "洗衣机",
           "dryer": "烘干机", "dishwasher": "洗碗机", "oven": "烤箱", "water_heater": "热水器", "humidifier": "加湿器"}
ROOMS = {"living": ("living room", "客厅"), "kitchen": ("kitchen", "厨房"), "main_bed": ("main bedroom", "主卧"),
         "kids": ("kids' room", "儿童房"), "study": ("study", "书房"), "dining": ("dining room", "餐厅"),
         "hallway": ("hallway", "走廊"), "guest": ("guest room", "客房"), "bathroom": ("bathroom", "浴室"),
         "laundry": ("laundry room", "洗衣间"), "balcony": ("balcony", "阳台"), "entry": ("entryway", "玄关"),
         "garage": ("garage", "车库"), "back": ("back porch", "后门廊")}
GENERAL_ROOMS = ("living", "kitchen", "main_bed", "kids", "study", "dining", "hallway", "guest", "bathroom")
LOCK_NAMES = {"entry": ("Front door lock", "前门门锁"), "garage": ("Garage door lock", "车库门锁"),
              "back": ("Back door lock", "后门门锁")}
ATTR_EN = {"power": "power", "brightness": "brightness", "volume": "volume", "position": "opening",
           "target_temp": "set temperature", "oven_temp": "temperature", "water_temp": "water temperature",
           "humidity": "target humidity", "speed": "speed", "mode": "mode", "status": "cycle status",
           "program": "programme", "lock_state": "lock state"}
ATTR_ZH = {"power": "电源", "brightness": "亮度", "volume": "音量", "position": "开合度", "target_temp": "设定温度",
           "oven_temp": "温度", "water_temp": "水温", "humidity": "目标湿度", "speed": "风速", "mode": "模式",
           "status": "运行状态", "program": "程序", "lock_state": "门锁状态"}
VAL_ZH = {"on": "开", "off": "关", "locked": "已上锁", "unlocked": "未上锁", "low": "低", "medium": "中", "high": "高",
          "heat": "制热", "cool": "制冷", "auto": "自动", "eco": "节能", "dry": "除湿", "fan": "送风", "idle": "空闲",
          "running": "运行中", "finished": "已完成", "quick": "快速", "cotton": "棉织物", "delicate": "轻柔",
          "timed": "定时", "low heat": "低温", "intensive": "强力", "glass": "玻璃器皿", "none": "无",
          "away": "外出", "home": "在家"}
ROLE_EN = {"owner": "owner", "adult": "adult member", "guest": "guest", "child": "child"}
ROLE_ZH = {"owner": "户主", "adult": "家庭成员", "guest": "访客", "child": "儿童"}
FIRST_EN = ("Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Robin", "Avery", "Quinn", "Noah",
            "Mia", "Leo", "Ava", "Ethan", "Zoe", "Owen", "Ivy", "Lucas", "Nora", "Theo", "Ella", "Hugo", "Iris")
NAMES_ZH = ("王磊", "李娜", "张伟", "刘洋", "陈静", "杨帆", "赵敏", "黄涛", "周琳", "吴昊", "徐婷", "孙浩", "马丽",
            "朱峰", "胡雪", "郭强", "林悦", "何军", "高洁", "罗晨")
GROUP_EN = ("Downstairs", "Evening", "Bedtime", "All off", "Comfort", "Media", "Night", "Morning", "Upstairs",
            "Away", "Relax", "Climate", "Kids", "Weekend", "Welcome")
GROUP_ZH = ("楼下", "晚间", "睡前", "全关", "舒适", "影音", "夜间", "早晨", "楼上", "离家", "放松", "温控", "孩子",
            "周末", "回家")
SCENE_EN = ("Movie night", "Good morning", "Dinner", "Reading", "Leaving", "Wind down", "Party", "Focus")
SCENE_ZH = ("观影", "早安", "晚餐", "阅读", "出门", "放松", "聚会", "专注")
VIA_EN = ("app", "voice", "wall panel", "watch")
VIA_ZH = ("手机应用", "语音", "墙面面板", "手表")


def attr_name(attr: str, lang: str) -> str:
    return ATTR_EN[attr] if lang == "en" else ATTR_ZH[attr]


def fmt_val(attr: str, v: Any, lang: str) -> str:
    if attr in NUM:
        unit = NUM[attr][3]
        return f"{v}{unit.strip() if lang == 'zh' and unit.strip() == '°C' else unit}" if lang == "en" else \
            f"{v}{unit.strip()}"
    v = "none" if v is None else str(v)
    return v if lang == "en" else VAL_ZH.get(v, v)


def domain(kind: str, attr: str) -> tuple:
    if attr == "power":
        return ("on", "off")
    if attr == "lock_state":
        return ("locked", "unlocked")
    if attr == "speed":
        return SPEEDS
    if attr == "mode":
        return MODES[kind]
    if attr == "status":
        return ("idle", "running", "finished")
    if attr == "program":
        return tuple(p for p, _ in PROGRAMS[kind]) + ("none",)
    lo, hi, step, _ = NUM[attr]
    return tuple(range(lo if lo % step == 0 else step, hi + 1, step))


# ---------------------------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------------------------
def supports(dev: dict, act: dict) -> bool:
    attrs, op = KINDS[dev["kind"]][0], act["op"]
    if op in ("on", "off", "toggle"):
        return "power" in attrs
    if op in ("lock", "unlock"):
        return "lock_state" in attrs
    if op == "start":
        return dev["kind"] in CYCLE_KINDS and act["program"] in dev["programs"]
    if op == "cancel":
        return dev["kind"] in CYCLE_KINDS
    if op in ("set", "adjust"):
        if act["attr"] not in attrs:
            return False
        if op == "set" and act["attr"] == "mode":
            return act["value"] in MODES[dev["kind"]]
        return True
    return False


def limit_covers(p: dict, dev: dict) -> bool:
    sc = p["scope"]
    if "device" in sc:
        return sc["device"] == dev["id"]
    if sc.get("room") is not None and sc["room"] != dev["room"]:
        return False
    return sc["kind"] == dev["kind"]


class Sim:
    """Replays a world's timeline. ``ablate`` switches single mechanisms off (used for distractors only)."""

    def __init__(self, world: dict, ablate: frozenset = frozenset()):
        self.w = world
        self.ab = ablate
        self.devs = {d["id"]: d for d in world["devices"]}
        self.st = {d["id"]: copy.deepcopy(d["state"]) for d in world["devices"]}
        for d in world["devices"]:
            if d["kind"] in CYCLE_KINDS:
                self.st[d["id"]]["_end"] = None
        self.online = {d["id"]: True for d in world["devices"]}
        self.sched_on = {s["id"]: s["enabled"] for s in world["schedules"]}
        self.auto_on = {a["id"]: a["enabled"] for a in world["automations"]}
        self.mode = world.get("mode", "home")
        self.users = {u["name"]: u["role"] for u in world["users"]}
        self.trace: list[dict] = []
        pol = world["policies"]
        self.limits = [] if "limits" in ablate else [p for p in pol if p["kind"] == "limit"]
        self.quiet = None if "quiet" in ablate else next((p for p in pol if p["kind"] == "quiet"), None)
        self.budget = None if "budget" in ablate else next((p for p in pol if p["kind"] == "budget"), None)
        self.roles = [] if "roles" in ablate else [p for p in pol if p["kind"] == "role"]

    # -- helpers
    def refresh(self, t: int) -> None:
        for did, d in self.devs.items():
            s = self.st[did]
            if d["kind"] in CYCLE_KINDS and s["status"] == "running" and s["_end"] is not None and s["_end"] <= t:
                s["status"] = "finished"

    def active(self, did: str) -> bool:
        d, s = self.devs[did], self.st[did]
        if d["kind"] in CYCLE_KINDS:
            return s["status"] == "running"
        return s.get("power") == "on"

    def targets(self, target: dict) -> list[str]:
        if target["type"] == "device":
            return [target["ref"]]
        if target["type"] == "group":
            return list(next(g for g in self.w["groups"] if g["name"] == target["ref"])["members"])
        raise ValueError(target)

    # -- one device
    def exec_dev(self, did: str, act: dict, role: str, t: int, changes: list) -> str:
        dev, s = self.devs[did], self.st[did]
        kind = dev["kind"]
        if not self.online[did]:
            return "ignored_offline"
        if not supports(dev, act):
            return "unsupported"
        if role != "system":
            for p in self.roles:
                if p["role"] == role and kind in p["kinds"]:
                    return "rejected_role"
        op = act["op"]
        clamped = False
        if op in ("on", "off", "toggle"):
            attr = "power"
            new: Any = op if op != "toggle" else ("off" if s["power"] == "on" else "on")
        elif op in ("lock", "unlock"):
            attr, new = "lock_state", "locked" if op == "lock" else "unlocked"
        elif op == "start":
            if s["status"] == "running":
                return "rejected_busy"
            attr, new = "status", "running"
        elif op == "cancel":
            if s["status"] != "running":
                return "no_change"
            attr, new = "status", "idle"
        else:
            attr = act["attr"]
            if attr == "speed":
                if op == "set":
                    new = act["value"]
                else:
                    i = SPEEDS.index(s["speed"]) + act["delta"]
                    new = SPEEDS[max(0, min(len(SPEEDS) - 1, i))]
            elif attr in NUM:
                lo, hi = NUM[attr][:2]
                new = act["value"] if op == "set" else s[attr] + act["delta"]
                if "range" not in self.ab:
                    new = max(lo, min(hi, new))
            else:
                new = act["value"]
        if attr in NUM:
            for p in self.limits:
                if p["attr"] != attr or not limit_covers(p, dev):
                    continue
                how = p["on_violation"]
                if "limit_mode" in self.ab:
                    how = "reject" if how == "clamp" else "clamp"
                bad = new > p["value"] if p["bound"] == "max" else new < p["value"]
                if bad:
                    if how == "reject":
                        return "rejected_limit"
                    new, clamped = p["value"], True
            q = self.quiet
            if q and attr == "volume" and kind in q["kinds"] and t >= q["start"] and new > q["value"]:
                new, clamped = q["value"], True
        if self.budget and KINDS[kind][4]:
            will = (attr == "power" and new == "on") or (attr == "status" and new == "running")
            if will and not self.active(did):
                n = sum(self.active(o) for o in self.devs if o != did and KINDS[self.devs[o]["kind"]][4])
                if n >= self.budget["max_active"]:
                    return "rejected_budget"
        if attr == "status":
            old = (s["status"], s["program"])
            if new == "running":
                s["status"], s["program"] = "running", act["program"]
                s["_end"] = t + dict(dev["programs"])[act["program"]]
            else:
                s["status"], s["program"], s["_end"] = "idle", None, None
            if old[0] != s["status"]:
                changes.append((did, "status", old[0], s["status"]))
            return "applied"
        old = s[attr]
        s[attr] = new
        if old != new:
            changes.append((did, attr, old, new))
        return "clamped" if clamped else ("applied" if old != new else "no_change")

    def exec_target(self, target: dict, act: dict, role: str, t: int, changes: list) -> dict:
        if target["type"] == "scene":
            sc = next(x for x in self.w["scenes"] if x["name"] == target["ref"])
            return {f"{did}#{i}": self.exec_dev(did, a, role, t, changes) for i, (did, a) in enumerate(sc["settings"])}
        return {did: self.exec_dev(did, act, role, t, changes) for did in self.targets(target)}

    def timeline(self) -> list[tuple]:
        items = []
        if self.quiet:
            items.append((self.quiet["start"], 0, 0, "quiet", self.quiet))
        if "schedules" not in self.ab:
            for i, sc in enumerate(self.w["schedules"]):
                items.append((sc["at"], 1, i, "schedule", sc))
        for i, ev in enumerate(self.w["events"]):
            items.append((ev["t"], 2, i, "event", ev))
        items.sort(key=lambda x: x[:3])
        return items

    def run(self) -> dict:
        for t, _, _, what, obj in self.timeline():
            self.refresh(t)
            changes: list = []
            mode_change = None
            res: Any = None
            if what == "quiet":
                res = {}
                for did, d in self.devs.items():
                    if d["kind"] in obj["kinds"] and self.online[did] and self.st[did]["volume"] > obj["value"]:
                        changes.append((did, "volume", self.st[did]["volume"], obj["value"]))
                        self.st[did]["volume"] = obj["value"]
                        res[did] = "lowered"
            elif what == "schedule":
                res = "disabled" if not self.sched_on[obj["id"]] else \
                    self.exec_target(obj["target"], obj.get("action") or {}, "system", t, changes)
            else:
                ev = obj
                typ = ev["type"]
                if typ == "cmd":
                    res = self.exec_target(ev["target"], ev.get("action") or {}, self.users[ev["user"]], t, changes)
                elif typ == "mode":
                    if self.mode != ev["value"]:
                        mode_change = ev["value"]
                    self.mode = ev["value"]
                    res = "applied"
                elif typ == "rule":
                    book = self.sched_on if ev["ref"] in self.sched_on else self.auto_on
                    book[ev["ref"]] = ev["enable"]
                    res = "applied"
                elif typ in ("offline", "online"):
                    if "offline" not in self.ab:
                        self.online[ev["device"]] = typ == "online"
                    res = "applied"
            self.trace.append({"t": t, "what": what, "id": obj.get("id") if isinstance(obj, dict) else None,
                               "res": res})
            if "automations" in self.ab:
                continue
            for a in self.w["automations"]:
                if not self.auto_on[a["id"]]:
                    continue
                tr = a["trigger"]
                fired = (mode_change is not None and mode_change == tr["value"]) if tr["type"] == "mode" else \
                    any(c[0] == tr["device"] and c[1] == tr["attr"] and c[3] == tr["value"] for c in changes)
                if fired:
                    r = self.exec_target(a["target"], a.get("action") or {}, "system", t, [])
                    self.trace.append({"t": t, "what": "automation", "id": a["id"], "res": r})
        if "cycle_end" not in self.ab:
            self.refresh(self.w["report_time"])
        return self.snapshot()

    def snapshot(self) -> dict:
        devs = {}
        for did, s in self.st.items():
            devs[did] = {k: v for k, v in s.items() if not k.startswith("_")}
            if self.devs[did]["kind"] in CYCLE_KINDS and devs[did]["program"] is None:
                devs[did]["program"] = "none"
        return {"devices": devs, "online": dict(self.online), "schedules": dict(self.sched_on),
                "automations": dict(self.auto_on), "mode": self.mode}


def simulate(world: dict, ablate: frozenset | set = frozenset()) -> dict:
    return Sim(world, frozenset(ablate)).run()


def initial_snapshot(world: dict) -> dict:
    devs = {}
    for d in world["devices"]:
        devs[d["id"]] = dict(d["state"])
        if d["kind"] in CYCLE_KINDS and devs[d["id"]]["program"] is None:
            devs[d["id"]]["program"] = "none"
    return {"devices": devs, "online": {d["id"]: True for d in world["devices"]},
            "schedules": {s["id"]: s["enabled"] for s in world["schedules"]},
            "automations": {a["id"]: a["enabled"] for a in world["automations"]}, "mode": world.get("mode", "home")}


def all_alternatives(world: dict) -> dict[str, dict]:
    alts = {ab: simulate(world, {ab}) for ab in ABLATIONS}
    alts["initial"] = initial_snapshot(world)
    return alts


# ---------------------------------------------------------------------------------------------
# World generation
# ---------------------------------------------------------------------------------------------
def rand_num(rng: random.Random, attr: str, lo: int | None = None, hi: int | None = None) -> int:
    vals = [v for v in domain("", attr) if (lo is None or v >= lo) and (hi is None or v <= hi)]
    return rng.choice(vals)


def make_devices(rng: random.Random, lang: str, n: int) -> list[dict]:
    counts: collections.Counter = collections.Counter()
    kinds: list[str] = ["light", "light"]
    while len(kinds) < n:
        k = wchoice(rng, [(k, v[5]) for k, v in KINDS.items() if counts[k] + kinds.count(k) < v[6]])
        kinds.append(k)
    rooms = rng.sample(GENERAL_ROOMS, rng.randint(3, 5))
    devices, names = [], set()
    for i, k in enumerate(kinds):
        allowed = KINDS[k][3]
        room = rng.choice(allowed) if allowed else rng.choice(rooms)
        if k == "lock":
            taken = {d["room"] for d in devices if d["kind"] == "lock"}
            room = rng.choice([r for r in allowed if r not in taken])
            name_en, name_zh = LOCK_NAMES[room]
        else:
            li = rng.randrange(len(KINDS[k][1]))
            name_en = f"{ROOMS[room][0].capitalize()} {KINDS[k][1][li]}"
            name_zh = f"{ROOMS[room][1]}{KINDS[k][2][li]}"
        name = name_en if lang == "en" else name_zh
        base, j = name, 2
        while name in names:
            name = f"{base} {j}"
            j += 1
        names.add(name)
        attrs = KINDS[k][0]
        st: dict[str, Any] = {}
        for a in attrs:
            if a == "power":
                st[a] = "on" if rng.random() < 0.4 else "off"
            elif a in NUM:
                lo, hi = NUM[a][:2]
                mid = {"brightness": (20, 90), "volume": (10, 70), "position": (0, 100), "target_temp": (18, 26),
                       "oven_temp": (150, 220), "water_temp": (40, 65), "humidity": (35, 60)}[a]
                st[a] = rand_num(rng, a, *mid)
            elif a == "speed":
                st[a] = rng.choice(SPEEDS)
            elif a == "mode":
                st[a] = rng.choice(MODES[k])
            elif a == "lock_state":
                st[a] = "locked" if rng.random() < 0.6 else "unlocked"
        dev = {"id": f"{k}_{i + 1}", "name": name, "kind": k, "room": room, "state": st}
        if k in CYCLE_KINDS:
            progs = [(p, max(15, d + rng.choice((-10, -5, 0, 5, 10)))) for p, d in PROGRAMS[k]]
            dev["programs"] = progs
            if rng.random() < 0.3:
                dev["state"] = {"status": "finished", "program": rng.choice(progs)[0]}
            else:
                dev["state"] = {"status": "idle", "program": None}
        if k in ("oven", "water_heater"):
            st["power"] = "on" if rng.random() < 0.2 else "off"
        devices.append(dev)
    return devices


def make_users(rng: random.Random, lang: str, compact: bool) -> list[dict]:
    pool = list(FIRST_EN if lang == "en" else NAMES_ZH)
    rng.shuffle(pool)
    roles = ["owner"] + (["adult"] if rng.random() < 0.7 else [])
    if rng.random() < 0.55:
        roles.append("guest")
    if rng.random() < 0.5:
        roles.append("child")
    if compact:
        roles = roles[:rng.randint(2, 3)] if len(roles) > 1 else roles + ["guest"]
    return [{"name": pool[i], "role": r} for i, r in enumerate(roles)]


def make_groups(rng: random.Random, lang: str, devices: list[dict], n: int) -> list[dict]:
    names = rng.sample(GROUP_EN if lang == "en" else GROUP_ZH, n)
    groups = []
    power = [d for d in devices if "power" in KINDS[d["kind"]][0]]
    for name in names:
        style = rng.choice(("lights", "mixed", "room"))
        if style == "lights":
            mem = [d for d in devices if d["kind"] == "light"]
            mem = rng.sample(mem, min(len(mem), rng.randint(2, 4)))
        elif style == "room":
            by_room = collections.defaultdict(list)
            for d in devices:
                by_room[d["room"]].append(d)
            rooms = [r for r, ds in sorted(by_room.items()) if len(ds) >= 2]
            mem = by_room[rng.choice(rooms)] if rooms else rng.sample(devices, 2)
        else:
            pool = [d for d in devices if d["kind"] not in CYCLE_KINDS]
            mem = rng.sample(pool, min(len(pool), rng.randint(2, 5)))
        if len(mem) < 2 and power:
            mem = rng.sample(power, min(2, len(power)))
        ids = sorted({d["id"] for d in mem}, key=lambda x: int(x.rsplit("_", 1)[1]))
        if len(ids) >= 2 and all(set(ids) != set(g["members"]) for g in groups):
            groups.append({"name": name, "members": ids})
    return groups


def random_action(rng: random.Random, dev: dict, policies: list[dict], bias: float = 0.45) -> dict:
    kind = dev["kind"]
    attrs = KINDS[kind][0]
    if kind in CYCLE_KINDS:
        if rng.random() < 0.8:
            return {"op": "start", "program": rng.choice(dev["programs"])[0]}
        return {"op": "cancel"}
    if kind == "lock":
        return {"op": rng.choice(("lock", "unlock"))}
    choices = []
    if "power" in attrs:
        choices += [("on", 2.0), ("off", 1.6), ("toggle", 0.6)]
    for a in attrs:
        if a in NUM:
            choices += [(f"set:{a}", 2.0), (f"adjust:{a}", 1.4)]
        elif a == "speed":
            choices += [("set:speed", 1.0), ("adjust:speed", 0.8)]
        elif a == "mode":
            choices += [("set:mode", 1.2)]
    op = wchoice(rng, choices)
    if ":" not in op:
        return {"op": op}
    kind_op, a = op.split(":")
    if a == "speed":
        if kind_op == "set":
            return {"op": "set", "attr": a, "value": rng.choice(SPEEDS)}
        return {"op": "adjust", "attr": a, "delta": rng.choice((1, -1))}
    if a == "mode":
        return {"op": "set", "attr": a, "value": rng.choice(MODES[kind])}
    lo, hi, step, _ = NUM[a]
    lim = [p for p in policies if p["kind"] == "limit" and p["attr"] == a and limit_covers(p, dev)]
    if kind_op == "set":
        if lim and rng.random() < bias:
            p = rng.choice(lim)
            v = rand_num(rng, a, lo=p["value"] + step) if p["bound"] == "max" and p["value"] < hi else \
                rand_num(rng, a, hi=p["value"] - step) if p["bound"] == "min" and p["value"] > lo else rand_num(rng, a)
            return {"op": "set", "attr": a, "value": v}
        return {"op": "set", "attr": a, "value": rand_num(rng, a)}
    mult = rng.choice((1, 2, 3, 4, 5, 6)) if a in ("target_temp",) else rng.choice((2, 3, 4, 5, 6))
    return {"op": "adjust", "attr": a, "delta": mult * step * rng.choice((1, -1))}


def make_policies(rng: random.Random, devices: list[dict], users: list[dict], compact: bool) -> list[dict]:
    pol: list[dict] = []
    num_devs = [(d, a) for d in devices for a in KINDS[d["kind"]][0] if a in NUM]
    n_limits = rng.choice((1, 1, 2)) if not compact else 1
    for _ in range(n_limits):
        if not num_devs:
            break
        d, a = rng.choice(num_devs)
        lo, hi, step, _ = NUM[a]
        bound = "max" if a != "target_temp" and a != "water_temp" or rng.random() < 0.5 else "min"
        if a == "position":
            bound = rng.choice(("max", "min"))
        if bound == "max":
            val = rand_num(rng, a, lo=lo + (hi - lo) // 3, hi=hi - 2 * step)
        else:
            val = rand_num(rng, a, lo=lo + 2 * step, hi=lo + 2 * (hi - lo) // 3)
        scope_style = rng.choice(("device", "device", "room_kind", "kind"))
        if scope_style == "device":
            scope: dict = {"device": d["id"]}
        elif scope_style == "room_kind":
            scope = {"kind": d["kind"], "room": d["room"]}
        else:
            scope = {"kind": d["kind"], "room": None}
        p = {"kind": "limit", "scope": scope, "attr": a, "bound": bound, "value": val,
             "on_violation": rng.choice(("clamp", "clamp", "reject"))}
        if any(q["kind"] == "limit" and q["attr"] == a and q["scope"] == scope for q in pol):
            continue
        pol.append(p)
    quiet_kinds = sorted({d["kind"] for d in devices if d["kind"] in ("speaker", "tv")})
    if quiet_kinds and rng.random() < (0.55 if not compact else 0.3):
        pol.append({"kind": "quiet", "kinds": quiet_kinds, "value": rng.choice((15, 20, 25, 30)), "start": None})
    high = [d for d in devices if KINDS[d["kind"]][4]]
    if len(high) >= 2 and rng.random() < (0.7 if not compact else 0.5):
        pol.append({"kind": "budget", "max_active": 1 if len(high) <= 3 or rng.random() < 0.5 else 2})
    roles = {u["role"] for u in users}
    for role in ("guest", "child"):
        if role not in roles or rng.random() > (0.7 if not compact else 0.5):
            continue
        present = sorted({d["kind"] for d in devices})
        if role == "guest":
            cand = [k for k in present if k in ("lock", "thermostat", "ac", "water_heater", "oven", "tv")]
        else:
            cand = [k for k in present if k in ("oven", "dryer", "washer", "water_heater", "lock", "tv", "speaker")]
        if not cand:
            continue
        kinds = sorted(rng.sample(cand, min(len(cand), rng.randint(1, 3))))
        pol.append({"kind": "role", "role": role, "kinds": kinds})
    return pol


def fit_initial(devices: list[dict], policies: list[dict]) -> None:
    for d in devices:
        for p in policies:
            if p["kind"] == "limit" and limit_covers(p, d) and p["attr"] in d["state"]:
                v = d["state"][p["attr"]]
                if (p["bound"] == "max" and v > p["value"]) or (p["bound"] == "min" and v < p["value"]):
                    d["state"][p["attr"]] = p["value"]


def make_scene(rng: random.Random, lang: str, name: str, devices: list[dict], policies: list[dict]) -> dict:
    pool = [d for d in devices if d["kind"] not in CYCLE_KINDS]
    picked = rng.sample(pool, min(len(pool), rng.randint(2, 4)))
    settings = []
    for d in picked:
        a = random_action(rng, d, policies, bias=0.3)
        if a["op"] in ("toggle", "adjust"):
            a = {"op": "on"} if "power" in KINDS[d["kind"]][0] else {"op": "set", "attr": "position",
                                                                     "value": rand_num(rng, "position")} \
                if d["kind"] == "blinds" else a
            if a["op"] == "adjust":
                continue
        settings.append((d["id"], a))
    return {"name": name, "settings": settings}


def make_world(idx: int, lang: str, compact: bool) -> tuple[dict | None, str | None]:
    rng = row_rng("world", idx)
    devices = make_devices(rng, lang, rng.randint(4, 5) if compact else rng.randint(8, 13))
    users = make_users(rng, lang, compact)
    groups = make_groups(rng, lang, devices, 0 if compact and rng.random() < 0.5 else
                         (1 if compact else rng.randint(1, 3)))
    policies = make_policies(rng, devices, users, compact)
    if not policies:
        return None, "no_policy"
    fit_initial(devices, policies)
    scene_names = rng.sample(SCENE_EN if lang == "en" else SCENE_ZH, 2)
    scenes = [] if compact else [make_scene(rng, lang, scene_names[i], devices, policies)
                                 for i in range(rng.choice((0, 1, 1, 2)))]
    scenes = [s for s in scenes if len(s["settings"]) >= 2]
    t0 = rng.randrange(6 * 60, 9 * 60 + 1, 5)
    n_cmd = rng.randint(4, 6) if compact else rng.randint(10, 16)
    # timestamps: distinct minutes, increasing
    times, t = [], t0
    for _ in range(n_cmd + 4):
        t += rng.randint(4, 55)
        times.append(t)
    if times[-1] > 22 * 60:
        return None, "timeline_too_long"
    by_id = {d["id"]: d for d in devices}
    focus = set()
    for p in policies:
        if p["kind"] == "limit":
            focus |= {d["id"] for d in devices if limit_covers(p, d)}
        elif p["kind"] == "quiet":
            focus |= {d["id"] for d in devices if d["kind"] in p["kinds"]}
        elif p["kind"] == "budget":
            focus |= {d["id"] for d in devices if KINDS[d["kind"]][4]}
        elif p["kind"] == "role":
            focus |= {d["id"] for d in devices if d["kind"] in p["kinds"]}
    blocked_roles = {p["role"]: p["kinds"] for p in policies if p["kind"] == "role"}
    # schedules
    n_sched = (rng.choice((0, 1)) if compact else rng.randint(1, 3))
    schedules = []
    for i in range(n_sched):
        at = rng.choice(times[:n_cmd]) if rng.random() < 0.3 else rng.randrange(t0 + 5, times[n_cmd - 1], 5)
        if rng.random() < 0.3 and groups:
            g = rng.choice(groups)
            target = {"type": "group", "ref": g["name"]}
            act = rng.choice(({"op": "off"}, {"op": "on"}))
        elif rng.random() < 0.2 and scenes:
            target, act = {"type": "scene", "ref": rng.choice(scenes)["name"]}, None
        else:
            d = by_id[rng.choice(sorted(focus))] if focus and rng.random() < 0.5 else rng.choice(devices)
            target, act = {"type": "device", "ref": d["id"]}, random_action(rng, d, policies)
        schedules.append({"id": f"S{i + 1}", "at": at, "target": target, "action": act,
                          "enabled": rng.random() < 0.9})
    # commands
    events: list[dict] = []
    user_w = [(u["name"], {"owner": 3, "adult": 2, "guest": 1.3, "child": 1.3}[u["role"]]) for u in users]
    for i in range(n_cmd):
        t = times[i]
        user = wchoice(rng, user_w)
        role = next(u["role"] for u in users if u["name"] == user)
        via = rng.randrange(len(VIA_EN))
        r = rng.random()
        if r < 0.13 and groups:
            g = rng.choice(groups)
            mem = [by_id[x] for x in g["members"]]
            opts = [{"op": "off"}, {"op": "on"}]
            if any(d["kind"] == "light" for d in mem):
                opts.append({"op": "set", "attr": "brightness", "value": rand_num(rng, "brightness")})
            if any("volume" in KINDS[d["kind"]][0] for d in mem):
                opts.append({"op": "adjust", "attr": "volume", "delta": rng.choice((10, 20, 30, -10, -20))})
            events.append({"type": "cmd", "t": t, "user": user, "via": via, "target": {"type": "group",
                                                                                       "ref": g["name"]},
                           "action": rng.choice(opts)})
            continue
        if r < 0.19 and scenes:
            events.append({"type": "cmd", "t": t, "user": user, "via": via,
                           "target": {"type": "scene", "ref": rng.choice(scenes)["name"]}, "action": None})
            continue
        if r < 0.23 and schedules:
            s = rng.choice(schedules)
            events.append({"type": "rule", "t": t, "user": user, "via": via, "ref": s["id"],
                           "enable": not s["enabled"] if rng.random() < 0.5 else rng.random() < 0.3})
            continue
        if role in blocked_roles and rng.random() < 0.5:
            cand = [d for d in devices if d["kind"] in blocked_roles[role]]
            d = rng.choice(cand)
        elif focus and rng.random() < 0.5:
            d = by_id[rng.choice(sorted(focus))]
        else:
            d = rng.choice(devices)
        events.append({"type": "cmd", "t": t, "user": user, "via": via, "target": {"type": "device", "ref": d["id"]},
                       "action": random_action(rng, d, policies)})
    # automations (triggers on changes that the log tries to make, or on home mode)
    automations = []
    n_auto = 0 if compact and rng.random() < 0.6 else (1 if compact else rng.choice((0, 1, 1, 2, 2)))
    cmd_devs = [e for e in events if e["type"] == "cmd" and e["target"]["type"] == "device"]
    use_mode = n_auto > 0 and rng.random() < 0.3
    for i in range(n_auto):
        if use_mode and i == 0:
            trig = {"type": "mode", "value": "away"}
        else:
            cands = []
            for e in cmd_devs:
                a, d = e["action"], by_id[e["target"]["ref"]]
                if a["op"] in ("on", "off"):
                    cands.append({"type": "change", "device": d["id"], "attr": "power", "value": a["op"]})
                elif a["op"] in ("lock", "unlock"):
                    cands.append({"type": "change", "device": d["id"], "attr": "lock_state",
                                  "value": "locked" if a["op"] == "lock" else "unlocked"})
                elif a["op"] == "start":
                    cands.append({"type": "change", "device": d["id"], "attr": "status", "value": "running"})
            if not cands:
                break
            trig = rng.choice(cands)
        others = [d for d in devices if trig.get("device") != d["id"] and d["kind"] not in CYCLE_KINDS]
        if groups and rng.random() < 0.3:
            target = {"type": "group", "ref": rng.choice(groups)["name"]}
            act = rng.choice(({"op": "off"}, {"op": "on"}))
        else:
            d = rng.choice(others)
            target, act = {"type": "device", "ref": d["id"]}, random_action(rng, d, policies)
        if trig["type"] == "mode" and rng.random() < 0.5:
            locks = [d for d in devices if d["kind"] == "lock"]
            if locks:
                target, act = {"type": "device", "ref": rng.choice(locks)["id"]}, {"op": "lock"}
        a = {"id": f"A{i + 1}", "trigger": trig, "target": target, "action": act, "enabled": True}
        if any(json.dumps(a["trigger"], sort_keys=True) == json.dumps(b["trigger"], sort_keys=True)
               for b in automations):
            continue
        automations.append(a)
    if any(a["trigger"]["type"] == "mode" for a in automations):
        slot = rng.randrange(1, n_cmd)
        e = events[slot]
        events[slot] = {"type": "mode", "t": e["t"], "user": e["user"], "via": e["via"], "value": "away"}
        if rng.random() < 0.4 and slot + 1 < n_cmd:
            e2 = events[slot + 1]
            events[slot + 1] = {"type": "mode", "t": e2["t"], "user": e2["user"], "via": e2["via"], "value": "home"}
    if automations and not compact and rng.random() < 0.25:
        slot = rng.randrange(0, n_cmd)
        e = events[slot]
        a = rng.choice(automations)
        events[slot] = {"type": "rule", "t": e["t"], "user": e["user"], "via": e["via"], "ref": a["id"],
                        "enable": False}
    # offline / online events on simple devices
    simple = [d for d in devices if d["kind"] in ("light", "plug", "fan", "purifier", "blinds", "humidifier")]
    if simple and rng.random() < (0.45 if not compact else 0.25):
        d = rng.choice(simple)
        i1 = rng.randrange(0, n_cmd - 1)
        t_off = times[i1] + 1 if times[i1] + 1 < times[i1 + 1] else None
        if t_off is not None:
            events.append({"type": "offline", "t": t_off, "device": d["id"]})
            later = [x for x in range(i1 + 1, n_cmd)]
            if later and rng.random() < 0.5:
                i2 = rng.choice(later)
                if times[i2] + 1 < times[i2 + 1]:
                    events.append({"type": "online", "t": times[i2] + 1, "device": d["id"]})
            # make sure the log touches the device while it is offline
            hits = [e for e in events if e["type"] == "cmd" and e["t"] > t_off and e["target"]["type"] == "device"]
            if hits and not any(e["target"]["ref"] == d["id"] for e in hits):
                e = rng.choice(hits)
                e["target"] = {"type": "device", "ref": d["id"]}
                e["action"] = random_action(rng, d, policies)
    events.sort(key=lambda e: e["t"])
    for p in policies:
        if p["kind"] == "quiet":
            p["start"] = rng.randrange(times[max(0, n_cmd // 3 - 1)], times[n_cmd - 1], 15) // 15 * 15
    last = max([e["t"] for e in events] + [s["at"] for s in schedules] +
               [p["start"] for p in policies if p["kind"] == "quiet"])
    report = last + rng.randint(5, 150)
    if report > 23 * 60 + 50:
        return None, "timeline_too_long"
    world = {"idx": idx, "lang": lang, "compact": compact, "devices": devices, "users": users, "groups": groups,
             "scenes": scenes, "policies": policies, "schedules": schedules, "automations": automations,
             "events": events, "report_time": report, "mode": "home", "start": t0}
    return world, None


# ---------------------------------------------------------------------------------------------
# Text rendering
# ---------------------------------------------------------------------------------------------
def dname(w: dict, did: str) -> str:
    return next(d["name"] for d in w["devices"] if d["id"] == did)


def dev_of(w: dict, did: str) -> dict:
    return next(d for d in w["devices"] if d["id"] == did)


def target_text(w: dict, target: dict, lang: str) -> str:
    if target["type"] == "device":
        return dname(w, target["ref"])
    if target["type"] == "group":
        return f'the "{target["ref"]}" group' if lang == "en" else f"“{target['ref']}”分组"
    return target["ref"]


def action_text(w: dict, target: dict, act: dict | None, lang: str) -> str:
    if target["type"] == "scene":
        return f'activate the scene "{target["ref"]}"' if lang == "en" else f"启动场景“{target['ref']}”"
    t = target_text(w, target, lang)
    op = act["op"]
    en = lang == "en"
    if op == "on":
        return f"turn on {t}" if en else f"打开{t}"
    if op == "off":
        return f"turn off {t}" if en else f"关闭{t}"
    if op == "toggle":
        return f"toggle {t} (switch its power to the opposite)" if en else f"切换{t}的开关（开变关、关变开）"
    if op == "lock":
        return f"lock {t}" if en else f"锁上{t}"
    if op == "unlock":
        return f"unlock {t}" if en else f"解锁{t}"
    if op == "cancel":
        return f"cancel the cycle on {t}" if en else f"取消{t}当前的程序"
    if op == "start":
        p = act["program"]
        return f'start {t} on the "{p}" programme' if en else f"以“{VAL_ZH[p]}”程序启动{t}"
    a = act["attr"]
    an = attr_name(a, lang)
    if op == "set":
        v = fmt_val(a, act["value"], lang)
        if a == "position":
            if act["value"] == 100:
                return f"open {t} fully" if en else f"把{t}完全打开"
            if act["value"] == 0:
                return f"close {t} fully" if en else f"把{t}完全关上"
            return f"open {t} to {v}" if en else f"把{t}打开到{v}"
        if a == "mode":
            return f"switch {t} to {v} mode" if en else f"把{t}切换到{v}模式"
        if a == "speed":
            return f"set {t} to {v} speed" if en else f"把{t}的风速设为{v}"
        return f"set the {an} of {t} to {v}" if en else f"把{t}的{an}设为{v}"
    d = act["delta"]
    if a == "speed":
        return (f"turn {t} {'up' if d > 0 else 'down'} one speed step" if en
                else f"把{t}的风速调{'高' if d > 0 else '低'}一档")
    amount = fmt_val(a, abs(d), lang)
    return (f"{'raise' if d > 0 else 'lower'} the {an} of {t} by {amount}" if en
            else f"把{t}的{an}调{'高' if d > 0 else '低'}{amount}")


def event_text(w: dict, e: dict, lang: str, with_time: bool = True) -> str:
    en = lang == "en"
    tm = hhmm(e["t"]) + (" " if en else " ") if with_time else ""
    if e["type"] in ("offline", "online"):
        n = dname(w, e["device"])
        if e["type"] == "offline":
            return f"{tm}[system] {n} lost its connection (offline)" if en else f"{tm}【系统】{n}断开连接（离线）"
        return f"{tm}[system] {n} is back online" if en else f"{tm}【系统】{n}重新上线"
    via = VIA_EN[e["via"]] if en else VIA_ZH[e["via"]]
    who = f"{e['user']} via {via}: " if en else f"{e['user']}（{via}）："
    if e["type"] == "mode":
        v = e["value"]
        return f"{tm}{who}set the home mode to {v}" if en else f"{tm}{who}把家庭模式设为{VAL_ZH[v]}"
    if e["type"] == "rule":
        verb = ("resume" if e["enable"] else "pause") if en else ("恢复" if e["enable"] else "暂停")
        return f"{tm}{who}{verb} {e['ref']}" if en else f"{tm}{who}{verb}{e['ref']}"
    return f"{tm}{who}{action_text(w, e['target'], e.get('action'), lang)}"


def scope_text(w: dict, sc: dict, lang: str) -> str:
    en = lang == "en"
    if "device" in sc:
        return dname(w, sc["device"])
    if sc.get("room"):
        r = ROOMS[sc["room"]][0 if en else 1]
        return f"every {KIND_EN[sc['kind']]} in the {r}" if en else f"{r}的每台{KIND_ZH[sc['kind']]}"
    return f"every {KIND_EN[sc['kind']]}" if en else f"每台{KIND_ZH[sc['kind']]}"


def kinds_list(kinds: list[str], lang: str) -> str:
    if lang == "en":
        xs = [KIND_EN_PL[k] for k in kinds]
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    return "、".join(KIND_ZH[k] for k in kinds)


def policy_text(w: dict, p: dict, lang: str) -> str:
    en = lang == "en"
    if p["kind"] == "limit":
        s, a = scope_text(w, p["scope"], lang), p["attr"]
        v = fmt_val(a, p["value"], lang)
        an = attr_name(a, lang)
        if p["bound"] == "max":
            if p["on_violation"] == "clamp":
                return (f"The {an} of {s} may not go above {v}; a request for more is set to {v} instead." if en
                        else f"{s}的{an}不得高于{v}；超出的请求会被改为{v}。")
            return (f"The {an} of {s} may not go above {v}; a request for more is rejected." if en
                    else f"{s}的{an}不得高于{v}；超出的请求会被拒绝。")
        if p["on_violation"] == "clamp":
            return (f"The {an} of {s} may not go below {v}; a request for less is set to {v} instead." if en
                    else f"{s}的{an}不得低于{v}；低于它的请求会被改为{v}。")
        return (f"The {an} of {s} may not go below {v}; a request for less is rejected." if en
                else f"{s}的{an}不得低于{v}；低于它的请求会被拒绝。")
    if p["kind"] == "quiet":
        k, v, t = kinds_list(p["kinds"], lang), p["value"], hhmm(p["start"])
        return (f"Quiet hours start at {t}: from then on the volume of {k} is capped at {v}; at {t} anything louder "
                f"is turned down to {v}, and later requests above {v} are set to {v}." if en else
                f"{t}起进入静音时段：{k}的音量上限为{v}；{t}时高于{v}的会被调到{v}，之后超过{v}的请求一律改为{v}。")
    if p["kind"] == "budget":
        high = [d["name"] for d in w["devices"] if KINDS[d["kind"]][4]]
        k = p["max_active"]
        names = ", ".join(high) if en else "、".join(high)
        return (f"Power budget: at most {k} of the high-power appliances ({names}) may be active at the same time "
                f"(active = switched on, or in the middle of a cycle); a command that would exceed this is rejected."
                if en else
                f"用电上限：大功率电器（{names}）同时处于工作状态的最多{k}台（工作 = 已开启或正在运行程序）；"
                f"会超出上限的指令被拒绝。")
    role = ROLE_EN[p["role"]] if en else ROLE_ZH[p["role"]]
    k = kinds_list(p["kinds"], lang)
    return (f"Any command from a {role} to the {k} is rejected, including through groups and scenes." if en
            else f"{role}对{k}发出的任何指令都会被拒绝（通过分组或场景发出的也一样）。")


def trigger_text(w: dict, tr: dict, lang: str) -> str:
    en = lang == "en"
    if tr["type"] == "mode":
        return f"the home mode changes to {tr['value']}" if en else f"家庭模式切换为{VAL_ZH[tr['value']]}"
    n = dname(w, tr["device"])
    v = tr["value"]
    if tr["attr"] == "power":
        return f"{n} is switched {v}" if en else f"{n}被{'打开' if v == 'on' else '关闭'}"
    if tr["attr"] == "lock_state":
        return f"{n} becomes {v}" if en else f"{n}变为{VAL_ZH[v]}"
    return f"{n} starts a cycle" if en else f"{n}开始运行程序"


def automation_text(w: dict, a: dict, lang: str) -> str:
    act = action_text(w, a["target"], a.get("action"), lang)
    if lang == "en":
        return f"{a['id']}: when {trigger_text(w, a['trigger'], lang)}, {act}"
    return f"{a['id']}：当{trigger_text(w, a['trigger'], lang)}时，{act}"


def schedule_text(w: dict, s: dict, lang: str) -> str:
    act = action_text(w, s["target"], s.get("action"), lang)
    if lang == "en":
        return f"{s['id']} at {hhmm(s['at'])}: {act}" + ("" if s["enabled"] else " (currently paused)")
    return f"{s['id']} {hhmm(s['at'])}：{act}" + ("" if s["enabled"] else "（当前已暂停）")


def settings_text(d: dict, lang: str) -> str:
    parts = []
    for a in KINDS[d["kind"]][0]:
        v = d["state"].get(a)
        if a == "program":
            if d["state"]["status"] == "idle":
                continue
            v = v or "none"
        parts.append(f"{attr_name(a, lang)} {fmt_val(a, v, lang)}" if lang == "en" else
                     f"{attr_name(a, lang)}{fmt_val(a, v, lang)}")
    if d["kind"] in CYCLE_KINDS:
        progs = ", ".join(f"{p} {m} min" for p, m in d["programs"]) if lang == "en" else \
            "、".join(f"{VAL_ZH[p]}{m}分钟" for p, m in d["programs"])
        parts.append(f"programmes: {progs}" if lang == "en" else f"程序：{progs}")
    return ", ".join(parts) if lang == "en" else "，".join(parts)


def device_line(d: dict, lang: str) -> str:
    if lang == "en":
        return f"{d['name']} ({KIND_EN[d['kind']]}, {ROOMS[d['room']][0]}): {settings_text(d, lang)}"
    return f"{d['name']}（{KIND_ZH[d['kind']]}，{ROOMS[d['room']][1]}）：{settings_text(d, lang)}"


def features(w: dict) -> set[str]:
    f = set()
    if w["schedules"]:
        f.add("schedules")
    if w["automations"]:
        f.add("automations")
    if w["groups"] or w["scenes"]:
        f.add("groups")
    if any(e["type"] == "offline" for e in w["events"]):
        f.add("offline")
    if any(d["kind"] in CYCLE_KINDS for d in w["devices"]):
        f.add("cycles")
    if any(d["kind"] in ("fan", "purifier") for d in w["devices"]):
        f.add("speed")
    if any(e["type"] == "rule" for e in w["events"]):
        f.add("pause")
    if any(p["kind"] == "role" for p in w["policies"]):
        f.add("roles")
    return f


CONV_EN = {
    "order": ("Entries are processed in time order; house rules apply to every change, whoever or whatever makes it.",
              "Process everything in time order; the house rules apply to every change."),
    "schedules": ("A scheduled action runs before a manual command at the same minute, and only if its schedule is "
                  "active at that moment.",
                  "At the same minute a schedule runs first, then manual commands; paused schedules do nothing."),
    "reject": ("A rejected or ignored command changes nothing on that device; other devices reached by the same "
               "command are still handled one by one.",
               "Rejections are per device: a rejected device stays as it was, the other targeted devices still "
               "change."),
    "range": ("Numeric settings stay inside the device range ({ranges}); a request outside it is set to the nearest "
              "end.",
              "Device ranges: {ranges}; values past an end are set to that end."),
    "power": ("Changing a setting other than power never switches a device on or off.",
              "Only power commands switch devices on or off; other settings leave power as it is."),
    "groups": ("A group or scene command affects only the devices that support the requested change; the others "
               "are left alone.",
               "Groups and scenes only change the members that support the requested setting."),
    "offline": ("An offline device ignores every command until it is back online, and keeps its settings.",
                "Offline devices ignore all commands until they reconnect; their settings stay as they were."),
    "automations": ("An automation runs right after the change that triggers it (a change to the stated value) and "
                    "does not trigger other automations; a paused automation does nothing.",
                    "Automations fire once, immediately after their trigger change; changes they make trigger no "
                    "further automations; paused ones do nothing."),
    "system": ("Schedules and automations act as the system: rules about who may issue commands do not apply to "
               "them, all other house rules do.",
               "Schedules and automations are not limited by rules about people, only by the other house rules."),
    "cycles": ("A started programme runs for its listed length and then shows as finished; starting a machine that "
               "is still running is rejected; cancelling makes it idle with no programme.",
               "A programme ends after its listed minutes (status finished); a running machine rejects a new start; "
               "cancel sets it to idle with no programme."),
    "speed": ("Speed steps are low < medium < high; stepping past an end leaves the speed at that end.",
              "Speeds: low < medium < high; one step past an end stays at the end."),
}
CONV_ZH = {
    "order": ("所有条目按时间顺序处理；无论改动由谁或什么触发，都要遵守家规。", "按时间先后处理；每一次改动都受家规约束。"),
    "schedules": ("同一分钟内，定时任务先于手动指令执行，并且只有在该任务处于启用状态时才会执行。",
                  "同一分钟先执行定时任务，再执行手动指令；已暂停的定时任务不执行。"),
    "reject": ("被拒绝或被忽略的指令不会改变该设备；同一指令涉及的其他设备仍逐台处理。",
               "拒绝按设备计算：被拒绝的设备保持原样，其他目标设备照常改变。"),
    "range": ("数值设置不会超出设备范围（{ranges}）；超出范围的请求取最近的端点。", "设备范围：{ranges}；超出端点的值按端点处理。"),
    "power": ("改变电源以外的设置不会打开或关闭设备。", "只有开关指令会改变电源；其他设置不影响开关状态。"),
    "groups": ("分组或场景指令只改变支持该设置的设备，其余设备不受影响。", "分组和场景只作用于支持该设置的成员。"),
    "offline": ("离线设备在重新上线之前忽略所有指令，并保持原有设置。", "设备离线期间忽略一切指令，设置保持不变，直到重新上线。"),
    "automations": ("自动化在触发它的改动（变为所写的值）发生后立即执行，它造成的改动不会再触发其他自动化；已暂停的自动化不执行。",
                    "自动化在触发改动后立刻执行一次；其改动不再触发别的自动化；暂停的自动化不起作用。"),
    "system": ("定时任务和自动化以系统身份执行：关于谁能发指令的家规对它们不适用，其他家规照常适用。",
               "定时任务和自动化不受针对人员的家规限制，但受其他家规约束。"),
    "cycles": ("启动的程序按所列时长运行，结束后状态为已完成；机器仍在运行时再次启动会被拒绝；取消后变为空闲且没有程序。",
               "程序运行到所列分钟数后变为已完成；运行中的机器拒绝新的启动；取消后为空闲、无程序。"),
    "speed": ("风速档位：低 < 中 < 高；超过端点的调档保持在端点。", "风速：低 < 中 < 高；越过端点仍停在端点。"),
}


def conventions(w: dict, lang: str, variant: int) -> list[str]:
    f = features(w)
    keys = ["order"] + (["schedules"] if "schedules" in f else []) + ["reject", "range", "power"]
    keys += [k for k in ("groups", "offline", "automations", "cycles", "speed") if k in f]
    if ("schedules" in f or "automations" in f) and "roles" in f:
        keys.append("system")
    attrs = sorted({a for d in w["devices"] for a in KINDS[d["kind"]][0] if a in NUM})
    if lang == "en":
        ranges = "; ".join(f"{ATTR_EN[a]} {NUM[a][0]}-{NUM[a][1]}{NUM[a][3]}" for a in attrs)
    else:
        ranges = "；".join(f"{ATTR_ZH[a]}{NUM[a][0]}-{NUM[a][1]}{NUM[a][3].strip()}" for a in attrs)
    pool = CONV_EN if lang == "en" else CONV_ZH
    return [pool[k][variant % 2].format(ranges=ranges) for k in keys]


LAYOUT_KEYS = {
    "devices": ("devices", "device_list", "inventory"), "people": ("household", "residents", "people"),
    "groups": ("groups", "device_groups"), "scenes": ("scenes", "presets"),
    "rules": ("house_rules", "policies", "restrictions"), "autos": ("automations", "triggers"),
    "scheds": ("schedules", "timers"), "log": ("command_log", "event_log", "activity"),
    "time": ("check_time", "report_time", "evaluate_at"), "conv": ("conventions", "processing_notes", "engine_rules"),
}


def render_state(w: dict, layout: str, rng: random.Random) -> dict:
    lang = w["lang"]
    en = lang == "en"
    k = {name: rng.choice(v) for name, v in LAYOUT_KEYS.items()}
    conv = conventions(w, lang, rng.randrange(2))
    people = [{"name": u["name"], "role": ROLE_EN[u["role"]] if en else ROLE_ZH[u["role"]]} for u in w["users"]]
    st: dict[str, Any] = {}
    if layout == "structured":
        devs = []
        for d in w["devices"]:
            o: dict[str, Any] = {"id": d["id"], "name": d["name"], "type": KIND_EN[d["kind"]] if en else KIND_ZH[d["kind"]],
                                 "room": ROOMS[d["room"]][0 if en else 1],
                                 "settings": {a: (d["state"].get(a) if a != "program" else d["state"].get(a) or "none")
                                              for a in KINDS[d["kind"]][0]}}
            if not en:
                o["settings"] = {a: (fmt_val(a, v, lang) if a not in NUM else v) for a, v in o["settings"].items()}
            if d["kind"] in CYCLE_KINDS:
                o["programmes_min"] = {(p if en else VAL_ZH[p]): m for p, m in d["programs"]}
            devs.append(o)
        st[k["devices"]] = devs
        st[k["people"]] = people
        if w["groups"]:
            st[k["groups"]] = {g["name"]: [dname(w, x) for x in g["members"]] for g in w["groups"]}
        if w["scenes"]:
            st[k["scenes"]] = {s["name"]: [action_text(w, {"type": "device", "ref": did}, a, lang)
                                           for did, a in s["settings"]] for s in w["scenes"]}
        st[k["rules"]] = [{"rule": f"R{i + 1}", "text": policy_text(w, p, lang)} for i, p in enumerate(w["policies"])]
        if w["schedules"]:
            st[k["scheds"]] = [{"id": s["id"], "at": hhmm(s["at"]), "do": action_text(w, s["target"], s.get("action"),
                                                                                      lang),
                                "active": s["enabled"]} for s in w["schedules"]]
        if w["automations"]:
            st[k["autos"]] = [{"id": a["id"], "when": trigger_text(w, a["trigger"], lang),
                               "then": action_text(w, a["target"], a.get("action"), lang), "active": True}
                              for a in w["automations"]]
        st[k["log"]] = [{"time": hhmm(e["t"]), "entry": event_text(w, e, lang, with_time=False)} for e in w["events"]]
    elif layout == "lines":
        st[k["devices"]] = [device_line(d, lang) for d in w["devices"]]
        st[k["people"]] = [f"{u['name']} ({u['role']})" if en else f"{u['name']}（{u['role']}）" for u in people]
        if w["groups"]:
            st[k["groups"]] = [f"{g['name']}: " + ", ".join(dname(w, x) for x in g["members"]) if en else
                               f"{g['name']}：" + "、".join(dname(w, x) for x in g["members"]) for g in w["groups"]]
        if w["scenes"]:
            st[k["scenes"]] = [f"{s['name']}: " + "; ".join(action_text(w, {"type": "device", "ref": did}, a, lang)
                                                            for did, a in s["settings"]) if en else
                               f"{s['name']}：" + "；".join(action_text(w, {"type": "device", "ref": did}, a, lang)
                                                           for did, a in s["settings"]) for s in w["scenes"]]
        st[k["rules"]] = [f"R{i + 1}. {policy_text(w, p, lang)}" for i, p in enumerate(w["policies"])]
        if w["schedules"]:
            st[k["scheds"]] = [schedule_text(w, s, lang) for s in w["schedules"]]
        if w["automations"]:
            st[k["autos"]] = [automation_text(w, a, lang) for a in w["automations"]]
        st[k["log"]] = [event_text(w, e, lang) for e in w["events"]]
    else:  # rooms
        rooms: dict[str, list[str]] = collections.defaultdict(list)
        for d in w["devices"]:
            rooms[ROOMS[d["room"]][0 if en else 1]].append(f"{d['name']}: {settings_text(d, lang)}" if en else
                                                           f"{d['name']}：{settings_text(d, lang)}")
        st["rooms"] = dict(rooms)
        st[k["people"]] = {u["name"]: u["role"] for u in people}
        extra = []
        for g in w["groups"]:
            extra.append((f"group {g['name']}: " + ", ".join(dname(w, x) for x in g["members"])) if en else
                         f"分组 {g['name']}：" + "、".join(dname(w, x) for x in g["members"]))
        for s in w["scenes"]:
            extra.append((f"scene {s['name']}: " + "; ".join(action_text(w, {"type": "device", "ref": did}, a, lang)
                                                             for did, a in s["settings"])) if en else
                         f"场景 {s['name']}：" + "；".join(action_text(w, {"type": "device", "ref": did}, a, lang)
                                                          for did, a in s["settings"]))
        if extra:
            st["groups_and_scenes"] = extra
        st[k["rules"]] = " ".join(f"(R{i + 1}) {policy_text(w, p, lang)}" for i, p in enumerate(w["policies"]))
        routines = [schedule_text(w, s, lang) for s in w["schedules"]] + \
            [automation_text(w, a, lang) for a in w["automations"]]
        if routines:
            st["routines"] = routines
        st[k["log"]] = "\n".join(event_text(w, e, lang) for e in w["events"])
    st[k["time"]] = hhmm(w["report_time"])
    st[k["conv"]] = conv
    return st


def render_inline(w: dict, rng: random.Random) -> str:
    lang = w["lang"]
    en = lang == "en"
    H = (("Devices", "People", "Groups", "House rules", "Schedules", "Automations", "Log", "Check time", "Notes")
         if en else ("设备", "人员", "分组", "家规", "定时任务", "自动化", "日志", "查看时间", "说明"))
    out = [f"{H[0]}:" if en else f"{H[0]}："] + [f"- {device_line(d, lang)}" for d in w["devices"]]
    out.append((f"{H[1]}: " if en else f"{H[1]}：") + (", ".join(f"{u['name']} ({ROLE_EN[u['role']]})"
                                                              for u in w["users"]) if en else
                                                    "、".join(f"{u['name']}（{ROLE_ZH[u['role']]}）" for u in w["users"])))
    for g in w["groups"]:
        out.append((f"{H[2]}: {g['name']} = " + ", ".join(dname(w, x) for x in g["members"])) if en else
                   f"{H[2]}：{g['name']} = " + "、".join(dname(w, x) for x in g["members"]))
    out.append(f"{H[3]}:" if en else f"{H[3]}：")
    out += [f"- {policy_text(w, p, lang)}" for p in w["policies"]]
    if w["schedules"]:
        out.append((f"{H[4]}: " if en else f"{H[4]}：") + "; ".join(schedule_text(w, s, lang) for s in w["schedules"]))
    if w["automations"]:
        out.append((f"{H[5]}: " if en else f"{H[5]}：") + "; ".join(automation_text(w, a, lang)
                                                                    for a in w["automations"]))
    out.append(f"{H[6]}:" if en else f"{H[6]}：")
    out += [f"- {event_text(w, e, lang)}" for e in w["events"]]
    out.append((f"{H[7]}: " if en else f"{H[7]}：") + hhmm(w["report_time"]))
    out.append((f"{H[8]}: " if en else f"{H[8]}：") + " ".join(conventions(w, lang, rng.randrange(2))))
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------
# Instruction pools (our own wording)
# ---------------------------------------------------------------------------------------------
PRE_EN = [
    "Replay the smart-home log against the setup and the house rules.",
    "Work through the home's command log in order, applying every rule.",
    "Simulate the household devices through the whole log.",
    "Using the device setup, rules, routines and log, work out the final situation.",
    "Trace each logged command and routine through the house rules.",
    "Follow the log from the first entry to the check time.",
    "Apply the log to the devices exactly as the home controller would.",
    "Step through the timeline of this smart home.",
    "Consider the home after every logged event has been processed.",
    "Run the command history against the device settings and restrictions.",
    "Determine the device states produced by the log.",
    "Play back the recorded activity for this home.",
    "Take the starting settings and apply the log, the schedules and the automations.",
    "Based on the home controller data, reason about the end state.",
    "Evaluate the home at the check time after all activity.",
    "Walk through the activity log, keeping track of every device.",
    "Keep the rules, schedules and automations in mind while replaying the log.",
    "Apply every entry of the log in time order.",
    "Model how the controller handles each request in the log.",
    "Reconstruct the device settings at the check time.",
    "Account for rejected, adjusted and ignored commands when replaying the log.",
    "Answer from the simulated state of the home at the check time.",
]
PRE_ZH = [
    "按照设备设置和家规重放这份智能家居日志。", "按时间顺序处理家中的指令日志，并应用每一条规则。",
    "把整份日志在这些家居设备上模拟一遍。", "结合设备设置、家规、定时任务和日志，推算最终状态。",
    "逐条追踪日志中的指令和定时任务，并套用家规。", "从第一条记录一直推演到查看时间。",
    "像家居控制器那样把日志应用到设备上。", "按时间线逐步推演这个智能家居。",
    "考虑所有日志事件处理完之后的家居状态。", "把指令历史套用到设备设置和限制上。",
    "确定日志执行后各设备的状态。", "回放这户人家的操作记录。", "从初始设置出发，依次应用日志、定时任务和自动化。",
    "根据家居控制器的数据推断最终状态。", "评估所有活动结束后、查看时间点的家居状态。",
    "逐条阅读操作日志，记录每台设备的变化。", "重放日志时要注意家规、定时任务和自动化。",
    "按时间顺序执行日志中的每一条。", "模拟控制器对日志中每个请求的处理。", "还原查看时间点各设备的设置。",
    "重放日志时要考虑被拒绝、被调整和被忽略的指令。",
]
TF_EN = ["True or false: {c}.", "{C}. Is this correct?", "Check this statement: {c}.", "Does this hold? {C}.",
         "Is it true that {c}?", "Verify: {c}.", "Statement: {c}. True?", "{C} - yes or no?"]
TF_ZH = ["判断正误：{c}。", "{c}，对吗？", "请核实这句话：{c}。", "以下说法是否成立？{c}。", "{c}，这一说法正确吗？",
         "是否属实：{c}？"]
CLAIM_EN = {
    "power_on": "at {T}, {d} is switched on", "power_off": "at {T}, {d} is switched off",
    "lock_locked": "at {T}, {d} is locked", "lock_unlocked": "at {T}, {d} is unlocked",
    "value": "at {T}, the {a} of {d} is {v}", "running": "at {T}, {d} is still in the middle of a cycle",
    "finished": "by {T}, {d} has finished a cycle and shows as finished",
    "higher": "at {T}, the {a} of {d} is higher than the {a} of {d2}",
    "lower": "at {T}, the {a} of {d} is lower than the {a} of {d2}",
    "count_room": "at {T}, exactly {k} of the switchable devices in the {r} are on",
    "count_group": 'at {T}, exactly {k} of the switchable devices in the "{g}" group are on',
    "all_off": 'at {T}, every switchable device in the "{g}" group is off',
    "all_on": 'at {T}, every switchable device in the "{g}" group is on',
    "unchanged": "at {T}, {d} has exactly the settings it had at the start of the log",
    "sched_active": "at {T}, schedule {s} is still active", "mode_away": "at {T}, the home mode is away",
    "mode_home": "at {T}, the home mode is home",
}
CLAIM_ZH = {
    "power_on": "在{T}，{d}处于开启状态", "power_off": "在{T}，{d}处于关闭状态", "lock_locked": "在{T}，{d}已上锁",
    "lock_unlocked": "在{T}，{d}未上锁", "value": "在{T}，{d}的{a}是{v}", "running": "在{T}，{d}仍在运行程序",
    "finished": "到{T}，{d}已完成一个程序、状态显示为已完成", "higher": "在{T}，{d}的{a}高于{d2}的{a}",
    "lower": "在{T}，{d}的{a}低于{d2}的{a}", "count_room": "在{T}，{r}里可开关的设备中恰好有{k}台开着",
    "count_group": "在{T}，“{g}”分组里可开关的设备中恰好有{k}台开着", "all_off": "在{T}，“{g}”分组里所有可开关的设备都关着",
    "all_on": "在{T}，“{g}”分组里所有可开关的设备都开着", "unchanged": "在{T}，{d}的所有设置与日志开始时完全相同",
    "sched_active": "在{T}，定时任务{s}仍处于启用状态", "mode_away": "在{T}，家庭模式为外出", "mode_home": "在{T}，家庭模式为在家",
}
Q_EN = {
    "value_choice": ["What is the {a} of {d} at {T}?", "At {T}, what {a} does {d} have?",
                     "Which value does the {a} of {d} show at {T}?", "After the log, what is {d}'s {a} at {T}?"],
    "cat_choice": ["What is the {a} of {d} at {T}?", "At {T}, which {a} is {d} in?",
                   "Which {a} does {d} show at {T}?", "Pick the {a} of {d} at {T}."],
    "which_on": ["Which of these devices is switched on at {T}?", "At {T}, which one of these is on?",
                 "Only one of these devices is on at {T}. Which?"],
    "which_off": ["Which of these devices is switched off at {T}?", "At {T}, which one of these is off?",
                  "Only one of these devices is off at {T}. Which?"],
    "count_room": ["How many switchable devices in the {r} are on at {T}?",
                   "At {T}, how many of the {r}'s switchable devices are switched on?"],
    "count_group": ['How many switchable devices in the "{g}" group are on at {T}?',
                    'At {T}, how many members of the "{g}" group with a power switch are on?'],
    "max": ["Which of these has the highest {a} at {T}?", "At {T}, which of these devices has the largest {a}?"],
    "min": ["Which of these has the lowest {a} at {T}?", "At {T}, which of these devices has the smallest {a}?"],
}
Q_ZH = {
    "value_choice": ["在{T}，{d}的{a}是多少？", "{T}时{d}的{a}为多少？", "日志执行完后，{T}时{d}的{a}显示为哪个值？"],
    "cat_choice": ["在{T}，{d}的{a}是什么？", "{T}时{d}处于哪种{a}？", "请选出{T}时{d}的{a}。"],
    "which_on": ["在{T}，下列哪台设备是开着的？", "{T}时，以下设备中只有一台开着，是哪台？"],
    "which_off": ["在{T}，下列哪台设备是关着的？", "{T}时，以下设备中只有一台关着，是哪台？"],
    "count_room": ["在{T}，{r}里可开关的设备有几台开着？", "{T}时{r}中开着的可开关设备有多少台？"],
    "count_group": ["在{T}，“{g}”分组里可开关的设备有几台开着？", "{T}时“{g}”分组中开着的可开关设备有多少台？"],
    "max": ["在{T}，下列设备中哪台的{a}最高？", "{T}时以下哪台设备的{a}最大？"],
    "min": ["在{T}，下列设备中哪台的{a}最低？", "{T}时以下哪台设备的{a}最小？"],
}
KEY_STYLES = ("upper", "lower", "digit", "opt")
NOUL_CRITS = {"en": ({"false": "no", "true": "yes"}, {"false": "false", "true": "true"},
                     {"false": "the statement does not hold", "true": "the statement holds"}),
              "zh": ({"false": "否", "true": "是"}, {"false": "错误", "true": "正确"},
                     {"false": "该说法不成立", "true": "该说法成立"})}
POOLS = {"pre_en": PRE_EN, "pre_zh": PRE_ZH, "tf_en": TF_EN, "tf_zh": TF_ZH,
         **{f"q_{k}_en": v for k, v in Q_EN.items()}, **{f"q_{k}_zh": v for k, v in Q_ZH.items()}}


def opt_keys(style: str, n: int) -> list[str]:
    if style == "upper":
        return [chr(65 + i) for i in range(n)]
    if style == "lower":
        return [chr(97 + i) for i in range(n)]
    if style == "digit":
        return [str(i + 1) for i in range(n)]
    return [f"opt{i + 1}" for i in range(n)]


# ---------------------------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------------------------
def switchable(w: dict, ids) -> list[str]:
    return [i for i in ids if "power" in KINDS[dev_of(w, i)["kind"]][0]]


def n_on(S: dict, ids) -> int:
    return sum(S["devices"][i]["power"] == "on" for i in ids)


def candidates(w: dict, rng: random.Random) -> list[dict]:
    """Every askable question as {qkey, t, kind, ans(S)->key, ...}; answers are functions of a final snapshot."""
    out: list[dict] = []
    devs = w["devices"]
    for d in devs:
        did, kind = d["id"], d["kind"]
        for a in KINDS[kind][0]:
            if a == "power":
                out.append({"qkey": "power_tf", "t": "noul", "subj": (did, a), "pol": rng.choice(("on", "off")),
                            "ans": lambda S, did=did: S["devices"][did]["power"]})
            elif a == "lock_state":
                out.append({"qkey": "lock_tf", "t": "noul", "subj": (did, a), "pol": rng.choice(("locked", "unlocked")),
                            "ans": lambda S, did=did: S["devices"][did]["lock_state"]})
            elif a in NUM:
                out.append({"qkey": "value_choice", "t": "choice", "subj": (did, a),
                            "ans": lambda S, did=did, a=a: S["devices"][did][a]})
                out.append({"qkey": "value_tf", "t": "noul", "subj": (did, a),
                            "ans": lambda S, did=did, a=a: S["devices"][did][a]})
            elif a in ("speed", "mode", "status", "program"):
                out.append({"qkey": "cat_choice", "t": "choice", "subj": (did, a),
                            "ans": lambda S, did=did, a=a: S["devices"][did][a]})
        if kind in CYCLE_KINDS:
            out.append({"qkey": "cycle_tf", "t": "noul", "subj": (did, "status"),
                        "pol": rng.choice(("running", "finished")),
                        "ans": lambda S, did=did: S["devices"][did]["status"]})
        out.append({"qkey": "unchanged_tf", "t": "noul", "subj": (did, "*"),
                    "ans": lambda S, did=did, d=d: S["devices"][did] == {**d["state"], **(
                        {"program": d["state"]["program"] or "none"} if d["kind"] in CYCLE_KINDS else {})}})
    # comparisons / extremes over numeric attrs
    by_attr: dict[str, list[str]] = collections.defaultdict(list)
    for d in devs:
        for a in KINDS[d["kind"]][0]:
            if a in NUM:
                by_attr[a].append(d["id"])
    for a, ids in sorted(by_attr.items()):
        if len(ids) >= 2:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    out.append({"qkey": "compare_tf", "t": "noul", "subj": (ids[i], ids[j], a),
                                "pol": rng.choice(("higher", "lower")),
                                "ans": lambda S, x=ids[i], y=ids[j], a=a: (S["devices"][x][a] > S["devices"][y][a]) -
                                (S["devices"][x][a] < S["devices"][y][a])})
        if len(ids) >= 3:
            out.append({"qkey": "extreme_choice", "t": "choice", "subj": tuple(ids) + (a,), "attr": a,
                        "ids": ids, "pol": rng.choice(("max", "min"))})
    power_ids = switchable(w, [d["id"] for d in devs])
    if len(power_ids) >= 3:
        out.append({"qkey": "which_choice", "t": "choice", "subj": ("which",), "ids": power_ids,
                    "pol": rng.choice(("on", "off"))})
    rooms = collections.defaultdict(list)
    for d in devs:
        rooms[d["room"]].append(d["id"])
    for r, ids in sorted(rooms.items()):
        sw = switchable(w, ids)
        if len(sw) >= 2:
            out.append({"qkey": "count_choice", "t": "choice", "subj": ("room", r), "ids": sw, "room": r,
                        "ans": lambda S, sw=sw: n_on(S, sw)})
            out.append({"qkey": "count_tf", "t": "noul", "subj": ("room", r), "ids": sw, "room": r,
                        "ans": lambda S, sw=sw: n_on(S, sw)})
    for g in w["groups"]:
        sw = switchable(w, g["members"])
        if len(sw) >= 2:
            out.append({"qkey": "count_choice", "t": "choice", "subj": ("group", g["name"]), "ids": sw,
                        "group": g["name"], "ans": lambda S, sw=sw: n_on(S, sw)})
            out.append({"qkey": "group_all_tf", "t": "noul", "subj": ("group_all", g["name"]), "ids": sw,
                        "group": g["name"], "pol": rng.choice(("on", "off")),
                        "ans": lambda S, sw=sw: "on" if n_on(S, sw) == len(sw) else
                        ("off" if n_on(S, sw) == 0 else "mixed")})
    if any(e["type"] == "rule" and e["ref"].startswith("S") for e in w["events"]):
        for s in w["schedules"]:
            out.append({"qkey": "sched_tf", "t": "noul", "subj": ("sched", s["id"]), "sid": s["id"],
                        "ans": lambda S, sid=s["id"]: S["schedules"][sid]})
    if any(e["type"] == "mode" for e in w["events"]):
        out.append({"qkey": "mode_tf", "t": "noul", "subj": ("mode",), "pol": rng.choice(("away", "home")),
                    "ans": lambda S: S["mode"]})
    return out


def realise(c: dict, w: dict, F: dict, alts: dict[str, dict], rng: random.Random) -> dict | None:
    """Fix the question's options/claim; return {crit|claim, gold, traps} or None if not askable."""
    lang, qk = w["lang"], c["qkey"]
    if qk in ("which_choice", "extreme_choice"):
        ids = list(c["ids"])
        if qk == "which_choice":
            want = c["pol"]
            yes = [i for i in ids if F["devices"][i]["power"] == want]
            no = [i for i in ids if F["devices"][i]["power"] != want]
            if not yes or len(no) < 2:
                return None
            gold_id = rng.choice(yes)
            picks = [gold_id] + rng.sample(no, min(len(no), rng.choice((2, 3))))
            fn = lambda S: [i for i in picks if S["devices"][i]["power"] == want]  # noqa: E731
        else:
            a = c["attr"]
            vals = {i: F["devices"][i][a] for i in ids}
            k = min(len(ids), rng.choice((3, 4)))
            for _ in range(10):
                picks = rng.sample(ids, k)
                pv = [vals[i] for i in picks]
                best = max(pv) if c["pol"] == "max" else min(pv)
                if pv.count(best) == 1:
                    break
            else:
                return None
            gold_id = picks[pv.index(best)]

            def fn(S, picks=picks, a=a):
                v = [S["devices"][i][a] for i in picks]
                b = max(v) if c["pol"] == "max" else min(v)
                return [i for i in picks if S["devices"][i][a] == b]
        rng.shuffle(picks)
        keys = [p for p in picks] if rng.random() < 0.35 else opt_keys(rng.choice(KEY_STYLES), len(picks))
        key_of = dict(zip(picks, keys))
        crit = {key_of[p]: dname(w, p) for p in picks}
        traps = sorted(ab for ab, S in alts.items() if fn(S) != [gold_id])
        return {"crit": crit, "gold": key_of[gold_id], "traps": traps, "picks": picks}
    gold = c["ans"](F)
    alt_vals = {ab: c["ans"](S) for ab, S in alts.items()}
    if qk == "value_choice":
        did, a = c["subj"]
        lo, hi, step, _ = NUM[a]
        opts = [gold]
        for ab in rng.sample(list(ABLATIONS) + ["initial"], len(ABLATIONS) + 1):
            v = alt_vals[ab]
            if v not in opts:
                opts.append(v)
        n = rng.choice((4, 4, 5))
        opts = opts[:n]
        near = [gold + k * step for k in (-2, -1, 1, 2, 3, -3)]
        rng.shuffle(near)
        for v in near:
            if len(opts) >= n:
                break
            if lo <= v <= hi and v not in opts:
                opts.append(v)
        rng.shuffle(opts)
        style = rng.choice(KEY_STYLES)
        keys = opt_keys(style, len(opts))
        crit = {k: fmt_val(a, v, lang) for k, v in zip(keys, opts)}
        gk = keys[opts.index(gold)]
        traps = sorted(ab for ab, v in alt_vals.items() if v != gold and v in opts)
        return {"crit": crit, "gold": gk, "traps": traps, "options": opts}
    if qk == "cat_choice":
        did, a = c["subj"]
        dom = list(domain(dev_of(w, did)["kind"], a))
        if a == "program" and F["devices"][did]["status"] == "idle":
            return None
        if a == "program":
            dom = [x for x in dom if x != "none"]
        rng.shuffle(dom)
        if rng.random() < 0.35:
            keys = [re.sub(r"\W+", "_", x) for x in dom]
        else:
            keys = opt_keys(rng.choice(KEY_STYLES), len(dom))
        crit = {k: fmt_val(a, v, lang) for k, v in zip(keys, dom)}
        traps = sorted(ab for ab, v in alt_vals.items() if v != gold)
        return {"crit": crit, "gold": keys[dom.index(gold)], "traps": traps}
    if qk == "count_choice":
        n = len(c["ids"])
        if n <= 4:
            vals = list(range(0, n + 1))
        else:
            lo = max(0, min(gold - rng.randint(0, 3), n - 4))
            vals = list(range(lo, lo + 5))
        keys = opt_keys(rng.choice(KEY_STYLES), len(vals)) if rng.random() < 0.6 else [str(v) for v in vals]
        if keys == [str(v) for v in vals] and rng.random() < 0.5:
            keys = [f"n{v}" for v in vals]
        crit = {k: str(v) for k, v in zip(keys, vals)}
        traps = sorted(ab for ab, v in alt_vals.items() if v != gold)
        return {"crit": crit, "gold": keys[vals.index(gold)], "traps": traps}
    # noul
    if qk in ("power_tf", "lock_tf", "cycle_tf", "mode_tf"):
        if qk == "cycle_tf" and c["pol"] == "finished" and gold == "idle" and rng.random() < 0.5:
            pass
        truth = lambda v: v == c["pol"]  # noqa: E731
        claim = {"power_tf": f"power_{c['pol']}", "lock_tf": f"lock_{c['pol']}", "cycle_tf": c["pol"],
                 "mode_tf": f"mode_{c['pol']}"}[qk]
        return {"claim": claim, "gold": "true" if truth(gold) else "false",
                "traps": sorted(ab for ab, v in alt_vals.items() if truth(v) != truth(gold))}
    if qk == "value_tf":
        did, a = c["subj"]
        lo, hi, step, _ = NUM[a]
        if rng.random() < 0.5:
            v = gold
        else:
            pool = sorted({x for x in alt_vals.values() if x != gold and lo <= x <= hi})
            pool = pool or [x for x in (gold - step, gold + step, gold + 2 * step) if lo <= x <= hi and x != gold]
            v = rng.choice(pool)
        return {"claim": "value", "v": v, "gold": "true" if v == gold else "false",
                "traps": sorted(ab for ab, x in alt_vals.items() if (x == v) != (gold == v))}
    if qk == "compare_tf":
        if gold == 0:
            return None
        want = 1 if c["pol"] == "higher" else -1
        return {"claim": c["pol"], "gold": "true" if gold == want else "false",
                "traps": sorted(ab for ab, x in alt_vals.items() if (x == want) != (gold == want))}
    if qk == "count_tf":
        k = gold if rng.random() < 0.5 else rng.choice([x for x in range(len(c["ids"]) + 1) if x != gold])
        return {"claim": "count_room", "k": k, "gold": "true" if k == gold else "false",
                "traps": sorted(ab for ab, x in alt_vals.items() if (x == k) != (gold == k))}
    if qk == "group_all_tf":
        return {"claim": f"all_{c['pol']}", "gold": "true" if gold == c["pol"] else "false",
                "traps": sorted(ab for ab, x in alt_vals.items() if (x == c["pol"]) != (gold == c["pol"]))}
    if qk == "unchanged_tf":
        return {"claim": "unchanged", "gold": "true" if gold else "false",
                "traps": sorted(ab for ab, x in alt_vals.items() if x != gold and ab != "initial")}
    if qk == "sched_tf":
        return {"claim": "sched_active", "gold": "true" if gold else "false",
                "traps": sorted(ab for ab, x in alt_vals.items() if x != gold)}
    raise ValueError(qk)


def question_text(c: dict, r: dict, w: dict, rng: random.Random) -> tuple[str, dict]:
    lang = w["lang"]
    en = lang == "en"
    T = hhmm(w["report_time"])
    slots: dict[str, Any] = {"T": T}
    subj = c["subj"]
    if c["qkey"] in ("value_choice", "cat_choice", "value_tf", "power_tf", "lock_tf", "cycle_tf", "unchanged_tf"):
        slots["d"] = dname(w, subj[0])
        if subj[1] != "*":
            slots["a"] = attr_name(subj[1], lang)
    if c["qkey"] == "compare_tf":
        slots.update(d=dname(w, subj[0]), d2=dname(w, subj[1]), a=attr_name(subj[2], lang))
    if c["qkey"] == "extreme_choice":
        slots["a"] = attr_name(c["attr"], lang)
    if "room" in c:
        slots["r"] = ROOMS[c["room"]][0 if en else 1]
    if "group" in c:
        slots["g"] = c["group"]
    if c["qkey"] == "sched_tf":
        slots["s"] = c["sid"]
    info: dict[str, Any] = {}
    if c["t"] == "noul":
        claim_key = r["claim"]
        if c["qkey"] == "count_tf" and "group" in c:
            claim_key = "count_group"
        if "v" in r:
            slots["v"] = fmt_val(subj[1], r["v"], lang)
        if "k" in r:
            slots["k"] = r["k"]
        claim = (CLAIM_EN if en else CLAIM_ZH)[claim_key].format(**slots)
        pool = TF_EN if en else TF_ZH
        i = rng.randrange(len(pool))
        text = pool[i].format(c=claim, C=claim[0].upper() + claim[1:])
        info = {"ins_pool": f"tf_{lang}", "ins_idx": i, "claim": claim_key}
    else:
        qk = {"value_choice": "value_choice", "cat_choice": "cat_choice", "count_choice":
              "count_group" if "group" in c else "count_room", "extreme_choice": c.get("pol"),
              "which_choice": f"which_{c.get('pol')}"}[c["qkey"]]
        pool = (Q_EN if en else Q_ZH)[qk]
        i = rng.randrange(len(pool))
        text = pool[i].format(**slots)
        info = {"ins_pool": f"q_{qk}_{lang}", "ins_idx": i}
    return text, info


def plan_questions(w: dict, F: dict, alts: dict, rng: random.Random, n: int) -> list[tuple[dict, dict]]:
    cands = candidates(w, rng)
    realised = []
    for c in cands:
        r = realise(c, w, F, alts, rng)
        if r is not None:
            realised.append((c, r))
    by_kind: dict[str, list] = collections.defaultdict(list)
    for c, r in realised:
        by_kind[c["qkey"]].append((c, r))
    for k in by_kind:
        rng.shuffle(by_kind[k])
        by_kind[k].sort(key=lambda cr: 0 if [t for t in cr[1]["traps"] if t != "initial"] else
                        (1 if cr[1]["traps"] else 2))
    cap = {"compare_tf": 2, "unchanged_tf": 2, "sched_tf": 1, "mode_tf": 1, "which_choice": 2, "extreme_choice": 2,
           "count_tf": 2, "count_choice": 2, "group_all_tf": 2, "cycle_tf": 2}
    kinds = sorted(by_kind)
    rng.shuffle(kinds)
    picked: list[tuple[dict, dict]] = []
    used_subj: collections.Counter = collections.Counter()
    taken: collections.Counter = collections.Counter()
    progress = True
    while len(picked) < n and progress:
        progress = False
        for k in kinds:
            if len(picked) >= n:
                break
            if taken[k] >= cap.get(k, 5):
                continue
            lst = by_kind[k]
            while lst:
                c, r = lst.pop(0)
                key = json.dumps(c["subj"])
                if used_subj[key] >= 2:
                    continue
                used_subj[key] += 1
                taken[k] += 1
                picked.append((c, r))
                progress = True
                break
    return picked


# ---------------------------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------------------------
def world_features(w: dict) -> dict:
    return {"n_devices": len(w["devices"]), "n_events": len(w["events"]), "n_groups": len(w["groups"]),
            "n_scenes": len(w["scenes"]), "n_schedules": len(w["schedules"]), "n_automations": len(w["automations"]),
            "policy_kinds": sorted(p["kind"] for p in w["policies"]),
            "device_kinds": sorted({d["kind"] for d in w["devices"]})}


def render_world(w: dict, split: str, dev_pool: str | None, di_id: int) -> tuple[list[dict], dict]:
    F = simulate(w)
    alts = all_alternatives(w)
    rng = row_rng("render", w["idx"])
    n = rng.randint(*(Q_COMPACT if w["compact"] else Q_NORMAL))
    plan = plan_questions(w, F, alts, rng, n)
    n_trap = sum(1 for _, r in plan if [t for t in r["traps"] if t != "initial"])
    info = {"n_plan": len(plan), "n_trap": n_trap}
    layout = "inline" if w["compact"] else rng.choice(("structured", "lines", "rooms"))
    if w["compact"]:
        state: Any = {}
        intro = rng.choice(("Here is a smart-home record:", "Home controller data:", "A household's device log:")
                           if w["lang"] == "en" else ("以下是一份智能家居记录：", "家居控制器数据：", "一户人家的设备日志："))
        prefix = f"{intro}\n{render_inline(w, rng)}\n\n"
    else:
        state = render_state(w, layout, rng)
        prefix = ""
    lang = w["lang"]
    req = f"{NAME}:h{w['idx']:05d}"
    group = f"{NAME}:{w['idx']:05d}"
    base = {"builder": BUILDER_VERSION, "request_id": req, "world_index": w["idx"], "layout": layout,
            "compact": w["compact"], "dev_pool": dev_pool, "translate_zh": False, "n_questions": len(plan),
            "report_time": hhmm(w["report_time"]), **world_features(w)}
    pre_pool = PRE_EN if lang == "en" else PRE_ZH
    out = []
    for qi, (c, r) in enumerate(plan):
        stem, qinfo = question_text(c, r, w, rng)
        pi = rng.randrange(len(pre_pool))
        ins = prefix + pre_pool[pi] + (" " if lang == "en" else "") + stem
        if c["t"] == "noul":
            q: dict = {"t": "noul", "ins": ins}
            if rng.random() < NOUL_CRIT_SHARE:
                q["crit"] = dict(rng.choice(NOUL_CRITS[lang]))
        else:
            q = {"t": "choice", "ins": ins, "crit": r["crit"]}
        rec = make_record(
            id=f"sfam_{NAME}/{split}/h{w['idx']:05d}.q{qi}", group_id=group, split=split, source=SOURCE,
            category=CATEGORY, lang=lang, license=LICENSE, state=state, question=q, valid=[r["gold"]],
            provenance={"dataset": f"generated:{MODULE}", "revision": BUILDER_VERSION, "file": None, "line": None,
                        "world_index": w["idx"]},
            meta={**base, "task": f"devsim_{c['qkey']}", "qkey": c["qkey"], "q_index": qi,
                  "subject": [str(x) for x in c["subj"]], "traps": r["traps"],
                  "trap": bool([t for t in r["traps"] if t != "initial"]), "pre_pool": f"pre_{lang}",
                  "pre_idx": pi, **qinfo})
        rowspec.enrich(rec, data_class="S", component=COMPONENT, family=FAMILY, label_method="code", teacher=[],
                       generator={"name": NAME, "version": BUILDER_VERSION, "seed": SEED}, twin_id=None,
                       di=[di_id], jevbench=None, overlap="benchmark_informed")
        errs = rowspec.validate_v4(rec)
        if errs:
            raise ValueError(f"{rec['id']}: {errs}")
        out.append(rec)
    return out, info


# ---------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------
def world_key(w: dict) -> str:
    return content_hash({k: w[k] for k in ("devices", "users", "groups", "scenes", "policies", "schedules",
                                           "automations", "events", "report_time")})


def load_exclusion_hashes() -> set[str]:
    hashes: set[str] = set()
    for path in sorted(EXCLUSIONS.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                i = line.find('"hash": "')
                if i >= 0:
                    hashes.add(line[i + 9:i + 73])
    return hashes


def texts_of(recs: list[dict]) -> list[str]:
    out = []
    for r in recs:
        out.append(r["question"]["ins"])
        out.extend(str(v) for v in (r["question"].get("crit") or {}).values())
        if r["state"]:
            out.append(json.dumps(r["state"], ensure_ascii=False, sort_keys=True))
    return out


def plan_langs(n: int) -> list[tuple[str, bool]]:
    """Deterministic (lang, compact) assignment per request slot."""
    n_zh, n_empty = round(n * ZH_SHARE), round(n * EMPTY_SHARE)
    langs = ["zh"] * n_zh + ["en"] * (n - n_zh)
    row_rng("langs", n).shuffle(langs)
    compact = [True] * n_empty + [False] * (n - n_empty)
    row_rng("compact", n).shuffle(compact)
    return list(zip(langs, compact))


def build(*, n_requests: int = N_REQUESTS, di_id: int | None = None,
          excluded: Callable[[str], bool] | None = None) -> dict:
    if di_id is None:
        di_id = rowspec.di_ids()[DI_BENCHMARK_NAME]
    dropped: collections.Counter = collections.Counter()
    seen: set[str] = set()
    slots = plan_langs(n_requests)
    rendered: list[tuple[dict, list[dict]]] = []
    idx = 0
    for lang, compact in slots:
        got = False
        tries = 0
        while not got and tries < MAX_ATTEMPT_FACTOR * 4:
            tries += 1
            i = idx
            idx += 1
            w, why = make_world(i, lang, compact)
            if w is None:
                dropped[f"world:{why}"] += 1
                continue
            k = world_key(w)
            if k in seen:
                dropped["world:duplicate"] += 1
                continue
            recs, info = render_world(w, "train", None, di_id)
            need_q = Q_COMPACT[0] if compact else Q_NORMAL[0]
            if info["n_plan"] < need_q:
                dropped["world:too_few_questions"] += 1
                continue
            if info["n_trap"] < (MIN_TRAPS_COMPACT if compact else MIN_TRAPS):
                dropped["world:too_few_rule_effects"] += 1
                continue
            texts = texts_of(recs)
            if any(RESERVED_NAME.search(t) for t in texts):
                dropped["world:reserved_name"] += 1
                continue
            if excluded is not None and any(excluded(t) for t in texts):
                dropped["world:matches_eval_exclusion_hash"] += 1
                continue
            seen.add(k)
            rendered.append((w, recs))
            got = True
        if not got:
            dropped["slot:unfilled"] += 1
    # dev: DEV_FRACTION of homes by seeded hash rank within each language
    strata: dict[str, list[dict]] = collections.defaultdict(list)
    for w, _ in rendered:
        strata[w["lang"]].append(w)
    dev_ids: set[int] = set()
    for key in sorted(strata):
        ws = sorted(strata[key], key=lambda w: (_h(SEED, "dev", w["idx"]), w["idx"]))
        dev_ids |= {w["idx"] for w in ws[:max(1, round(len(ws) * DEV_FRACTION))]}
    out: dict[str, list[dict]] = {"train": [], "dev": []}
    for w, _ in rendered:
        split = "dev" if w["idx"] in dev_ids else "train"
        recs, _ = render_world(w, split, "DIS" if split == "dev" else None, di_id)
        out[split].extend(recs)
    for sp in out:
        out[sp].sort(key=lambda r: (r["meta"]["request_id"], r["meta"]["q_index"]))
    gs = {sp: {r["group_id"] for r in out[sp]} for sp in out}
    assert not gs["train"] & gs["dev"], "cluster leak"
    return {**out, "dropped": dropped, "n_requests": len(rendered)}


# ---------------------------------------------------------------------------------------------
# Stats and manifest
# ---------------------------------------------------------------------------------------------
def prompt_text(rec: dict) -> str:
    q = rec["question"]
    crit = "\n".join(f"{k}: {v}" for k, v in (q.get("crit") or {}).items())
    st = rec["state"]
    return (json.dumps(st, ensure_ascii=False) if st else "") + f"\n{q['ins']}\n{crit}"


def request_text(recs: list[dict]) -> str:
    st = recs[0]["state"]
    parts = [json.dumps(st, ensure_ascii=False) if st else ""]
    for r in recs:
        q = r["question"]
        parts.append(q["ins"] + "\n" + "\n".join(f"{k}: {v}" for k, v in (q.get("crit") or {}).items()))
    return "\n".join(parts)


def by_request(recs: list[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = collections.defaultdict(list)
    for r in recs:
        g[r["meta"]["request_id"]].append(r)
    return dict(g)


def _stats(xs: list[int]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    return {"n": len(s), "mean": round(statistics.fmean(s), 1), "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(0.95 * len(s)))], "max": s[-1], "total": sum(s)}


def token_stats(splits: dict[str, list[dict]], tok) -> dict:
    out = {}
    for split, recs in splits.items():
        if not recs:
            out[split] = {}
            continue
        pt = [len(x) for x in tok([prompt_text(r) for r in recs], add_special_tokens=False)["input_ids"]]
        reqs = list(by_request(recs).values())
        rt = [len(x) for x in tok([request_text(g) for g in reqs], add_special_tokens=False)["input_ids"]]
        st = [len(x) for x in tok([json.dumps(g[0]["state"], ensure_ascii=False) for g in reqs],
                                  add_special_tokens=False)["input_ids"]]
        out[split] = {"row_prompt_tokens": _stats(pt), "request_tokens_state_once": _stats(rt),
                      "request_state_tokens": _stats(st)}
    return out


def summary(recs: list[dict]) -> dict:
    c = collections.Counter
    n = max(1, len(recs))
    reqs = by_request(recs)
    heads = [g[0] for g in reqs.values()]
    noul = [r for r in recs if r["question"]["t"] == "noul"]
    choice = [r for r in recs if r["question"]["t"] == "choice"]
    per_kind = {}
    for k in sorted({r["meta"]["qkey"] for r in noul}):
        rs = [r for r in noul if r["meta"]["qkey"] == k]
        per_kind[k] = round(sum(r["label"]["valid"] == ["true"] for r in rs) / len(rs), 4)
    trap_by = c(t for r in recs for t in r["meta"]["traps"])
    return {"rows": len(recs), "requests": len(reqs),
            "by_qtype": dict(sorted(c(r["question"]["t"] for r in recs).items())),
            "by_qkey": dict(sorted(c(r["meta"]["qkey"] for r in recs).items())),
            "by_lang_rows": dict(sorted(c(r["lang"] for r in recs).items())),
            "by_lang_requests": dict(sorted(c(h["lang"] for h in heads).items())),
            "state_empty_share_rows": round(sum(r["meta"]["state_empty"] for r in recs) / n, 4),
            "state_empty_requests": sum(h["meta"]["state_empty"] for h in heads),
            "zh_share_rows": round(sum(r["lang"] == "zh" for r in recs) / n, 4),
            "questions_per_request": _stats([len(g) for g in reqs.values()]),
            "noul_true_share": round(sum(r["label"]["valid"] == ["true"] for r in noul) / max(1, len(noul)), 4),
            "noul_true_share_by_qkey": per_kind,
            "choice_options": _stats([len(r["question"]["crit"]) for r in choice]),
            "choice_gold_first_option_share": round(sum(r["label"]["valid"][0] == next(iter(r["question"]["crit"]))
                                                        for r in choice) / max(1, len(choice)), 4),
            "trap_share_rows": round(sum(r["meta"]["trap"] for r in recs) / n, 4),
            "trap_mechanisms_rows": dict(sorted(trap_by.items())),
            "by_layout_requests": dict(sorted(c(h["meta"]["layout"] for h in heads).items())),
            "policy_kinds_requests": dict(sorted(c(k for h in heads for k in set(h["meta"]["policy_kinds"])).items())),
            "devices_per_request": _stats([h["meta"]["n_devices"] for h in heads]),
            "events_per_request": _stats([h["meta"]["n_events"] for h in heads]),
            "dev_pool": dict(c(str(r["meta"]["dev_pool"]) for r in recs))}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_manifest(res: dict, *, di_id: int, shas: dict[str, str] | None = None, tok_stats: dict | None = None,
                  exclusions_used: bool = True) -> dict:
    return {
        "builder": BUILDER_VERSION, "module": MODULE, "seed": SEED, "name": NAME, "family": FAMILY,
        "component": COMPONENT, "data_class": "S", "category": CATEGORY, "source": SOURCE,
        "repo": None, "revision": BUILDER_VERSION, "license": LICENSE,
        "license_evidence": {"source": "homes, devices, people, rules, routines, logs and instructions are generated "
                                       "by this module's code and pools; no dataset or benchmark file is downloaded, "
                                       "opened or hashed", "third_party_text": False},
        "source_files": {},
        "generator": {"name": NAME, "version": BUILDER_VERSION, "seed": SEED, "n_requests_target": N_REQUESTS,
                      "n_requests": res["n_requests"], "device_kinds": sorted(KINDS),
                      "rule_kinds": ["limit (device / type in room / type; clamp or reject; max or min)",
                                     "quiet hours (volume cap from a time on)", "power budget (high-power appliances)",
                                     "role restriction (guest / child -> device types)"],
                      "routines": ["schedules (pausable)", "automations (change or home-mode trigger, no chaining)",
                                   "offline/online events", "scenes", "groups"],
                      "ablations_for_distractors": list(ABLATIONS) + ["initial"],
                      "min_rule_effect_questions": {"normal": MIN_TRAPS, "compact": MIN_TRAPS_COMPACT},
                      "questions_per_request": {"normal": list(Q_NORMAL), "compact": list(Q_COMPACT)},
                      "independence": "written without opening any benchmark generator, kit, seed, dev file or item"},
        "splits_used": {"train": "homes not held out",
                        "dev": f"{DEV_FRACTION:.0%} of homes by seeded hash rank per language (meta.dev_pool = DIS); "
                               "cluster = home"},
        "forbidden_splits": {"Home appliances (DI)": "kit generator, its seeds and its dev set never read or run by "
                                                     "this module (contract §4.1a); only the benchmark id is read from "
                                                     "the export manifest"},
        "lb_tags": {"di": [di_id], "overlap": "benchmark_informed", "jevbench": None},
        "label_prior": {"source": "labels computed by the simulator on generated homes (generator's natural "
                                  "distribution); noul value/count claims use the true value with probability 0.5, "
                                  "other claim polarities are uniform; no benchmark statistics used",
                        "noul_true_share": {s: summary(res[s])["noul_true_share"] for s in ("train", "dev")}},
        "teacher_jobs": {"count": 0, "estimated_output_tokens": 0, "note": "code-only family; no teacher used"},
        "decontamination": {"in_module": None if not exclusions_used else
                            "content_hash(instruction / option / state) vs data/master-v3/exclusions/*.jsonl "
                            "(hash files only); reserved-name regex",
                            "pending": "T11 DI gate (G1-G3) runs later; rows are not in any pool yet"},
        "clustering": {"group_id": f"{NAME}:<home index>", "twin_id": None, "dev_fraction": DEV_FRACTION},
        "instruction_pools": {k: len(v) for k, v in POOLS.items()},
        "instruction_strings_total": sum(len(v) for v in POOLS.values()),
        "state_fields": {"structured": {k: list(v) for k, v in LAYOUT_KEYS.items()},
                         "lines": "same keys; devices/rules/log as text lines",
                         "rooms": ["rooms{room: [device lines]}", "groups_and_scenes", "routines", "log as one string",
                                   "people / rules / time / conventions keys from the pools above"],
                         "inline": "state = {} ; home written into the question"},
        "outputs": {s: {"file": f"{s}.jsonl", "sha256": (shas or {}).get(s), **summary(res[s])}
                    for s in ("train", "dev")},
        "token_stats": tok_stats,
        "drops": dict(sorted(res["dropped"].items())),
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-token-check", action="store_true")
    ap.add_argument("--no-exclusions", action="store_true")
    ap.add_argument("--n", type=int, default=N_REQUESTS)
    args = ap.parse_args(argv)
    di_id = rowspec.di_ids()[DI_BENCHMARK_NAME]
    excluded = None
    if not args.no_exclusions:
        hashes = load_exclusion_hashes()
        excluded = lambda text: content_hash(text) in hashes  # noqa: E731
    res = build(n_requests=args.n, di_id=di_id, excluded=excluded)
    shas = {}
    for s in ("train", "dev"):
        rowspec.write_jsonl(OUT_DIR / f"{s}.jsonl", res[s])
        shas[s] = sha256_file(OUT_DIR / f"{s}.jsonl")
    tok_stats = None
    if not args.no_token_check:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
        tok_stats = {"tokenizer": str(TOKENIZER_DIR.relative_to(ROOT)),
                     **token_stats({s: res[s] for s in ("train", "dev")}, tok)}
    manifest = make_manifest(res, di_id=di_id, shas=shas, tok_stats=tok_stats, exclusions_used=not args.no_exclusions)
    errs = rowspec.validate_manifest_v4(manifest, data_class="S")
    if errs:
        raise ValueError(errs)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


if __name__ == "__main__":
    m = main()
    print(json.dumps({k: m[k] for k in ("outputs", "token_stats", "drops")}, indent=2, ensure_ascii=False))
