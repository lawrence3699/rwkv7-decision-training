"""Generator `home_command` (ft-corpus-v4, 2026-11-29): one simulated home + ONE spoken command -> about 18 questions
on how the command must be handled. Labels are computed by the program below; no model, no download.

    python scripts/j5/gen_home_command.py [--cases 9000] [--workers 4] [--limit N]

Why a second home generator. The pool's `sfam_device_simulator` replays a log of 10-16 commands and asks for the final
device states. The leaderboard's own description of its household benchmark is different in shape: "given a simulated
home and a command, answers ~18 questions on handling it; all must be right" (methodology page; nothing else of that
benchmark was read: not its generator, not its items, not its field names). This generator has that shape with our
own content: the device catalogue of `macjev.v4data.fam_device_simulator`, house rules, and twelve kinds of command.

    1 power          switch one named device on or off (sometimes it is already in that state)
    2 set_value      set a level / temperature / opening to a value
    3 adjust         raise or lower a value by an amount (the device's range may stop it)
    4 room_group     everything, or one kind of device, in one room
    5 kind_group     every device of one kind in the home
    6 scene          a named scene: several devices, several settings
    7 ambiguous      the words fit two devices and name no room: the assistant must ask
    8 unsupported    a device is asked for something it cannot do, or for a value outside its range
    9 restricted     a house rule refuses the speaker, or caps the value
   10 conditional    "if X is on, ..." checked against the current state
   11 timed          accepted now, takes effect at a stated time or after a delay
   12 status         a question about the current state: nothing changes

The conventions the answers rest on are written into every material ("How the assistant handles commands"), so a
question never depends on an unstated habit. Every case is replayed twice: by the rules (the answer) and naively
(the first matching device, no rule, no range): the naive replay supplies the wrong values that false statements
and wrong options are made of.
"""
from __future__ import annotations

import argparse
import collections
import copy
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ingest_official_v4 as O  # noqa: E402  (sets the output directory to data/pool-j5/ingest-v4)
import ingest_lib as L  # noqa: E402
import ingest_sources as S  # noqa: E402
from macjev.v4data import fam_device_simulator as D  # noqa: E402

SEED = 20261129
SCENARIOS = ("power", "set_value", "adjust", "room_group", "kind_group", "scene", "ambiguous", "unsupported", "restricted",
             "conditional", "timed", "status")
# how often a scenario is tried: the ones where a rule or a question back decides the answer come up more often
WEIGHTS = {"ambiguous": 1.6, "unsupported": 1.3, "restricted": 2.2, "status": 0.8}
DECISIONS = {"execute": "carry it out as asked", "adjust": "carry it out with a changed value", "ask": "ask which device is meant",
             "refuse": "refuse it", "nothing": "do nothing: it is already so", "answer": "only report the current state"}
KINDS_OF_REQUEST = {"power": "switching on or off", "level": "setting a level or temperature", "relative": "raising or lowering a value",
                    "lock": "locking or unlocking", "scene": "starting a scene", "question": "asking about the current state"}
RULE_NAMES = {"none": "no house rule", "quiet": "the quiet-hours rule", "role": "a rule about who may operate a device",
              "limit": "a limit on a setting"}
CONVENTIONS = ("If the words of a command fit more than one device and no room is named, nothing is changed and the assistant asks which device is meant.",
               "A value outside a device's range is set to the nearest value the device supports.",
               "A house rule that sets a limit replaces the asked value by the limit. A house rule that forbids a command means it is refused and nothing changes.",
               "A device cannot be given a setting it does not have: such a command is refused.",
               "A command whose effect is already in place changes nothing.",
               "A timed command is accepted now; the devices change at the stated time.",
               "A condition is checked against the device states listed here.",
               "\"Everything\" in a room means every device there that can be switched on or off.")
NUM_WORD = {"brightness": "brightness", "volume": "volume", "position": "opening", "target_temp": "temperature",
            "oven_temp": "temperature", "water_temp": "water temperature", "humidity": "target humidity"}


def rng_for(*parts) -> random.Random:
    return random.Random(D._h(SEED, *parts))


def hhmm(m: int) -> str:
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


# ------------------------------------------------------------------------------------------------------------- the home
def make_home(rng: random.Random) -> dict:
    devs = [d for d in D.make_devices(rng, "en", rng.randint(6, 11)) if d["kind"] not in D.CYCLE_KINDS]
    people = [{"name": n, "role": r} for n, r in zip(rng.sample(D.FIRST_EN, 4), ("owner", "adult", rng.choice(("child", "guest")), rng.choice(("child", "guest"))))]
    people = people[:rng.randint(2, 4)]
    now = rng.randrange(6 * 60, 23 * 60 + 30, 5)
    rules = []
    kinds = {d["kind"] for d in devs}
    if kinds & {"speaker", "tv"} and rng.random() < 0.6:
        start = rng.choice((21 * 60, 21 * 60 + 30, 22 * 60, 22 * 60 + 30))
        rules.append({"type": "quiet", "start": start, "cap": rng.choice((15, 20, 25, 30))})
    blockable = sorted(kinds & {"oven", "lock", "water_heater", "thermostat", "ac", "tv"})
    roles = sorted({p["role"] for p in people} & {"child", "guest"})
    if blockable and roles and rng.random() < 0.7:
        rules.append({"type": "role", "role": rng.choice(roles), "kinds": sorted(rng.sample(blockable, min(len(blockable), rng.randint(1, 2))))})
    limitable = sorted(kinds & {"thermostat", "ac"})
    if limitable and rng.random() < 0.6:
        lo = rng.choice((18, 19, 20)); rules.append({"type": "limit", "kind": rng.choice(limitable), "attr": "target_temp", "lo": lo, "hi": lo + rng.choice((5, 6, 7))})
    if "light" in kinds and rng.random() < 0.3:
        rules.append({"type": "limit", "kind": "light", "attr": "brightness", "lo": 1, "hi": rng.choice((60, 70, 80))})
    for r in rules:                                    # the listed states already respect the limits
        if r["type"] == "limit":
            for d in devs:
                if d["kind"] == r["kind"]:
                    d["state"][r["attr"]] = min(r["hi"], max(r["lo"], d["state"][r["attr"]]))
    scenes = []
    for name in rng.sample(D.SCENE_EN, rng.randint(1, 2)):
        acts = []
        for d in rng.sample(devs, min(len(devs), rng.randint(2, 4))):
            attrs = D.KINDS[d["kind"]][0]
            num = [a for a in attrs if a in D.NUM]
            if num and rng.random() < 0.5:
                acts.append((d["id"], num[0], D.rand_num(rng, num[0])))
            elif "power" in attrs:
                acts.append((d["id"], "power", rng.choice(("on", "off"))))
        if len(acts) >= 2:
            scenes.append({"name": name, "acts": acts})
    return {"devices": devs, "people": people, "now": now, "rules": rules, "scenes": scenes}


def dev(home: dict, did: str) -> dict:
    return next(d for d in home["devices"] if d["id"] == did)


def short_name(d: dict) -> str:
    """The device's name without its room: what a speaker says when they do not name the room."""
    room = D.ROOMS[d["room"]][0]
    n = d["name"]
    return (n[len(room):].strip() if n.lower().startswith(room) else n).lower() or n.lower()


# ---------------------------------------------------------------------------------------------------------- the command
def make_command(home: dict, scenario: str, rng: random.Random) -> dict | None:
    """{"text", "speaker", "kind", "targets": [device id], "ops": [(device id, attr, asked value)], extras}; None when
    this home cannot host the scenario."""
    devs = home["devices"]
    speaker = rng.choice(home["people"])
    c = {"scenario": scenario, "speaker": speaker, "when": None, "condition": None, "ambiguous": False, "question": None}
    power = [d for d in devs if "power" in d["state"]]
    numeric = [(d, a) for d in devs for a in D.KINDS[d["kind"]][0] if a in D.NUM]
    if scenario == "power":
        locks = [d for d in devs if "lock_state" in d["state"]]
        if locks and rng.random() < 0.2:
            d = rng.choice(locks); v = rng.choice(("locked", "unlocked"))
            c.update(kind="lock", ops=[(d["id"], "lock_state", v)], text=f"{'Lock' if v == 'locked' else 'Unlock'} the {d['name']}.")
            return c
        if not power:
            return None
        d = rng.choice(power); v = rng.choice(("on", "off"))
        c.update(kind="power", ops=[(d["id"], "power", v)], text=rng.choice((f"Turn {v} the {d['name']}.", f"Switch the {d['name']} {v}.",
                                                                            f"Please turn the {d['name']} {v}.")))
    elif scenario == "set_value":
        if not numeric:
            return None
        d, a = rng.choice(numeric); v = rng.choice([x for x in D.domain(d["kind"], a) if x != d["state"][a]])
        c.update(kind="level", ops=[(d["id"], a, v)], text=rng.choice((f"Set the {d['name']} {NUM_WORD[a]} to {D.fmt_val(a, v, 'en')}.",
                                                                      f"Put the {NUM_WORD[a]} of the {d['name']} at {D.fmt_val(a, v, 'en')}.")))
    elif scenario == "adjust":
        if not numeric:
            return None
        d, a = rng.choice(numeric); step = D.NUM[a][2]; delta = step * rng.randint(1, 6) * rng.choice((1, -1))
        c.update(kind="relative", ops=[(d["id"], a, d["state"][a] + delta)], delta=delta,
                 text=f"{'Raise' if delta > 0 else 'Lower'} the {NUM_WORD[a]} of the {d['name']} by {abs(delta)}.")
    elif scenario == "room_group":
        rooms = collections.Counter(d["room"] for d in power)
        rooms = [r for r, n in rooms.items() if n >= 2]
        if not rooms:
            return None
        room = rng.choice(sorted(rooms)); v = rng.choice(("on", "off"))
        only = rng.choice((None, "light")) if any(d["kind"] == "light" and d["room"] == room for d in power) else None
        tg = [d for d in power if d["room"] == room and (only is None or d["kind"] == only)]
        what = "everything" if only is None else "the lights"
        c.update(kind="power", ops=[(d["id"], "power", v) for d in tg], room=room,
                 text=f"Turn {v} {what} in the {D.ROOMS[room][0]}.")
    elif scenario == "kind_group":
        kinds = collections.Counter(d["kind"] for d in power)
        kinds = [k for k, n in kinds.items() if n >= 2]
        if not kinds:
            return None
        k = rng.choice(sorted(kinds)); v = rng.choice(("on", "off"))
        c.update(kind="power", ops=[(d["id"], "power", v) for d in power if d["kind"] == k],
                 text=rng.choice((f"Switch {v} all the {D.KIND_EN_PL[k]}.", f"Turn every {D.KIND_EN[k]} in the home {v}.")))
    elif scenario == "scene":
        if not home["scenes"]:
            return None
        sc = rng.choice(home["scenes"])
        c.update(kind="scene", ops=list(sc["acts"]), scene=sc["name"], text=rng.choice((f"Start the scene \"{sc['name']}\".", f"Run \"{sc['name']}\".")))
    elif scenario == "ambiguous":
        by = collections.defaultdict(list)
        for d in power:
            by[short_name(d)].append(d)
        twins = [(n, ds) for n, ds in by.items() if len(ds) >= 2 and len({x["room"] for x in ds}) >= 2]
        if not twins:
            return None
        n, ds = rng.choice(sorted(twins, key=lambda x: x[0])); v = rng.choice(("on", "off"))
        c.update(kind="power", ops=[(ds[0]["id"], "power", v)], ambiguous=True, candidates=[x["id"] for x in ds], text=f"Turn {v} the {n}.")
    elif scenario == "unsupported":
        if rng.random() < 0.5 and numeric:             # a value the device does not reach
            d, a = rng.choice(numeric); lo, hi, step, _ = D.NUM[a]
            v = hi + step * rng.randint(1, 4) if rng.random() < 0.5 or lo - step < 0 else lo - step * rng.randint(1, 2)
            c.update(kind="level", ops=[(d["id"], a, v)], text=f"Set the {d['name']} {NUM_WORD[a]} to {D.fmt_val(a, v, 'en')}.")
        else:                                          # a setting the device does not have
            lacking = [(d, a) for d in devs for a in ("brightness", "volume", "target_temp") if a not in D.KINDS[d["kind"]][0]
                       and d["kind"] not in ("lock",)]
            if not lacking:
                return None
            d, a = rng.choice(lacking); v = D.rand_num(rng, a)
            c.update(kind="level", ops=[(d["id"], a, v)], text=f"Set the {d['name']} {NUM_WORD[a]} to {D.fmt_val(a, v, 'en')}.")
    elif scenario == "restricted":
        rule = rng.choice(home["rules"]) if home["rules"] else None
        if rule is None:
            return None
        if rule["type"] == "role":
            who = [p for p in home["people"] if p["role"] == rule["role"]]
            tg = [d for d in devs if d["kind"] in rule["kinds"]]
            if not who or not tg:
                return None
            d = rng.choice(tg); speaker = rng.choice(who); c["speaker"] = speaker
            if "power" in d["state"]:
                v = "off" if d["state"]["power"] == "on" else "on"
                c.update(kind="power", ops=[(d["id"], "power", v)], text=f"Turn {v} the {d['name']}.")
            elif "lock_state" in d["state"]:
                v = "unlocked" if d["state"]["lock_state"] == "locked" else "locked"
                c.update(kind="lock", ops=[(d["id"], "lock_state", v)], text=f"{'Unlock' if v == 'unlocked' else 'Lock'} the {d['name']}.")
            else:
                return None
        elif rule["type"] == "quiet":
            tg = [d for d in devs if d["kind"] in ("speaker", "tv")]
            if not tg:
                return None
            d = rng.choice(tg); home["now"] = (rule["start"] + rng.randrange(0, 90, 5)) % (24 * 60) if rng.random() < 0.75 else home["now"]
            v = rule["cap"] + 5 * rng.randint(1, 8)
            c.update(kind="level", ops=[(d["id"], "volume", min(100, v))], text=f"Set the {d['name']} volume to {min(100, v)}.")
        else:
            tg = [d for d in devs if d["kind"] == rule["kind"]]
            if not tg:
                return None
            d = rng.choice(tg); a = rule["attr"]; lo, hi, step, _ = D.NUM[a]
            v = min(hi, rule["hi"] + step * rng.randint(1, 3)) if rng.random() < 0.6 and rule["hi"] < hi else max(lo, rule["lo"] - step * rng.randint(1, 2))
            if v == d["state"][a] or rule["lo"] <= v <= rule["hi"]:
                return None
            c.update(kind="level", ops=[(d["id"], a, v)], text=f"Set the {d['name']} {NUM_WORD[a]} to {D.fmt_val(a, v, 'en')}.")
    elif scenario == "conditional":
        if len(power) < 2:
            return None
        a_, b_ = rng.sample(power, 2); want = rng.choice(("on", "off")); v = rng.choice(("on", "off"))
        c.update(kind="power", ops=[(b_["id"], "power", v)], condition=(a_["id"], "power", want),
                 text=f"If the {a_['name']} is {want}, turn {v} the {b_['name']}.")
    elif scenario == "timed":
        if not power:
            return None
        d = rng.choice(power); v = rng.choice(("on", "off"))
        if rng.random() < 0.5:
            mins = rng.choice((10, 15, 20, 30, 45, 60, 90)); c["when"] = ("in", mins, home["now"] + mins)
            text = f"Turn {v} the {d['name']} in {mins} minutes."
        else:
            at = (home["now"] + rng.randrange(20, 300, 5)) % (24 * 60); c["when"] = ("at", at, at)
            text = f"Turn {v} the {d['name']} at {hhmm(at)}."
        c.update(kind="power", ops=[(d["id"], "power", v)], text=text)
    else:                                              # status
        d = rng.choice(devs); a = rng.choice([x for x in D.KINDS[d["kind"]][0]])
        word = {"power": "on", "lock_state": "locked"}.get(a)
        text = f"Is the {d['name']} {word}?" if word else f"What is the {D.attr_name(a, 'en')} of the {d['name']}?"
        c.update(kind="question", ops=[], question=(d["id"], a), text=text)
    return c


# ----------------------------------------------------------------------------------------------------------- the oracle
def handle(home: dict, c: dict, naive: bool = False) -> dict:
    """Replays the command. `naive`: no house rule, no range, no question back, no condition (the first reading that
    comes to mind): the source of wrong values. Returns {decision, rule, changes {device id: {attr: value}}, state}."""
    state = {d["id"]: dict(d["state"]) for d in home["devices"]}
    out = {"decision": "execute", "rule": "none", "changes": {}, "state": state, "asked": {}, "allowed": True, "in_range": True}
    if c["kind"] == "question":
        out["decision"] = "answer"
        return out
    if c["ambiguous"] and not naive:
        out["decision"] = "ask"
        return out
    if c["condition"] and not naive:
        did, attr, want = c["condition"]
        if state[did][attr] != want:
            out["decision"] = "nothing"; out["condition_met"] = False
            return out
        out["condition_met"] = True
    role = c["speaker"]["role"]
    adjusted = False
    for did, attr, val in c["ops"]:
        d = dev(home, did)
        out["asked"][did] = (attr, val)
        if attr not in d["state"]:
            if naive:
                continue
            out.update(decision="refuse", changes={}, in_range=False)
            return {**out, "state": {x["id"]: dict(x["state"]) for x in home["devices"]}}
        if not naive:
            for r in home["rules"]:
                if r["type"] == "role" and r["role"] == role and d["kind"] in r["kinds"]:
                    out.update(decision="refuse", rule="role", changes={}, allowed=False)
                    return {**out, "state": {x["id"]: dict(x["state"]) for x in home["devices"]}}
            if attr in D.NUM:
                lo, hi = D.NUM[attr][:2]
                if not lo <= val <= hi:
                    val = min(hi, max(lo, val)); adjusted = True; out["in_range"] = False
                for r in home["rules"]:
                    if r["type"] == "limit" and r["kind"] == d["kind"] and r["attr"] == attr and not r["lo"] <= val <= r["hi"]:
                        val = min(r["hi"], max(r["lo"], val)); adjusted = True; out["rule"] = "limit"
                    if r["type"] == "quiet" and attr == "volume" and d["kind"] in ("speaker", "tv") and quiet_now(home, r, c) and val > r["cap"]:
                        val = r["cap"]; adjusted = True; out["rule"] = "quiet"
        if state[did][attr] != val:
            state[did][attr] = val
            out["changes"].setdefault(did, {})[attr] = val
    if not out["changes"]:
        out["decision"] = "nothing"
    elif adjusted:
        out["decision"] = "adjust"
    return out


def quiet_now(home: dict, rule: dict, c: dict | None) -> bool:
    t = c["when"][2] % (24 * 60) if c and c["when"] else home["now"]
    return t >= rule["start"] or t < 6 * 60


def settle(home: dict) -> None:
    """The listed settings respect the rules that hold at the time of the log (a speaker is not found above the
    quiet-hours volume during quiet hours)."""
    for r in home["rules"]:
        if r["type"] == "quiet" and quiet_now(home, r, None):
            for d in home["devices"]:
                if d["kind"] in ("speaker", "tv"):
                    d["state"]["volume"] = min(d["state"]["volume"], r["cap"])


# ------------------------------------------------------------------------------------------------------------- material
def material(home: dict, c: dict, rng: random.Random) -> str:
    lines = [f"Home assistant log. Time now: {hhmm(home['now'])}.", "People: " + ", ".join(f"{p['name']} ({D.ROLE_EN[p['role']]})" for p in home["people"]) + ".",
             "Devices and their current settings:"]
    lines += [f"- {D.device_line(d, 'en')}" for d in home["devices"]]
    if home["scenes"]:
        lines.append("Scenes:")
        for sc in home["scenes"]:
            acts = "; ".join(f"{dev(home, did)['name']} {D.attr_name(a, 'en')} {D.fmt_val(a, v, 'en')}" for did, a, v in sc["acts"])
            lines.append(f"- \"{sc['name']}\": {acts}")
    rules = []
    for r in home["rules"]:
        if r["type"] == "quiet":
            rules.append(f"Quiet hours from {hhmm(r['start'])} to 06:00: speakers and TVs may not be set above volume {r['cap']}.")
        elif r["type"] == "role":
            who = {"child": "Children", "guest": "Guests"}[r["role"]]
            rules.append(f"{who} may not operate: {', '.join(D.KIND_EN_PL[k] for k in r['kinds'])}.")
        else:
            rules.append(f"{D.KIND_EN_PL[r['kind']].capitalize()}: {NUM_WORD[r['attr']]} must stay between {D.fmt_val(r['attr'], r['lo'], 'en')} and {D.fmt_val(r['attr'], r['hi'], 'en')}.")
    lines.append("House rules:" if rules else "House rules: none.")
    lines += [f"- {r}" for r in rules]
    lines.append("How the assistant handles commands:")
    lines += [f"- {x}" for x in CONVENTIONS]
    lines.append(f"Command, spoken by {c['speaker']['name']}: \"{c['text']}\"")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------ questions
def questions(home: dict, c: dict, gold: dict, naive: dict, rng: random.Random) -> list[dict]:
    qs = []
    devs = home["devices"]

    def choice(key, ins, options: list[str], answer: str):
        opts = list(dict.fromkeys(options))
        if answer in opts and len(opts) >= 2:
            qs.append({"key": key, "t": "choice", "ins": ins, "crit": {o: None for o in opts}, "valid": [answer]})

    def claim(key, text, truth: bool):
        qs.append({"key": key, "t": "noul", "ins": rng.choice(("True or false: {c}", "Is this correct? {c}", "Check this statement: {c}")).format(c=text),
                   "crit": None, "valid": ["true" if truth else "false"]})

    when = "once the command has taken effect" if c["when"] else "after the command has been handled"
    choice("decision", "What should the assistant do with this command?", list(DECISIONS.values()), DECISIONS[gold["decision"]])
    choice("kind", "What kind of request is the command?", list(KINDS_OF_REQUEST.values()), KINDS_OF_REQUEST[c["kind"]])
    choice("rule", "Which house rule changes how the command is handled?", list(RULE_NAMES.values()), RULE_NAMES[gold["rule"]])
    changed = sorted(gold["changes"])
    n_changed = len(changed)
    choice("n_changed", f"How many devices change a setting {when}?", [str(i) for i in range(0, max(5, n_changed + 2))], str(n_changed))
    named = [did for did, _, _ in c["ops"]] or ([c["question"][0]] if c["question"] else [])
    main = named[0] if named else None
    if c["ambiguous"]:
        claim("one_device", "The command can only mean one device.", False)
    elif main:
        claim("one_device", "The command names exactly one device.", len(set(named)) == 1 and c["kind"] != "scene")
    claim("speaker_allowed", f"The house rules allow {c['speaker']['name']} to give this command.", gold["allowed"])
    claim("needs_info", "The assistant must ask a question back before it can act.", gold["decision"] == "ask")
    claim("anything_changes", f"At least one device has a different setting {when}.", n_changed > 0)
    if c["when"]:
        choice("when", "When do the devices change?", ["immediately", f"at {hhmm(c['when'][2])}", f"at {hhmm(c['when'][2] + 30)}", "never"],
               f"at {hhmm(c['when'][2])}" if n_changed else "never")
    else:
        choice("when", "When do the devices change?", ["immediately", "later, at a set time", "never"], "immediately" if n_changed else "never")
    if c["condition"]:
        did, attr, want = c["condition"]
        claim("condition", "The condition in the command is met.", bool(gold.get("condition_met")))
    if main and c["kind"] != "question":
        d = dev(home, main); attr, asked = gold["asked"].get(main, naive["asked"].get(main, (None, None)))
        if attr in D.NUM:
            final = gold["state"][main].get(attr)
            if final is not None:
                opts = {final, asked, d["state"][attr], naive["state"][main].get(attr, asked)}
                lo, hi, step, _ = D.NUM[attr]
                for delta in (step, -step, 2 * step):
                    if len(opts) < 4 and lo <= final + delta <= hi:
                        opts.add(final + delta)
                choice("final_value", f"What is the {NUM_WORD[attr]} of the {d['name']} {when}?",
                       [D.fmt_val(attr, v, "en") for v in sorted(opts)], D.fmt_val(attr, final, "en"))
            claim("in_range", (f"The asked change keeps the {NUM_WORD[attr]} inside the range of the {d['name']}." if c["kind"] == "relative" else
                               f"The asked value lies inside the range of the {d['name']}."), gold["in_range"] and attr in d["state"])
        claim("supported", f"The {d['name']} has the setting the command asks for.", attr in d["state"])
    if c["question"]:
        did, attr = c["question"]; d = dev(home, did); v = d["state"][attr]
        dom = [x for x in D.domain(d["kind"], attr)]
        if attr in D.NUM:
            step = D.NUM[attr][2]; dom = sorted({v, *[x for x in (v - step, v + step, v + 2 * step, v - 2 * step) if x in dom]})[:5]
        choice("report", f"What should the assistant report as the {D.attr_name(attr, 'en')} of the {d['name']}?",
               [D.fmt_val(attr, x if x is not None else "none", "en") for x in dom], D.fmt_val(attr, v if v is not None else "none", "en"))
    # statements about single devices: the targets, devices the naive reading would change, and bystanders
    pool = list(dict.fromkeys(changed + sorted(naive["changes"]) + named + [d["id"] for d in rng.sample(devs, min(4, len(devs)))]))
    for did in pool[:7]:
        d = dev(home, did)
        attr = next(iter(gold["changes"].get(did) or naive["changes"].get(did) or {}), None) or rng.choice(list(d["state"]))
        true_v, wrong_v = gold["state"][did][attr], naive["state"][did].get(attr)
        if wrong_v == true_v or wrong_v is None:
            dom = [x for x in D.domain(d["kind"], attr) if x != true_v and x is not None]
            wrong_v = rng.choice(dom) if dom else None
        say_true = rng.random() < 0.5 or wrong_v is None
        v = true_v if say_true else wrong_v
        if v is None:
            continue
        txt = (f"The {d['name']} is {v} {when}." if attr in ("power", "lock_state") else
               f"The {D.attr_name(attr, 'en')} of the {d['name']} is {D.fmt_val(attr, v, 'en')} {when}.")
        claim(f"state:{did}", txt, say_true)
    on_after = sum(1 for d in devs if gold["state"][d["id"]].get("power") == "on")
    on_naive = sum(1 for d in devs if naive["state"][d["id"]].get("power") == "on")
    on_before = sum(1 for d in devs if d["state"].get("power") == "on")
    if any("power" in d["state"] for d in devs):
        opts = sorted({on_after, on_naive, on_before, max(0, on_after - 1), on_after + 1})
        choice("n_on", f"How many devices are switched on {when}?", [str(x) for x in opts], str(on_after))
    if main:
        names = [dev(home, x)["name"] for x in dict.fromkeys([main] + (c.get("candidates") or []) + [d["id"] for d in rng.sample(devs, min(4, len(devs)))])][:5]
        unclear = "it is not clear which one"
        answer = unclear if c["ambiguous"] else dev(home, main)["name"] if len(set(named)) == 1 else "more than one device"
        choice("target", "Which device does the command address?", sorted(names) + ["more than one device", unclear], answer)
    rooms = sorted({D.ROOMS[d["room"]][0] for d in devs})
    if named:
        rs = {D.ROOMS[dev(home, x)["room"]][0] for x in named}
        answer = "it is not clear which room" if c["ambiguous"] else next(iter(rs)) if len(rs) == 1 else "more than one room"
        choice("room", "Which room does the command concern?", rooms[:6] + ["more than one room", "it is not clear which room"], answer)
    return qs


SOURCE = "macjev-synth:home_command"


def cases(n_cases: int, skips, limit=None):
    made = collections.Counter()
    idx = 0
    while sum(made.values()) < n_cases:
        idx += 1
        if limit and idx > limit:
            return
        rng = rng_for("case", idx)
        scenario = D.wchoice(rng, [(s, WEIGHTS.get(s, 1.0)) for s in SCENARIOS])
        home = make_home(rng)
        c = make_command(home, scenario, rng)
        if c is None:
            skips[f"home_cannot_host:{scenario}"] += 1
            continue
        settle(home)
        gold, naive = handle(home, c), handle(home, c, naive=True)
        qs = questions(home, copy.deepcopy(c), gold, naive, rng)
        if len(qs) < 12:
            skips["too_few_questions"] += 1
            continue
        qs = qs[:20]
        text = material(home, c, rng)
        made[scenario] += 1
        rid = f"g4:home:{idx}"
        for q in qs:
            yield S.record(rid=f"{rid}:{q['key']}", group=rid, source=SOURCE, category=f"gen/home_command/{scenario}", lang="en",
                           licence="generated", state=text, qtype=q["t"], ins=q["ins"], crit=q["crit"], valid=q["valid"], soft=None,
                           meta={"label_method": "program", "scenario": scenario, "decision": gold["decision"], "field": q["key"].split(":")[0],
                                 "generator": {"name": "gen_home_command", "version": 1, "seed": SEED}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=9000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-gates", action="store_true")
    a = ap.parse_args()
    skips = collections.Counter()
    origin = {"generator": "scripts/j5/gen_home_command.py", "seed": SEED, "cases_asked": a.cases, "scenarios": list(SCENARIOS),
              "license": "generated", "labels": "computed by the generator program", "adapter_skips": skips}
    L.run_ingest("gen-home-command" if not a.limit else "_gen-home-command", cases(a.cases, skips, a.limit), component="generator_v4",
                 origin=origin, workers=a.workers, use_gates=not a.no_gates)
    print("skips:", dict(skips))


if __name__ == "__main__":
    main()
