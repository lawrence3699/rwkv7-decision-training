"""Generator `long_read` (ft-corpus-v4, 2026-11-29): long documents of 4,000 - 24,000 tokens whose answer-bearing
sentences sit at a CONTROLLED depth (front / middle / back third, one third each), each with a look-alike sentence
somewhere else in the document. Labels are computed by the program; no model, no download.

    python scripts/j5/gen_long_read.py [--docs 4000] [--workers 4] [--limit N]

Why. The pool's long rows are short materials glued together with one planted "needle" (v4S_long_needle), or public
long documents whose evidence position nobody controlled; 4K+ token rows are 0.5% of the pool. An RNN reads a long
material once and must still hold a fact from its first third when the question comes: that is what is trained here.

A document is one coherent register (a plant handbook, a shift log, a project portfolio, a lease book, a lab
notebook, a shipping ledger): 30 - 190 sections, one per entity, each stating several attributes of that entity in
running sentences. Every (entity, attribute) pair is stated exactly once. Entities come in families of look-alike
names ("Halden-3", "Halden-8"), so a question about one has the other's value among its options.

Questions of one document (5 - 6, all read from one pass over the material):
    lookup     the value of an attribute of an entity                      evidence: 1 section at the drawn depth
    two_hop    the value of an attribute of the entity that another entity points to   evidence: 2 sections
    absent     an attribute the entity's section does not state            answer: "the document does not say"
    compare    which of two entities has the larger value                  evidence: 2 sections
    claim      a yes / no statement about a value (half of them false, with the look-alike's value)
`meta.depth` says in which third of the document the (last needed) evidence sits; the manifest counts the thirds.
"""
from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ingest_official_v4 as O  # noqa: E402,F401  (sets the output directory to data/pool-j5/ingest-v4)
import ingest_lib as L  # noqa: E402
import ingest_sources as S  # noqa: E402
from macjev.v4data.fam_device_simulator import _h  # noqa: E402

SEED = 20261129
SOURCE = "macjev-synth:long_read"
NOT_STATED = "the document does not say"
SYL_A = ("Hal", "Ker", "Mor", "Tes", "Vin", "Bra", "Ost", "Lun", "Fen", "Gar", "Ild", "Nor", "Pel", "Quer", "Ros", "Syl", "Tor", "Ulv",
         "Wes", "Yar", "Zan", "Cal", "Dov", "Eld", "Ash", "Bex", "Cor", "Dun", "Esk", "Fal")
SYL_B = ("den", "wick", "mere", "holt", "stad", "by", "ford", "gate", "lund", "mar", "ness", "pool", "rath", "sey", "thorp", "vale",
         "worth", "bury", "combe", "dale")
FIRST = ("Alma", "Bruno", "Celia", "Dario", "Edda", "Farid", "Greta", "Hakon", "Ines", "Jarek", "Kaia", "Lorne", "Mirel", "Nilo", "Odile",
         "Pavel", "Quill", "Renata", "Soren", "Tamsin", "Ugo", "Vesna", "Wim", "Xenia", "Yorick", "Zdena", "Anouk", "Bastian", "Corin", "Delia")
LAST = ("Aldane", "Brisk", "Corvel", "Dunmore", "Eskil", "Farrow", "Grell", "Halvor", "Imre", "Jost", "Kessler", "Lindqvist", "Morrow",
        "Nyberg", "Okoro", "Pell", "Quist", "Radek", "Sorley", "Tarn", "Uhlan", "Varga", "Wynter", "Yates", "Zeller", "Abbot", "Birk", "Crane")
FIRMS = ("Northgate Fittings", "Brightwater Supply", "Kestrel & Lowe", "Amberline Works", "Stonebridge Freight", "Juniper Controls",
         "Harrowfield Services", "Redmoor Analytics", "Pikeman Tooling", "Silverbirch Logistics", "Oakhurst Metering", "Tidewell Marine",
         "Farrier Cold Chain", "Copperleaf Builds", "Wrenfield Instruments", "Marlowe Hauliers")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
COLOURS = ("amber", "teal", "crimson", "slate", "ivory", "olive", "cobalt", "ochre", "violet", "charcoal")
REMARKS = ("No change was recorded in the last review.", "The entry was checked against the previous edition.",
           "Earlier notes on this entry are kept in the archive binder.", "Nothing else is reported for this entry.",
           "The figures above were confirmed during the last round.", "A reminder was filed with the duty desk.",
           "Staff are asked to keep this entry up to date.", "The remaining details follow the general rules of this register.")


def person(r):
    return f"{r.choice(FIRST)} {r.choice(LAST)}"


def date(r):
    return f"{r.randint(1, 28)} {r.choice(MONTHS)}"


def code(prefix):
    return lambda r: f"{prefix}-{r.randrange(100, 999)}-{r.choice('KQZTWX')}"


def num(lo, hi, step, unit):
    return lambda r: (r.randrange(lo, hi + 1, step), unit)


# genre: (title, entity noun, attributes). attribute: name -> (generator, sentence templates, kind)
#   kind "v" = a plain value, "n" = a number (comparable), "ref" = points to another entity of the document
GENRES = {
    "plant": ("Operations handbook of the {org} waterworks", "station", {
        "supervisor": (person, ("{e} is supervised by {v}.", "The supervisor of {e} is {v}.", "{v} is in charge of {e}."), "v"),
        "capacity": (num(120, 9800, 20, " cubic metres per hour"), ("{e} is rated for {v}.", "The rated capacity of {e} is {v}."), "n"),
        "inspection day": (lambda r: r.choice(WEEKDAYS), ("{e} is inspected every {v}.", "Inspections of {e} take place on {v}."), "v"),
        "alarm threshold": (num(12, 96, 1, " bar"), ("The alarm of {e} trips at {v}.", "{e} raises its alarm at {v}."), "n"),
        "contractor": (lambda r: r.choice(FIRMS), ("Maintenance of {e} is contracted to {v}.", "{v} holds the maintenance contract for {e}."), "v"),
        "last overhaul": (date, ("{e} was last overhauled on {v}.", "The last overhaul of {e} was completed on {v}."), "v"),
        "zone code": (code("ZN"), ("{e} belongs to zone {v}.", "The zone code of {e} is {v}."), "v"),
        "backup station": (None, ("If {e} fails, its load passes to {v}.", "The backup for {e} is {v}."), "ref"),
    }),
    "shiftlog": ("Duty register of the {org} depot", "bay", {
        "shift lead": (person, ("The shift lead of {e} is {v}.", "{v} leads the shift at {e}."), "v"),
        "vehicles": (num(2, 64, 1, " vehicles"), ("{e} holds {v}.", "There is room for {v} in {e}."), "n"),
        "opening time": (lambda r: f"{r.randint(4, 11):02d}:{r.choice(('00', '15', '30', '45'))}", ("{e} opens at {v}.", "Work at {e} starts at {v}."), "v"),
        "fuel reserve": (num(300, 9900, 50, " litres"), ("The fuel reserve of {e} is {v}.", "{e} keeps a reserve of {v}."), "n"),
        "radio channel": (num(3, 88, 1, ""), ("{e} uses radio channel {v}.", "The radio channel of {e} is {v}."), "n"),
        "cleaning firm": (lambda r: r.choice(FIRMS), ("{e} is cleaned by {v}.", "{v} cleans {e}."), "v"),
        "floor marking": (lambda r: r.choice(COLOURS), ("The floor marking of {e} is {v}.", "{e} is marked in {v} on the floor plan."), "v"),
        "overflow bay": (None, ("When {e} is full, vehicles are sent to {v}.", "The overflow bay of {e} is {v}."), "ref"),
    }),
    "portfolio": ("Project portfolio of the {org} council", "project", {
        "manager": (person, ("{e} is managed by {v}.", "The manager of {e} is {v}."), "v"),
        "budget": (num(40, 9600, 10, " thousand credits"), ("{e} has a budget of {v}.", "The budget of {e} is {v}."), "n"),
        "deadline": (date, ("{e} is due on {v}.", "The deadline of {e} is {v}."), "v"),
        "staff": (num(2, 85, 1, " people"), ("{e} employs {v}.", "A team of {v} works on {e}."), "n"),
        "auditor": (lambda r: r.choice(FIRMS), ("{e} is audited by {v}.", "{v} audits {e}."), "v"),
        "risk colour": (lambda r: r.choice(COLOURS), ("The risk register shows {e} in {v}.", "{e} is filed under the {v} risk band."), "v"),
        "file number": (code("PF"), ("The file number of {e} is {v}.", "{e} is filed as {v}."), "v"),
        "successor project": (None, ("{e} hands its results to {v}.", "The successor of {e} is {v}."), "ref"),
    }),
    "leases": ("Lease book of the {org} estate", "unit", {
        "tenant": (person, ("{e} is let to {v}.", "The tenant of {e} is {v}."), "v"),
        "monthly rent": (num(310, 9800, 10, " credits"), ("The monthly rent of {e} is {v}.", "{e} costs {v} a month."), "n"),
        "lease end": (date, ("The lease of {e} ends on {v}.", "{e} is let until {v}."), "v"),
        "floor area": (num(18, 940, 1, " square metres"), ("{e} measures {v}.", "The floor area of {e} is {v}."), "n"),
        "notice period": (num(1, 24, 1, " months"), ("The notice period for {e} is {v}.", "{e} can be given up with {v} of notice."), "n"),
        "managing agent": (lambda r: r.choice(FIRMS), ("{e} is managed by {v}.", "The managing agent of {e} is {v}."), "v"),
        "door colour": (lambda r: r.choice(COLOURS), ("The door of {e} is painted {v}.", "{e} has a {v} door."), "v"),
        "storage unit": (None, ("The storage room of {e} is inside {v}.", "{e} keeps its storage in {v}."), "ref"),
    }),
    "labbook": ("Notebook of the {org} materials laboratory", "sample", {
        "analyst": (person, ("{e} was analysed by {v}.", "The analyst of {e} is {v}."), "v"),
        "melting point": (num(180, 1900, 5, " degrees"), ("{e} melts at {v}.", "The melting point of {e} is {v}."), "n"),
        "received on": (date, ("{e} was received on {v}.", "The laboratory received {e} on {v}."), "v"),
        "mass": (num(4, 980, 1, " grams"), ("{e} weighs {v}.", "The mass of {e} is {v}."), "n"),
        "supplier": (lambda r: r.choice(FIRMS), ("{e} was supplied by {v}.", "{v} supplied {e}."), "v"),
        "shelf": (code("SH"), ("{e} is stored on shelf {v}.", "The shelf of {e} is {v}."), "v"),
        "hardness": (num(11, 97, 1, " points"), ("The hardness of {e} is {v}.", "{e} scores {v} in the hardness test."), "n"),
        "reference sample": (None, ("{e} is compared against {v}.", "The reference for {e} is {v}."), "ref"),
    }),
    "ledger": ("Shipping ledger of the {org} harbour office", "consignment", {
        "skipper": (person, ("{e} sails under {v}.", "The skipper responsible for {e} is {v}."), "v"),
        "weight": (num(2, 940, 1, " tonnes"), ("{e} weighs {v}.", "The declared weight of {e} is {v}."), "n"),
        "departure": (date, ("{e} leaves on {v}.", "The departure of {e} is set for {v}."), "v"),
        "crates": (num(3, 720, 1, " crates"), ("{e} is made up of {v}.", "{e} counts {v}."), "n"),
        "carrier": (lambda r: r.choice(FIRMS), ("{e} is carried by {v}.", "{v} carries {e}."), "v"),
        "berth": (code("BR"), ("{e} loads at berth {v}.", "The berth of {e} is {v}."), "v"),
        "customs fee": (num(15, 4800, 5, " credits"), ("The customs fee of {e} is {v}.", "{e} pays {v} in customs fees."), "n"),
        "follow-up consignment": (None, ("{e} is followed by {v}.", "After {e} comes {v}."), "ref"),
    }),
}
LENGTHS = ((0.50, 4000, 6000), (0.30, 6000, 10000), (0.15, 10000, 16000), (0.05, 16000, 23500))
TOKENS_PER_SECTION = 95                                # measured on the first documents; only sets how many sections are drawn


def fmt(v) -> str:
    return f"{v[0]}{v[1]}" if isinstance(v, tuple) else str(v)


def make_doc(idx: int) -> dict:
    r = random.Random(_h(SEED, "doc", idx))
    genre = sorted(GENRES)[idx % len(GENRES)]
    title, noun, attrs = GENRES[genre]
    x = r.random(); acc = 0.0
    for share, lo, hi in LENGTHS:
        acc += share
        if x < acc:
            break
    target = r.randrange(lo, hi)
    n_sec = max(28, target // TOKENS_PER_SECTION)
    # entities in families of look-alike names
    names, fams = [], []
    while len(names) < n_sec:
        fam = r.choice(SYL_A) + r.choice(SYL_B)
        if fam in fams:
            continue
        fams.append(fam)
        for k in r.sample(range(2, 40), r.choice((2, 2, 3))):
            names.append((fam, f"{noun} {fam}-{k}"))
    names = names[:n_sec]
    r.shuffle(names)                                    # siblings end up in different parts of the document
    ents = [n for _, n in names]
    fam_of = {n: f for f, n in names}
    facts, stated = {}, {}
    for e in ents:
        keys = list(attrs)
        left_out = r.sample(keys, r.choice((1, 2, 2, 3)))            # attributes this section does not state
        for a in keys:
            gen, _, kind = attrs[a]
            if a in left_out:
                continue
            facts[(e, a)] = r.choice([x_ for x_ in ents if x_ != e]) if kind == "ref" else gen(r)
        stated[e] = [a for a in keys if a not in left_out]
    sections = []
    for i, e in enumerate(ents):
        order = stated[e][:]; r.shuffle(order)
        sents = []
        for j, a in enumerate(order):                   # after the first sentence the section mostly says "this station"
            who = e if j == 0 or r.random() < 0.35 else f"this {noun}"
            s = r.choice(attrs[a][1]).format(e=who, v=fmt(facts[(e, a)]))
            sents.append(s[0].upper() + s[1:])
        for _ in range(r.choice((0, 1, 1, 2))):
            sents.insert(r.randrange(1, len(sents) + 1), r.choice(REMARKS))
        sections.append(f"Section {i + 1}. {e[0].upper() + e[1:]}\n" + " ".join(sents))
    org = r.choice(SYL_A) + r.choice(SYL_B)
    text = title.format(org=org) + f"\nThis register has {n_sec} sections, one for each {noun}.\n\n" + "\n\n".join(sections)
    return {"idx": idx, "genre": genre, "noun": noun, "attrs": attrs, "ents": ents, "fam_of": fam_of, "facts": facts, "stated": stated,
            "text": text, "r": r, "n_sec": n_sec}


def third(doc: dict, e: str) -> str:
    i = doc["ents"].index(e)
    return ("front", "middle", "back")[min(2, 3 * i // doc["n_sec"])]


def pick_entity(doc: dict, depth: str, need: list[str], r) -> str | None:
    lo = {"front": 0, "middle": doc["n_sec"] // 3, "back": 2 * doc["n_sec"] // 3}[depth]
    hi = {"front": doc["n_sec"] // 3, "middle": 2 * doc["n_sec"] // 3, "back": doc["n_sec"]}[depth]
    cand = [e for e in doc["ents"][lo:hi] if all(a in doc["stated"][e] for a in need)]
    return r.choice(cand) if cand else None


def options_for(doc: dict, e: str, a: str, gold, r, with_absent: bool) -> list[str]:
    """The gold value, the look-alike entity's value, and values of the same attribute elsewhere in the document."""
    sib = [x for x in doc["ents"] if x != e and doc["fam_of"][x] == doc["fam_of"][e] and (x, a) in doc["facts"]]
    out = [fmt(gold)] if gold is not None else []
    for x in sib:
        out.append(fmt(doc["facts"][(x, a)]))
    others = [fmt(v) for (x, a2), v in doc["facts"].items() if a2 == a and x != e]
    r.shuffle(others)
    for v in others:
        if len(dict.fromkeys(out)) >= (4 if gold is not None else 3):
            break
        out.append(v)
    out = list(dict.fromkeys(out))
    r.shuffle(out)
    if with_absent or gold is None:
        out.append(NOT_STATED)
    return out


def questions(doc: dict, plan: list[str]) -> list[dict]:
    r, attrs, facts = doc["r"], doc["attrs"], doc["facts"]
    plain = [a for a, (_, _, k) in attrs.items() if k != "ref"]
    numeric = [a for a, (_, _, k) in attrs.items() if k == "n"]
    ref = next(a for a, (_, _, k) in attrs.items() if k == "ref")
    qs, used = [], set()

    def add(kind, depth, ins, opts, answer, hops):
        opts = list(dict.fromkeys(opts))
        if answer in opts and len(opts) >= 2 and ins not in used:
            used.add(ins)
            qs.append({"kind": kind, "depth": depth, "t": "choice", "ins": ins, "crit": {o: None for o in opts}, "valid": [answer], "hops": hops})

    for kind, depth in plan:
        a = r.choice(plain)
        if kind == "lookup":
            e = pick_entity(doc, depth, [a], r)
            if e:
                add(kind, depth, f"What is the {a} of {e}?", options_for(doc, e, a, facts[(e, a)], r, r.random() < 0.4), fmt(facts[(e, a)]), [e])
        elif kind == "absent":
            lo_hi = [e for e in doc["ents"] if third(doc, e) == depth and a not in doc["stated"][e]]
            if lo_hi:
                e = r.choice(lo_hi)
                add(kind, depth, f"What is the {a} of {e}?", options_for(doc, e, a, None, r, True), NOT_STATED, [e])
        elif kind == "two_hop":
            for _ in range(12):                         # the section that holds the answer sits at the drawn depth
                e2 = pick_entity(doc, depth, [a], r)
                src = [e for e in doc["ents"] if facts.get((e, ref)) == e2] if e2 else []
                if src:
                    break
            if src:
                e1 = r.choice(src)
                opts = options_for(doc, e2, a, facts[(e2, a)], r, False)
                if (e1, a) in facts:
                    opts.append(fmt(facts[(e1, a)]))    # the value of the entity named in the question: the one-hop mistake
                add(kind, depth, f"What is the {a} of the {ref} of {e1}?", opts, fmt(facts[(e2, a)]), [e1, e2])
        elif kind == "compare" and numeric:
            a = r.choice(numeric)
            e1 = pick_entity(doc, depth, [a], r)
            rest = [e for e in doc["ents"] if e != e1 and (e, a) in facts and third(doc, e) != depth] if e1 else []
            if rest:
                e2 = r.choice(rest); v1, v2 = facts[(e1, a)][0], facts[(e2, a)][0]
                ans = "they are equal" if v1 == v2 else e1 if v1 > v2 else e2
                add(kind, depth, f"Which has the larger {a}: {e1} or {e2}?", [e1, e2, "they are equal"], ans, [e1, e2])
        elif kind == "claim":
            e = pick_entity(doc, depth, [a], r)
            if e:
                truth = r.random() < 0.5
                wrong = [o for o in options_for(doc, e, a, facts[(e, a)], r, False) if o != fmt(facts[(e, a)])]
                if not truth and not wrong:
                    continue
                v = fmt(facts[(e, a)]) if truth else wrong[0]
                ins = f"True or false: the {a} of {e} is {v}."
                if ins not in used:
                    used.add(ins)
                    qs.append({"kind": kind, "depth": depth, "t": "noul", "ins": ins, "crit": None, "valid": ["true" if truth else "false"], "hops": [e]})
    return qs


KINDS = (("lookup", 2), ("two_hop", 1), ("absent", 1), ("compare", 1), ("claim", 1))
DEPTHS = ("front", "middle", "back")


def docs(n_docs: int, skips, limit=None):
    made = 0
    idx = 0
    while made < n_docs:
        idx += 1
        if limit and idx > limit:
            return
        doc = make_doc(idx)
        r = doc["r"]
        kinds = [k for k, n in KINDS for _ in range(n)]
        plan = [(k, DEPTHS[(idx + j) % 3]) for j, k in enumerate(kinds)]       # every kind meets every depth equally often
        qs = questions(doc, plan)
        if len(qs) < 4:
            skips["too_few_questions"] += 1
            continue
        made += 1
        rid = f"g4:long:{idx}"
        for j, q in enumerate(qs):
            yield S.record(rid=f"{rid}:{j}:{q['kind']}", group=rid, source=SOURCE, category=f"gen/long_read/{q['kind']}", lang="en",
                           licence="generated", state=doc["text"], qtype=q["t"], ins=q["ins"], crit=q["crit"], valid=q["valid"], soft=None,
                           meta={"label_method": "program", "genre": doc["genre"], "depth": q["depth"], "sections": doc["n_sec"],
                                 "evidence_sections": [doc["ents"].index(e) + 1 for e in q["hops"]],
                                 "generator": {"name": "gen_long_read", "version": 1, "seed": SEED}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-gates", action="store_true")
    a = ap.parse_args()
    skips = collections.Counter()
    origin = {"generator": "scripts/j5/gen_long_read.py", "seed": SEED, "documents_asked": a.docs, "genres": sorted(GENRES),
              "length_plan": LENGTHS, "license": "generated", "labels": "computed by the generator program", "adapter_skips": skips}
    L.run_ingest("gen-long-read" if not a.limit else "_gen-long-read", docs(a.docs, skips, a.limit), component="generator_v4",
                 origin=origin, workers=a.workers, use_gates=not a.no_gates, batch=20)
    print("skips:", dict(skips))


if __name__ == "__main__":
    main()
