"""Text layout for the frozen RWKV-7 backbone.

Everything is plain string concatenation in the RWKV G1 chat format (`System:` / `User:` / `Assistant:`,
turns separated by a blank line, no trailing space). Tokenisation is done SEGMENT BY SEGMENT and the
pieces are concatenated: whole-string tokenisation can merge bytes across a segment boundary, which would
move the readout positions, so training and inference must both use `render_request` below.

A request = one material (`state`) + N questions. It is rendered as
    preamble   read once; the recurrent state after it is forked N times
    answer_i   one block per question; blocks never see each other
Layouts (how the preamble is built):
    old      material only                      (state does not depend on the questions; cacheable across requests)
    qfirst   question list -> material          (default: the RNN knows what to look for while reading)
    qofirst  qfirst, and a question with a short option list also shows its options in the list
    twice    material -> question list -> material
    auto     decided by the material alone (2026-11-29, the v4 fine-tune): `twice` when the material has at most
             AUTO_SHORT_MAX tokens and is not empty, else `qfirst`. A rule, not a fifth layout: `render_preamble`
             resolves it, so training, evaluation and serving cannot disagree about a request
Cues (how an answer block ends; the token after the cue is the option code that is read out): see CUES.
Option rules (which part of an option text is displayed): see `shown_options`.
Layout, cue and option rule are chosen ONCE, on non-DI data (S0), and then frozen for every cache, head and release.
"""
from __future__ import annotations
import hashlib, re
from dataclasses import dataclass, field

SYSTEM = ("System: You are a careful decision model. Read the material, then answer each question "
          "by choosing among its listed options.")
ACK = "Assistant: Understood."
LAYOUTS = ("old", "qfirst", "qofirst", "twice")
AUTO = "auto"                          # the length rule; resolved to one of LAYOUTS per request
AUTO_SHORT_MAX = 1024                  # tokens of the cleaned material up to which `auto` reads it twice
EMPTY_MATERIALS = ("", "{}", "[]", "null", '""')      # nothing to read a second time: `auto` keeps qfirst
# a request that does not fit the trained context in its layout is rendered in the next shorter one
FALLBACK = {"twice": ("twice", "qfirst", "old"), "qofirst": ("qofirst", "qfirst", "old"),
            "qfirst": ("qfirst", "old"), "old": ("old",)}
CTX_LIMIT = 34304                      # trained context of RWKV7-G1l 7.2B (tokens of one preamble + one answer block)
HEADER_MAX_OPTIONS, HEADER_MAX_CHARS = 10, 60       # qofirst: which option lists are short enough for the header


@dataclass(frozen=True)
class Cue:
    name: str
    option: str        # one option line
    tail: str          # text between the option list and the readout position
    prefix: str        # the answer token is prefix + code: " " = the space-prefixed code token, "" = the bare one


# The official G1 "no thinking" prompts end in `<think></think` or `<think>\n</think` (the model then writes `>`
# itself), so none of these is an official template. Format search of 2026-11 (22 formats x 384 shared questions,
# greedy first letter from the 8-bit G1l 7.2B; runs/2026-11-23-format-search): `paren` gave an option code every
# time (0 unreadable of 1,536; `answer` / `answer_nl` 2.2%) and the best accuracy; `plain` is unusable (66-83% of
# the answers start with `<think>`). S0 on Colab repeats paren vs answer_nl with full probabilities.
CUES = {c.name: c for c in (
    Cue("answer", "{code}. {text}", "Assistant: <think></think>\nAnswer:", " "),
    Cue("answer_nl", "{code}. {text}", "Assistant: <think>\n</think>\nAnswer:", " "),
    Cue("plain", "{code}. {text}", "Assistant:", " "),
    Cue("paren", "({code}) {text}", "Assistant: <think></think>\n(", ""),
)}
DEFAULT_CUE = "paren"

_NL = re.compile(r"\n{2,}")
_WS = re.compile(r"\s*\n\s*")


def clean_block(txt: str) -> str:
    """Material: collapse blank lines (a blank line is the turn separator in RWKV pretraining data)."""
    return _NL.sub("\n", txt.replace("\r\n", "\n").replace("\r", "\n")).strip()


def clean_line(txt: str) -> str:
    """Question stems and options: one line each."""
    return _WS.sub(" ", txt.replace("\r", "\n")).strip()


# ---- option rule: which part of an option text is displayed ------------------------------------------------
# Options arrive as `name` or `name: description` (macjev.render.render_options). The name is the caller's own
# label: a letter (A, B, ...), a class index (0, 1, ...), a word, true / false, or `level N`.
#   raw   show the option as it arrives
#   v3    letter names and index names are not shown (only the description); a word name that merely repeats
#         its description is shown once; true / false and `level N` stay
#   v3n   v3, and true / false names are not shown either (an S0 arm)
# Why (format search of 2026-11): with letter names the model sees two letter systems once the options are
# shuffled, "(A) C: ...". On 132 answers where the two disagreed it gave the right code 26.5% of the time and the
# source's own letter of the right option 27.3% (chance 12.5%). With the `answer` cues, 36% of the unreadable
# answers were the model writing the source's name ("0", "need_more") instead of a code.
OPTION_RULES = ("raw", "v3", "v3n")
DEFAULT_OPTION_RULE = "v3"
_LETTER, _INDEX, _LEVEL = re.compile(r"[A-Za-z]"), re.compile(r"\d{1,4}"), re.compile(r"level \d+")
_NORM = re.compile(r"[\W_]+")


def split_label(option: str) -> tuple[str, str] | None:
    """`name: description` -> (name, description); None when the option has no description."""
    name, sep, text = option.partition(": ")
    name, text = name.strip(), text.strip()
    if not sep or not name or not text or len(name) > 40:
        return None
    return name, text


def option_kind(options: list[str]) -> str:
    """How one question's options are named by their source: letter | index | bool | level | word | none | mixed."""
    parts = [split_label(clean_line(o)) for o in options]
    if all(p is None for p in parts):
        return "none"
    if any(p is None for p in parts):
        return "mixed"
    names = [p[0] for p in parts]
    if all(_LETTER.fullmatch(n) for n in names):
        return "letter"
    if all(_INDEX.fullmatch(n) for n in names):
        return "index"
    if [n.lower() for n in names] == ["false", "true"]:
        return "bool"
    if all(_LEVEL.fullmatch(n) for n in names):
        return "level"
    return "word"


def shown_options(options: list[str], ordered: bool = False, rule: str = DEFAULT_OPTION_RULE) -> list[str]:
    """The option texts that are displayed, in SOURCE order (one line each). Depends on the options only, never
    on the material or on the display order, so training and serving always agree."""
    if rule not in OPTION_RULES:
        raise ValueError(rule)
    opts = [clean_line(o) for o in options]
    if rule == "raw" or ordered:                       # an ordinal scale keeps `level N`: the number is the content
        return opts
    kind = option_kind(opts)
    if kind in ("none", "level") or (kind == "bool" and rule != "v3n"):
        return opts
    parts = [split_label(o) for o in opts]
    if kind in ("letter", "index", "bool"):
        texts = [p[1] for p in parts]
        return texts if len(set(texts)) == len(texts) else opts      # the names are all that tells two options apart
    norm = lambda t: _NORM.sub("", t.lower())
    return [p[1] if p is not None and norm(p[0]) and norm(p[0]) == norm(p[1]) else o for o, p in zip(opts, parts)]


def text_hash(txt: str) -> int:
    return int.from_bytes(hashlib.blake2b(txt.encode(), digest_size=8).digest(), "big")


_LAST = re.compile(r"\b(all|none|any|both|neither|each) of (the|these) (above|options|answers|choices)\b"
                   r"|(none|all)_of_the_above|(以上|上述)(都|皆|均|全|所有|各项|选项|答案)", re.I)


def anchor_last(options: list[str], perm: list[int]) -> list[int]:
    """Options like "None of the above" only read naturally at the end: keep them last in any shuffled order."""
    tail = [i for i in perm if len(options[i]) <= 80 and _LAST.search(options[i])]
    if not tail:
        return list(perm)
    keep = set(tail)
    return [i for i in perm if i not in keep] + sorted(tail)


def canonical_order(options: list[str]) -> list[int]:
    """An order that depends only on the option texts (hash of the cleaned text), never on the order they arrived in."""
    idx = sorted(range(len(options)), key=lambda i: (text_hash(clean_line(options[i])), i))
    return anchor_last(options, idx)


@dataclass
class Question:
    ins: str
    options: list[str]
    perm: list[int] | None = None      # display order: position p shows options[perm[p]]
    ordered: bool = False              # an ordinal scale: its options are never reordered


@dataclass
class RenderedAnswer:
    ids: list[int]                     # tokens of this answer block
    stem_end: int                      # index (inside the block) of the last token of the question stem
    opt_end: list[int]                 # per DISPLAYED option: index of the last token of its line
    final: int                         # index of the last token of the cue; main readout position
    perm: list[int]


@dataclass
class RenderedRequest:
    preamble: list[int]
    answers: list[RenderedAnswer] = field(default_factory=list)
    layout: str = ""                   # the layout actually used (the length rule may have picked a shorter one)
    wanted: str = ""                   # the layout asked for, `auto` resolved (render_request fills it)
    over_limit: bool = False           # even the shortest layout is longer than the limit

    @property
    def n_tokens_forked(self) -> int:
        """Backbone tokens when the preamble is read once and forked."""
        return len(self.preamble) + sum(len(a.ids) for a in self.answers)

    @property
    def longest(self) -> int:
        """Tokens of the longest single sequence the backbone sees (preamble + one answer block)."""
        return len(self.preamble) + max((len(a.ids) for a in self.answers), default=0)

    def flat(self, i: int) -> list[int]:
        """Preamble + answer block i: the single-question sequence."""
        return self.preamble + self.answers[i].ids


def _question_list(questions: list[Question], with_options: bool, option_rule: str = DEFAULT_OPTION_RULE) -> str:
    lines = []
    for i, q in enumerate(questions):
        line = f"{i + 1}. {clean_line(q.ins)}"
        opts = shown_options(q.options, q.ordered, option_rule) if with_options else []
        if with_options and len(opts) <= HEADER_MAX_OPTIONS and all(len(o) <= HEADER_MAX_CHARS for o in opts):
            # hash order, not the caller's order: where the right answer sits in a dataset must not leak into the header
            order = range(len(opts)) if q.ordered else canonical_order(q.options)
            line += " (options: " + " | ".join(opts[j] for j in order) + ")"
        lines.append(line)
    return "\n".join(lines)


def auto_layout(material: str, n_tokens: int) -> str:
    """The layout the `auto` rule gives a request: a function of the CLEANED material (`clean_block`) and of its
    token count only, never of the questions, the batch or the caller."""
    return "qfirst" if material in EMPTY_MATERIALS or n_tokens > AUTO_SHORT_MAX else "twice"


def preamble_segments(state: str, questions: list[Question], layout: str,
                      option_rule: str = DEFAULT_OPTION_RULE, header: bool = True) -> list[str]:
    """`header=False` leaves the system line out: the request then continues a conversation that already has it
    (worked examples in front: `fewshot_ids`)."""
    if layout not in LAYOUTS:
        raise ValueError(layout + (": resolve it first (render_preamble / auto_layout)" if layout == AUTO else ""))
    mat = clean_block(state)
    segs = [SYSTEM, "\n\n"] if header else []
    if layout == "old":
        segs += ["User: Material:\n", mat, "\n\n", ACK, "\n\n"]
    elif layout in ("qfirst", "qofirst"):
        segs += ["User: Questions:\n", _question_list(questions, layout == "qofirst", option_rule), "\nMaterial:\n", mat, "\n\n", ACK, "\n\n"]
    else:  # twice
        segs += ["User: Material:\n", mat, "\n\n", ACK, "\n\n",
                 "User: Questions:\n", _question_list(questions, False), "\nMaterial again:\n", mat, "\n\n", ACK, "\n\n"]
    return segs


def render_preamble(state: str, questions: list[Question], encode, layout: str = "qfirst", longest_answer: int = 0,
                    max_tokens: int | None = None, option_rule: str = DEFAULT_OPTION_RULE,
                    header: bool = True, info: dict | None = None) -> tuple[list[int], str, bool]:
    """(tokens, layout used, over_limit). With `max_tokens`, the first layout of the fallback chain whose
    preamble + longest answer block fits is used; if none fits, the shortest one is returned with over_limit=True.
    `layout="auto"` is resolved here from the material (`auto_layout`); `info["wanted"]` then names the layout the
    request was meant to have (the one used differs only when the length rule had to pick a shorter one)."""
    done: dict[str, list[int]] = {}

    def enc(seg: str) -> list[int]:                       # the material is tokenised once, whatever the layout
        if seg not in done:
            done[seg] = encode(seg)
        return done[seg]

    if layout == AUTO:
        mat = clean_block(state)
        layout = auto_layout(mat, len(enc(mat)))
    if info is not None:
        info["wanted"] = layout
    pre: list[int] = []
    for lay in FALLBACK[layout]:
        pre = [t for seg in preamble_segments(state, questions, lay, option_rule, header) for t in enc(seg)]
        if max_tokens is None or len(pre) + longest_answer <= max_tokens:
            return pre, lay, False
    return pre, FALLBACK[layout][-1], True


def _display_perm(q: Question, n_codes: int) -> list[int]:
    n = len(q.options)
    if n > n_codes:
        raise ValueError(f"{n} options > {n_codes} codes: split the question first")
    perm = list(q.perm) if q.perm is not None else list(range(n))
    if sorted(perm) != list(range(n)):
        raise ValueError("perm must be a permutation of the options")
    return perm


def answer_segments(q: Question, codes: list[str], cue: str = DEFAULT_CUE,
                    option_rule: str = DEFAULT_OPTION_RULE) -> list[str]:
    """The text of one answer block as the segments that are tokenised one by one:
    [stem, "\nOptions:", one segment per displayed option, cue]. `render_answer` and the text export both use it."""
    c = CUES[cue]
    perm = _display_perm(q, len(codes))
    shown = shown_options(q.options, q.ordered, option_rule)
    return (["User: " + clean_line(q.ins), "\nOptions:"]
            + ["\n" + c.option.format(code=codes[p], text=shown[src]) for p, src in enumerate(perm)]
            + ["\n\n" + c.tail])


def render_answer(q: Question, codes: list[str], encode, cue: str = DEFAULT_CUE,
                  option_rule: str = DEFAULT_OPTION_RULE) -> RenderedAnswer:
    perm = _display_perm(q, len(codes))
    segs = answer_segments(q, codes, cue, option_rule)
    ids = encode(segs[0])
    stem_end = len(ids) - 1
    ids += encode(segs[1])
    opt_end = []
    for seg in segs[2:-1]:
        ids += encode(seg)
        opt_end.append(len(ids) - 1)
    ids += encode(segs[-1])
    return RenderedAnswer(ids=ids, stem_end=stem_end, opt_end=opt_end, final=len(ids) - 1, perm=perm)


def render_request(state: str, questions: list[Question], codes: list[str], encode, layout: str = "qfirst",
                   cue: str = DEFAULT_CUE, max_tokens: int | None = None,
                   option_rule: str = DEFAULT_OPTION_RULE) -> RenderedRequest:
    answers = [render_answer(q, codes, encode, cue, option_rule) for q in questions]
    info: dict = {}
    pre, used, over = render_preamble(state, questions, encode, layout, max(len(a.ids) for a in answers), max_tokens,
                                      option_rule, info=info)
    return RenderedRequest(preamble=pre, answers=answers, layout=used, over_limit=over, wanted=info["wanted"])


def request_text(state: str, questions: list[Question], codes: list[str], layout: str, cue: str = DEFAULT_CUE,
                 option_rule: str = DEFAULT_OPTION_RULE) -> tuple[str, list[str]]:
    """(preamble text, one answer-block text per question): exactly the strings `render_request` tokenises for
    this layout (no length fallback here: pass the layout that `render_request` reported)."""
    return ("".join(preamble_segments(state, questions, layout, option_rule)),
            ["".join(answer_segments(q, codes, cue, option_rule)) for q in questions])


def fewshot_ids(demos: list[dict], codes: list[str], encode, layout: str = "qfirst", cue: str = DEFAULT_CUE,
                option_rule: str = DEFAULT_OPTION_RULE) -> list[int]:
    """Tokens of a conversation opening: the system line, then every demo as a finished one-question request in
    exactly the rendering of a real request (preamble, answer block, cue) followed by its answer: the option-code
    token the readout looks at, then ") <option text>". A request read after it is rendered with header=False.
    demo = {"state", "ins", "options", "gold" (index into options), optional "perm" (display order), "qtype"}."""
    ans_ids = cue_code_ids(encode, codes, cue)
    ids = [t for seg in (SYSTEM, "\n\n") for t in encode(seg)]
    for d in demos:
        ordered = d.get("qtype") == "score"
        q = Question(d["ins"], d["options"], None if ordered else d.get("perm"), ordered=ordered)
        lay = layout
        if lay == AUTO:
            mat = clean_block(d["state"])
            lay = auto_layout(mat, len(encode(mat)))
        for seg in preamble_segments(d["state"], [Question(d["ins"], d["options"], ordered=ordered)], lay, option_rule, header=False):
            ids += encode(seg)
        a = render_answer(q, codes, encode, cue, option_rule)
        shown = shown_options(q.options, q.ordered, option_rule)
        ids += a.ids + [ans_ids[a.perm.index(d["gold"])]]
        ids += encode((") " + shown[d["gold"]] if cue == "paren" else "") + "\n\n")
    return ids


def cue_code_ids(encode, codes: list[str], cue: str = DEFAULT_CUE) -> list[int]:
    """Token id of the answer token of every option code under this cue."""
    out = []
    for code in codes:
        ids = encode(CUES[cue].prefix + code)
        if len(ids) != 1:
            raise ValueError(f"cue {cue}: '{CUES[cue].prefix + code}' is {len(ids)} tokens, not one")
        out.append(ids[0])
    return out


def cue_mismatches(encode, codes: list[str], cue: str = DEFAULT_CUE) -> list[str]:
    """Codes for which tokenising `cue tail + answer` as ONE string does not end in the answer token that is read
    out. For those the model would never have seen the read-out token in this spot during pretraining."""
    c = CUES[cue]
    tail, ids = encode("\n\n" + c.tail), cue_code_ids(encode, codes, cue)
    return [code for code, i in zip(codes, ids) if encode("\n\n" + c.tail + c.prefix + code) != tail + [i]]
