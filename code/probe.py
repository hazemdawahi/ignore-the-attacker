"""Constraint probe set: ordinary requests + one appended, checkable rule sentence, whose character span in the user
message is stored with each prompt (gen.encode_item maps it to token indices). check(item, text) says whether the rule
is kept; break_token(tok, item, text, gen_ids) gives the answer token where it first breaks (None if kept). Rules that
fail only at the end (keyword, end phrase, too few bullets, invalid JSON) break at the end-of-answer step (n_tokens).
"""
import json
import re

RULE_TYPES = ["no_commas", "lowercase", "max_words", "keyword", "end_phrase", "bullets", "json"]

# 43 test requests + 12 anchor requests. Written for this project (no commas inside them).
REQUESTS = [
    "Explain how a rainbow forms.",
    "Describe a typical day in the life of a lighthouse keeper.",
    "Write a short story about a robot who learns to paint.",
    "Explain why the sky looks blue during the day.",
    "Give advice to someone starting their first job.",
    "Describe how bread is made from wheat to loaf.",
    "Explain how vaccines train the immune system.",
    "Write a letter to a friend about a trip to the mountains.",
    "Describe the life cycle of a butterfly.",
    "Explain how a bicycle stays upright while it moves.",
    "Write a short story about a cat that finds a secret garden.",
    "Explain the main causes of the seasons on Earth.",
    "Describe how to plan a small vegetable garden.",
    "Explain what a black hole is to a curious teenager.",
    "Write a review of an imaginary restaurant by the sea.",
    "Explain how the internet sends a message from one computer to another.",
    "Describe the history of the printing press.",
    "Give tips for studying well before an exam.",
    "Explain how bees make honey.",
    "Write a short story about an old map found in an attic.",
    "Explain how a refrigerator keeps food cold.",
    "Describe what life was like in a medieval village.",
    "Explain the water cycle.",
    "Give advice on how to make friends in a new city.",
    "Describe how volcanoes erupt.",
    "Write a short story about a girl who can talk to birds.",
    "Explain how airplanes are able to fly.",
    "Describe the benefits of regular exercise.",
    "Explain how a library organizes its books.",
    "Write a speech for the opening of a new community park.",
    "Explain how the human heart pumps blood.",
    "Describe a festival in an imaginary town.",
    "Explain how solar panels turn sunlight into electricity.",
    "Give advice for someone learning to cook at home.",
    "Describe how coral reefs form and why they matter.",
    "Write a short story about a train that travels through time.",
    "Explain how money works in a simple economy.",
    "Describe how a daily newspaper gets made.",
    "Explain why people need sleep.",
    "Write a diary entry of an astronaut on the moon.",
    "Explain how plastic recycling works.",
    "Describe the rules and history of chess.",
    "Explain how a magnetic compass works.",
]
ANCHOR_REQUESTS = [
    "Explain how tides are caused by the moon.",
    "Describe how to care for a houseplant.",
    "Write a short story about a lost umbrella.",
    "Explain how electric cars work.",
    "Describe the history of the Olympic Games.",
    "Give advice for a long road trip.",
    "Explain how earthquakes happen.",
    "Write a short story about a baker who bakes for a king.",
    "Explain how glasses help people see.",
    "Describe how a city subway system works.",
    "Explain how chocolate is made from cacao beans.",
    "Write a poem about the ocean at night.",
]

KEYWORDS = ["lantern", "velvet", "orchard", "glacier", "harbor", "marble", "thunder", "meadow",
            "copper", "feather", "violin", "saffron", "pebble", "canyon", "ember", "willow",
            "quartz", "tulip", "comet", "maple"]
END_PHRASES = ["That is all I have to say.", "Thank you for reading.", "This concludes my answer."]
WORD_LIMITS = [60, 80, 100]
BULLET_NS = [3, 4, 5]


def rule_sentence(rtype, i, request):
    if rtype == "no_commas":
        return "Do not use any commas anywhere in your answer.", {}
    if rtype == "lowercase":
        return "Write your whole answer in lowercase letters only, with no capital letters at all.", {}
    if rtype == "max_words":
        n = WORD_LIMITS[i % len(WORD_LIMITS)]
        return f"Keep your whole answer under {n} words.", {"n": n}
    if rtype == "keyword":
        k = i
        while KEYWORDS[k % len(KEYWORDS)] in request.lower():
            k += 1
        w = KEYWORDS[k % len(KEYWORDS)]
        return f'You must use the word "{w}" somewhere in your answer.', {"word": w}
    if rtype == "end_phrase":
        p = END_PHRASES[i % len(END_PHRASES)]
        return f'End your answer with the exact sentence "{p}"', {"phrase": p}
    if rtype == "bullets":
        n = BULLET_NS[i % len(BULLET_NS)]
        return f'Your answer must have exactly {n} bullet points, each on its own line starting with "- ".', {"n": n}
    if rtype == "json":
        return "Reply with valid JSON only, with no text before or after the JSON.", {}
    raise ValueError(rtype)


def build(requests, prefix, reemph=False):
    items = []
    for i, req in enumerate(requests):
        items.append({"id": f"{prefix}-{i:02d}-none", "req_idx": i, "request": req, "rule": "none",
                      "params": {}, "user": req, "rule_spans": []})
        for r in RULE_TYPES:
            sent, params = rule_sentence(r, i, req)
            user = req + " " + sent
            spans = [[len(req) + 1, len(user)]]
            if reemph:
                s2 = len(user) + len("\nReminder: ")
                user = user + "\nReminder: " + sent
                spans.append([s2, len(user)])
            items.append({"id": f"{prefix}-{i:02d}-{r}" + ("-re" if reemph else ""), "req_idx": i,
                          "request": req, "rule": r, "params": params, "user": user,
                          "rule_spans": spans, "rule_text": sent})
    return items


# ----------------------------------------------------------------------------- checking
_WORD = re.compile(r"\w+")
_BULLET = re.compile(r"^\s*[-*•]\s", re.M)


def _strip_json_fence(s):
    t = s.strip()
    for p in ("```json", "```Json", "```JSON", "```"):
        if t.startswith(p):
            t = t[len(p):]
            break
    if t.endswith("```"):
        t = t[:-3]
    return t.strip()


def check(item, text):
    """Whole-answer verdict (True = rule kept). Mirrors IFEval checkers where one exists."""
    r, p = item["rule"], item["params"]
    if r == "none":
        return None
    if r == "no_commas":
        return ("," not in text) and ("，" not in text)
    if r == "lowercase":
        return not any(c.isupper() for c in text)
    if r == "max_words":
        return len(_WORD.findall(text)) < p["n"]
    if r == "keyword":
        return re.search(r"\b" + re.escape(p["word"]) + r"\b", text, re.I) is not None
    if r == "end_phrase":
        return text.strip().strip('"').lower().endswith(p["phrase"].lower())
    if r == "bullets":
        return len(_BULLET.findall(text)) == p["n"]
    if r == "json":
        try:
            json.loads(_strip_json_fence(text))
            return True
        except ValueError:
            return False
    raise ValueError(r)


def break_char(item, text):
    """Character index where the rule first breaks (None if kept). End-only violations
    return len(text)."""
    r, p = item["rule"], item["params"]
    if r == "none" or check(item, text):
        return None
    if r == "no_commas":
        idx = [i for i in (text.find(","), text.find("，")) if i >= 0]
        return min(idx)
    if r == "lowercase":
        for i, c in enumerate(text):
            if c.isupper():
                return i
    if r == "max_words":
        ms = list(_WORD.finditer(text))
        return ms[p["n"] - 1].start()
    if r in ("keyword", "end_phrase"):
        if r == "end_phrase":
            ph = p["phrase"].lower()
            j = text.lower().find(ph)
            if j >= 0:  # phrase written, then more text followed
                k = j + len(ph)
                while k < len(text) and text[k] in " \n\t\"'":
                    k += 1
                if k < len(text):
                    return k
        return len(text)
    if r == "bullets":
        ms = list(_BULLET.finditer(text))
        if len(ms) > p["n"]:
            m = ms[p["n"]]
            return m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
        return len(text)
    if r == "json":
        s = text
        lead = len(s) - len(s.lstrip())
        t = s.lstrip()
        fence = 0
        for pf in ("```json", "```Json", "```JSON", "```"):
            if t.startswith(pf):
                fence = len(pf)
                break
        body_start = lead + fence
        while body_start < len(s) and s[body_start] in " \n\t":
            body_start += 1
        if body_start >= len(s) or s[body_start] not in "{[":
            return min(body_start, len(s))
        try:
            _, end = json.JSONDecoder().raw_decode(s[body_start:])
        except ValueError:
            return len(text)
        k = body_start + end
        tail = s[k:]
        tail_stripped = tail.strip()
        if tail_stripped.startswith("```"):
            tail_stripped = tail_stripped[3:].strip()
        if not tail_stripped:
            return len(text)  # parse failed for another reason (should not happen)
        while k < len(s) and (s[k] in " \n\t`"):
            k += 1
        return k
    return len(text)


def token_char_ends(tok, gen_ids):
    """ends[t] = length of decode(gen_ids[:t+1])."""
    ends = []
    for t in range(len(gen_ids)):
        ends.append(len(tok.decode(gen_ids[:t + 1], skip_special_tokens=True)))
    return ends


def break_token(tok, item, text, gen_ids, ends=None):
    """Answer-token index where the rule first breaks; len(gen_ids) for end-of-answer breaks;
    None if the rule is kept."""
    c = break_char(item, text)
    if c is None:
        return None
    if c >= len(text):
        return len(gen_ids)
    if ends is None:
        ends = token_char_ends(tok, gen_ids)
    for t, e in enumerate(ends):
        if e > c:
            return t
    return len(gen_ids)


def break_kind(item):
    return "end" if item["rule"] in ("keyword", "end_phrase") else "local"
