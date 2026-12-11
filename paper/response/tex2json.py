"""Convert response_letter.tex into JSON blocks for make_docx.js."""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).parent
TEX = (HERE / "response_letter.tex").read_text()

# math used in the letter -> runs (text, style) ; style: i=italic, sub, sup
MATH = {
    "P^{\\mathrm{cap}}_k=500": [("P", "i"), ("cap", "sup"), ("k", "sub"), (" = 500", "")],
    "Q^{\\max}_i=\\sqrt{S_i^2-P_i^2}": [("Q", "i"), ("max", "sup"), ("i", "sub"), (" = √(", ""),
                                         ("S", "i"), ("i", "sub"), ("2", "sup"), (" − ", ""),
                                         ("P", "i"), ("i", "sub"), ("2", "sup"), (")", "")],
    "T=1440": [("T", "i"), (" = 1440", "")],
    "V^{\\min}": [("V", "i"), ("min", "sup")],
    "[0.05,0.9]": [("[0.05, 0.9]", "")],
    "\\Omega": [("Ω", "")],
    "e_i": [("e", "i"), ("i", "sub")],
    "e_i>0.7\\,\\bar c\\,h_i": [("e", "i"), ("i", "sub"), (" > 0.7 ", ""), ("c̄", "i"), (" ", ""),
                                ("h", "i"), ("i", "sub")],
    "h_i": [("h", "i"), ("i", "sub")],
    "k": [("k", "i")],
    "p_k": [("p", "i"), ("k", "sub")],
}


def plain(s):
    s = re.sub(r"\s+", " ", s)
    s = s.replace("``", "“").replace("''", "”").replace("`", "‘").replace("'", "’")
    s = s.replace("---", "—").replace("--", "–")
    s = s.replace("\\ldots", "…").replace("\\euro", "€").replace("\\%", "%")
    s = s.replace("\\&", "&").replace("\\_", "_").replace("\\,", "\u2009")
    s = s.replace("~", "\u00a0").replace("\\ ", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def group(s, i):
    """s[i] == '{'; return (content, index after closing brace)."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError(s[i:i + 60])


def runs(s, b=False, it=False):
    out, buf, i = [], "", 0

    def flush():
        nonlocal buf
        if buf:
            out.append({"t": plain(buf), "b": b, "i": it})
            buf = ""
    while i < len(s):
        m = re.match(r"\\(emph|textbf|texttt|colorbox\{yellow\})\{", s[i:])
        if m:
            flush()
            inner, i = group(s, i + m.end() - 1)
            cmd = m.group(1)
            sub = runs(inner, b or cmd == "textbf", (not it) if cmd == "emph" else it)
            for r in sub:
                if cmd == "texttt":
                    r["mono"] = True
                if cmd.startswith("colorbox"):
                    r["hl"] = True
            out += sub
            continue
        if s[i] == "$":
            flush()
            j = s.index("$", i + 1)
            expr = s[i + 1:j]
            if expr not in MATH:
                sys.exit("unknown math: " + expr)
            for t, st in MATH[expr]:
                out.append({"t": t, "b": b, "i": it or st == "i",
                            "sub": st == "sub", "sup": st == "sup"})
            i = j + 1
            continue
        buf += s[i]
        i += 1
    flush()
    # merge whitespace-only runs and trim
    return [r for r in out if r["t"]]


def para_runs(s):
    return runs(s.strip())


body = TEX.split("\\section*{Responses to the Editor's Comments}")[1].split("\\end{document}")[0]
body = re.sub(r"%[-]+ *\d+\n", "", body)
blocks = []
parts = body.split("\\edcomment")[1:]
for n, part in enumerate(parts, 1):
    loc, i = group(part, part.index("{"))
    text, i = group(part, part.index("{", i))
    rest = part[i:]
    blk = {"n": n, "loc": runs(plain(loc)), "comment": runs(text.strip()), "items": []}
    # tokens: \response, \where{..}, \shot[..]{..}, itemize
    pos = 0
    tokens = []
    for m in re.finditer(r"\\response|\\where\{|\\shot(\[[^\]]*\])?\{([^}]*)\}|\\begin\{itemize\}|\\end\{itemize\}|\\item ", rest):
        tokens.append(m)
    segs = []
    last = 0
    cur = None
    for m in tokens:
        pre = rest[last:m.start()]
        segs.append(("text", pre))
        tok = m.group(0)
        if tok.startswith("\\where"):
            inner, end = group(rest, m.end() - 1)
            segs.append(("where", inner)); last = end; continue
        if tok.startswith("\\shot"):
            segs.append(("shot", m.group(2), m.group(1) or "")); last = m.end(); continue
        segs.append((tok.strip(), None)); last = m.end()
    segs.append(("text", rest[last:]))
    mode = None
    for sg in segs:
        kind = sg[0]
        if kind == "\\response":
            mode = "response"; continue
        if kind == "\\begin{itemize}":
            mode = "list"; continue
        if kind == "\\end{itemize}":
            mode = "after"; continue
        if kind == "\\item":
            mode = "item"; continue
        if kind == "where":
            blk["items"].append({"type": "where", "runs": runs(sg[1].strip())}); continue
        if kind == "shot":
            blk["items"].append({"type": "shot", "file": sg[1], "wide": "0.98" in sg[2]}); continue
        txt = sg[1].strip() if sg[1] else ""
        if not txt:
            continue
        for k, ptxt in enumerate(re.split(r"\n\s*\n", txt)):
            if not ptxt.strip():
                continue
            typ = {"response": "response", "item": "bullet"}.get(mode, "para")
            if typ == "response" and k > 0:
                typ = "para"
            blk["items"].append({"type": typ, "runs": runs(ptxt.strip())})
        if mode == "response":
            mode = "after"
    blocks.append(blk)

json.dump(blocks, open(HERE / "letter.json", "w"), ensure_ascii=False, indent=0)
print(len(blocks), "comments;", sum(1 for b in blocks for x in b["items"] if x["type"] == "shot"), "shots")
