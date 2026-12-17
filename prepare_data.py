"""Build the input document and the human reference summary.

Document : Sabahattin Ali, "Kürk Mantolu Madonna" (1943), extracted from the PDF in this folder.
           Only the novel itself is kept (no biography, footnotes, page numbers or afterword).
Reference: the section "Konusu ve özeti" of the Turkish Wikipedia article about the novel,
           written by Wikipedia editors (CC BY-SA 4.0). It is downloaded once and then stays fixed.
"""
import json
import re
from pathlib import Path

import pdfplumber
import requests

ROOT = Path(__file__).parent
DATA = ROOT / "data"
WIKI = "https://tr.wikipedia.org/w/api.php"
TITLE = "Kürk Mantolu Madonna"
FIRST_PAGE, LAST_PAGE = 8, 157      # pages of the PDF that contain the novel
BODY_SIZE = 10.5                    # font size of the novel (page numbers 12, footnotes 8)
WORD_GAP = 1.8                      # points; real spaces are at least 2 points wide


def line_text(line):
    """Rebuild the words of a line from the positions of its letters.

    This PDF contains a hidden space after almost every syllable ("Şim di ye kad ar"), so
    normal text extraction breaks the words. The hidden spaces have no visible width. We
    ignore all space characters and insert a space only where there is a visible gap.
    """
    chars = sorted((c for c in line["chars"] if c["text"].strip()), key=lambda c: c["x0"])
    if not chars or round(chars[len(chars) // 2]["size"], 1) != BODY_SIZE:
        return ""
    text = chars[0]["text"]
    for left, right in zip(chars, chars[1:]):
        text += (" " if right["x0"] - left["x1"] > WORD_GAP else "") + right["text"]
    return text.replace("\u00ad ", "").replace("*", "")                                       # footnote marks


def extract_novel(pdf_path):
    """PDF -> list of paragraphs. An indented line starts a new paragraph. The novel has no
    chapters, but the author separates parts with an empty line; these get a "## " heading."""
    blocks = ["## Kısım 1"]
    parts = 1
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages[FIRST_PAGE - 1:LAST_PAGE]:
            previous_top = None
            for line in page.extract_text_lines():
                text = line_text(line)
                if not text:
                    continue
                empty_line = previous_top is not None and line["top"] - previous_top > 20
                previous_top = line["top"]
                if text.startswith("İkinciteşrin 1940"):               # date after the last sentence
                    continue
                if empty_line and not blocks[-2].startswith("## "):
                    parts += 1
                    blocks += [f"## Kısım {parts}", text]
                elif line["x0"] > 55 or empty_line or blocks[-1].startswith("## "):
                    blocks.append(text)
                elif re.search(r"[a-zçğıöşü][\u00ad-]$", blocks[-1]):  # word divided at the line end
                    blocks[-1] = blocks[-1][:-1] + text
                else:
                    blocks[-1] += " " + text
    return [b.replace("\u00ad", "") for b in blocks]


def download_reference():
    """Text of the section "Konusu ve özeti" and the revision number of the article."""
    r = requests.get(WIKI, timeout=60, headers={"User-Agent": "NLP-course-project/1.0"},
                     params={"action": "query", "titles": TITLE, "redirects": 1,
                             "prop": "extracts|revisions", "rvprop": "ids|timestamp",
                             "explaintext": 1, "format": "json", "formatversion": 2})
    r.raise_for_status()
    page = r.json()["query"]["pages"][0]
    section = re.search(r"== Konusu ve özeti ==\n(.*?)\n+== ", page["extract"], re.S).group(1)
    return {"source": f"https://tr.wikipedia.org/wiki/{TITLE.replace(' ', '_')}",
            "license": "CC BY-SA 4.0", "revision": page["revisions"][0]["revid"],
            "paragraphs": [p.strip() for p in section.split("\n") if p.strip()]}


def main():
    DATA.mkdir(exist_ok=True)
    pdfs = sorted(ROOT.glob("*.pdf"), key=lambda f: -f.stat().st_size)
    pdfs = [f for f in pdfs if "madonna" in f.name.lower()]
    if not pdfs:
        raise SystemExit("The PDF of the novel (file name with 'Madonna') is not in this folder.")
    blocks = extract_novel(pdfs[0])
    (DATA / "document.txt").write_text("\n\n".join(blocks), encoding="utf-8")
    parts = sum(b.startswith("## ") for b in blocks)
    print(f"document : {parts} parts, {len(blocks)} paragraphs, {len(' '.join(blocks).split())} words")

    target = DATA / "reference.json"
    if not target.exists():
        target.write_text(json.dumps(download_reference(), indent=2, ensure_ascii=False), encoding="utf-8")
    ref = json.loads(target.read_text(encoding="utf-8"))
    print(f"reference: {len(ref['paragraphs'])} paragraphs, "
          f"{len(' '.join(ref['paragraphs']).split())} words, Wikipedia revision {ref['revision']}")


if __name__ == "__main__":
    main()
