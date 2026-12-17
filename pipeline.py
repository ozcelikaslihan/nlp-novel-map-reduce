"""Map-Reduce summarization of a complete Turkish novel ("Kürk Mantolu Madonna") with a local LLM (Ollama).

Order of the file = order of the pipeline:
    1. settings      2. token counting   3. chunking    4. Ollama call
    5. Map           6. Reduce           7. baseline    8. evaluation
"""
import hashlib
import json
import re
import time
from pathlib import Path

import requests
import sentencepiece as spm
from rouge_score import rouge_scorer

# ---------------------------------------------------------------- 1. settings
ROOT = Path(__file__).parent
OLLAMA = "http://localhost:11434"
MODEL = "gemma3:4b-it-q4_K_M"   # exact tag, 4-bit K-means quantization (medium)
NUM_CTX = 8192          # tokens for prompt + answer (the model itself allows 131072)
TEMPERATURE = 0.0       # always take the most likely token
SEED = 42
CHUNK_TOKENS = 4000     # maximum size of one chunk
MAP_WORDS = 100         # requested length of one chunk summary
FINAL_WORDS = 500       # requested length of the final summary
MAP_PREDICT = 500       # hard limit for generated tokens in Map
GROUP_WORDS = 250       # requested length of an intermediate summary in Reduce
GROUP_PREDICT = 1200    # hard limit for generated tokens of an intermediate summary
FINAL_PREDICT = 2500    # hard limit for the final summary (1600 cut it off, see results/first_run)
TEMPLATE_TOKENS = 20    # safety margin for the chat template (<start_of_turn>user ...)

# ---------------------------------------------------------- 2. token counting
TOKENIZER_URL = ("https://raw.githubusercontent.com/google/gemma_pytorch/"
                 "main/tokenizer/gemma3_cleaned_262144_v2.spiece.model")
_tokenizer = None


def tokenizer():
    """Official Gemma 3 tokenizer (downloaded once). Ollama has no tokenize endpoint."""
    global _tokenizer
    if _tokenizer is None:
        path = ROOT / "data" / "gemma3_tokenizer.model"
        if not path.exists():
            r = requests.get(TOKENIZER_URL, timeout=120)
            r.raise_for_status()
            path.write_bytes(r.content)
        # bytes instead of a path: sentencepiece cannot open non-ASCII Windows paths
        _tokenizer = spm.SentencePieceProcessor(model_proto=path.read_bytes())
    return _tokenizer


def count_tokens(text):
    return len(tokenizer().encode(text))


# ---------------------------------------------------------------- 3. chunking
def split_sentences(text):
    """Split after . ! ? if a capital letter or a quote follows, but not after "Mr." etc."""
    return re.split(r"(?<=[.!?\"])(?<!Mr\.)(?<!Mrs\.)(?<!Miss\.)(?<!Dr\.)\s+(?=[A-ZÇĞİÖŞÜ“\"(])", text)


def chunk_by_paragraphs(text, max_tokens=CHUNK_TOKENS):
    """Pack whole paragraphs into a chunk until max_tokens would be exceeded.

    A part of the novel ("## ...") always starts a new chunk, so one chunk never mixes two parts.
    A paragraph is cut (between sentences) only if it is larger than a chunk.
    """
    chunks, current, size = [], [], 0
    for paragraph in text.split("\n\n"):
        n = count_tokens(paragraph)
        pieces = [paragraph] if n <= max_tokens else split_sentences(paragraph)
        for piece in pieces:
            n = count_tokens(piece) + 2                       # +2: blank line
            new_part = piece.startswith("## ")
            if current and (new_part or size + n > max_tokens):
                # do not leave a heading alone at the end of a chunk
                carry = [current.pop()] if len(current) > 1 and current[-1].startswith("#") else []
                chunks.append("\n\n".join(current))
                current, size = carry, sum(count_tokens(c) + 2 for c in carry)
            current.append(piece)
            size += n
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_by_tokens(text, max_tokens=CHUNK_TOKENS, overlap=0.0):
    """Naive alternative: cut every max_tokens tokens, even inside a sentence."""
    ids = tokenizer().encode(text)
    step = int(max_tokens * (1 - overlap))
    chunks = []
    for start in range(0, len(ids), step):
        chunks.append(tokenizer().decode(ids[start:start + max_tokens]))
        if start + max_tokens >= len(ids):
            break
    return chunks


# ------------------------------------------------------------- 4. Ollama call
LOG = []                 # one record per LLM call (tokens and seconds)
CACHE_DIR = None         # run_experiments.py sets a folder, so a stopped run can resume


def ask(prompt, num_predict, model=MODEL, num_ctx=NUM_CTX, phase="", check=True):
    """Send one prompt to Ollama and return the answer."""
    if check:
        needed = count_tokens(prompt) + TEMPLATE_TOKENS + num_predict
        if needed > num_ctx:
            # Ollama 0.40 refuses such a prompt with an error; if only the answer does not fit,
            # the answer is cut off. We stop before that happens.
            raise ValueError(f"prompt + answer need {needed} tokens, num_ctx is {num_ctx}")
    body = {"model": model, "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": TEMPERATURE, "seed": SEED,
                        "num_ctx": num_ctx, "num_predict": num_predict}}

    cache = None
    if CACHE_DIR:
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
        cache = Path(CACHE_DIR) / f"{key}.json"
    record = None
    if cache and cache.exists():
        try:
            record = json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:                           # damaged file, e.g. after a power cut
            pass
    if record is None:
        start = time.time()
        for attempt in range(3):
            r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=4 * 3600)
            if r.status_code < 500:                  # 5xx = server problem, worth another try
                break
            time.sleep(10)
        if not r.ok:
            raise RuntimeError(f"Ollama {r.status_code}: {r.text[:300]}")
        d = r.json()
        record = {"answer": d["message"]["content"].strip(),
                  "seconds": time.time() - start,
                  "load_seconds": d.get("load_duration", 0) / 1e9,
                  "prompt_seconds": d.get("prompt_eval_duration", 0) / 1e9,
                  "answer_seconds": d.get("eval_duration", 0) / 1e9,
                  "prompt_tokens": d.get("prompt_eval_count", 0),
                  "answer_tokens": d.get("eval_count", 0),
                  "done_reason": d.get("done_reason", "")}
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            temporary.replace(cache)                 # so a cache file is always complete
    LOG.append({k: v for k, v in record.items() if k != "answer"}
               | {"phase": phase, "model": model, "num_ctx": num_ctx})
    return record["answer"]


# --------------------------------------------------------------------- 5. Map
# The prompts are in Turkish because the novel and the reference are in Turkish.
MAP_PROMPT = """Aşağıda bir romandan bir parça var. Bu parçada olanları yaklaşık {words} kelimeyle özetle.
Önemli olayları, kararları ve kişilerin adlarını yaz. Kimin ne yaptığı açık olsun.
Yalnızca parçadaki bilgileri kullan. Giriş cümlesi, başlık ve madde işareti olmadan tek paragraf yaz.

PARÇA:
{text}

ÖZET:"""


def map_phase(chunks, words=MAP_WORDS, verbose=False, **kw):
    """Summarize every chunk independently of the others."""
    summaries = []
    for i, chunk in enumerate(chunks, 1):
        s = ask(MAP_PROMPT.format(words=words, text=chunk), MAP_PREDICT, phase="map", **kw)
        summaries.append(s)
        if verbose:
            print(f"--- MAP {i}/{len(chunks)}: {count_tokens(chunk)} -> {count_tokens(s)} tokens\n{s}\n")
        else:
            print(f"\r   map {i}/{len(chunks)}  ({LOG[-1]['seconds']:.0f} s per chunk)   ", end="", flush=True)
    return summaries


# ------------------------------------------------------------------ 6. Reduce
REDUCE_PROMPT = """Aşağıda bir romanın art arda gelen parçalarının özetleri sırayla verilmiştir.
Bunları birleştirip romanın en fazla {words} kelimelik tek bir özetini yaz.
İlk parçadan son parçaya kadar hepsine benzer ölçüde yer ver ve olayların sırasını koru.
Yalnızca verilen özetlerdeki bilgileri kullan. Aynı şeyi tekrar etme.
Başlık, madde işareti ve giriş cümlesi olmadan düz paragraflar yaz.

{text}

BİRLEŞTİRİLMİŞ ÖZET:"""


def join_parts(summaries):
    return "\n\n".join(f"[Parça {i}]\n{s}" for i, s in enumerate(summaries, 1))


def reduce_phase(summaries, words=FINAL_WORDS, prompt=REDUCE_PROMPT,
                 num_ctx=NUM_CTX, verbose=False, **kw):
    """Merge the chunk summaries. If they do not fit into num_ctx, merge them in groups
    first and repeat (hierarchical Reduce)."""
    empty_prompt = count_tokens(prompt.format(words=words, text=""))
    budget = num_ctx - FINAL_PREDICT - TEMPLATE_TOKENS - empty_prompt
    while count_tokens(join_parts(summaries)) > budget:
        groups, current = [], []
        for s in summaries:
            if len(current) >= 2 and count_tokens(join_parts(current + [s])) > budget // 2:
                groups.append(current)
                current = []
            current.append(s)
        groups.append(current)
        if verbose:
            print(f"Reduce input too long: {len(summaries)} summaries -> {len(groups)} groups")
        summaries = [ask(prompt.format(words=GROUP_WORDS, text=join_parts(g)), GROUP_PREDICT,
                         num_ctx=num_ctx, phase="reduce", **kw) for g in groups]
    return ask(prompt.format(words=words, text=join_parts(summaries)), FINAL_PREDICT,
               num_ctx=num_ctx, phase="reduce", **kw)


def map_reduce(text, max_tokens=CHUNK_TOKENS, words=FINAL_WORDS, verbose=False, **kw):
    """Complete pipeline. Returns chunks, chunk summaries and the final summary."""
    chunks = chunk_by_paragraphs(text, max_tokens)
    summaries = map_phase(chunks, verbose=verbose, **kw)
    return chunks, summaries, reduce_phase(summaries, words=words, verbose=verbose, **kw)


# ---------------------------------------------------------------- 7. baseline
DIRECT_PROMPT = """Aşağıdaki roman metnini yaklaşık {words} kelimeyle özetle.
Önemli olayları, kararları ve kişilerin adlarını yaz. Olayların sırasını koru.
Yalnızca metindeki bilgileri kullan. Başlık, madde işareti ve giriş cümlesi olmadan düz paragraflar yaz.

METİN:
{text}

ÖZET:"""


def truncate(text, num_ctx=NUM_CTX, words=FINAL_WORDS):
    """The beginning of the document that fits into num_ctx next to prompt and answer."""
    used = count_tokens(DIRECT_PROMPT.format(words=words, text=""))
    budget = num_ctx - FINAL_PREDICT - 2 * TEMPLATE_TOKENS - used
    return tokenizer().decode(tokenizer().encode(text)[:budget])


def truncated_baseline(text, words=FINAL_WORDS, num_ctx=NUM_CTX, **kw):
    prompt = DIRECT_PROMPT.format(words=words, text=truncate(text, num_ctx, words))
    return ask(prompt, FINAL_PREDICT, num_ctx=num_ctx, phase="baseline", **kw)


# -------------------------------------------------------------- 8. evaluation
def turkish_lower(text):
    """Python turns "I" into "i", but in Turkish I -> ı and İ -> i."""
    return text.replace("I", "ı").replace("İ", "i").lower()


class TurkishTokenizer:
    """The default tokenizer of rouge-score keeps only a-z and 0-9, so it would break Turkish
    words ("önyargı" -> "nyarg"). This one keeps Turkish letters and drops the suffix after
    an apostrophe ("Elizabeth'in" -> "elizabeth").

    stem=5 keeps only the first 5 letters of a word. This simple stemmer makes "evlenme",
    "evlendi" and "evlenmek" equal, because Turkish puts suffixes at the end of the word.
    """

    def __init__(self, stem=None):
        self.stem = stem

    def tokenize(self, text):
        text = re.sub(r"(?<=\w)['’]\w+", "", text)
        return [w[:self.stem] for w in re.findall(r"\w+", turkish_lower(text))]


_METRICS = ["rouge1", "rouge2", "rougeL"]
_word_scorer = rouge_scorer.RougeScorer(_METRICS, tokenizer=TurkishTokenizer())
_stem_scorer = rouge_scorer.RougeScorer(_METRICS, tokenizer=TurkishTokenizer(stem=5))


def rouge(reference, summary, stem=False):
    """ROUGE-1/2/L precision, recall and F1 (0-100), on full words or on 5-letter stems."""
    scores = (_stem_scorer if stem else _word_scorer).score(reference, summary)
    return {name: {"p": round(100 * s.precision, 2), "r": round(100 * s.recall, 2),
                   "f": round(100 * s.fmeasure, 2)} for name, s in scores.items()}


# Key facts: five for the beginning, the middle and the end of the novel. A fact counts as
# present if all its patterns occur within two neighbouring sentences.
KEY_FACTS = {
    "beginning": {
        "narrator gets a job through Hamdi": [r"hamdi", r"\biş|banka|şirket|memur"],
        "Raif is a German translator": [r"raif|masa arkadaş", r"tercüm|çevir|mütercim"],
        "Raif falls ill": [r"raif", r"hasta|rahatsız"],
        "narrator reads Raif's notebook": [r"defter|günlü[kğ]"],
        "Raif is sent to Germany (soap trade)": [r"berlin|almanya", r"sabun|baba"],
    },
    "middle": {
        "Raif admires a painting in an exhibition": [r"sergi|galeri", r"tablo|resim|resm|portre"],
        "the painting resembles a Madonna": [r"madonna|meryem", r"tablo|resim|resm|portre"],
        "Raif meets Maria Puder": [r"maria", r"tanış|karşılaş|ressam|sahibi"],
        "Maria performs at the Atlantik": [r"maria|kadın", r"atlantik|gece kul|kabare|\bbar"],
        "friendship becomes love": [r"maria", r"arkadaş|dost", r"aşk|aşık|âşık|sev"],
    },
    "end": {
        "Maria falls ill": [r"maria", r"hasta|zatülcen"],
        "Raif's father dies, he returns": [r"baba", r"öl[mdüe]|vefat", r"dön|havran|türkiye|memleket"],
        "Maria's letters stop": [r"mektu", r"kesil|gelme|cevap|artık|iade|geri"],
        "Raif learns that Maria died": [r"maria", r"\böl[mdüe]|vefat|hayatını kaybe"],
        "Raif and Maria have a daughter": [r"\bkız|çocu", r"maria|raif", r"baba|doğ|hamile|olduğ|dünyaya"],
    },
}


def summary_sentences(summary):
    return [s.strip() for p in summary.split("\n") if p.strip() for s in split_sentences(p.strip())]


def check_facts(summary):
    """{part: {fact: True/False}}"""
    s = [turkish_lower(x) for x in summary_sentences(summary)]
    windows = [" ".join(s[i:i + 2]) for i in range(len(s))]
    return {part: {fact: any(all(re.search(p, w) for p in patterns) for w in windows)
                   for fact, patterns in facts.items()}
            for part, facts in KEY_FACTS.items()}


def fact_counts(summary):
    return {part: sum(f.values()) for part, f in check_facts(summary).items()}


def unknown_words(text, document_lower):
    """Numbers and names (capitalized words inside a sentence) that never occur in the document."""
    found = []
    for sentence in summary_sentences(text):
        for w in re.findall(r"\d+|(?<!^)(?<![\"“])\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}", sentence):
            if turkish_lower(w) not in document_lower and w not in found:
                found.append(w)
    return found


def check_faithfulness(summary, document, map_summaries=()):
    """Rough automatic check of every summary sentence against the document.

    similarity : TF-IDF cosine (5-letter stems) with the most similar passage of the source
    unknown    : numbers and names that never occur in the document
    origin     : if something is unknown, was it already in a Map output?
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    source = [s for p in document.split("\n\n") for s in split_sentences(p)]
    passages = [" ".join(source[i:i + 4]) for i in range(0, len(source), 2)]
    sentences = summary_sentences(summary)
    vec = TfidfVectorizer(analyzer=TurkishTokenizer(stem=5).tokenize, sublinear_tf=True, max_df=0.2)
    matrix = vec.fit_transform(passages)
    sims = (vec.transform(sentences) @ matrix.T).toarray()
    doc_low, map_low = turkish_lower(document), turkish_lower(" ".join(map_summaries))
    rows = []
    for sentence, row in zip(sentences, sims):
        unknown = unknown_words(sentence, doc_low)
        origin = ""
        if unknown and map_summaries:
            origin = "map" if any(turkish_lower(w) in map_low for w in unknown) else "reduce"
        rows.append({"sentence": sentence, "similarity": round(float(row.max()), 2),
                     "evidence": passages[int(row.argmax())][:150], "unknown": unknown, "origin": origin})
    return rows


# ------------------------------------------------------------------ utilities
def load_data():
    """Novel, complete reference, list of the reference paragraphs."""
    data = ROOT / "data"
    paragraphs = json.loads((data / "reference.json").read_text(encoding="utf-8"))["paragraphs"]
    return (data / "document.txt").read_text(encoding="utf-8"), "\n".join(paragraphs), paragraphs


def get_passage(document, first_words, last_words):
    """The paragraphs from the one that starts with first_words to the one with last_words."""
    paragraphs = document.split("\n\n")
    start = next(i for i, x in enumerate(paragraphs) if x.startswith(first_words))
    end = next(i for i, x in enumerate(paragraphs) if x.startswith(last_words) and i >= start)
    return "\n\n".join(paragraphs[start:end + 1])


def environment(model=MODEL):
    """Version numbers and model details for the report."""
    info = requests.post(f"{OLLAMA}/api/show", json={"model": model}, timeout=60).json()
    details, meta = info.get("details", {}), info.get("model_info", {})
    loaded = requests.get(f"{OLLAMA}/api/ps", timeout=60).json().get("models", [])
    return {"ollama_version": requests.get(f"{OLLAMA}/api/version", timeout=60).json().get("version"),
            "model": model, "quantization": details.get("quantization_level"),
            "parameters": details.get("parameter_size"),
            "model_max_context": next((v for k, v in meta.items() if k.endswith("context_length")), None),
            "num_ctx": NUM_CTX, "temperature": TEMPERATURE, "seed": SEED,
            "loaded": [{"name": m.get("name"), "size_gb": round(m.get("size", 0) / 1e9, 2),
                        "gpu_gb": round(m.get("size_vram", 0) / 1e9, 2)} for m in loaded]}
