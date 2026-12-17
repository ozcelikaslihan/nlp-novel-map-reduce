"""Run all experiments on the complete novel and store the results in results/.

    python run_experiments.py          all experiments
    python run_experiments.py core     only the main result and the baseline

Every answer of the LLM is cached in results/cache, so an interrupted run continues
where it stopped. Delete results/ to start from zero.
"""
import json
import platform
import random
import sys
import time
import traceback

import numpy as np

import pipeline as p

OUT = p.ROOT / "results"
p.CACHE_DIR = OUT / "cache"
SMALL_MODEL = "gemma3:1b-it-q4_K_M"     # same family, 1B parameters

doc, ref, ref_paragraphs = p.load_data()
R = {}                                       # all results


def save():
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False), encoding="utf-8")


def record(name, summary, log_start, map_summaries=None, **extra):
    """Evaluate a summary and store it together with its running time."""
    calls = p.LOG[log_start:]
    R.setdefault("runs", {})[name] = {
        "words": len(summary.split()), "rouge": p.rouge(ref, summary), "rouge_stem": p.rouge(ref, summary, stem=True),
        "facts": p.fact_counts(summary),
        "cut_off": calls[-1]["done_reason"] == "length",     # answer stopped by num_predict?
        "llm_calls": len(calls),
        "seconds": round(sum(c["seconds"] - c["load_seconds"] for c in calls), 1),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "answer_tokens": sum(c["answer_tokens"] for c in calls), **extra}
    folder = OUT / "summaries"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.txt").write_text(summary, encoding="utf-8")
    if map_summaries:
        (folder / f"{name}_map.txt").write_text(p.join_parts(map_summaries), encoding="utf-8")
    f = R["runs"][name]
    print(f"\r   {name}: {f['words']} words, R1/R2/RL F1 = "
          f"{f['rouge']['rouge1']['f']}/{f['rouge']['rouge2']['f']}/{f['rouge']['rougeL']['f']}, "
          f"facts {f['facts']}, {f['seconds']} s")
    save()


def paragraph_recall(summary):
    """ROUGE-1 recall (stems) for each paragraph of the reference."""
    return [p.rouge(par, summary, stem=True)["rouge1"]["r"] for par in ref_paragraphs]


# ------------------------------------------------------- core results
def main_run():
    n = len(p.LOG)
    chunks, maps, final = p.map_reduce(doc)
    record("main", final, n, maps, chunks=len(chunks),
           chunk_tokens=[p.count_tokens(c) for c in chunks],
           map_output_tokens=p.count_tokens(p.join_parts(maps)))
    R["environment"] = p.environment()
    R["environment"]["python"] = platform.python_version()
    R["environment"]["machine"] = platform.platform()
    R["document"] = {"tokens": p.count_tokens(doc), "words": len(doc.split()),
                     "reference_tokens": p.count_tokens(ref), "reference_words": len(ref.split())}
    R["fact_detail"] = p.check_facts(final)
    R["fact_detail_map"] = p.check_facts("\n".join(maps))     # lost in Map or in Reduce?
    R["faithfulness"] = p.check_faithfulness(final, doc, maps)
    doc_lower = p.turkish_lower(doc)
    R["unknown_in_map"] = {i: w for i, m in enumerate(maps, 1) if (w := p.unknown_words(m, doc_lower))}
    R["unknown_in_final"] = p.unknown_words(final, doc_lower)
    R["paragraph_recall"] = paragraph_recall(final)


def baseline():
    n = len(p.LOG)
    final = p.truncated_baseline(doc)
    record("baseline_truncated", final, n, seen_tokens=p.count_tokens(p.truncate(doc)))
    R["paragraph_recall_baseline"] = paragraph_recall(final)


# ------------------------------------------------------- tests for the defense questions
def reduce_order():
    """F: shuffle the chunk summaries before Reduce."""
    maps = p.map_phase(p.chunk_by_paragraphs(doc))
    n = len(p.LOG)
    shuffled = maps[:]
    random.Random(p.SEED).shuffle(shuffled)
    record("reduce_shuffled", p.reduce_phase(shuffled), n)


def same_prompt():
    """G: use the Map prompt also for Reduce."""
    maps = p.map_phase(p.chunk_by_paragraphs(doc))
    n = len(p.LOG)
    record("reduce_with_map_prompt", p.reduce_phase(maps, prompt=p.MAP_PROMPT), n)


def ctx_overflow():
    """B: send the complete novel although num_ctx is only 8192."""
    n = len(p.LOG)
    try:
        answer = p.ask(p.DIRECT_PROMPT.format(words=p.FINAL_WORDS, text=doc),
                       p.FINAL_PREDICT, phase="overflow", check=False)
    except RuntimeError as e:
        R["overflow_error"] = str(e)
        return
    record("overflow_full_novel", answer, n, sent_tokens=p.count_tokens(doc),
           tokens_read=p.LOG[-1]["prompt_tokens"])


def tfidf_first():
    """F: select the most important sentences with TF-IDF, then one LLM call."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    sentences = [s for par in doc.split("\n\n") if not par.startswith("#")
                 for s in p.split_sentences(par)]
    m = TfidfVectorizer(analyzer=p.TurkishTokenizer(stem=5).tokenize, sublinear_tf=True,
                        max_df=0.1).fit_transform(sentences)
    score = np.asarray(m @ np.asarray(m.mean(axis=0)).T).ravel()     # similarity to the whole novel
    budget, chosen = p.count_tokens(p.truncate(doc)) - 100, []
    for i in np.argsort(-score):
        cost = p.count_tokens(sentences[i]) + 1
        if cost <= budget:
            chosen.append(int(i))
            budget -= cost
    text = " ".join(sentences[i] for i in sorted(chosen))            # original order
    n = len(p.LOG)
    record("tfidf_then_llm", p.ask(p.DIRECT_PROMPT.format(words=p.FINAL_WORDS, text=text),
                                   p.FINAL_PREDICT), n, sentences=len(chosen), of=len(sentences))


def speed():
    """B: time of one call for different input sizes (answer length fixed at 50 tokens)."""
    rows = []
    ids = p.tokenizer().encode(doc)
    p.ask("Merhaba de.", 5, phase="warmup")
    for i, size in enumerate((500, 1000, 2000, 4000, 7000)):
        text = p.tokenizer().decode(ids[i * 8000:i * 8000 + size])   # new text: no prefix cache
        p.ask(f"{text}\n\nBu metni özetle.", 50, phase="speed")
        c = p.LOG[-1]
        rows.append({k: round(c[k], 2) for k in
                     ("prompt_tokens", "prompt_seconds", "answer_tokens", "answer_seconds")})
    R["speed"] = rows


def needle():
    """B: lost in the middle. Hide one sentence at different depths of one long prompt."""
    sentence = "Profesör Demir, eski anketi yeşil bir bavulun içinde saklıyordu."
    question = "Profesör Demir eski anketi nerede saklıyordu?"
    paragraphs = p.tokenizer().decode(p.tokenizer().encode(doc)[:6000]).split("\n\n")
    rows = []
    for depth in (0, 25, 50, 75, 100):
        pos = round(len(paragraphs) * depth / 100)
        text = "\n\n".join(paragraphs[:pos] + [sentence] + paragraphs[pos:])
        answer = p.ask(f"{text}\n\nYukarıdaki metne göre tek kısa cümleyle cevap ver: {question}",
                       60, phase="needle")
        direct = p.ask(p.DIRECT_PROMPT.format(words=300, text=text), 1500, phase="needle")
        rows.append({"depth": depth, "cut_off": p.LOG[-1]["done_reason"] == "length",
                     "answered": "bavul" in p.turkish_lower(answer),
                     "in_summary": "demir" in p.turkish_lower(direct), "answer": answer})
    R["needle"] = rows


def chunk_sizes():
    for size in (1000, 2000, 6000):
        n = len(p.LOG)
        chunks, maps, final = p.map_reduce(doc, size)
        record(f"chunk_{size}", final, n, maps, chunks=len(chunks))


def fixed_tokens_and_overlap():
    """C: cut every 4000 tokens, without and with 15% overlap."""
    for name, overlap in (("fixed_tokens", 0.0), ("fixed_tokens_overlap15", 0.15)):
        n = len(p.LOG)
        chunks = p.chunk_by_tokens(doc, p.CHUNK_TOKENS, overlap)
        maps = p.map_phase(chunks)
        record(name, p.reduce_phase(maps), n, maps, chunks=len(chunks))


REFINE_PROMPT = """Bir romanın şimdiye kadarki kısmının özeti:
{summary}

Romanın sıradaki parçası:
{text}

Özeti, hem şimdiye kadarki özeti hem de yeni parçayı kapsayacak şekilde güncelle. En fazla {words} kelime yaz.
Şimdiye kadarki özetin önemli noktalarını koru. Yalnızca verilen bilgileri kullan.
Başlık, madde işareti ve giriş cümlesi olmadan düz paragraflar yaz.

GÜNCEL ÖZET:"""


def refine():
    """C: update one running summary chunk by chunk instead of Map-Reduce."""
    n = len(p.LOG)
    chunks = p.chunk_by_paragraphs(doc)
    summary = p.ask(p.MAP_PROMPT.format(words=p.MAP_WORDS, text=chunks[0]), p.MAP_PREDICT)
    for chunk in chunks[1:]:
        summary = p.ask(REFINE_PROMPT.format(summary=summary, text=chunk, words=p.FINAL_WORDS),
                        1500, phase="refine")
    record("refine", summary, n, chunks=len(chunks))


def small_model():
    """G: the same pipeline with a 1B model."""
    n = len(p.LOG)
    chunks, maps, final = p.map_reduce(doc, model=SMALL_MODEL)
    record("model_1b", final, n, maps, chunks=len(chunks))
    R["environment_small_model"] = p.environment(SMALL_MODEL)


def long_context():
    """F: the whole novel at once. Needs a large num_ctx, so it is slow and needs much memory."""
    num_ctx = p.count_tokens(doc) + p.FINAL_PREDICT + 500
    R["long_context_num_ctx"] = num_ctx
    n = len(p.LOG)
    final = p.ask(p.DIRECT_PROMPT.format(words=p.FINAL_WORDS, text=doc), p.FINAL_PREDICT,
                  num_ctx=num_ctx, phase="long")
    record("long_context", final, n, tokens_read=p.LOG[-1]["prompt_tokens"])
    R["long_context_memory"] = p.environment()["loaded"]


def reproducibility():
    """The same Reduce call twice without cache: is the answer identical?"""
    _, maps, final = p.map_reduce(doc)
    cache, p.CACHE_DIR = p.CACHE_DIR, None
    try:
        again = p.reduce_phase(maps)
    finally:
        p.CACHE_DIR = cache
    R["reproducible"] = again == final


def write_tables():
    lines = ["| run | words | R1 | R2 | RL | R1 stem | R2 stem | RL stem | facts B/M/E | cut off | LLM calls | seconds |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in R.get("runs", {}).items():
        scores = [str(x[m]["f"]) for x in (r["rouge"], r["rouge_stem"])
                  for m in ("rouge1", "rouge2", "rougeL")]
        lines.append(f"| {name} | {r['words']} | {' | '.join(scores)} | "
                     f"{'/'.join(map(str, r['facts'].values()))} | {'yes' if r['cut_off'] else 'no'} | {r['llm_calls']} | {r['seconds']} |")
    lines += ["", "ROUGE values are F1 scores (0-100). Facts: found key facts (of 5) from the beginning, middle and end."]
    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


CORE = [main_run, baseline]
EXTRA = [ctx_overflow, speed, tfidf_first, reduce_order, same_prompt, needle, refine, chunk_sizes,
         fixed_tokens_and_overlap, small_model, reproducibility, long_context]

if __name__ == "__main__":
    errors = []
    for step in CORE + ([] if "core" in sys.argv[1:] else EXTRA):
        print(f"[{time.strftime('%H:%M:%S')}] {step.__name__}", flush=True)
        try:
            step()
        except Exception:                        # one failed experiment must not stop the others
            errors.append(step.__name__)
            R.setdefault("errors", {})[step.__name__] = traceback.format_exc()
            traceback.print_exc()
        save()
    write_tables()
    print("\nFAILED: " + ", ".join(errors) if errors else "\nAll experiments finished.")
    sys.exit(bool(errors))
