# eval_bleu.py
import argparse
import pandas as pd
import sacrebleu
from sacrebleu.metrics import CHRF
from tqdm import tqdm
import json
import requests
import re
from pathlib import Path

"""
Usage:
  # Évaluer via l'API Flask qui tourne en local
  python eval_bleu.py --pairs sms_normal_pairs.csv --mode sms2text --api http://localhost:5000

  # Autre sens
  python eval_bleu.py --pairs sms_normal_pairs.csv --mode text2sms --api http://localhost:5000

Sorties :
  - eval_outputs/preds_<mode>.csv           (sms, normal, pred, bleu_sentence)
  - eval_outputs/top_errors_<mode>.csv      (les pires exemples)
  - eval_outputs/metrics_<mode>.json        (BLEU, chrF, moyennes, etc.)
"""

AMBIG_TOKENS = {"cv", "t", "stp", "svp", "ok", "oklm", "dak", "pr", "pcq", "pq", "tt", "bcp", "mnt", "mtnt", "2m1"}
RE_WORD = re.compile(r"\w+", re.UNICODE)

def normalize_text(s: str) -> str:
    # Normalisation légère pour évaluation (minimiser pénalités de casse/espaces)
    s = s.strip()
    s = s.replace("’","'").replace("`","'").replace("´","'")
    s = re.sub(r"\s+", " ", s)
    return s

def tokenize_words(s: str):
    # Tokenisation mot simple (pour analyses d’erreurs)
    return RE_WORD.findall(s.lower())

def call_api(base_url: str, mode: str, txt: str) -> str:
    if mode == "sms2text":
        url = f"{base_url}/api/sms-to-text"
        payload = {"sms": txt}
        key = "normalized"
    else:
        url = f"{base_url}/api/text-to-sms"
        payload = {"text": txt}
        key = "sms"

    r = requests.post(url, json=payload, timeout=20)
    r.raise_for_status()
    js = r.json()
    return js.get(key, "")

def sentence_bleu(hyp: str, ref: str):
    # BLEU phrase par phrase (sacrebleu sentence-level)
    bleu = sacrebleu.sentence_bleu(hyp, [ref])
    return bleu.score

def evaluate(pairs_csv: str, mode: str, api_base: str, limit: int = None):
    out_dir = Path("eval_outputs")
    out_dir.mkdir(exist_ok=True)

    df = pd.read_csv(pairs_csv)
    # Colonnes attendues : sms, normal
    df = df[["sms","normal"]].dropna().reset_index(drop=True)
    if limit:
        df = df.head(limit)

    src_col = "sms" if mode=="sms2text" else "normal"
    ref_col = "normal" if mode=="sms2text" else "sms"

    hyps = []
    refs = []
    srcs = []

    print(f"→ Évaluation {mode} sur {len(df)} exemples (API={api_base})")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        src = normalize_text(str(row[src_col]))
        ref = normalize_text(str(row[ref_col]))
        try:
            hyp = call_api(api_base, mode, src)
        except Exception as e:
            hyp = ""
        hyps.append(normalize_text(hyp))
        refs.append(ref)
        srcs.append(src)

    # Metrics globales
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = CHRF(word_order=2).corpus_score(hyps, [refs])

    # Scores phrase par phrase
    sent_bleus = [sentence_bleu(h, r) for h, r in zip(hyps, refs)]

    out = pd.DataFrame({
        "source": srcs,
        "reference": refs,
        "prediction": hyps,
        "bleu_sentence": sent_bleus
    })
    out_path = out_dir / f"preds_{mode}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8")

    # Top erreurs (les 30 plus faibles BLEU phrase)
    worst = out.sort_values("bleu_sentence").head(30)
    worst_path = out_dir / f"top_errors_{mode}.csv"
    worst.to_csv(worst_path, index=False, encoding="utf-8")

    metrics = {
        "mode": mode,
        "num_examples": len(df),
        "BLEU_corpus": bleu.score,
        "BLEU_precisions": bleu.precisions,
        "BLEU_bp": bleu.bp,
        "chrF2": chrf.score,
        "BLEU_sentence_mean": float(out["bleu_sentence"].mean()),
        "BLEU_sentence_median": float(out["bleu_sentence"].median()),
        "files": {
            "preds_csv": str(out_path),
            "top_errors_csv": str(worst_path)
        }
    }

    # Analyse complémentaire
    extra = analyze_errors(out, mode)
    metrics["analysis"] = extra

    metrics_path = out_dir / f"metrics_{mode}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n=== RÉSUMÉ ===")
    print(f"Corpus BLEU     : {metrics['BLEU_corpus']:.2f}")
    print(f"chrF++ (chrF2)  : {metrics['chrF2']:.2f}")
    print(f"BLEU sent (avg) : {metrics['BLEU_sentence_mean']:.2f}")
    print(f"→ Détails : {metrics_path}")
    print(f"→ Prédictions : {out_path}")
    print(f"→ Pires cas : {worst_path}")

def analyze_errors(df: pd.DataFrame, mode: str):
    """
    Analyses rapides :
      - buckets longueur source
      - présence de chiffres
      - présence d’ambiguïtés (cv, t, stp, etc.)
      - tokens ratés fréquents
    """
    def has_digit(s): return any(ch.isdigit() for ch in s)
    def length_bucket(n):
        if n <= 15: return "≤15"
        if n <= 30: return "16–30"
        if n <= 60: return "31–60"
        return ">60"

    # Buckets
    df["_src_len"] = df["source"].str.len()
    df["_src_bucket"] = df["_src_len"].apply(length_bucket)
    df["_has_digit"] = df["source"].apply(has_digit)
    df["_has_ambig"] = df["source"].apply(lambda t: any(tok in AMBIG_TOKENS for tok in tokenize_words(t)))

    bucket_stats = (df.groupby("_src_bucket")["bleu_sentence"]
                      .agg(["count","mean","median"])
                      .reset_index()
                      .sort_values("count", ascending=False)
                      .to_dict(orient="records"))

    digit_stats = (df.groupby("_has_digit")["bleu_sentence"]
                     .agg(["count","mean","median"])
                     .reset_index()
                     .rename(columns={"_has_digit":"has_digit"})
                     .to_dict(orient="records"))

    ambig_stats = (df.groupby("_has_ambig")["bleu_sentence"]
                     .agg(["count","mean","median"])
                     .reset_index()
                     .rename(columns={"_has_ambig":"has_ambig"})
                     .to_dict(orient="records"))

    # Tokens mal rendus (approx)
    # On regarde des mots de la référence qu’on ne retrouve pas (ou très partiellement) dans la prédiction.
    miss_counts = {}
    for _, row in df.iterrows():
        ref_tokens = tokenize_words(row["reference"])
        hyp_tokens = set(tokenize_words(row["prediction"]))
        for tok in ref_tokens:
            if tok not in hyp_tokens:
                miss_counts[tok] = miss_counts.get(tok, 0) + 1

    top_missed = sorted(miss_counts.items(), key=lambda x: -x[1])[:20]

    return {
        "buckets_by_length": bucket_stats,
        "buckets_has_digit": digit_stats,
        "buckets_has_ambiguity": ambig_stats,
        "top_missing_reference_tokens": top_missed
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="CSV avec colonnes: sms, normal")
    ap.add_argument("--mode", required=True, choices=["sms2text","text2sms"])
    ap.add_argument("--api", required=True, help="Base URL API Flask (ex: http://localhost:5000)")
    ap.add_argument("--limit", type=int, default=None, help="Evaluer seulement les N premiers exemples")
    args = ap.parse_args()

    evaluate(args.pairs, args.mode, args.api, args.limit)
