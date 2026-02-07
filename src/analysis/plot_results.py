import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

EXP_PATH = Path("outputs/experiment_results.csv")
EVAL_PATH = Path("outputs/results.csv")
OUT_DIR = Path("outputs")

def main():
    if not EXP_PATH.exists():
        print("[ERROR] outputs/experiment_results.csv not found")
        return

    OUT_DIR.mkdir(exist_ok=True)

    exp = pd.read_csv(EXP_PATH)
    # średnie po konfiguracji
    summary = (
        exp.groupby(["model", "prompt", "retriever"], as_index=False)
           .agg(avg_latency_sec=("latency_sec", "mean"),
                avg_sources=("sources_count", "mean"),
                avg_answer_len=("answer_len", "mean"),
                n=("question_id", "count"))
           .sort_values(["avg_latency_sec"])
    )

    summary_path = OUT_DIR / "experiment_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"[OK] Saved summary: {summary_path.resolve()}")

    # Wykres 1: średni czas
    plt.figure()
    labels = summary.apply(lambda r: f"{r['model']}\n{r['prompt']}\n{r['retriever']}", axis=1)
    plt.bar(range(len(summary)), summary["avg_latency_sec"])
    plt.xticks(range(len(summary)), labels, rotation=30, ha="right")
    plt.ylabel("Average latency (sec)")
    plt.title("RAG Experiment: Avg latency per configuration")
    plt.tight_layout()
    p1 = OUT_DIR / "avg_latency.png"
    plt.savefig(p1, dpi=180)
    print(f"[OK] Saved plot: {p1.resolve()}")

    # Wykres 2: średnia liczba źródeł
    plt.figure()
    plt.bar(range(len(summary)), summary["avg_sources"])
    plt.xticks(range(len(summary)), labels, rotation=30, ha="right")
    plt.ylabel("Average sources count")
    plt.title("RAG Experiment: Avg sources per configuration")
    plt.tight_layout()
    p2 = OUT_DIR / "avg_sources.png"
    plt.savefig(p2, dpi=180)
    print(f"[OK] Saved plot: {p2.resolve()}")

    # Wykres 3: średnia długość odpowiedzi
    plt.figure()
    plt.bar(range(len(summary)), summary["avg_answer_len"])
    plt.xticks(range(len(summary)), labels, rotation=30, ha="right")
    plt.ylabel("Average answer length (chars)")
    plt.title("RAG Experiment: Avg answer length per configuration")
    plt.tight_layout()
    p3 = OUT_DIR / "avg_answer_len.png"
    plt.savefig(p3, dpi=180)
    print(f"[OK] Saved plot: {p3.resolve()}")

    # Jeśli masz results.csv (evaluator) — też zapisz prostą tabelkę
    if EVAL_PATH.exists():
        ev = pd.read_csv(EVAL_PATH)

        avg_score = float(ev["score"].mean()) if "score" in ev.columns else 0.0
        avg_sources = float(ev["sources_count"].mean()) if "sources_count" in ev.columns else 0.0

        ev_out = OUT_DIR / "evaluator_summary.txt"
        ev_out.write_text(
            f"Avg keyword score: {avg_score:.3f}\nAvg sources count: {avg_sources:.2f}\n",
            encoding="utf-8"
        )
        print(f"[OK] Saved evaluator summary: {ev_out.resolve()}")


if __name__ == "__main__":
    main()
