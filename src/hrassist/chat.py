"""Interactive CLI: python -m hrassist.chat   (run from repo root with PYTHONPATH=src)"""
from .baseline import BaselineAssistant
from .ingest import ingest_domain

if __name__ == "__main__":
    ingest_domain()
    a = BaselineAssistant()
    print("HR assistant (baseline). Ctrl+C to quit.")
    while True:
        q = input("you> ")
        r = a.chat("cli", q)
        print(f"bot> {r['answer']}\n     [cost Rs {r['cost_inr']:.4f} | cites {r['citations']}]")
