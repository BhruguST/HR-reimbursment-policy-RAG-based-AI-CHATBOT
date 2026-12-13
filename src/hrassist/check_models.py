"""Discover live available models on Google, Groq, and NVIDIA keys, and smoke-test selected models."""
import os
import sys
import time

import httpx

from . import config, llm


def list_models():
    print("=== GROQ MODELS ===")
    try:
        r = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            timeout=15,
        )
        print(r.status_code, sorted([m["id"] for m in r.json().get("data", [])]))
    except Exception as e:
        print("ERR:", e)

    print("\n=== GOOGLE GEMINI MODELS ===")
    try:
        r = httpx.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={os.environ['GOOGLE_API_KEY']}",
            timeout=15,
        )
        ms = [
            m["name"]
            for m in r.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]
        print(r.status_code, sorted(ms)[:40])
    except Exception as e:
        print("ERR:", e)

    print("\n=== NVIDIA NIM MODELS (sample) ===")
    try:
        r = httpx.get(
            "https://integrate.api.nvidia.com/v1/models",
            headers={"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}"},
            timeout=15,
        )
        ms = [
            m["id"]
            for m in r.json().get("data", [])
            if any(k in m["id"].lower() for k in ["llama", "nemotron", "qwen", "mistral", "gemma", "deepseek"])
        ]
        print(r.status_code, sorted(ms)[:40])
    except Exception as e:
        print("ERR:", e)


def smoke_test():
    tests = [
        ("groq-120b", "groq/openai/gpt-oss-120b"),
        ("groq-20b", "groq/openai/gpt-oss-20b"),
        ("groq-qwen", "groq/qwen/qwen3.8-27b"),
        ("gem-2.5f", "gemini/gemini-2.5-flash"),
        ("gem-3.5f", "gemini/gemini-3.5-flash"),
        ("nv-30b", "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b"),
    ]
    for label, model in tests:
        t0 = time.perf_counter()
        try:
            txt, itok, otok = llm.complete(model, "Reply with one word: OK", "ping", max_tokens=64)
            dt = (time.perf_counter() - t0) * 1000
            print(f"{label:10s} | {model:48s} | PASS ({dt:.0f}ms, {itok}/{otok} tok) -> {txt!r}")
        except Exception as e:
            dt = (time.perf_counter() - t0) * 1000
            print(f"{label:10s} | {model:48s} | FAIL ({dt:.0f}ms) -> {type(e).__name__}: {str(e)[:180]}")


if __name__ == "__main__":
    if "--list" in sys.argv:
        list_models()
    else:
        smoke_test()
