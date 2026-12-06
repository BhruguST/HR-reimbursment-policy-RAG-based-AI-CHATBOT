"""LLM access. mock mode = deterministic extractive answerer (offline, same token/price accounting);
live mode = LiteLLM. Returns (text, in_tokens, out_tokens)."""
import re

from . import config
from .embed import _tok

NO_ANSWER = "I don't know based on the policy. Please contact HR."


def _mock_answer(prompt: str, question: str) -> str:
    prompt = re.split(r"\n\n(?:CONVERSATION SO FAR|QUESTION):", prompt)[0]
    blocks = re.findall(r"\[Clause (\d+\.\d+)[^\]]*\]\n(.*?)(?=\n\[Clause |\Z)", prompt, re.S)
    q = set(_tok(question))
    best, best_s = None, 0
    for clause, body in blocks:
        for line in re.split(r"\n", body):
            if not line.strip():
                continue
            s = sum(3 if re.fullmatch(r"l[1-5]", t) else 1 for t in q & set(_tok(line))) / (1 + 0.02 * len(_tok(line)))
            if s > best_s:
                best, best_s = (clause, line.strip("- ").strip()), s
    if not best or best_s < 1.5:
        return NO_ANSWER
    return f"{best[1]} (Clause {best[0]})"


def complete(model: str, system: str, user: str, question: str, max_tokens: int = 400):
    in_tok = config.count_tokens(system) + config.count_tokens(user)
    if model.startswith("mock-"):
        text = _mock_answer(user, question)
    else:
        import litellm
        r = litellm.completion(model=model, temperature=0, max_tokens=max_tokens,
                               messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        text = r.choices[0].message.content
        in_tok = r.usage.prompt_tokens
        return text, in_tok, r.usage.completion_tokens
    return text, in_tok, config.count_tokens(text)
