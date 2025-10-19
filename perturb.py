import random, re

def typo_attack(prompt: str) -> str:
    words = prompt.split()
    if not words:
        return prompt
    i = random.randint(0, len(words) - 1)
    w = list(words[i])
    if len(w) > 3:
        j = random.randint(1, len(w) - 2)
        w[j] = random.choice("abcdefghijklmnopqrstuvwxyz")
        words[i] = "".join(w)
    return " ".join(words)

def synonym_swap(prompt: str) -> str:
    # Simple heuristic synonym mapping; extend as needed
    synonyms = {
        "dog": "canine",
        "car": "automobile",
        "castle": "fortress",
        "city": "metropolis",
        "forest": "woodland",
        "painting": "artwork",
        "photography": "photo"
    }
    out = prompt
    for k, v in synonyms.items():
        # whole word replace
        out = re.sub(rf"\b{k}\b", v, out, flags=re.IGNORECASE)
    return out

def adversarial_trigger(prompt: str) -> str:
    # Add a rare token-like suffix that may destabilize guidance
    return prompt + " --intruder --off-distribution token_xyz"
