import re
from collections import Counter


COLOR_WORDS = {
    "red": "red", "pink": "pink", "orange": "orange", "yellow": "yellow",
    "white": "white", "purple": "purple", "blue": "blue",
    "crimson": "red", "scarlet": "red", "maroon": "red",
    "fuchsia": "pink", "magenta": "pink",
    "ivory": "white", "cream": "white", "lavender": "purple",
    "violet": "purple", "lilac": "purple", "mauve": "purple",
}
COLOR_WORD = "|".join(COLOR_WORDS)
COLOR_PHRASE = rf"(?:{COLOR_WORD})(?:(?:\s*[,/-]\s*|\s+(?:and\s+|or\s+)?)(?:{COLOR_WORD}))*"
ATTRIBUTIVE = re.compile(rf"\b({COLOR_PHRASE})[\s-]+(?:petals?|flowers?|florets?|blooms?|blossoms?|wildflowers?)\b")
PREDICATIVE = re.compile(
    rf"\b(?:petals?|flowers?|florets?|blooms?|blossoms?|wildflowers?)\s+"
    rf"(?:are\s+|is\s+|in\s+|appear\s+)(?:light\s+|pale\s+|dark\s+|bright\s+)?({COLOR_PHRASE})\b"
)


def color_id(captions: list[str], colors: list[str]) -> int:
    votes: Counter[str] = Counter()
    # 複数の色に言及したキャプションは投票から外す。
    for caption in captions:
        matches = ATTRIBUTIVE.findall(caption.lower()) + PREDICATIVE.findall(caption.lower())
        mentioned = {
            COLOR_WORDS[word] for match in matches for word in re.findall(rf"\b(?:{COLOR_WORD})\b", match)
        }
        if len(mentioned) == 1:
            votes.update(mentioned)
    if not votes:
        return 0
    candidates = votes.most_common(2)
    color, count = candidates[0]
    runner_up = candidates[1][1] if len(candidates) == 2 else 0
    return colors.index(color) if color in colors and count >= 2 and count >= 2 * runner_up else 0
