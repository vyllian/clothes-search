"""Canonical clothing categories shared by dataset import and detector class mapping."""

from __future__ import annotations

import re

# Ordered: the first matching rule wins (e.g. "sock boot" -> shoes, "denim shorts" -> shorts,
# "vest dress" -> dress).
_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("bag", ("bag", "handbag", "clutch", "tote", "backpack", "wallet", "crossbody", "purse")),
    ("shoes", ("shoe", "sneaker", "boot", "sandal", "pump", "heel", "loafer", "slipper", "mule", "oxford", "espadrille")),
    ("jewelry", ("necklace", "earring", "bracelet", "ring", "jewel", "pendant", "brooch")),
    ("glasses", ("glasses", "sunglasses", "eyewear")),
    ("watch", ("watch",)),
    ("umbrella", ("umbrella",)),
    ("belt", ("belt",)),
    ("tie", ("tie", "bow tie")),
    ("glove", ("glove", "mitten")),
    ("hair accessory", ("headband", "hair", "head covering")),
    ("dress", ("vest dress", "sling dress", "sleeved dress")),
    ("t-shirt", ("t-shirt", "tee", "tshirt", "top")),
    ("sweatshirt", ("sweatshirt", "hoodie")),
    ("shirt", ("shirt",)),
    ("blouse", ("blouse",)),
    ("sweater", ("sweater", "jumper", "pullover")),
    ("cardigan", ("cardigan",)),
    ("vest", ("vest", "waistcoat", "gilet", "sling")),
    ("jacket", ("jacket", "blazer", "bomber", "outwear", "outerwear")),
    ("coat", ("coat", "parka", "trench")),
    ("shorts", ("shorts",)),
    ("skirt", ("skirt",)),
    ("dress", ("dress",)),
    ("jumpsuit", ("jumpsuit", "overall", "romper")),
    ("pants", ("pants", "trousers", "jeans", "leggings", "joggers")),
    ("cape", ("cape", "poncho")),
    ("hat", ("hat", "beanie", "cap")),
    ("scarf", ("scarf", "shawl")),
    ("tights", ("tights", "stockings", "колготк")),
    ("sock", ("sock",)),
]

# Coarse body-zone groups: detector vocabularies (DeepFashion2, Fashionpedia) are coarser or
# different from catalog labels, e.g. DeepFashion2 "long_sleeved_outwear" covers jacket/coat/cardigan.
CATEGORY_GROUPS: dict[str, frozenset[str]] = {
    "upper": frozenset({"t-shirt", "shirt", "blouse", "sweatshirt", "sweater", "cardigan", "vest", "jacket", "coat", "cape"}),
    "lower": frozenset({"pants", "shorts", "skirt", "tights"}),
    "full": frozenset({"dress", "jumpsuit"}),
    "feet": frozenset({"shoes", "sock"}),
    "head": frozenset({"hat"}),
    "neck": frozenset({"scarf"}),
}


# Label set for zero-shot classification with the embedding model's text encoder: every canonical
# category, including out-of-scope ones, so that e.g. a bag is not forced into a garment class.
ZERO_SHOT_LABELS: tuple[str, ...] = tuple(dict.fromkeys(c for c, _ in _CATEGORY_RULES))
_PLURAL_LABELS = {"pants", "shorts", "shoes", "glasses", "jewelry", "tights"}


def category_prompt(label: str) -> str:
    """Text prompt for a canonical category, e.g. 'a photo of a coat', 'a photo of pants'."""
    if label in _PLURAL_LABELS:
        return f"a photo of {label}"
    return f"a photo of {'an' if label[0] in 'aeiou' else 'a'} {label}"


def normalize_category(text: str | None) -> str:
    """Maps a free-form category label to a small canonical vocabulary ('other' if unknown)."""
    if not text:
        return "other"
    t = text.lower().replace("_", " ")
    words = set(re.findall(r"[\w-]+", t))
    for canonical, keywords in _CATEGORY_RULES:
        for kw in keywords:
            # multi-word / cyrillic stems: substring; single words: whole-word or plural match
            if " " in kw or not kw.isascii():
                if kw in t:
                    return canonical
            elif kw in words or f"{kw}s" in words or f"{kw}es" in words:
                return canonical
    return "other"


def category_group(category: str | None) -> str | None:
    for group, members in CATEGORY_GROUPS.items():
        if category in members:
            return group
    return None
