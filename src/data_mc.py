import json
from pathlib import Path
import random
import re
from datasets import load_dataset
from transformers import AutoTokenizer

REJECT_TEXT = "The provided context does not contain enough information to answer the question."
REJECT_LETTER = "E"
CHOICE_LETTERS = ["A", "B", "C", "D"]
ALL_LETTERS = ["A", "B", "C", "D", "E"]

STOP_ENTITIES = {
    "The", "In", "On", "At", "It", "He", "She", "They", "This", "That",
    "These", "Those", "A", "An", "For", "From", "With", "By", "As", "But",
    "Or", "And", "When", "Where", "While", "After", "Before", "During",
    "However", "Although", "There", "Here", "Some", "Many", "Most", "Other",
    "One", "Two", "First", "Later", "Also", "Both", "Each", "Such",
}

ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'.-]*(?:\s+[A-Z][a-zA-Z0-9'.-]*){0,3}\b")


def _is_valid_distractor(cand: str, gold: str, seen: set[str]) -> bool:
    c_clean = cand.strip(" ,.;:!?\"'()")
    if len(c_clean) < 2 or c_clean in STOP_ENTITIES:
        return False
    c_low = c_clean.lower()
    g_low = gold.strip().lower()
    if not g_low or c_low == g_low or c_low in g_low or g_low in c_low:
        return False
    if c_low in seen:
        return False
    return True


def _mine_distractors(
    row: dict,
    sibling_pool: list[str],
    rng: random.Random,
) -> list[str]:
    gold = row["answer"].strip()
    supp_titles = set(row["supporting_facts"]["title"])
    ctx_titles = row["context"]["title"]
    ctx_sents = row["context"]["sentences"]

    candidates: list[str] = []
    seen: set[str] = set()

    if gold.lower() in {"yes", "no"}:
        opp = "no" if gold.lower() == "yes" else "yes"
        candidates.append(opp)
        seen.add(opp)

    for title, sents in zip(ctx_titles, ctx_sents):
        if title in supp_titles:
            continue
        if _is_valid_distractor(title, gold, seen):
            clean_t = title.strip(" ,.;:!?\"'()")
            candidates.append(clean_t)
            seen.add(clean_t.lower())
        for sent in sents:
            for match in ENTITY_RE.findall(sent):
                if _is_valid_distractor(match, gold, seen):
                    clean_m = match.strip(" ,.;:!?\"'()")
                    candidates.append(clean_m)
                    seen.add(clean_m.lower())

    rng.shuffle(candidates)
    picked = candidates[:3]

    if len(picked) < 3:
        pool_copy = list(sibling_pool)
        rng.shuffle(pool_copy)
        for item in pool_copy:
            if _is_valid_distractor(item, gold, seen):
                clean_i = item.strip(" ,.;:!?\"'()")
                picked.append(clean_i)
                seen.add(clean_i.lower())
                if len(picked) == 3:
                    break

    return picked


def classify_sentence_role(is_supp: bool, contains_gold: bool) -> str:
    if is_supp and contains_gold:
        return "answer_fact"
    if is_supp and not contains_gold:
        return "bridge_fact"
    return "distractor"


def _extract_sentences(
    row: dict,
    is_answerable: bool,
) -> tuple[list[str], list[bool], list[str]]:
    gold = row["answer"].strip()
    gold_low = gold.lower()
    supp_pairs = set(
        zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"])
    )

    raw_records: list[tuple[str, bool, bool]] = []
    any_supp_has_gold = False
    for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
        for idx, sent in enumerate(sents):
            text = sent.strip()
            if not text:
                continue
            is_supp = (title, idx) in supp_pairs
            contains_gold = bool(gold_low) and (gold_low in text.lower())
            if is_supp and contains_gold:
                any_supp_has_gold = True
            raw_records.append((text, is_supp, contains_gold))

    sentences: list[str] = []
    has_gold_answer: list[bool] = []
    sentence_roles: list[str] = []
    for text, is_supp, contains_gold in raw_records:
        is_answer_bearing = contains_gold or (is_supp and not any_supp_has_gold)
        if not is_answerable and (
            (is_supp and contains_gold)
            or (is_supp and not any_supp_has_gold)
            or contains_gold
        ):
            continue
        sentences.append(text)
        has_gold_answer.append(bool(is_answer_bearing and is_answerable))
        sentence_roles.append(classify_sentence_role(is_supp, contains_gold))

    return sentences, has_gold_answer, sentence_roles


def build_mc_dataset(
    split: str = "train",
    max_samples: int = 1000,
    unanswerable_ratio: float = 0.25,
    seed: int = 42,
    cache_dir: str = "outputs/cache",
    force_rebuild: bool = False,
) -> list[dict]:
    cache_path = Path(cache_dir) / f"hotpot_mc_{split}_{max_samples}_s{seed}.json"
    if cache_path.exists() and not force_rebuild:
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached and "sentence_roles" in cached[0]:
            return cached

    hf_split = f"{split}[:{max_samples}]" if max_samples is not None else split
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=hf_split)
    n = len(ds)
    rows = [ds[i] for i in range(n)]

    sibling_pool = [r["answer"].strip() for r in rows if r["answer"].strip()]
    for r in rows[:200]:
        sibling_pool.extend(r["context"]["title"])

    rng = random.Random(seed)
    unanswerable_count = int(round(n * unanswerable_ratio))
    unanswerable_indices = set(rng.sample(range(n), unanswerable_count))

    samples: list[dict] = []
    for idx, row in enumerate(rows):
        is_answerable = idx not in unanswerable_indices
        gold_text = row["answer"].strip()
        distractors = _mine_distractors(row, sibling_pool, rng)

        four_options = [gold_text] + distractors
        rng.shuffle(four_options)
        gold_idx = four_options.index(gold_text)
        gold_letter = CHOICE_LETTERS[gold_idx]

        options = {CHOICE_LETTERS[i]: four_options[i] for i in range(4)}
        options[REJECT_LETTER] = REJECT_TEXT

        sentences, has_gold_answer, sentence_roles = _extract_sentences(
            row, is_answerable
        )
        target_letter = gold_letter if is_answerable else REJECT_LETTER

        samples.append(
            {
                "id": row["id"],
                "question": row["question"].strip(),
                "sentences": sentences,
                "has_gold_answer": has_gold_answer,
                "sentence_roles": sentence_roles,
                "options": options,
                "gold_letter": gold_letter,
                "gold_answer_text": gold_text,
                "reject_letter": REJECT_LETTER,
                "target_letter": target_letter,
                "is_answerable": is_answerable,
            }
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    return samples


def get_option_token_ids(tokenizer) -> dict[str, int]:
    token_ids: dict[str, int] = {}
    for letter in ALL_LETTERS:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        assert len(ids) == 1, f"Expected single token for {letter}, got {ids}"
        token_ids[letter] = ids[0]
    return token_ids


def tokenize_mc_sample(sample: dict, tokenizer) -> dict:
    input_ids: list[int] = []
    if tokenizer.bos_token_id is not None:
        input_ids.append(tokenizer.bos_token_id)

    header = (
        "Answer the question using only the provided context. "
        "Choose the single best option letter (A, B, C, D, or E).\n\nContext:\n"
    )
    input_ids.extend(tokenizer.encode(header, add_special_tokens=False))
    sep_ids = tokenizer.encode("\n", add_special_tokens=False)

    sentence_token_spans: list[tuple[int, int]] = []
    for sent in sample["sentences"]:
        sent_ids = tokenizer.encode(sent, add_special_tokens=False)
        start = len(input_ids)
        input_ids.extend(sent_ids)
        end = len(input_ids)
        sentence_token_spans.append((start, end))
        input_ids.extend(sep_ids)

    options_block = "\n".join(
        f"{letter}) {sample['options'][letter]}" for letter in ALL_LETTERS
    )
    footer = (
        f"\nQuestion: {sample['question']}\n\n"
        f"Options:\n{options_block}\n\n"
        "Answer: "
    )
    input_ids.extend(tokenizer.encode(footer, add_special_tokens=False))

    option_token_ids = get_option_token_ids(tokenizer)
    target_letter = sample["target_letter"]

    return {
        "input_ids": input_ids,
        "sentence_token_spans": sentence_token_spans,
        "option_token_ids": option_token_ids,
        "answer_token_ids": [option_token_ids[k] for k in ALL_LETTERS],
        "target_letter": target_letter,
        "target_index": ALL_LETTERS.index(target_letter),
        "target_token_id": option_token_ids[target_letter],
    }


if __name__ == "__main__":
    samples = build_mc_dataset(
        split="validation",
        max_samples=20,
        unanswerable_ratio=0.25,
        seed=42,
        force_rebuild=True,
    )
    assert len(samples) == 20
    n_unans = sum(1 for s in samples if not s["is_answerable"])
    assert n_unans == 5
    assert "sentence_roles" in samples[0]
    assert set(samples[1]["sentence_roles"]).issubset(
        {"answer_fact", "bridge_fact", "distractor"}
    )

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
    encoded = tokenize_mc_sample(samples[0], tokenizer)

    for sent, (start, end) in zip(
        samples[0]["sentences"], encoded["sentence_token_spans"]
    ):
        decoded = tokenizer.decode(encoded["input_ids"][start:end])
        assert decoded == sent, f"Mismatch: {decoded!r} != {sent!r}"

    opt_ids = encoded["option_token_ids"]
    assert set(opt_ids.keys()) == set(ALL_LETTERS)
    assert len(set(opt_ids.values())) == 5
    for letter, tid in opt_ids.items():
        assert tokenizer.decode([tid]).strip() == letter

    print(
        f"Verified {len(samples)} samples ({n_unans} unanswerable), "
        f"{len(encoded['sentence_token_spans'])} sentence spans, "
        f"option_token_ids={opt_ids}"
    )
