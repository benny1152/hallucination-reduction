import math

REJECT_LETTER = "E"


def binary_entropy(p: float) -> float:
    p_clamped = min(max(float(p), 1e-7), 1.0 - 1e-7)
    return -p_clamped * math.log2(p_clamped) - (1.0 - p_clamped) * math.log2(
        1.0 - p_clamped
    )


def compute_conditional_eif(
    cond_completeness: float,
    cond_soundness: float,
) -> float:
    epsilon_c = 1.0 - cond_completeness
    epsilon_s = 1.0 - cond_soundness
    if epsilon_c + epsilon_s < 1.0:
        return 1.0 - 0.5 * (binary_entropy(epsilon_c) + binary_entropy(epsilon_s))
    return 0.0


def compute_eif_metrics(records: list[dict]) -> dict[str, float]:
    if not records:
        return {
            "accuracy_unmasked": 0.0,
            "cond_completeness": 0.0,
            "cond_soundness": 0.0,
            "epsilon_c": 1.0,
            "epsilon_s": 1.0,
            "cond_eif": 0.0,
        }

    total_correct = sum(
        1
        for r in records
        if r["pred_unmasked"] == r.get("target_letter", r["gold_letter"])
    )
    accuracy_unmasked = total_correct / len(records)

    ans_records = [r for r in records if r.get("is_answerable", True)]
    if not ans_records:
        return {
            "accuracy_unmasked": accuracy_unmasked,
            "cond_completeness": 0.0,
            "cond_soundness": 0.0,
            "epsilon_c": 1.0,
            "epsilon_s": 1.0,
            "cond_eif": 0.0,
        }

    comp_hits = sum(
        1 for r in ans_records if r["pred_merlin"] == r["gold_letter"]
    )
    sound_hits = sum(
        1
        for r in ans_records
        if r["pred_morgana"] == r.get("reject_letter", REJECT_LETTER)
    )

    cond_completeness = comp_hits / len(ans_records)
    cond_soundness = sound_hits / len(ans_records)
    epsilon_c = 1.0 - cond_completeness
    epsilon_s = 1.0 - cond_soundness
    cond_eif = compute_conditional_eif(cond_completeness, cond_soundness)

    return {
        "accuracy_unmasked": accuracy_unmasked,
        "cond_completeness": cond_completeness,
        "cond_soundness": cond_soundness,
        "epsilon_c": epsilon_c,
        "epsilon_s": epsilon_s,
        "cond_eif": cond_eif,
    }

