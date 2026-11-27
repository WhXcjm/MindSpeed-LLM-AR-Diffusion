"""Observations of the distributions and responses already used by training."""

import torch


DISTRIBUTION_METRICS = (
    "teacher_entropy_before_correction",
    "teacher_entropy_after_correction",
    "student_entropy",
    "teacher_top1_probability",
    "student_top1_probability",
    "argmax_agreement",
    "teacher_top16_mass_before_correction",
    "teacher_top16_mass_after_correction",
    "student_top16_mass",
    "top16_overlap_ratio_before_correction",
    "top16_overlap_ratio_after_correction",
    "teacher_mass_on_student_top16",
    "student_mass_on_teacher_top16",
    "correction_delta",
)


def repeated_ngram_ratio(token_ids: list[int], ngram_size: int = 4) -> float:
    count = len(token_ids) - ngram_size + 1
    if count <= 0:
        return 0.0
    unique = {tuple(token_ids[index : index + ngram_size]) for index in range(count)}
    return 1.0 - len(unique) / count


def response_diagnostics(token_ids: list[int], eos_id: int | None, token_cap: int):
    """Measure the continuation up to the first EOS and retain its raw token IDs."""
    eos_generated = eos_id is not None and eos_id in token_ids
    end = token_ids.index(eos_id) if eos_generated else len(token_ids)
    content = token_ids[:end]
    return content, {
        "eos_generated": eos_generated,
        "hit_response_token_cap": not eos_generated and end >= token_cap,
        "repeated_4gram_ratio": repeated_ngram_ratio(content),
    }


@torch.no_grad()
def distribution_diagnostics(before, after, student, response_positions):
    """Return sums over selected loss positions and the largest log-probability gap."""
    k = min(16, after.shape[-1])
    b_values, b_ids = before.topk(k, dim=-1)
    t_values, t_ids = after.topk(k, dim=-1)
    s_values, s_ids = student.topk(k, dim=-1)
    b_probs, t_probs, s_probs = before.exp(), after.exp(), student.exp()

    def entropy(log_probs, probs):
        log_probs = log_probs.masked_fill(probs.eq(0), 0)
        return -(log_probs * probs).sum()

    def overlap(teacher_ids):
        return teacher_ids.unsqueeze(-1).eq(s_ids.unsqueeze(-2)).sum(dtype=torch.float32) / k

    gap = (after - student).abs()
    # Equal zero-probability entries have zero difference, even though -inf - -inf is NaN.
    gap.masked_fill_(after.eq(student), 0)
    position_gaps, position_tokens = gap.max(dim=-1)
    largest_gap, position_index = position_gaps.max(dim=0, keepdim=True)
    token_id = position_tokens.gather(0, position_index)
    response_index = response_positions.gather(0, position_index)
    teacher_logp = after.index_select(0, position_index).gather(1, token_id[:, None]).flatten()
    student_logp = student.index_select(0, position_index).gather(1, token_id[:, None]).flatten()
    peak = torch.cat((largest_gap, response_index, token_id, teacher_logp, student_logp))

    totals = torch.stack((
        entropy(before, b_probs),
        entropy(after, t_probs),
        entropy(student, s_probs),
        t_values[:, 0].exp().sum(),
        s_values[:, 0].exp().sum(),
        after.argmax(dim=-1).eq(student.argmax(dim=-1)).sum(dtype=torch.float32),
        b_values.exp().sum(),
        t_values.exp().sum(),
        s_values.exp().sum(),
        overlap(b_ids),
        overlap(t_ids),
        t_probs.gather(-1, s_ids).sum(),
        s_probs.gather(-1, t_ids).sum(),
        (t_probs - b_probs).abs().sum() * 0.5,
    ))
    return totals, peak
