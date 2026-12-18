"""Parse answer formats without access to reference answers."""

import re


def format_answer(text, domain):
    """Format only: this function never receives answers or hidden tests."""
    final = text.rsplit("</think>", 1)[-1].strip()
    if domain == "code":
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", final, re.S)
        program = blocks[-1] if blocks else final
        try:
            compile(program, "<candidate>", "exec")
        except (SyntaxError, ValueError):
            return None
        return program if program.strip() else None
    if domain == "choice":
        choices = re.findall(
            r"(?:final answer|answer)\s*[:：]?\s*\(?([A-P])\)?(?=[.\s]|$)", final, re.I
        )
        if choices:
            labels = {c.upper() for c in choices}
            return choices[0].upper() if len(labels) == 1 else None
        match = re.fullmatch(r"\(?([A-P])\)?[.\s]*", final)
        return match.group(1).upper() if match else None
    start = final.rfind("\\boxed{")
    if start >= 0:
        depth = 1
        for i in range(start + 7, len(final)):
            depth += (final[i] == "{") - (final[i] == "}")
            if depth == 0:
                return final[start + 7 : i].strip() or None
    match = re.search(r"(?:final answer|answer)\s*[:：]\s*([^\n]+)$", final, re.I)
    return match.group(1).strip() if match else None
