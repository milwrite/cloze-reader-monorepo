"""Per-task validators for the cloze-reader eval suite.

Each module exports a `validate(prompt: dict, response: str) -> ValidationResult`
function. Validators are stricter than `filter_training_data.py` — they add
proper-noun detection, stopword rejection, level-aware count constraints,
hint-type appropriateness, and on-topic checks for contextualization.
"""

from eval.validators.common import ValidationResult

__all__ = ["ValidationResult"]
