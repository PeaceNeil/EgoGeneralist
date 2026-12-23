"""Small, dependency-free helpers for action-video text conditions."""


def normalize_prompt(prompt: str) -> str:
    """Clear prompts containing EgoDex's missing-description marker, ignoring case."""
    return "" if "description unavailable" in prompt.lower() else prompt
