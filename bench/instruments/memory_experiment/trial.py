"""One made-up prompt sent once for each model and effort: does the effort change what a session writes? The stream
names no effort, so this is the only sign that the command line keeps to it."""

from .asof import refuse_output
from .claude_route import ClaudeReader
from .prompt import Prompt
from .reader import SESSION_SECONDS

EFFORTS = ("low", "medium", "high")
SYSTEM = "You are an assistant. Answer with one number and nothing else."
QUESTION = ("Seven boats lie at a pier in a row. Heron is not at an end. Gull lies directly left of Tern. Auk has exactly "
            "two boats between itself and Heron. Skua is somewhere right of Tern, Rail somewhere left of Auk, and Teal at "
            "the right end. In how many different orders can the seven boats lie?")


class TrialReader(ClaudeReader):
    """The reader route with a model and an effort outside the pairs a run may name."""

    def __init__(self, account, model, effort, **options):
        super().__init__(account, **options)
        self.model, self.effort = model, effort


def trial(account, models, efforts, folder, **options):
    """A line for each session: model, effort, output tokens (thinking included), seconds and how it ended."""
    import time

    refuse_output(folder)
    folder.mkdir(mode=0o700)
    (folder / "route").mkdir(mode=0o700)
    lines = [f"{'model':20} {'effort':8} {'output tokens':>13} {'seconds':>8}  outcome"]
    for model in models:
        for effort in efforts:
            route = TrialReader(account, model, effort, **options)
            route.pause()
            started = time.monotonic()
            result = route.session(Prompt({"system": SYSTEM, "note": "", "summaries": "", "extra": "", "tail": "",
                                           "question": QUESTION}, []), [],
                                   {"private": str(folder / "route"), "home": "", "root": ""}, SESSION_SECONDS)
            tokens = "unknown" if result.usage.get("usage_unknown") else result.usage["output_tokens"]
            lines.append(f"{model:20} {effort:8} {tokens:>13} "
                         f"{time.monotonic() - started:>8.1f}  {result.outcome}")
    return "\n".join(lines) + "\n"
