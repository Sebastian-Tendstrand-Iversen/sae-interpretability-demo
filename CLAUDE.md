# Repo notes for Claude Code

## demo/

Written with an AI assistant. Tested end to end on 2026-12-26 (Python 3.13,
pinned versions) with **random stand-in weights**, because Hugging Face was
blocked in that environment. `demo/check.py` is the test with the real weights:
delete this paragraph once it has printed OK.

- `pretrained.py` loads GPT-2 and the open SAE used by `app.py`. Its docstring
  explains the centering and BOS handling. Getting either wrong raises no error,
  so run `python demo/check.py` after any change there.
- `train.py` and `sae.py` are a standalone learning example. `app.py` does not
  use their output.
- `requirements.txt` is pinned. Run `check.py` again after bumping versions.

The rest of the repo (`src/`, `scripts/`, `thesis.pdf`) is the original,
working master's thesis codebase — treat that as trusted, unlike `demo/`.
