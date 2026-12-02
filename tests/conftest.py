import os


# The tests replace every external LLM call with a deterministic fake.  A
# placeholder keeps the production client importable without exposing a secret.
os.environ.setdefault("HUNYUAN_API_KEY", "ci-placeholder-not-a-real-key")
