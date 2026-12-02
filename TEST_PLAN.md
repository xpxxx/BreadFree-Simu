# BreadFree-Simu Agent Quality Test Plan

## Objective

Build a deterministic regression baseline for the LangGraph investment committee
without calling a live model or market-data service.  The suite focuses on the
Analyst -> Risk Manager -> Fund Manager -> Broker decision path.

## Risk model

| Risk | Why it matters | Automated evidence |
| --- | --- | --- |
| Context is lost between agents | A later role can decide from incomplete evidence | Node query assertions |
| LLM output is malformed | Truncated or prose-wrapped JSON is normal in production | Invalid-output parameterized tests |
| Position ratio is outside 0..1 | An unconstrained model value can create an oversized order | Executable `xfail` defect reproduction |
| Fund Manager ignores a Risk Manager veto | A prompt-only control is not a deterministic safety gate | Executable `xfail` defect reproduction |
| Markdown-fenced JSON is returned | Models often wrap structured output in code fences | Fence-normalization regression test |

## Test levels

- Component: each LangGraph node receives the expected state and prompt.
- Integration: a fixed graph result is converted into a board-lot broker order.
- Negative: malformed outputs fail closed and place no trade.
- Behavioral defect reproduction: known control gaps remain visible as `xfail`
  instead of being hidden or silently asserted as correct behavior.

## CI merge gate

GitHub Actions runs the deterministic suite for pull requests and pushes to
`main` or `codex/**`.  Live API keys are deliberately absent.  A placeholder is
used only because the production LLM client validates configuration at import
time; every LLM call in the node tests is replaced by an asynchronous mock.

Passing regression tests are merge-blocking checks.  Known defects are reported
separately as expected failures so that the baseline remains green while the
risks stay executable and reviewable.

## Out of scope for this baseline

- Financial return or strategy quality.
- Live Hunyuan model quality and availability.
- AkShare data correctness and rate limits.
- Full historical backtest performance.
- Production deployment, canary release, and observability.

These require stable external test environments, credentials, datasets, and
business acceptance thresholds.  They should be added after the deterministic
merge gate is reliable.
