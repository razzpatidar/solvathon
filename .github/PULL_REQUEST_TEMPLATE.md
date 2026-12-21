## Summary

Describe what changed and why.

## Affected Modules & Assurance Level

- [ ] `MATH_CORE` (`ID-AL2`)
- [ ] `INPUT_BOUNDARY` (`ID-AL2`)
- [ ] `BUILD_VERIFY` (`ID-AL2`)
- [ ] `APP_UI` (`ID-AL3`)
- [ ] `UI_THEME` (`ID-AL4`)

## Requirement IDs

List affected `REQ-*`, `DERIVED-*`, `SEC-*`, `OPS-*` identifiers (or `N/A` for cosmetic changes):

-

## Verification

Paste executed commands and results:

- [ ] `uv run --no-sync python tools/assurance.py run` passed
- [ ] `uv run --no-sync python tools/assurance.py check --stage pr --run <RUN_PATH>` passed
- [ ] `assurance/requirements.json` and `assurance/traceability.json` updated (if behavior changed)
- [ ] Documented unconfigured or skipped checks (`coverage`, `dependency`, `mutation`, `fault`)

## Safety & Review Checklist

- [ ] No `pickle`, `allow_pickle=True`, or `shell=True` introduced in runtime code
- [ ] No user-supplied strings interpolated unescaped into HTML/JS
- [ ] Human review requested (automated checks and AI reviews do not replace human approval)
