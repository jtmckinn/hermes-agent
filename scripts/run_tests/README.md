# Canonical runner: bounded partial results and lifecycle units

The canonical entry is `scripts/run_tests.sh`; per-file isolation, process-tree
cleanup and the selected file timeout/retry policy still apply.

## Timeout reporting contract

A timed-out file is **not a pass**, even if some calls passed before the kill.
The per-file subprocess loads `scripts.run_tests.reports` and receives its
unique journal through pytest's supported `-o hermes_runner_report=...` option.
The journal contains only collection size and native node/phase/outcome records.
On timeout the runner consumes it before temp-root cleanup and explicitly labels
partial results; it never manufactures results for interrupted/unreported work.
Quiet output is supported: dots and printed strings are not an assertion oracle.
Missing or malformed journals mean **completed counts unknown**, not zero tests
ran. Ordinary completed-run summaries keep the existing parser. A timeout is
never automatically retried or admitted to the known-good duration cache.

An external `-p plugin` can configure an `addini` setting with `-o key=value`.
The canonical pre-parser validates bare flags before it loads the named external
plugin, so a plugin-specific custom CLI flag can be rejected before pytest starts.
Do not treat that prelaunch refusal as an executed test or silently relax parsing.
`tests/scripts/run_tests/test_partial_timeout.py` exercises the supported plugin
configuration, native partial pass/failure/error reports, quiet and verbose killed
children, unavailable/corrupt reports and non-retry behavior.

## Real dispatcher lifecycle granularity

`tests/gateway/test_session_kanban_{complete,timeout,rate_limit,billing,crash}.py`
are independent canonical file units sharing the unchanged assertion contract in
`tests/gateway/fixtures/kanban_lifecycle.py`. Each mode retains its own fresh
pytest process and child-home isolation, 150-second child timeout, and the
caller's unchanged per-file budget (180 seconds in the bounded qualification).
Do not recombine all modes into a single file or silently increase that budget
to hide aggregate exhaustion. The policy/race tests remain in
`tests/gateway/test_session_kanban.py`.

The original eight-node aggregate baseline remains retained evidence, not a
baseline to retry. Passing missing billing/crash units and policy/steer coexistence
does not assert a full fleet/release audit, a healthy eventual result from an
interrupted historical call, or a filesystem explanation for precompile cleanup
errors. Those are separate owner obligations.
