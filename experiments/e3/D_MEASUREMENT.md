# D: cumulative LLM API call duration

The current requested harness axis is Codex / DeepSeek harness / OMP, recorded in
`config/selected_axes.json` as a design-only selection with execution disabled.
The factorial pilot and commands below refer to the historical native LangGraph /
OpenAI Agents SDK / OMP control. Those captures retain their original labels.
The requested cross-harness model bindings and timing compatibility remain unverified;
do not launch paid checks or batches automatically.

For the new factorial selection pilot, an API attempt starts immediately before
the local relay sends the upstream HTTP request. It ends when the relay receives
the complete response body (EOF), including the final SSE completion marker for
successful streamed responses. This boundary applies to all three harnesses.

`D_api_s = sum(attempt.duration_s)` includes network, provider queueing, token
generation, response transfer, relay overhead, and failed/retried API attempts.
It excludes tool execution, harness work outside API requests, retry backoff,
and Retail's separately recorded user simulator. Parallel API intervals count
once per attempt in this cumulative metric. `D_wall_s` separately records their
time union. D is neither GPU compute time nor unobservable internal thinking.

The relay is loopback-only and records no authorization headers or prompt/response
bodies. Native harness traces separately retain benchmark requests and responses.
The OpenAI client/OMP still supplies the real external provider credential.

S remains the existing SDK's cumulative logical state reads plus writes. Repeated
accesses count; object JSON and session files are included. MCP Sessions retain
state between calls: S is not actual object-storage traffic. FaaS restore/save
semantics are a separate experiment and are not measured in this pilot.

Historical e3 and Retail/PaperSearch pilot artifacts retain their original timing
definitions. Some historical decision timers include retry backoff; do not rename
or pool them as exact measurements of this new D. New figures use `D_api_s` from
the uniform HTTP relay.

Run the new predeclared experiment with:

```sh
.venv/bin/python -m experiments.e3.factorial_selection run
.venv/bin/python -m experiments.e3.analyze_factorial_selection
```

The plan pins source hashes, task inputs, upstream MCPMark commit, model IDs,
provider routing, and package versions. Existing observation receipts are never
overwritten; all failures remain in the dataset. Two tasks per workload provide
selection/compatibility evidence, not reliable distribution widths or separation
confidence. Selected MoE tiers are 35B/3B active, 397B/17B active, and 1.6T/49B
active. Both total and active parameter counts increase; actual API durations
still depend on provider serving, generated tokens and the task's chosen actions.
