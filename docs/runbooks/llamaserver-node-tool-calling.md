# Tool calling on a llama-server node

## Purpose

Configure the inference process to handle OpenAI function tools forwarded by the gateway.

## Prerequisites

- The selected model has a Jinja chat template that renders function definitions, assistant
  tool calls, and `tool` results.
- Jinja is enabled on the serving `llama-server` process with `--jinja`. In router mode this
  applies to the model process launched by the selected preset.

## Procedure

1. Check that the selected model uses its tool-capable template. If the embedded template
   lacks tool support, use a compatible template via `--chat-template-file` in the serving
   process or router preset.
2. Use that model ID through the gateway's `/v1/chat/completions` endpoint. The harness
   supplies the tools, executes returned calls and submits results using the call IDs.
3. If the model and template support parallel calls, the harness can request them with
   `parallel_tool_calls: true`. The gateway forwards the preference to the backend.

## Troubleshooting

- If tool requests fail at the node or return text describing a call, check that Jinja and
  the template are effective for the selected model. A router can use a different template
  for each preset.

## Related

- [llama.cpp function calling documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)
- [Gateway function tool calling contract](../specs/20260711-openai-compatible-api-gateway.md#function-tool-calling)
