# HTTP API

Base URL `http://127.0.0.1:8000`. Standard JSON; streaming responses are server-sent events ending with `data: [DONE]`.

## `GET /health`, `GET /v1/models`

`/health` returns `{"status": "ok", "max_context": N, ...}`. `/v1/models` lists the served model name.

## `POST /v1/chat/completions`

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

Supported fields: `messages` (text, and `image_url` parts when the server runs with `--mmproj`: data URLs, or local files under `--image-root`), `stream`, `stream_options.include_usage`, `max_tokens` /
`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `tools`, `tool_choice` (`auto`, `none`, `required`, or a named function),
`chat_template_kwargs`, `enable_thinking`, `thinking: {"type": "disabled"}`, `reasoning_effort`. `n` must be 1.

The reply carries `reasoning_content` when the model thinks, `tool_calls` (streamed incrementally: the name first, then the arguments), and
`usage` with `prompt_tokens_details.cached_tokens` and `timings` (`prefill_s`, `decode_s`, `tokens_per_second`).

## `POST /v1/completions`

`prompt` is text or a list of token ids; same sampling fields as above. No reasoning or tool parsing.

## Errors

OpenAI-style `{"error": {"message", "type", "code"}}`; `context_length_exceeded` when the prompt does not fit.

## Not available

Anthropic `/v1/messages`, OpenAI `/v1/responses`, JSON-Schema output, bearer-token authentication.
