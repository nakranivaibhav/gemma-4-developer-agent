"""training/verl_ext/env/or_passthrough.py: the harness's vLLM request maps to an OpenRouter request without touching
the prompt, tools or sampling, and the reply comes back in vLLM's shape. No test calls the network."""
import argparse
import copy

from training.verl_ext.env import or_passthrough as p

ARGS = argparse.Namespace(model="google/gemma-4-31b-it", quant="fp4", providers=["CoreWeave"], strict=False)
REQ = {"model": "/x/gemma-4-31B", "max_completion_tokens": 8192, "temperature": 0.7, "top_p": 0.95, "top_k": 64.0,
       "chat_template_kwargs": {"enable_thinking": True}, "thinking_token_budget": 4096,
       "return_token_ids": True, "logprobs": True,
       "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                                                          "function": {"name": "f", "arguments": "{}"}}],
                     "reasoning_content": "t", "reasoning": "t"},
                    {"role": "tool", "tool_call_id": "c1", "content": "{}"}],
       "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}


def test_request_keeps_prompt_tools_and_sampling():
    out = p.to_openrouter(copy.deepcopy(REQ), ARGS)
    assert out["model"] == "google/gemma-4-31b-it" and out["max_tokens"] == 8192
    assert (out["temperature"], out["top_p"], out["top_k"]) == (0.7, 0.95, 64) and isinstance(out["top_k"], int)
    assert out["tools"] == REQ["tools"]
    assert [m["role"] for m in out["messages"]] == ["system", "user", "assistant", "tool"]
    assert out["messages"][2]["reasoning"] == "t" and "reasoning_content" not in out["messages"][2]
    assert out["messages"][3] == REQ["messages"][3]


def test_request_drops_vllm_only_fields_and_pins_the_quantization():
    out = p.to_openrouter(copy.deepcopy(REQ), ARGS)
    for k in ("return_token_ids", "logprobs", "chat_template_kwargs", "thinking_token_budget", "max_completion_tokens"):
        assert k not in out
    assert out["reasoning"] == {"enabled": True, "max_tokens": 4096}
    assert out["provider"] == {"allow_fallbacks": True, "require_parameters": True, "quantizations": ["fp4"],
                               "order": ["CoreWeave"]}
    off = p.to_openrouter({**copy.deepcopy(REQ), "chat_template_kwargs": {"enable_thinking": False}}, ARGS)
    assert off["reasoning"] == {"enabled": False}
    strict = p.to_openrouter(copy.deepcopy(REQ), argparse.Namespace(**{**vars(ARGS), "strict": True}))
    assert strict["provider"]["allow_fallbacks"] is False


def test_reply_comes_back_in_vllm_shape():
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    resp = {"model": "google/gemma-4-31b-it", "provider": "CoreWeave",
            "usage": {"prompt_tokens": 9, "completion_tokens": 3},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": None, "reasoning": "t",
                                                              "reasoning_details": [{"x": 1}], "tool_calls": [call]}}]}
    d = p.from_openrouter(resp, "/x/gemma-4-31B")
    m = d["choices"][0]["message"]
    assert d["model"] == "/x/gemma-4-31B" and d["model_openrouter"] == "google/gemma-4-31b-it"
    assert d["choices"][0]["finish_reason"] == "tool_calls"
    assert m["reasoning_content"] == "t" and "reasoning_details" not in m and m["content"] is None
    assert d["usage"] == {"prompt_tokens": 9, "completion_tokens": 3}
    text = p.from_openrouter({"choices": [{"finish_reason": "stop",
                                           "message": {"role": "assistant", "content": None}}]}, "m")
    assert text["choices"][0]["message"]["content"] == "" and text["choices"][0]["finish_reason"] == "stop"
