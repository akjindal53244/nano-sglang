"""Serving on a CPU: text deltas, the HTTP contract, and both sides of the queue and the pipe."""

import asyncio
import json
import multiprocessing
import os
import queue
import signal
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from jinja2 import TemplateError
from nanosgl.config import Config, parse_args
from nanosgl.core import Output, SamplingParams
from nanosgl.media import MediaPrompt, PromptEncoder
from nanosgl.server import (
    ChatCompletionRequest,
    Frontend,
    IncrementalDecoder,
    _receive_scheduler_messages,
    create_app,
    launch_server,
    read_next_reply,
    run_scheduler,
    run_shell,
)
from nanosgl.utils import load_tokenizer

EOS = 99
USER_MESSAGES = [{"role": "user", "content": "hi"}]


def make_tokenizer(**overrides):
    """Token 5 decodes to "<5>". A raw prompt is [7]; a chat is one token per message."""
    tokenizer = SimpleNamespace(
        encode=lambda text: [7],
        decode=lambda ids: "".join(f"<{token_id}>" for token_id in ids),
        apply_chat_template=lambda chat, **kwargs: list(range(len(chat))),
    )
    tokenizer.__dict__.update(overrides)
    return tokenizer


class FakeScheduler:
    """The frontend's request queue and reply pipe. Every request gets the same script."""

    def __init__(self, *script):
        """script: for each output of a request, its (token_id, finish_reason, error) fields."""
        self.script, self.sent, self.inbox = script, [], []

    def put(self, message):
        """Record a message. A new request is answered at once: its whole script, in one step."""
        self.sent.append(message)
        request_id, input_ids, _ = message
        if input_ids is not None:
            self.inbox.append([Output(request_id, *fields) for fields in self.script])
            self.frontend.receive()  # The event loop calls this when the pipe is readable.

    def recv(self):
        """The oldest step's outputs, as the pipe would deliver them."""
        return self.inbox.pop(0)


def make_frontend(monkeypatch, *script, tokenizer=None):
    """A Frontend wired to a FakeScheduler that answers every request with ``script``."""
    monkeypatch.setattr("nanosgl.media.load_tokenizer", lambda path: tokenizer or make_tokenizer())
    scheduler = FakeScheduler(*script)
    scheduler.frontend = Frontend(Config("model"), scheduler, scheduler, workers=[])
    return scheduler.frontend


async def send_chat_request(app, connected=True, **body):
    """Call the chat endpoint without a network. Return (status, response body)."""
    request = [{"type": "http.request", "body": json.dumps({"model": "model", **body}).encode()}]
    sent = []

    async def receive():
        """ASGI receive: the request body once, then a disconnect or an endless wait."""
        if request:
            return request.pop()
        if not connected:
            return {"type": "http.disconnect"}
        await asyncio.Event().wait()  # The client stays connected.

    async def send(message):
        """ASGI send: collect the response messages."""
        sent.append(message)

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    await app(scope, receive, send)
    return sent[0]["status"], b"".join(message.get("body", b"") for message in sent[1:])


def post(app, **body):
    """Run one chat request to completion. Return (status, response body)."""
    return asyncio.run(send_chat_request(app, **body))


def test_text_deltas_add_up_to_the_text_when_tokens_split_characters():
    """Deltas add up to the exact text, and none shows half a character as U+FFFD."""
    text = "naïve café ✓ 你好"
    tokens = list(text.encode())  # One token per byte: most of these characters span several.
    decoder = IncrementalDecoder(
        SimpleNamespace(decode=lambda ids: bytes(ids).decode(errors="replace"))
    )
    deltas = [decoder.decode(Output(0, token)) for token in tokens]
    assert "".join(deltas) == text
    assert "" in deltas and not any("�" in delta for delta in deltas)
    assert decoder.window == list("好".encode())  # Keep only the last complete character.


def test_final_token_flushes_text_held_for_an_incomplete_character():
    """A length limit can end the stream inside a character: the last delta still carries it."""
    texts = {(): "", (1,): "ab", (1, 2): "ab cd�"}
    decoder = IncrementalDecoder(SimpleNamespace(decode=lambda ids: texts[tuple(ids)]))
    assert decoder.decode(Output(0, 1)) == "ab"
    assert decoder.decode(Output(0, 2, "length")) == " cd�"


@pytest.mark.parametrize("reason,expected", [("stop", ""), ("length", "<99>")])
def test_only_a_stopping_eos_is_left_out_of_the_text(reason, expected):
    """An EOS that stops the request adds no text. The same token at the length limit does."""
    assert IncrementalDecoder(make_tokenizer()).decode(Output(0, EOS, reason)) == expected


def test_chat_template_token_ids_are_not_tokenized_twice():
    """A chat goes through its template only: encoding the result again could duplicate BOS."""
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1, 2, 3]
    assert PromptEncoder("unused", tokenizer).encode(USER_MESSAGES) == [1, 2, 3]
    tokenizer.apply_chat_template.assert_called_once_with(
        USER_MESSAGES, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    tokenizer.encode.assert_not_called()


@pytest.mark.skipif(not os.getenv("NANOSGL_QWEN_PATH"), reason="requires local Qwen3.8 tokenizer")
def test_pinned_qwen_chat_template():
    """Check Qwen3.8-27B revision 37561816 offline, including Jinja's omitted defaults."""
    tokenizer = load_tokenizer(os.environ["NANOSGL_QWEN_PATH"])
    encoder = PromptEncoder(os.environ["NANOSGL_QWEN_PATH"], tokenizer)
    messages = [{"role": "user", "content": "What is 2+2?"}]
    default_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    assert default_ids == encoder.encode(messages, reasoning_effort="xhigh")
    for effort, expected_length in [("low", 47), ("medium", 17), ("xhigh", 59)]:
        token_ids = encoder.encode(messages, reasoning_effort=effort)
        assert len(token_ids) == expected_length and token_ids[-2:] == [248068, 198]
        assert token_ids == tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            reasoning_effort=effort,
        )
    assert encoder.encode(messages) == encoder.encode(messages, reasoning_effort="medium")
    non_thinking_ids = encoder.encode(messages, enable_thinking=False)
    assert len(non_thinking_ids) == 19 and non_thinking_ids[-4:] == [248068, 271, 248069, 271]
    assert non_thinking_ids == tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        enable_thinking=False,
    )
    history = [
        {"role": "system", "content": "Answer directly."},
        *messages,
        {"role": "assistant", "content": "4", "reasoning_content": "Add two pairs."},
        {"role": "user", "content": "用中文回答"},
    ]
    for preserve_thinking in [True, False]:
        token_ids = encoder.encode(history, preserve_thinking=preserve_thinking)
        assert ("Add two pairs." in tokenizer.decode(token_ids)) is preserve_thinking


def test_qwen_runtime_thinking_defaults(monkeypatch):
    """HTTP and offline chats use the same defaults for text and attachments."""
    from transformers import Qwen3_5Tokenizer

    tokenizer = Mock(spec=Qwen3_5Tokenizer)
    tokenizer.encode.return_value = [7]
    tokenizer.apply_chat_template.return_value = [1, 5]
    tokenizer.decode.return_value = "ok"
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    app = create_app(frontend)
    defaults = {"enable_thinking": True, "reasoning_effort": "medium"}
    for request_options, expected_options in [
        ({}, defaults),
        ({"chat_template_kwargs": {"enable_thinking": False}}, {"enable_thinking": False}),
        (
            {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "low"},
            {"enable_thinking": True, "reasoning_effort": "low"},
        ),
    ]:
        assert post(app, messages=USER_MESSAGES, **request_options)[0] == 200
        tokenizer.apply_chat_template.assert_called_once_with(
            USER_MESSAGES,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **expected_options,
        )
        tokenizer.apply_chat_template.reset_mock()

    encoder = frontend.encoder
    encoder._encode_media = Mock()
    image = [{"role": "user", "content": [{"type": "image", "image": "photo.jpg"}]}]
    encoder.encode(image)
    encoder._encode_media.assert_called_once_with(image, **defaults)
    encoder.encode(image, enable_thinking=False)
    encoder._encode_media.assert_called_with(image, enable_thinking=False)
    with pytest.raises(ValueError, match="thinking disabled"):
        encoder.encode(image, enable_thinking=False, reasoning_effort="low")
    with pytest.raises(ValueError, match="boolean"):
        encoder.encode(image, enable_thinking="false")
    assert encoder.encode("raw") == [7]
    tokenizer.encode.assert_called_once_with("raw")


def test_chat_options_and_assistant_reasoning_reach_the_template(monkeypatch):
    """Forward only supplied options. Preserve explicit False and separate history fields."""
    template = Mock(return_value=[1, 5])
    tokenizer = make_tokenizer(apply_chat_template=template)
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    app = create_app(frontend)
    messages = [
        *USER_MESSAGES,
        {"role": "assistant", "content": "Hello", "reasoning_content": "Greet them."},
        *USER_MESSAGES,
    ]
    defaults = {"tokenize": True, "add_generation_prompt": True, "return_dict": False}
    assert post(app, messages=messages, reasoning_effort="low", preserve_thinking=False)[0] == 200
    template.assert_called_once_with(
        messages, **defaults, reasoning_effort="low", preserve_thinking=False
    )
    assert post(app, messages=USER_MESSAGES, enable_thinking=False, reasoning_effort=None)[0] == 200
    template.assert_called_with(USER_MESSAGES, **defaults, enable_thinking=False)


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "raw", "enable_thinking": False},
        {"prompt": "raw", "preserve_thinking": True},
        {"messages": USER_MESSAGES, "enable_thinking": False, "reasoning_effort": "low"},
        {"messages": USER_MESSAGES, "enable_thinking": "off"},
        {"messages": USER_MESSAGES, "preserve_thinking": "yes"},
        {"messages": USER_MESSAGES, "chat_template_kwargs": {"preserve_thinking": 1}},
        {"messages": USER_MESSAGES, "chat_template_kwargs": {"enable_thinking": "false"}},
        {"messages": USER_MESSAGES, "chat_template_kwargs": {"unknown": True}},
        {
            "messages": USER_MESSAGES,
            "chat_template_kwargs": {"enable_thinking": False},
            "enable_thinking": True,
        },
        {
            "messages": USER_MESSAGES,
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "medium",
        },
        {"messages": USER_MESSAGES, "reasoning_effort": "high"},
        {"messages": [{**USER_MESSAGES[0], "reasoning_content": "assistant only"}]},
        {"messages": [{**USER_MESSAGES[0], "image": "photo.jpg"}]},
        {"messages": [{"role": "user", "content": [{"type": "video", "video": "clip"}]}]},
        {"messages": USER_MESSAGES, "image_url": "photo.jpg"},
        {"messages": [], "prompt": "raw"},
    ],
)
def test_invalid_chat_options_and_media_never_reach_the_scheduler(monkeypatch, body):
    """Reject unsupported options and malformed messages before submitting a request."""
    frontend = make_frontend(monkeypatch, (5, "length"))
    assert post(create_app(frontend), **body)[0] in (400, 422)
    assert not frontend.request_queue.sent


def test_structured_text_uses_the_existing_template(monkeypatch):
    """Text blocks work on a text-only checkpoint and preserve their exact spacing."""
    template = Mock(return_value=[42])
    tokenizer = make_tokenizer(apply_chat_template=template)
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    parts = [{"type": "text", "text": text} for text in ("describe ", "this")]
    assert post(create_app(frontend), messages=[{"role": "user", "content": parts}])[0] == 200
    assert template.call_args.args[0] == [{"role": "user", "content": "describe this"}]
    assert frontend.request_queue.sent[0][1] == [42]


def test_http_forwards_the_prepared_prompt_for_stream_and_whole_reply(monkeypatch):
    """Preserve media order and thinking options through both HTTP response modes."""
    frontend = make_frontend(monkeypatch, (5, "length"))
    app = create_app(frontend)
    encode_media = frontend.encoder._encode_media = Mock()
    blocks = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
        {"type": "text", "text": "Does the clip match?"},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,Yg=="}},
    ]
    messages = [{"role": "user", "content": blocks}]
    for stream in (False, True):
        status, body = post(app, messages=messages, stream=stream, enable_thinking=False)
        assert status == 200 and b"<5>" in body
        assert encode_media.call_args.args == (messages,)
        assert encode_media.call_args.kwargs["enable_thinking"] is False
        assert frontend.request_queue.sent[-1][1] is encode_media.return_value
    # A corrupt video must fail before SSE sends HTTP 200 and starts its first event.
    encode_media.side_effect = ValueError("invalid MP4")
    assert post(app, messages=messages, stream=True)[0] == 400
    assert len(frontend.request_queue.sent) == 2


@pytest.mark.parametrize("stream", [False, True])
def test_processor_failures_reach_the_server_error_handler(monkeypatch, stream):
    """FastAPI sends 500 and reraises unexpected failures before any stream starts."""
    frontend = make_frontend(monkeypatch, (5, "length"))
    encode_media = frontend.encoder._encode_media = Mock()
    encode_media.side_effect = OverflowError("processor bug")
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}
    messages = [{"role": "user", "content": [image]}]
    app = create_app(frontend)
    with pytest.raises(OverflowError, match="processor bug"):
        post(app, messages=messages, stream=stream)
    assert not frontend.request_queue.sent
    assert post(app, prompt="hi")[0] == 200


def make_media_prompt():
    """One page for positions and three for the storage behind a one-byte slice."""
    pixels = torch.zeros(8193, dtype=torch.uint8)[:1]
    return MediaPrompt([42], torch.zeros(3, 1), 0, {"pixel_values": pixels})


@pytest.mark.parametrize("stream", [False, True])
def test_queue_reserves_shared_bytes_before_http_success(monkeypatch, stream):
    """One prompt fits. A second can enter as soon as the first releases its pixels."""
    frontend = make_frontend(monkeypatch, (5,))
    app = create_app(frontend)
    scheduler = frontend.request_queue
    submitted = asyncio.Event()
    mount_stats = SimpleNamespace(f_frsize=4096, f_blocks=8, f_bavail=8)
    monkeypatch.setattr("nanosgl.server.os.statvfs", lambda path: mount_stats)
    frontend.encoder.encode = lambda prompt, **kwargs: (
        make_media_prompt() if prompt == "image" else [7]
    )
    put = scheduler.put

    def enqueue(message):
        put(message)
        submitted.set()

    scheduler.put = enqueue

    async def check_shared_memory_limit():
        first_request = asyncio.create_task(send_chat_request(app, prompt="image", stream=stream))
        await submitted.wait()
        request_id, prompt, _ = scheduler.sent.pop()
        assert prompt.rotary_positions.is_shared() and prompt.inputs["pixel_values"].is_shared()
        mount_stats.f_bavail -= 4
        scheduler.script = [(6, "length")]
        status, body = await send_chat_request(app, prompt="image", stream=stream)
        assert status == 503 and b"shared memory" in body
        assert not scheduler.sent
        assert (await send_chat_request(app, prompt="text"))[0] == 200

        # Simulate the scheduler dropping its last reference after prefill.
        pixel_reference = weakref.ref(prompt.inputs["pixel_values"])
        del prompt
        assert pixel_reference() is None and not first_request.done()
        mount_stats.f_bavail += 4
        assert (await send_chat_request(app, prompt="image", stream=stream))[0] == 200
        scheduler.inbox.append([Output(request_id, 6, "length")])
        frontend.receive()
        assert (await first_request)[0] == 200

    asyncio.run(asyncio.wait_for(check_shared_memory_limit(), timeout=5))
    assert not frontend.streams


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image_url", "image_url": {"url": "file:///tmp/photo.jpg"}},
        {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
        {"type": "image_url", "image_url": {"url": "data:video/mp4;base64,YQ=="}},
        {"type": "image", "image": "photo.jpg"},
        {"type": "text", "text": "hi", "image": "photo.jpg"},
        {"type": "video_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
    ],
)
def test_http_never_passes_file_or_network_references_to_the_processor(monkeypatch, block):
    """HTTP accepts only explicitly typed inline media, unlike the local shell."""
    frontend = make_frontend(monkeypatch)
    frontend.encoder._encode_media = Mock()
    status, _ = post(create_app(frontend), messages=[{"role": "user", "content": [block]}])
    assert status == 422
    frontend.encoder._encode_media.assert_not_called()
    assert not frontend.request_queue.sent


def test_stream_and_whole_reply_keep_generated_thinking_markers(monkeypatch):
    """Clients receive the same raw output even when the closing marker spans deltas."""
    pieces = ["note", "</thi", "nk>", "\n\nanswer"]
    tokenizer = make_tokenizer(decode=lambda ids: "".join(pieces[token_id] for token_id in ids))
    frontend = make_frontend(monkeypatch, (0,), (1,), (2,), (3, "length"), tokenizer=tokenizer)
    app = create_app(frontend)
    _, whole = post(app, messages=USER_MESSAGES)
    _, stream = post(app, messages=USER_MESSAGES, stream=True)
    *events, _, _ = stream.decode().split("\n\n")
    deltas = [json.loads(event[6:])["choices"][0]["delta"]["content"] for event in events]
    content = json.loads(whole)["choices"][0]["message"]["content"]
    assert content == "".join(deltas) == "".join(pieces)


def test_http_keeps_the_original_model_name_after_snapshot_resolution(monkeypatch):
    """Advertise the requested model ID and keep the local snapshot path private."""
    frontend = make_frontend(monkeypatch, (5, "length"))
    frontend.config = Config("/snapshot", served_model_name="model")
    app = create_app(frontend)
    models = next(route.endpoint for route in app.routes if route.path == "/v1/models")
    assert asyncio.run(models())["data"][0]["id"] == "model"
    assert post(app, messages=USER_MESSAGES, model="/snapshot")[0] == 404
    status, body = post(app, messages=USER_MESSAGES)
    assert status == 200 and json.loads(body)["model"] == "model"


def test_legacy_chat_template_loads_from_a_local_snapshot(monkeypatch, tmp_path):
    """A tokenizer without a template takes it from chat_template.json in the folder, offline."""
    load = Mock(return_value=SimpleNamespace(chat_template=None))
    monkeypatch.setattr("nanosgl.utils.AutoTokenizer.from_pretrained", load)
    monkeypatch.setattr("nanosgl.utils.hf_hub_download", Mock(side_effect=AssertionError))
    (tmp_path / "chat_template.json").write_text('{"chat_template": "{{ messages }}"}')
    assert load_tokenizer(str(tmp_path)).chat_template == "{{ messages }}"
    # Space clean-up changes text after the fact, so streamed pieces would lose letters.
    load.assert_called_once_with(str(tmp_path), clean_up_tokenization_spaces=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("temperature", -1),
        ("temperature", float("nan")),
        ("temperature", float("inf")),
        ("temperature", 1e41),  # Finite in Python but infinite in the sampler.
        ("top_k", -2),
        ("top_p", 0),
        ("top_p", 1.1),
        ("top_p", float("nan")),
    ],
)
def test_http_and_offline_reject_invalid_sampling_values(field, value):
    with pytest.raises(ValueError, match=field):
        SamplingParams(**{field: value})
    with pytest.raises(ValueError, match=field):
        ChatCompletionRequest(model="test", prompt="hello", **{field: value})


@pytest.mark.parametrize(
    "request_fields",
    [
        {"max_tokens": 0},
        {"prompt": ""},
        {"messages": USER_MESSAGES},  # With the prompt: only one of the two could be answered.
        {"n": 2},
        {"stop": ["END"]},
        {"tools": []},
        {"presence_penalty": 1},
        {"frequency_penalty": 1},
    ],
)
def test_api_rejects_settings_it_cannot_honor(request_fields):
    """A setting the engine cannot run is a validation error, never a silently ignored field."""
    with pytest.raises(ValueError):
        ChatCompletionRequest(**{"model": "test", "prompt": "hello", **request_fields})


def test_a_request_streams_until_its_finish_reason_then_releases_its_state(monkeypatch):
    """generate yields (delta, finish reason) up to the last token, then forgets the request."""
    frontend = make_frontend(monkeypatch, (5,), (6, "length"))
    sampling_params = SamplingParams(max_tokens=2)

    async def check():
        """Collect the whole stream on an event loop."""
        deltas = [delta async for delta in frontend.generate(7, [1, 2], sampling_params)]
        assert deltas == [("<5>", None), ("<6>", "length")]

    asyncio.run(check())
    assert frontend.request_queue.sent == [
        (7, [1, 2], sampling_params)
    ]  # A finished request needs no abort.
    assert frontend.streams == {}


def test_a_client_that_leaves_aborts_its_request(monkeypatch):
    """Cancelling a stream mid-reply sends the abort, and a late token finds nobody waiting."""
    frontend = make_frontend(monkeypatch, (5,))  # One token arrives; the request is still running.

    async def check():
        """Read one delta, then cancel the wait for the next, as a disconnect does."""
        stream = frontend.generate(7, [1, 2], SamplingParams())
        assert await anext(stream) == ("<5>", None)
        waiting = asyncio.ensure_future(anext(stream))
        await asyncio.sleep(0)
        waiting.cancel()  # What a disconnect does to a streaming response.
        with pytest.raises(asyncio.CancelledError):
            await waiting

    asyncio.run(check())
    assert frontend.streams == {} and frontend.request_queue.sent[-1] == (7, None, None)
    frontend.reply_pipe.inbox.append([Output(7, 6)])
    frontend.receive()  # A token that was already on its way is dropped.


@pytest.mark.parametrize("script", [[], [(5,)]], ids=["before-first-token", "during-decode"])
def test_a_client_that_leaves_before_its_whole_reply_aborts_it_too(monkeypatch, script):
    """The server aborts a whole reply on disconnect, even before the first token."""
    frontend = make_frontend(monkeypatch, *script)
    leaving = send_chat_request(create_app(frontend), connected=False, prompt="hi")
    asyncio.run(asyncio.wait_for(leaving, timeout=1))  # Unaborted, it would wait forever.
    assert frontend.streams == {} and frontend.request_queue.sent[-1] == (0, None, None)


def test_chat_completion_returns_the_whole_reply(monkeypatch):
    """A whole reply joins the text, reports the finish reason, and submits the template's IDs."""
    frontend = make_frontend(monkeypatch, (5,), (6,), (EOS, "stop"))
    status, body = post(create_app(frontend), messages=USER_MESSAGES, max_tokens=8, temperature=0)
    assert status == 200
    assert json.loads(body)["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": "<5><6>"}, "finish_reason": "stop"}
    ]
    assert frontend.request_queue.sent == [(0, [0], SamplingParams(temperature=0, max_tokens=8))]


def test_streaming_sends_one_event_per_token_and_then_done(monkeypatch):
    """A stream is one SSE chunk per token, the role in the first only, and then [DONE]."""
    frontend = make_frontend(monkeypatch, (5,), (6, "length"))
    status, body = post(create_app(frontend), prompt="hi", stream=True)
    *events, done, _ = body.decode().split("\n\n")
    choices = [json.loads(event.removeprefix("data: "))["choices"][0] for event in events]
    assert status == 200 and done == "data: [DONE]"
    assert [choice["delta"] for choice in choices] == [{"content": "<5>", "role": "assistant"}, {"content": "<6>"}]  # fmt: skip
    assert [choice["finish_reason"] for choice in choices] == [None, "length"]
    assert frontend.streams == {}


@pytest.mark.parametrize("error", [ValueError, TemplateError])
def test_a_request_that_cannot_be_tokenized_fails_alone(monkeypatch, error):
    """A wrong model is 404 and a template error 400: neither reaches the scheduler or stops it."""
    tokenizer = make_tokenizer(apply_chat_template=Mock(side_effect=error("invalid roles")))
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    app = create_app(frontend)
    assert post(app, model="another-model", prompt="hi")[0] == 404
    status, body = post(app, messages=USER_MESSAGES)
    assert status == 400 and b"invalid roles" in body
    assert frontend.request_queue.sent == []  # Neither request reached the scheduler.
    assert post(app, prompt="hi")[0] == 200  # And the server keeps serving.


def test_a_burst_of_streams_reaches_the_scheduler_one_request_at_a_time(monkeypatch):
    """Tokenize and submit alternate, request by request.

    Tokenizing blocks the event loop. Back to back, a burst would reach the scheduler
    only after its last prompt was tokenized, and no running stream would get a token.
    """
    events = []
    tokenizer = make_tokenizer(encode=lambda text: events.append("tokenize") or [7])
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    put = frontend.request_queue.put
    frontend.request_queue.put = lambda message: events.append("put") or put(message)
    app = create_app(frontend)

    async def burst():
        """Three streamed requests at once."""
        return await asyncio.gather(
            *(send_chat_request(app, prompt="hi", stream=True) for _ in range(3))
        )

    assert [status for status, _ in asyncio.run(burst())] == [200, 200, 200]
    assert events == ["tokenize", "put"] * 3


@pytest.mark.parametrize("stream", [False, True])
def test_a_prompt_the_scheduler_rejects_is_the_clients_error(monkeypatch, stream):
    """A scheduler's error reaches the client: status 400, or an error event inside a stream."""
    frontend = make_frontend(monkeypatch, (None, None, "over the context limit"))
    status, body = post(create_app(frontend), prompt="hi", stream=stream)
    # A stream has already sent its status line when the scheduler replies.
    assert status == (200 if stream else 400)
    assert b"over the context limit" in body and b"<" not in body
    assert (
        frontend.streams == {} and len(frontend.request_queue.sent) == 1
    )  # Nothing is left to abort.


def test_a_dead_scheduler_stops_the_server(monkeypatch):
    """One dead scheduler stops the server: its clients would otherwise wait forever for tokens."""
    monkeypatch.setattr("nanosgl.server.os._exit", Mock(side_effect=SystemExit))
    frontend = make_frontend(monkeypatch)
    frontend.workers = [Mock(is_alive=lambda: True), Mock(is_alive=lambda: False)]
    with pytest.raises(SystemExit):
        asyncio.run(frontend.watch_workers())
    frontend.workers[0].kill.assert_called_once()  # SIGTERM would be ignored.


def test_a_running_server_reads_the_pipe_and_watches_its_schedulers(monkeypatch):
    """The app's lifespan hands pipe outputs to their requests and starts the worker watch."""
    frontend = make_frontend(monkeypatch)
    frontend.reply_pipe, scheduler_end = multiprocessing.Pipe(duplex=False)
    frontend.workers, exit_process = [Mock(is_alive=lambda: False)], Mock()
    monkeypatch.setattr("nanosgl.server.os._exit", exit_process)
    app = create_app(frontend)

    async def serve():
        """Enter the lifespan as uvicorn does, and wait for one output to come through the pipe."""
        async with app.router.lifespan_context(app):  # What uvicorn runs at startup.
            frontend.streams[3] = output_queue = asyncio.Queue()
            scheduler_end.send([Output(3, 5)])
            assert await asyncio.wait_for(output_queue.get(), timeout=2) == Output(3, 5)

    asyncio.run(serve())
    exit_process.assert_called_once_with(1)  # The dead scheduler was noticed without a request.


def test_an_idle_scheduler_wakes_every_second(monkeypatch):
    """An idle rank 0 waits one second at most for a request; a busy one does not wait.

    Other ranks wait in a Gloo broadcast. If rank 0 slept until a request came,
    that broadcast would time out and an idle multi-GPU server would die.
    """
    requests = Mock()
    requests.get.side_effect = requests.get_nowait.side_effect = queue.Empty
    monkeypatch.setattr(torch.distributed, "broadcast", Mock())
    assert _receive_scheduler_messages(requests, "gloo group", idle=True) == []
    assert requests.get.call_args_list == [call(timeout=1)] and torch.distributed.broadcast.called
    assert (
        _receive_scheduler_messages(requests, None, idle=False) == []
    )  # A busy scheduler does not wait at all.
    assert requests.get.call_count == 1


@pytest.mark.parametrize("pipeline", [False, True], ids=["tp", "pp"])
def test_every_rank_receives_the_same_requests(monkeypatch, pipeline):
    """Only the ranks that run the vision encoder need image and video patches."""
    media = make_media_prompt()
    media.inputs["pixel_values_videos"] = torch.ones(2, 3)
    media.rope_delta = -3
    sampling_params = SamplingParams()
    requests = [(0, [1, 2], sampling_params), (1, None, None), (2, media, sampling_params), None]
    inbox = queue.Queue()
    for request in requests:
        inbox.put(request)

    # Record rank zero's two broadcasts, then deliver them to the next rank.
    send_count, send_messages = Mock(), Mock()
    monkeypatch.setattr(torch.distributed, "broadcast", send_count)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", send_messages)
    primary_messages = _receive_scheduler_messages(
        inbox, "gloo group", idle=False, pipeline=pipeline
    )
    assert primary_messages == requests and primary_messages[2][1] is media
    assert set(media.inputs) == {"pixel_values", "pixel_values_videos"}

    def receive_count(count, src, group):
        count.copy_(send_count.call_args.args[0])

    def receive_messages(packet, src, group):
        packet[:] = send_messages.call_args.args[0]

    monkeypatch.setattr(torch.distributed, "broadcast", receive_count)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", receive_messages)
    other_rank_messages = _receive_scheduler_messages(
        None, "gloo group", idle=False, pipeline=pipeline
    )
    assert other_rank_messages[:2] == requests[:2] and other_rank_messages[3:] == [None]
    request_id, prompt, received_params = other_rank_messages[2]
    assert request_id == 2 and received_params == sampling_params
    assert prompt.input_ids == media.input_ids and prompt.rope_delta == -3
    assert torch.equal(prompt.rotary_positions, media.rotary_positions)
    assert prompt.inputs == ({} if pipeline else media.inputs)


@pytest.fixture
def scheduler_worker(monkeypatch):
    """Run the worker loop without loading a model or changing this process's signals."""
    scheduler = Mock(idle=False, engine=SimpleNamespace(cpu_group=None))
    monkeypatch.setattr("nanosgl.scheduler.Scheduler", lambda config: scheduler)
    monkeypatch.setattr(signal, "signal", Mock())
    monkeypatch.setattr(multiprocessing, "parent_process", Mock())
    return scheduler


def test_scheduler_process_turns_messages_into_submits_aborts_and_outputs(scheduler_worker):
    requests = queue.Queue()
    replies, replies_writer = multiprocessing.Pipe(duplex=False)
    sampling_params = SamplingParams(temperature=0.5)
    requests.put((0, [1, 2], sampling_params))
    requests.put((0, None, None))

    def steps():
        yield [Output(0, 5)]
        requests.put(None)  # Stop after one more step without outputs.
        yield []

    scheduler_worker.step.side_effect = steps()
    run_scheduler(Config("unused"), requests, replies_writer)
    assert scheduler_worker.method_calls == [
        call.submit(0, [1, 2], sampling_params),
        call.abort(0),
        call.step(),
        call.step(),
        call.shutdown(),
    ]
    assert replies.recv() == "ready" and replies.recv() == [Output(0, 5)]
    assert not replies.poll()  # A step without outputs sends nothing.
    # Signals to the whole process group stop the frontend, which then stops the schedulers.
    ignored = [call(signum, signal.SIG_IGN) for signum in (signal.SIGINT, signal.SIGTERM)]
    assert signal.signal.call_args_list == ignored


def test_scheduler_reads_the_stop_message_even_after_a_broken_pipe(scheduler_worker):
    requests = queue.Queue()
    replies = Mock()
    replies.send.side_effect = [None, BrokenPipeError]  # Only "ready" succeeds.

    def step():
        requests.put(None)
        return [Output(0, 5)]

    scheduler_worker.step.side_effect = step
    run_scheduler(Config("unused"), requests, replies)
    assert replies.send.call_args_list == [call("ready"), call([Output(0, 5)])]
    scheduler_worker.shutdown.assert_called_once()


def test_scheduler_exits_without_waiting_for_a_dead_parent(scheduler_worker):
    """A killed frontend cannot send a stop message. Its workers must release the GPU."""
    parent = multiprocessing.parent_process()
    parent.is_alive.return_value = False
    scheduler_worker.step.side_effect = AssertionError("Worker kept running after its parent died")
    replies = Mock()
    run_scheduler(Config("unused"), queue.Queue(), replies)
    replies.send.assert_called_once_with("ready")
    assert not scheduler_worker.method_calls


def test_scheduler_loop_does_not_keep_the_last_media_alive(scheduler_worker):
    """When the scheduler releases a prompt, an idle worker must give back its storage."""
    requests = queue.Queue()
    prompt = make_media_prompt()
    pixels = weakref.ref(prompt.inputs["pixel_values"])
    requests.put((0, prompt, SamplingParams()))
    del prompt

    def step():
        assert pixels() is None
        requests.put(None)

    scheduler_worker.submit = lambda *args: None  # Mock would keep a reference in call_args.
    scheduler_worker.step.side_effect = step
    run_scheduler(Config("unused"), requests, None)


def test_shell_keeps_the_conversation_and_forgets_a_turn_that_failed(monkeypatch, capsys):
    """Each turn sends the whole history. A failed turn is dropped from it; /reset clears it."""
    user_inputs = iter(["hi", "a very long message", "next", "/reset", "again", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(user_inputs))
    chat_history = []

    def apply_chat_template(chat, **kwargs):
        """Record the contents of each chat that is tokenized."""
        chat_history.append([message["content"] for message in chat])
        return [1]

    tokenizer = make_tokenizer(apply_chat_template=apply_chat_template)
    monkeypatch.setattr("nanosgl.media.load_tokenizer", lambda path: tokenizer)
    steps = [
        [Output(0, 5)],
        [Output(0, 6, "length")],
        [Output(1, None, error="over the context limit")],
        [Output(2, EOS, "stop")],
        [Output(4, 7, "length")],
    ]
    requests, replies = Mock(), Mock(recv=lambda: steps.pop(0))
    run_shell(Config("model"), requests, replies, workers=[])
    assert chat_history == [
        ["hi"],
        ["hi", "<5><6>", "a very long message"],
        ["hi", "<5><6>", "next"],
        ["again"],
    ]
    assert "<5><6>" in capsys.readouterr().out and not steps


@pytest.mark.parametrize("marker", [["<think>\n"], ["<think>", "\n"], ["<", "think", ">\n"]])
@pytest.mark.parametrize("closed", [False, True])
def test_shell_keeps_qwen_reasoning_separate_for_the_next_turn(monkeypatch, marker, closed):
    """A complete thought can be hidden. A truncated reply must survive the next turn."""
    user_inputs = iter(["hi", "next", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(user_inputs))
    chat_history = []

    def apply_chat_template(history, **kwargs):
        """Record a snapshot before the shell appends its next reply."""
        chat_history.append((list(history), kwargs))
        return [0, *range(3, 3 + len(marker))]

    pieces = {
        0: "assistant\n",
        1: "note</thi" if closed else "no",
        2: "nk>answer" if closed else "te",
    }
    pieces.update(enumerate(marker, start=3))
    tokenizer = make_tokenizer(
        apply_chat_template=apply_chat_template,
        decode=lambda ids: "".join(pieces[token_id] for token_id in ids),
    )
    monkeypatch.setattr("nanosgl.media.load_tokenizer", lambda path: tokenizer)
    steps = [[Output(0, 1)], [Output(0, 2, "length")], [Output(1, EOS, "stop")]]
    config = Config("model", shell=True, reasoning_effort="medium", preserve_thinking=False)
    run_shell(config, Mock(), Mock(recv=lambda: steps.pop(0)), workers=[])
    history, template_options = chat_history[1]
    if closed:
        assert history[1] == {"role": "assistant", "content": "answer", "reasoning_content": "note"}
    else:
        assert history[1] == {"role": "assistant", "content": "note"}
    assert (
        template_options["reasoning_effort"] == "medium"
        and template_options["preserve_thinking"] is False
    )
    assert "enable_thinking" not in template_options


def test_shell_attachments_are_local_and_follow_the_conversation(monkeypatch, capsys):
    """Failed attachments are forgotten, successful ones stay until /reset."""
    user_inputs = iter(
        [
            "/video",
            "/image missing.jpg what?",
            "/video a.mp4 what color?",
            "again",
            "/reset",
            "hi",
            "/exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(user_inputs))
    monkeypatch.setattr("nanosgl.media.load_tokenizer", lambda path: make_tokenizer())
    prepared_prompt = SimpleNamespace(input_ids=[42])
    histories = []

    def prepare(encoder, messages, **options):
        """Record history before the shell appends new messages."""
        histories.append(list(messages))
        if len(histories) == 1:
            raise ValueError("bad image")
        assert options["enable_thinking"] is False
        return prepared_prompt

    monkeypatch.setattr(PromptEncoder, "_encode_media", prepare)
    requests = Mock()
    replies = Mock(recv=lambda: [Output(0, 5, "length")])
    run_shell(Config("model", shell=True, enable_thinking=False), requests, replies, workers=[])
    output_text = capsys.readouterr().out
    assert "Usage" in output_text and "bad image" in output_text
    assert histories[1] == [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": "a.mp4"},
                {"type": "text", "text": "what color?"},
            ],
        }
    ]
    assert histories[2][0] == histories[1][0] and len(histories[2]) == 3
    assert [submission.args[0][1] for submission in requests.put.call_args_list] == [
        prepared_prompt,
        prepared_prompt,
        [0],
    ]


def test_waiting_for_a_reply_ends_when_a_scheduler_has_died(monkeypatch):
    """read_next_reply raises EOFError once a worker is dead, in the shell too, and reads nothing.

    With TP or PP, rank 0 can wait forever for a rank that is gone, and never reply.
    """
    silent = Mock(poll=Mock(side_effect=[False, False, AssertionError("It kept waiting")]))
    workers = [Mock(is_alive=lambda: True), Mock(is_alive=lambda: False)]
    with pytest.raises(EOFError):
        read_next_reply(silent, workers)
    monkeypatch.setattr("builtins.input", lambda prompt: "hi")
    monkeypatch.setattr("nanosgl.media.load_tokenizer", lambda path: make_tokenizer())
    with pytest.raises(EOFError):  # The shell waits for its reply the same way.
        run_shell(Config("model"), Mock(), silent, workers)
    silent.recv.assert_not_called()


@pytest.mark.parametrize("when", ["loading", "serving", "leaving"])
def test_a_stop_signal_interrupts_the_server_once(monkeypatch, when):
    """The first Ctrl-C or SIGTERM starts the one cleanup. A second copy changes nothing.

    The first signal arrives while the model loads, while uvicorn serves, or when the
    server leaves already. `uv run` forwards a second copy.
    """
    events, handlers = [], {}

    def send_stop_signals(first=False):
        """Deliver Ctrl-C and SIGTERM to the installed handlers, as the operating system does."""
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum](signum, None)
        assert not first, "The first signal must interrupt"

    def poll(timeout):
        """The pipe's poll, where read_next_reply waits for "ready" and notices a dead scheduler."""
        events.append("poll")
        return when != "loading" or send_stop_signals(first=True)

    replies = Mock(poll=poll, recv=lambda: "ready", close=lambda: events.append("close"))
    stuck_worker = Mock(is_alive=lambda: True)  # A scheduler that outlives the wait.
    stuck_worker.join = lambda timeout: send_stop_signals() or events.append("join")
    stuck_worker.kill = lambda: send_stop_signals() or events.append("kill")
    context = Mock(Pipe=lambda duplex: (replies, Mock()), Process=Mock(return_value=stuck_worker))
    context.Queue = lambda: Mock(put=events.append)
    serve = Mock(
        side_effect=lambda app, **kwargs: when == "serving" and send_stop_signals(first=True)
    )
    monkeypatch.setattr("nanosgl.server.mp.get_context", lambda method: context)
    monkeypatch.setattr(
        "nanosgl.server.resolve_model_path", resolve_path := Mock(return_value="/local")
    )
    monkeypatch.setattr("nanosgl.server.signal.signal", handlers.__setitem__)
    monkeypatch.setattr("nanosgl.server.Frontend", Mock())
    monkeypatch.setattr("nanosgl.server.uvicorn.run", serve)
    monkeypatch.setattr("sys.argv", ["nanosgl", "--model", "model"])
    try:
        launch_server()  # A stop signal is no error.
    except KeyboardInterrupt:
        pytest.fail("A second signal interrupted the cleanup")
    # The pipe closes before the stop message: rank 0 may be waiting to write into it.
    shutdown_events = [] if when == "loading" else ["close", None, "join"]
    assert events == ["poll", *shutdown_events, "kill"]
    resolve_path.assert_called_once_with("model")
    worker_config = context.Process.call_args.kwargs["args"][0]
    assert worker_config.model_path == "/local" and worker_config.served_model_name == "model"


def test_shell_thinking_flags():
    """Only explicit booleans override the encoder default. A bare flag enables thinking."""
    args = ["--model", "model", "--shell"]
    assert parse_args(args).enable_thinking is None
    assert parse_args([*args, "--enable-thinking"]).enable_thinking is True
    assert parse_args([*args, "--enable-thinking", "true"]).enable_thinking is True
    assert parse_args([*args, "--enable-thinking", "false"]).enable_thinking is False
    low = parse_args([*args, "--reasoning-effort", "low", "--no-preserve-thinking"])
    assert low.reasoning_effort == "low" and low.preserve_thinking is False
    with pytest.raises(ValueError, match="reasoning_effort"):
        parse_args([*args, "--enable-thinking", "false", "--reasoning-effort", "low"])
    with pytest.raises(SystemExit):
        parse_args([*args, "--enable-thinking", "off"])
    with pytest.raises(SystemExit):
        parse_args(["--model", "model", "--enable-thinking"])  # HTTP uses per-request flags.


def test_shell_mode_runs_a_single_request_row():
    """--shell means one request row and at most the size-1 graph. No flag: the engine picks."""
    config = parse_args(["--model", "model", "--shell"])
    assert config.max_running_req == 1 and config.cuda_graph_bs is None
    assert parse_args(
        ["--model", "model", "--shell", "--cuda-graph-max-bs", "4"]
    ).cuda_graph_bs == [1]
    assert parse_args(["--model", "model", "--cuda-graph-max-bs", "0"]).cuda_graph_bs == []
    assert parse_args(["--model", "model"]).cuda_graph_bs is None  # The engine picks the sizes.


@pytest.mark.skipif(not os.getenv("NANOSGL_QWEN_PATH"), reason="requires local Qwen3.8 tokenizer")
@pytest.mark.parametrize("preserve", [True, False])
def test_http_reasoning_round_trip(monkeypatch, preserve):
    tokenizer = load_tokenizer(os.environ["NANOSGL_QWEN_PATH"])
    tokens = tokenizer.encode("Greet them.</think>\n\nHello!", add_special_tokens=False)
    frontend = make_frontend(
        monkeypatch, *((token,) for token in tokens), (EOS, "stop"), tokenizer=tokenizer
    )
    app = create_app(frontend)
    status, body = post(app, messages=USER_MESSAGES)
    assert status == 200
    reply = json.loads(body)["choices"][0]["message"]
    messages = [*USER_MESSAGES, reply, {"role": "user", "name": "Lee", "content": "Again"}]
    options = {"enable_thinking": True, "preserve_thinking": preserve}
    assert post(app, messages=messages, chat_template_kwargs=options)[0] == 200
    expected = tokenizer.apply_chat_template(
        [
            *USER_MESSAGES,
            {"role": "assistant", "reasoning_content": "Greet them.", "content": "\n\nHello!"},
            messages[-1],
        ],
        **options,
        reasoning_effort="medium",
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    assert frontend.request_queue.sent[-1][1] == expected


def test_media_too_large_for_empty_mount_is_not_retryable(monkeypatch):
    frontend = make_frontend(monkeypatch)
    frontend.encoder.encode = lambda *args, **kwargs: make_media_prompt()
    monkeypatch.setattr(
        "nanosgl.server.os.statvfs",
        lambda _: SimpleNamespace(f_frsize=4096, f_blocks=3, f_bavail=3),
    )
    assert post(create_app(frontend), prompt="image")[0] == 413
    assert not frontend.request_queue.sent


def test_http_body_is_bounded_before_json_parsing(monkeypatch):
    monkeypatch.setattr("nanosgl.server.MAX_BODY_BYTES", 50)
    frontend = make_frontend(monkeypatch)
    assert post(create_app(frontend), prompt="x" * 51)[0] == 413
    assert not frontend.request_queue.sent


def test_slow_media_does_not_block_text(monkeypatch):
    from threading import Event

    frontend = make_frontend(monkeypatch)
    started, release = Event(), Event()

    def prepare(prompt, **options):
        if isinstance(prompt, list):
            started.set()
            release.wait(timeout=5)
        return [42]

    frontend.encoder.encode = prepare

    async def check():
        video = [{"role": "user", "content": [{"type": "video_url"}]}]
        task = asyncio.create_task(frontend.prepare(video))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            assert await asyncio.wait_for(frontend.prepare("hi"), timeout=2) == [42]
            assert not task.done()
        finally:
            release.set()
            await task

    asyncio.run(check())
