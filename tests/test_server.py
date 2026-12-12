"""Serving on a CPU: text deltas, the HTTP contract, and both sides of the queue and the pipe."""

import asyncio
import hashlib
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
from nanosgl.media import MediaPrompt
from nanosgl.server import (
    ChatCompletionRequest,
    Frontend,
    IncrementalDecoder,
    PromptEncoder,
    _receive,
    create_app,
    launch_server,
    next_reply,
    run_scheduler,
    shell,
    tokenize,
)
from nanosgl.utils import load_tokenizer

EOS = 99
CHAT = [{"role": "user", "content": "hi"}]


def fake_tokenizer(**overrides):
    """Token 5 decodes to "<5>". A raw prompt is [7]; a chat is one token per message."""
    tokenizer = SimpleNamespace(
        encode=lambda text: [7],
        decode=lambda ids: "".join(f"<{i}>" for i in ids),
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
        uid, input_ids, _ = message
        if input_ids is not None:
            self.inbox.append([Output(uid, *fields) for fields in self.script])
            self.frontend.receive()  # The event loop calls this when the pipe is readable.

    def recv(self):
        """The oldest step's outputs, as the pipe would deliver them."""
        return self.inbox.pop(0)


def make_frontend(monkeypatch, *script, tokenizer=None):
    """A Frontend wired to a FakeScheduler that answers every request with ``script``."""
    monkeypatch.setattr("nanosgl.server.load_tokenizer", lambda path: tokenizer or fake_tokenizer())
    scheduler = FakeScheduler(*script)
    scheduler.frontend = Frontend(Config("model"), scheduler, scheduler, workers=[])
    return scheduler.frontend


async def chat(app, connected=True, **body):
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
    return asyncio.run(chat(app, **body))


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


def test_final_token_flushes_text_held_for_an_incomplete_character():
    """A length limit can end the stream inside a character: the last delta still carries it."""
    texts = {(): "", (1,): "ab", (1, 2): "ab cd�"}
    decoder = IncrementalDecoder(SimpleNamespace(decode=lambda ids: texts[tuple(ids)]))
    assert decoder.decode(Output(0, 1)) == "ab"
    assert decoder.decode(Output(0, 2, "length")) == " cd�"


@pytest.mark.parametrize("reason,expected", [("stop", ""), ("length", "<99>")])
def test_only_a_stopping_eos_is_left_out_of_the_text(reason, expected):
    """An EOS that stops the request adds no text. The same token at the length limit does."""
    assert IncrementalDecoder(fake_tokenizer()).decode(Output(0, EOS, reason)) == expected


def test_chat_template_token_ids_are_not_tokenized_twice():
    """A chat goes through its template only: encoding the result again could duplicate BOS."""
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1, 2, 3]
    assert tokenize(tokenizer, CHAT) == [1, 2, 3]
    tokenizer.apply_chat_template.assert_called_once_with(
        CHAT, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    tokenizer.encode.assert_not_called()


@pytest.mark.skipif(not os.getenv("NANOSGL_QWEN_PATH"), reason="requires local Qwen3.8 tokenizer")
def test_pinned_qwen_chat_template():
    """Check Qwen3.8-27B revision 37561816 offline, including Jinja's omitted defaults."""
    tokenizer = load_tokenizer(os.environ["NANOSGL_QWEN_PATH"])
    messages = [{"role": "user", "content": "What is 2+2?"}]
    default = tokenize(tokenizer, messages)
    digest = hashlib.sha256(json.dumps(default, separators=(",", ":")).encode()).hexdigest()
    assert digest == "0f432a0458254032320c9a9d07b93129ada0e907181577f614d9ba8e5890afa3"
    assert default == tokenize(tokenizer, messages, reasoning_effort="xhigh")
    for effort, length in [("low", 47), ("medium", 17), ("xhigh", 59)]:
        ids = tokenize(tokenizer, messages, reasoning_effort=effort)
        assert len(ids) == length and ids[-2:] == [248068, 198]
    disabled = tokenize(tokenizer, messages, enable_thinking=False)
    assert len(disabled) == 19 and disabled[-4:] == [248068, 271, 248069, 271]
    history = [
        {"role": "system", "content": "Answer directly."},
        *messages,
        {"role": "assistant", "content": "4", "reasoning_content": "Add two pairs."},
        {"role": "user", "content": "用中文回答"},
    ]
    for preserve in [True, False]:
        ids = tokenize(tokenizer, history, preserve_thinking=preserve)
        assert ("Add two pairs." in tokenizer.decode(ids)) is preserve


def test_chat_options_and_assistant_reasoning_reach_the_template(monkeypatch):
    """Forward only supplied options. Preserve explicit False and separate history fields."""
    template = Mock(return_value=[1, 5])
    tokenizer = fake_tokenizer(apply_chat_template=template)
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    app = create_app(frontend)
    messages = [
        *CHAT,
        {"role": "assistant", "content": "Hello", "reasoning_content": "Greet them."},
        *CHAT,
    ]
    defaults = {"tokenize": True, "add_generation_prompt": True, "return_dict": False}
    assert post(app, messages=messages, reasoning_effort="low", preserve_thinking=False)[0] == 200
    template.assert_called_once_with(
        messages, **defaults, reasoning_effort="low", preserve_thinking=False
    )
    assert post(app, messages=CHAT, enable_thinking=False, reasoning_effort=None)[0] == 200
    template.assert_called_with(CHAT, **defaults, enable_thinking=False)


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "raw", "enable_thinking": False},
        {"prompt": "raw", "preserve_thinking": True},
        {"messages": CHAT, "enable_thinking": False, "reasoning_effort": "low"},
        {"messages": CHAT, "reasoning_effort": "high"},
        {"messages": [{**CHAT[0], "reasoning_content": "assistant only"}]},
        {"messages": [{**CHAT[0], "image": "photo.jpg"}]},
        {"messages": [{"role": "user", "content": [{"type": "video", "video": "clip"}]}]},
        {"messages": CHAT, "image_url": "photo.jpg"},
        {"messages": [], "prompt": "raw"},
    ],
)
def test_invalid_chat_options_and_media_never_reach_the_scheduler(monkeypatch, body):
    """Reject unsupported options and malformed messages before submitting a request."""
    frontend = make_frontend(monkeypatch, (5, "length"))
    assert post(create_app(frontend), **body)[0] in (400, 422)
    assert not frontend.requests.sent


def test_structured_text_uses_the_existing_template(monkeypatch):
    """Text blocks work on a text-only checkpoint and preserve their exact spacing."""
    template = Mock(return_value=[42])
    tokenizer = fake_tokenizer(apply_chat_template=template)
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    parts = [{"type": "text", "text": s} for s in ("describe ", "this")]
    assert post(create_app(frontend), messages=[{"role": "user", "content": parts}])[0] == 200
    assert template.call_args.args[0] == [{"role": "user", "content": "describe this"}]
    assert frontend.requests.sent[0][1] == [42]


def test_http_forwards_the_prepared_prompt_for_stream_and_whole_reply(monkeypatch):
    """Preserve media order and thinking options through both HTTP response modes."""
    frontend = make_frontend(monkeypatch, (5, "length"))
    app = create_app(frontend)
    processor = frontend.encoder.media = Mock()
    blocks = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
        {"type": "text", "text": "Does the clip match?"},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,Yg=="}},
    ]
    messages = [{"role": "user", "content": blocks}]
    for stream in (False, True):
        status, body = post(app, messages=messages, stream=stream, enable_thinking=False)
        assert status == 200 and b"<5>" in body
        assert processor.prepare.call_args.args == (messages,)
        assert processor.prepare.call_args.kwargs["enable_thinking"] is False
        assert frontend.requests.sent[-1][1] is processor.prepare.return_value
    # A corrupt video must fail before SSE sends HTTP 200 and starts its first event.
    processor.prepare.side_effect = ValueError("invalid MP4")
    assert post(app, messages=messages, stream=True)[0] == 400
    assert len(frontend.requests.sent) == 2


@pytest.mark.parametrize("stream", [False, True])
def test_processor_failures_reach_the_server_error_handler(monkeypatch, stream):
    """FastAPI sends 500 and reraises unexpected failures before any stream starts."""
    frontend = make_frontend(monkeypatch, (5, "length"))
    processor = frontend.encoder.media = Mock()
    processor.prepare.side_effect = RuntimeError("processor bug")
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}
    messages = [{"role": "user", "content": [image]}]
    app = create_app(frontend)
    with pytest.raises(RuntimeError, match="processor bug"):
        post(app, messages=messages, stream=stream)
    assert not frontend.requests.sent
    assert post(app, prompt="hi")[0] == 200


def small_media():
    """One page for positions and three for the storage behind a one-byte slice."""
    pixels = torch.zeros(8193, dtype=torch.uint8)[:1]
    return MediaPrompt([42], torch.zeros(3, 1), 0, {"pixel_values": pixels})


@pytest.mark.parametrize("stream", [False, True])
def test_queue_reserves_shared_bytes_before_http_success(monkeypatch, stream):
    """One prompt fits. A second can enter as soon as the first releases its pixels."""
    frontend = make_frontend(monkeypatch, (5,))
    app = create_app(frontend)
    scheduler = frontend.requests
    submitted = asyncio.Event()
    space = SimpleNamespace(f_frsize=4096, f_blocks=8, f_bavail=8)
    monkeypatch.setattr("nanosgl.server.os.statvfs", lambda path: space)
    frontend.encoder.encode = lambda prompt, **kw: small_media() if prompt == "image" else [7]
    put = scheduler.put

    def enqueue(message):
        put(message)
        submitted.set()

    scheduler.put = enqueue

    async def check():
        first = asyncio.create_task(chat(app, prompt="image", stream=stream))
        await submitted.wait()
        uid, prompt, _ = scheduler.sent.pop()
        assert prompt.positions.is_shared() and prompt.inputs["pixel_values"].is_shared()
        space.f_bavail -= 4
        scheduler.script = [(6, "length")]
        status, body = await chat(app, prompt="image", stream=stream)
        assert status == 503 and b"shared memory" in body
        assert not scheduler.sent
        assert (await chat(app, prompt="text"))[0] == 200

        # Simulate the scheduler dropping its last reference after prefill.
        pixels = weakref.ref(prompt.inputs["pixel_values"])
        del prompt
        assert pixels() is None and not first.done()
        space.f_bavail += 4
        assert (await chat(app, prompt="image", stream=stream))[0] == 200
        scheduler.inbox.append([Output(uid, 6, "length")])
        frontend.receive()
        assert (await first)[0] == 200

    asyncio.run(asyncio.wait_for(check(), timeout=5))
    assert not frontend.pending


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
    frontend.encoder.media = Mock()
    status, _ = post(create_app(frontend), messages=[{"role": "user", "content": [block]}])
    assert status == 422
    frontend.encoder.media.prepare.assert_not_called()
    assert not frontend.requests.sent


def test_stream_and_whole_reply_keep_generated_thinking_markers(monkeypatch):
    """Clients receive the same raw output even when the closing marker spans deltas."""
    pieces = ["note", "</thi", "nk>", "\n\nanswer"]
    tokenizer = fake_tokenizer(decode=lambda ids: "".join(pieces[i] for i in ids))
    frontend = make_frontend(monkeypatch, (0,), (1,), (2,), (3, "length"), tokenizer=tokenizer)
    app = create_app(frontend)
    _, whole = post(app, messages=CHAT)
    _, stream = post(app, messages=CHAT, stream=True)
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
    assert post(app, messages=CHAT, model="/snapshot")[0] == 404
    status, body = post(app, messages=CHAT)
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
    "settings",
    [
        {"max_tokens": 0},
        {"prompt": ""},
        {"messages": CHAT},  # With the prompt: only one of the two could be answered.
        {"n": 2},
        {"stop": ["END"]},
        {"tools": []},
        {"presence_penalty": 1},
        {"frequency_penalty": 1},
    ],
)
def test_api_rejects_settings_it_cannot_honor(settings):
    """A setting the engine cannot run is a validation error, never a silently ignored field."""
    with pytest.raises(ValueError):
        ChatCompletionRequest(**{"model": "test", "prompt": "hello", **settings})


def test_a_request_streams_until_its_finish_reason_then_releases_its_state(monkeypatch):
    """generate yields (delta, finish reason) up to the last token, then forgets the request."""
    frontend = make_frontend(monkeypatch, (5,), (6, "length"))
    params = SamplingParams(max_tokens=2)

    async def check():
        """Collect the whole stream on an event loop."""
        deltas = [delta async for delta in frontend.generate(7, [1, 2], params)]
        assert deltas == [("<5>", None), ("<6>", "length")]

    asyncio.run(check())
    assert frontend.requests.sent == [(7, [1, 2], params)]  # A finished request needs no abort.
    assert frontend.pending == {}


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
    assert frontend.pending == {} and frontend.requests.sent[-1] == (7, None, None)
    frontend.replies.inbox.append([Output(7, 6)])
    frontend.receive()  # A token that was already on its way is dropped.


@pytest.mark.parametrize("script", [[], [(5,)]], ids=["before-first-token", "during-decode"])
def test_a_client_that_leaves_before_its_whole_reply_aborts_it_too(monkeypatch, script):
    """The server aborts a whole reply on disconnect, even before the first token."""
    frontend = make_frontend(monkeypatch, *script)
    leaving = chat(create_app(frontend), connected=False, prompt="hi")
    asyncio.run(asyncio.wait_for(leaving, timeout=1))  # Unaborted, it would wait forever.
    assert frontend.pending == {} and frontend.requests.sent[-1] == (0, None, None)


def test_chat_completion_returns_the_whole_reply(monkeypatch):
    """A whole reply joins the text, reports the finish reason, and submits the template's IDs."""
    frontend = make_frontend(monkeypatch, (5,), (6,), (EOS, "stop"))
    status, body = post(create_app(frontend), messages=CHAT, max_tokens=8, temperature=0)
    assert status == 200
    assert json.loads(body)["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": "<5><6>"}, "finish_reason": "stop"}
    ]
    assert frontend.requests.sent == [(0, [0], SamplingParams(temperature=0, max_tokens=8))]


def test_streaming_sends_one_event_per_token_and_then_done(monkeypatch):
    """A stream is one SSE chunk per token, the role in the first only, and then [DONE]."""
    frontend = make_frontend(monkeypatch, (5,), (6, "length"))
    status, body = post(create_app(frontend), prompt="hi", stream=True)
    *events, done, _ = body.decode().split("\n\n")
    choices = [json.loads(event.removeprefix("data: "))["choices"][0] for event in events]
    assert status == 200 and done == "data: [DONE]"
    assert [c["delta"] for c in choices] == [{"content": "<5>", "role": "assistant"}, {"content": "<6>"}]  # fmt: skip
    assert [c["finish_reason"] for c in choices] == [None, "length"]
    assert frontend.pending == {}


@pytest.mark.parametrize("error", [ValueError, TemplateError])
def test_a_request_that_cannot_be_tokenized_fails_alone(monkeypatch, error):
    """A wrong model is 404 and a template error 400: neither reaches the scheduler or stops it."""
    tokenizer = fake_tokenizer(apply_chat_template=Mock(side_effect=error("invalid roles")))
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    app = create_app(frontend)
    assert post(app, model="another-model", prompt="hi")[0] == 404
    status, body = post(app, messages=CHAT)
    assert status == 400 and b"invalid roles" in body
    assert frontend.requests.sent == []  # Neither request reached the scheduler.
    assert post(app, prompt="hi")[0] == 200  # And the server keeps serving.


def test_a_burst_of_streams_reaches_the_scheduler_one_request_at_a_time(monkeypatch):
    """Tokenize and submit alternate, request by request.

    Tokenizing blocks the event loop. Back to back, a burst would reach the scheduler
    only after its last prompt was tokenized, and no running stream would get a token.
    """
    events = []
    tokenizer = fake_tokenizer(encode=lambda text: events.append("tokenize") or [7])
    frontend = make_frontend(monkeypatch, (5, "length"), tokenizer=tokenizer)
    put = frontend.requests.put
    frontend.requests.put = lambda message: events.append("put") or put(message)
    app = create_app(frontend)

    async def burst():
        """Three streamed requests at once."""
        return await asyncio.gather(*(chat(app, prompt="hi", stream=True) for _ in range(3)))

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
    assert frontend.pending == {} and len(frontend.requests.sent) == 1  # Nothing is left to abort.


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
    frontend.replies, scheduler_end = multiprocessing.Pipe(duplex=False)
    frontend.workers, leave = [Mock(is_alive=lambda: False)], Mock()
    monkeypatch.setattr("nanosgl.server.os._exit", leave)
    app = create_app(frontend)

    async def serve():
        """Enter the lifespan as uvicorn does, and wait for one output to come through the pipe."""
        async with app.router.lifespan_context(app):  # What uvicorn runs at startup.
            frontend.pending[3] = arrived = asyncio.Queue()
            scheduler_end.send([Output(3, 5)])
            assert await asyncio.wait_for(arrived.get(), timeout=2) == Output(3, 5)

    asyncio.run(serve())
    leave.assert_called_once_with(1)  # The dead scheduler was noticed without a request.


def test_an_idle_scheduler_wakes_every_second(monkeypatch):
    """An idle rank 0 waits one second at most for a request; a busy one does not wait.

    Other ranks wait in a Gloo broadcast. If rank 0 slept until a request came,
    that broadcast would time out and an idle multi-GPU server would die.
    """
    requests = Mock()
    requests.get.side_effect = requests.get_nowait.side_effect = queue.Empty
    monkeypatch.setattr(torch.distributed, "broadcast", Mock())
    assert _receive(requests, "gloo group", idle=True) == []
    assert requests.get.call_args_list == [call(timeout=1)] and torch.distributed.broadcast.called
    assert _receive(requests, None, idle=False) == []  # A busy scheduler does not wait at all.
    assert requests.get.call_count == 1


@pytest.mark.parametrize("pipeline", [False, True], ids=["tp", "pp"])
def test_every_rank_receives_the_same_requests(monkeypatch, pipeline):
    """Only the ranks that run the vision encoder need image and video patches."""
    media = small_media()
    media.inputs["pixel_values_videos"] = torch.ones(2, 3)
    media.delta = -3
    params = SamplingParams()
    requests = [(0, [1, 2], params), (1, None, None), (2, media, params), None]
    inbox, wire = queue.Queue(), {}
    for request in requests:
        inbox.put(request)
    monkeypatch.setattr(
        torch.distributed, "broadcast", lambda count, src, group: wire.update(count=int(count))
    )
    monkeypatch.setattr(
        torch.distributed,
        "broadcast_object_list",
        lambda packet, src, group: wire.update(packet=list(packet)),
    )
    first = _receive(inbox, "gloo group", idle=False, pipeline=pipeline)
    assert first == requests and first[2][1] is media
    assert set(media.inputs) == {"pixel_values", "pixel_values_videos"}
    monkeypatch.setattr(
        torch.distributed, "broadcast", lambda count, src, group: count.fill_(wire["count"])
    )
    monkeypatch.setattr(
        torch.distributed,
        "broadcast_object_list",
        lambda packet, src, group: packet.__setitem__(slice(None), wire["packet"]),
    )
    later = _receive(None, "gloo group", idle=False, pipeline=pipeline)
    assert later[:2] == requests[:2] and later[3:] == [None]
    uid, prompt, sampling = later[2]
    assert uid == 2 and sampling == params
    assert prompt.input_ids == media.input_ids and prompt.delta == -3
    assert torch.equal(prompt.positions, media.positions)
    assert prompt.inputs == ({} if pipeline else media.inputs)


def test_scheduler_process_turns_messages_into_submits_aborts_and_outputs(monkeypatch):
    """run_scheduler turns queue messages into submit, abort and shutdown, and sends outputs.

    It also ignores stop signals, survives a closed pipe, and exits once its parent is gone.
    """
    calls = []

    class FakeScheduler:
        """A scheduler that records its calls, and has the stop message queued at its last step."""

        idle = False
        engine = SimpleNamespace(cpu_group=None)

        def __init__(self, config):
            """Two scripted steps: one output, then none."""
            self.steps = [[Output(0, 5)], []]

        def submit(self, *request):
            """Record a submitted request."""
            calls.append(("submit", *request))

        def abort(self, uid):
            """Record an abort."""
            calls.append(("abort", uid))

        def step(self):
            """Return the next scripted outputs. On the last step, queue the stop message."""
            if len(self.steps) == 1:
                requests.put(None)  # The frontend stops the schedulers when it exits.
            return self.steps.pop(0)

        def shutdown(self):
            """Record the shutdown."""
            calls.append(("shutdown",))

    frontend = Mock()  # The scheduler's parent process.
    monkeypatch.setattr("nanosgl.scheduler.Scheduler", FakeScheduler)
    monkeypatch.setattr("nanosgl.server.signal.signal", ignore := Mock())
    monkeypatch.setattr("nanosgl.server.mp.parent_process", lambda: frontend)
    requests = queue.Queue()
    replies, replies_writer = multiprocessing.Pipe(duplex=False)
    params = SamplingParams(temperature=0.5)
    requests.put((0, [1, 2], params))
    requests.put((0, None, None))
    run_scheduler(Config("unused"), requests, replies_writer)
    assert calls == [("submit", 0, [1, 2], params), ("abort", 0), ("shutdown",)]
    assert replies.recv() == "ready" and replies.recv() == [Output(0, 5)]
    assert not replies.poll()  # A step without outputs sends nothing.
    # Signals to the whole process group stop the frontend, which then stops the schedulers.
    ignored = [call(signum, signal.SIG_IGN) for signum in (signal.SIGINT, signal.SIGTERM)]
    assert ignore.call_args_list == ignored
    closed = Mock(send=Mock(side_effect=[None, BrokenPipeError]))  # After "ready".
    run_scheduler(Config("unused"), requests, closed)  # A frontend that reads no more ...
    assert calls[3:] == [("shutdown",)]  # ... does not keep rank 0 from its stop message.
    frontend.is_alive.return_value = False  # Killed outright, it sent no stop message.
    run_scheduler(Config("unused"), requests, replies_writer)  # An orphan would keep its GPU.
    assert replies.recv() == "ready" and not replies.poll() and len(calls) == 4


def test_scheduler_loop_does_not_keep_the_last_media_alive(monkeypatch):
    """When the scheduler releases a prompt, an idle worker must give back its storage."""
    requests = queue.Queue()
    prompt = small_media()
    pixels = weakref.ref(prompt.inputs["pixel_values"])
    requests.put((0, prompt, SamplingParams()))
    del prompt

    def step():
        assert pixels() is None
        requests.put(None)

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(cpu_group=None),
        idle=False,
        submit=lambda *args: None,
        step=step,
        shutdown=lambda: None,
    )
    monkeypatch.setattr("nanosgl.scheduler.Scheduler", lambda config: scheduler)
    monkeypatch.setattr("nanosgl.server.signal.signal", Mock())
    monkeypatch.setattr("nanosgl.server.mp.parent_process", Mock())
    run_scheduler(Config("unused"), requests, None)


def test_shell_keeps_the_conversation_and_forgets_a_turn_that_failed(monkeypatch, capsys):
    """Each turn sends the whole history. A failed turn is dropped from it; /reset clears it."""
    typed = iter(["hi", "a very long message", "next", "/reset", "again", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    chats = []

    def apply_chat_template(chat, **kwargs):
        """Record the contents of each chat that is tokenized."""
        chats.append([message["content"] for message in chat])
        return [1]

    tokenizer = fake_tokenizer(apply_chat_template=apply_chat_template)
    monkeypatch.setattr("nanosgl.server.load_tokenizer", lambda path: tokenizer)
    steps = [
        [Output(0, 5)],
        [Output(0, 6, "length")],
        [Output(1, None, error="over the context limit")],
        [Output(2, EOS, "stop")],
        [Output(4, 7, "length")],
    ]
    requests, replies = Mock(), Mock(recv=lambda: steps.pop(0))
    shell(Config("model"), requests, replies, workers=[])
    assert chats == [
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
    typed = iter(["hi", "next", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    chats = []

    def template(history, **kwargs):
        """Record a snapshot before the shell appends its next reply."""
        chats.append((list(history), kwargs))
        return [0, *range(3, 3 + len(marker))]

    pieces = {
        0: "assistant\n",
        1: "note</thi" if closed else "no",
        2: "nk>answer" if closed else "te",
    }
    pieces.update(enumerate(marker, start=3))
    tokenizer = fake_tokenizer(
        apply_chat_template=template, decode=lambda ids: "".join(pieces[i] for i in ids)
    )
    monkeypatch.setattr("nanosgl.server.load_tokenizer", lambda path: tokenizer)
    steps = [[Output(0, 1)], [Output(0, 2, "length")], [Output(1, EOS, "stop")]]
    config = Config("model", shell=True, reasoning_effort="medium", preserve_thinking=False)
    shell(config, Mock(), Mock(recv=lambda: steps.pop(0)), workers=[])
    history, options = chats[1]
    if closed:
        assert history[1] == {"role": "assistant", "content": "answer", "reasoning_content": "note"}
    else:
        assert history[1] == {"role": "assistant", "content": "note"}
    assert options["reasoning_effort"] == "medium" and options["preserve_thinking"] is False
    assert "enable_thinking" not in options


def test_shell_attachments_are_local_and_follow_the_conversation(monkeypatch, capsys):
    """Failed attachments are forgotten, successful ones stay until /reset."""
    typed = iter(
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
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    monkeypatch.setattr("nanosgl.server.load_tokenizer", lambda path: fake_tokenizer())
    prepared = SimpleNamespace(input_ids=[42])
    histories = []

    def prepare(messages, **options):
        """Record history before the shell appends new messages."""
        histories.append(list(messages))
        if len(histories) == 1:
            raise ValueError("bad image")
        assert options["enable_thinking"] is False
        return prepared

    monkeypatch.setattr(PromptEncoder, "media", SimpleNamespace(prepare=prepare))
    requests = Mock()
    replies = Mock(recv=lambda: [Output(0, 5, "length")])
    shell(Config("model", shell=True, enable_thinking=False), requests, replies, workers=[])
    out = capsys.readouterr().out
    assert "Usage" in out and "bad image" in out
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
    assert [c.args[0][1] for c in requests.put.call_args_list] == [prepared, prepared, [0]]


def test_waiting_for_a_reply_ends_when_a_scheduler_has_died(monkeypatch):
    """next_reply raises EOFError once a worker is dead, in the shell too, and reads nothing.

    With TP or PP, rank 0 can wait forever for a rank that is gone, and never reply.
    """
    silent = Mock(poll=Mock(side_effect=[False, False, AssertionError("It kept waiting")]))
    workers = [Mock(is_alive=lambda: True), Mock(is_alive=lambda: False)]
    with pytest.raises(EOFError):
        next_reply(silent, workers)
    monkeypatch.setattr("builtins.input", lambda prompt: "hi")
    monkeypatch.setattr("nanosgl.server.load_tokenizer", lambda path: fake_tokenizer())
    with pytest.raises(EOFError):  # The shell waits for its reply the same way.
        shell(Config("model"), Mock(), silent, workers)
    silent.recv.assert_not_called()


@pytest.mark.parametrize("when", ["loading", "serving", "leaving"])
def test_a_stop_signal_interrupts_the_server_once(monkeypatch, when):
    """The first Ctrl-C or SIGTERM starts the one cleanup. A second copy changes nothing.

    The first signal arrives while the model loads, while uvicorn serves, or when the
    server leaves already. `uv run` forwards a second copy.
    """
    events, handlers = [], {}

    def signalled(first=False):
        """Deliver Ctrl-C and SIGTERM to the installed handlers, as the operating system does."""
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum](signum, None)
        assert not first, "The first signal must interrupt"

    def poll(timeout):
        """The pipe's poll, where next_reply waits for "ready" and notices a dead scheduler."""
        events.append("poll")
        return when != "loading" or signalled(first=True)

    replies = Mock(poll=poll, recv=lambda: "ready", close=lambda: events.append("close"))
    stuck = Mock(is_alive=lambda: True)  # A scheduler that outlives the wait.
    stuck.join = lambda timeout: signalled() or events.append("join")
    stuck.kill = lambda: signalled() or events.append("kill")
    context = Mock(Pipe=lambda duplex: (replies, Mock()), Process=Mock(return_value=stuck))
    context.Queue = lambda: Mock(put=events.append)
    serve = Mock(side_effect=lambda app, **kwargs: when == "serving" and signalled(first=True))
    monkeypatch.setattr("nanosgl.server.mp.get_context", lambda method: context)
    monkeypatch.setattr("nanosgl.server.download_hf_weight", resolve := Mock(return_value="/local"))
    monkeypatch.setattr("nanosgl.server.signal.signal", handlers.__setitem__)
    monkeypatch.setattr("nanosgl.server.Frontend", Mock())
    monkeypatch.setattr("nanosgl.server.uvicorn.run", serve)
    monkeypatch.setattr("sys.argv", ["nanosgl", "--model", "model"])
    try:
        launch_server()  # A stop signal is no error.
    except KeyboardInterrupt:
        pytest.fail("A second signal interrupted the cleanup")
    # The pipe closes before the stop message: rank 0 may be waiting to write into it.
    asked = [] if when == "loading" else ["close", None, "join"]
    assert events == ["poll", *asked, "kill"]
    resolve.assert_called_once_with("model")
    worker_config = context.Process.call_args.kwargs["args"][0]
    assert worker_config.model_path == "/local" and worker_config.served_model_name == "model"


def test_shell_flags_leave_thinking_to_the_template_by_default():
    """The shell can disable thinking or select an effort, never both at once."""
    args = ["--model", "model", "--shell"]
    assert parse_args(args).enable_thinking is None
    assert parse_args([*args, "--no-thinking"]).enable_thinking is False
    low = parse_args([*args, "--reasoning-effort", "low", "--no-preserve-thinking"])
    assert low.reasoning_effort == "low" and low.preserve_thinking is False
    with pytest.raises(ValueError, match="reasoning_effort"):
        parse_args([*args, "--no-thinking", "--reasoning-effort", "low"])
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
