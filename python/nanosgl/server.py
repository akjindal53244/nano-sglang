"""Serve the engine: an OpenAI-style HTTP API, or a chat in the terminal.

Two kinds of process, joined by a queue and a pipe:

    client <-> frontend (tokenize, detokenize) <-> scheduler, rank 0 <-> other ranks

The frontend is this process. It prepares token IDs and any image or video
patches on the CPU, then turns sampled tokens back into text. Each GPU rank runs
one Scheduler in its own process.

Down the queue go (uid, prompt, sampling_params) to start a request,
(uid, None, None) to abort it, and None to stop the schedulers. Up the pipe come
lists of core.Output, one list per step. The queue is what keeps the two from
waiting on each other: its put returns at once, so the frontend goes on reading
outputs while a busy scheduler has yet to read its requests.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from jinja2 import TemplateError
from nanosgl.config import Config, parse_args
from nanosgl.core import Output, SamplingParams
from nanosgl.distributed import DistributedInfo
from nanosgl.media import MediaPrompt, PromptEncoder
from nanosgl.media import tokenize as tokenize
from nanosgl.utils import align_ceil, download_hf_weight, init_logger, load_tokenizer
from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = init_logger(__name__)
_sharing = threading.Lock()


class MediaQueueFull(Exception):
    """The visual prompt would leave too little shared memory for other work."""


def _prepare_prompt(encoder: PromptEncoder, prompt, **options) -> list[int] | MediaPrompt:
    """Reserve shared storage before the queue's background thread sees the tensors."""
    prepared = encoder.encode(prompt, **options)
    if not isinstance(prepared, MediaPrompt):
        return prepared

    # A cancelled HTTP handler can leave its worker thread running. Keep the
    # check and allocation together so two workers cannot spend the same space.
    with _sharing:
        space = os.statvfs("/dev/shm")
        tensors = [prepared.positions, *prepared.inputs.values()]
        # PyTorch shares the entire backing storage, even for a small view.
        needed = sum(
            align_ceil(t.untyped_storage().nbytes(), space.f_frsize)
            for t in tensors
            if not t.is_shared()
        )
        # Leave one eighth of the mount free for other users. The OS counts
        # these bytes until the last reference disappears, even after an abort.
        available = (space.f_bavail - space.f_blocks // 8) * space.f_frsize
        if needed > available:
            raise MediaQueueFull(
                "Insufficient shared memory for media. Retry later or reduce the input."
            )
        for tensor in tensors:
            tensor.share_memory_()
    return prepared


class IncrementalDecoder:
    """Turn one request's token stream into text deltas.

    Decoding tokens one at a time is wrong: a token can hold part of a UTF-8
    character, and leading spaces depend on the previous token. So decode a small
    overlapping window twice and emit only the text the new token added.
    """

    def __init__(self, tokenizer):
        """Start with no tokens and nothing delivered."""
        self.tokenizer = tokenizer
        self.token_ids: list[int] = []
        self.read_offset = 0  # Tokens whose text has been delivered.
        self.context_start = 0  # Start of the overlap used to decode the next token.

    def decode(self, output: Output) -> str:
        """Add one output's token. Return the text that is now complete, which may be empty."""
        if output.finish_reason != "stop":  # A stopping EOS is not output text.
            self.token_ids.append(output.token_id)
        window = self.token_ids[self.context_start :]
        delivered = self.token_ids[self.context_start : self.read_offset]
        new_text = self.tokenizer.decode(window)[len(self.tokenizer.decode(delivered)) :]
        # U+FFFD means the last token ended inside a character, so wait for the
        # next token. A final token has no successor: flush what we have.
        if new_text and (output.finish_reason or not new_text.endswith("�")):
            self.context_start, self.read_offset = self.read_offset, len(self.token_ids)
            return new_text
        return ""


class Frontend:
    """Start requests on the queue, and hand each output from the pipe to its client."""

    def __init__(self, config: Config, requests, replies, workers: list):
        """Keep the queue to the schedulers and the pipe from them, and load the tokenizer."""
        self.config, self.requests, self.replies, self.workers = config, requests, replies, workers
        self.tokenizer = load_tokenizer(config.model_path)
        self.encoder = PromptEncoder(config.model_path, self.tokenizer)
        self.pending: dict[int, asyncio.Queue[Output]] = {}  # uid -> its client's outputs
        self.uids = itertools.count()
        self.tokenizing = asyncio.Lock()

    async def tokenize(self, prompt: str | list[dict], **options) -> list[int] | MediaPrompt:
        """Prepare one prompt at a time while the event loop keeps serving other streams."""
        async with self.tokenizing:
            await asyncio.sleep(0)  # Submit the previous request before preparing the next.
            return await asyncio.to_thread(_prepare_prompt, self.encoder, prompt, **options)

    def receive(self) -> None:
        """Called by the event loop whenever the scheduler has sent a step's outputs."""
        try:
            outputs = self.replies.recv()
        except EOFError:  # The scheduler died; watch_workers stops the server.
            asyncio.get_running_loop().remove_reader(self.replies.fileno())
            return
        for output in outputs:
            if output.uid in self.pending:  # Otherwise its client has left.
                self.pending[output.uid].put_nowait(output)

    async def generate(self, uid: int, prompt: list[int] | MediaPrompt, params: SamplingParams):
        """Yield (text delta, finish reason) until the request ends. Abort it if the caller leaves."""
        self.pending[uid] = outputs = asyncio.Queue()
        decoder, active = IncrementalDecoder(self.tokenizer), False
        try:
            self.requests.put((uid, prompt, params))
            del prompt  # Only the queue and scheduler need the visual tensors now.
            active = True
            while active:
                output = await outputs.get()
                active = not (output.error or output.finish_reason)
                if output.error:
                    raise ValueError(output.error)
                yield decoder.decode(output), output.finish_reason
        finally:
            del self.pending[uid]
            if active:  # The client left first: a disconnect cancels this generator.
                self.requests.put((uid, None, None))

    async def watch_workers(self) -> None:
        """A dead scheduler never replies. Exit, so that no client waits for it."""
        while all(worker.is_alive() for worker in self.workers):
            await asyncio.sleep(1)
        logger.error("A scheduler process exited; stopping the server")
        for worker in self.workers:
            worker.kill()  # A scheduler ignores SIGTERM.
        os._exit(1)


class ContentPart(BaseModel):
    """HTTP accepts inline data only. Local paths belong to trusted offline clients."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["text", "image_url", "video_url"]
    text: str | None = None
    image_url: dict[str, str] | None = None
    video_url: dict[str, str] | None = None

    @model_validator(mode="after")
    def check_payload(self):
        """Each block has exactly one payload, named by its type."""
        content = getattr(self, self.type)
        if self.model_fields_set != {"type", self.type} or content is None:
            raise ValueError("Content block must contain only type and its matching payload")
        if self.type != "text":
            kind = self.type.removesuffix("_url")
            if set(content) != {"url"} or not content["url"].startswith(f"data:{kind}/"):
                raise ValueError(f"Use an inline {kind} data URI in {self.type}.url")
        return self


class ChatMessage(BaseModel):
    """A chat turn. Only user turns may attach media or provide structured content."""

    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str | list[ContentPart]
    reasoning_content: str | None = None

    @model_validator(mode="after")
    def check_content(self):
        """Validate the role before handing the conversation to the template."""
        if isinstance(self.content, list) and (self.role != "user" or not self.content):
            raise ValueError("Content blocks require a nonempty user turn")
        if self.role != "assistant" and self.reasoning_content is not None:
            raise ValueError("Only assistant messages can include reasoning_content")
        return self


class ChatCompletionRequest(BaseModel):
    """The body of POST /v1/chat/completions: the OpenAI fields this engine implements.

    An unknown field is an error, so an unsupported option is never silently ignored.
    """

    model_config = ConfigDict(extra="forbid")
    model: str
    messages: list[ChatMessage] | None = Field(default=None, min_length=1)
    prompt: str | None = Field(default=None, min_length=1)  # Raw-prompt extension.
    enable_thinking: bool | None = None
    reasoning_effort: Literal["low", "medium", "xhigh"] | None = None
    preserve_thinking: bool | None = None
    # KV for the whole budget is reserved at admission, so keep the default finite.
    max_tokens: int = Field(default=SamplingParams.max_tokens, gt=0)
    temperature: float = Field(default=1.0, ge=0)
    top_k: int = Field(default=-1, ge=-1)
    top_p: float = Field(default=1.0, gt=0, le=1)
    ignore_eos: bool = False
    stream: bool = False
    # Accept neutral SDK defaults; reject settings we cannot implement faithfully.
    n: Literal[1] = 1
    stop: Literal[None] = None
    presence_penalty: Literal[0.0] = 0.0
    frequency_penalty: Literal[0.0] = 0.0

    @model_validator(mode="after")
    def require_input(self):
        """Exactly one of messages and prompt must be given."""
        if bool(self.messages) == bool(self.prompt):
            raise ValueError("Provide either messages or a nonempty prompt")
        return self


async def _sse(stream, uid: int, model: str):
    """Format (text delta, finish reason) pairs as server-sent chat-completion chunks."""

    def event(data: dict) -> bytes:
        """One server-sent event with a JSON payload."""
        return f"data: {json.dumps(data)}\n\n".encode()

    first = True
    try:
        async for text, reason in stream:
            delta = {"content": text}
            if first:
                delta["role"], first = "assistant", False
            yield event(
                {
                    "id": f"chatcmpl-{uid}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                }
            )
    except ValueError as error:
        yield event({"error": {"message": str(error), "type": "invalid_request_error"}})
    yield b"data: [DONE]\n\n"


async def _whole_reply(stream, http: Request) -> tuple[str, str | None]:
    """Collect a nonstreaming reply until it finishes or the client disconnects.

    Starlette watches disconnects for streaming responses. Watch here too, even
    while a request waits in the queue or processes a long prompt.
    """

    async def collect():
        """Join the text deltas and keep the last token's finish reason."""
        text, reason = [], None
        async for delta, reason in stream:
            text.append(delta)
        return "".join(text), reason

    async def disconnected():
        """Wait for the ASGI disconnect event independently of token delivery."""
        while (await http.receive())["type"] != "http.disconnect":
            pass

    reply = asyncio.create_task(collect())
    left = asyncio.create_task(disconnected())
    try:
        await asyncio.wait((reply, left), return_when=asyncio.FIRST_COMPLETED)
        if reply.done():
            return reply.result()
        left.result()  # Propagate any receive error.
        return "", None  # The client is gone.
    finally:
        # Cancelling collect while it waits for a token runs generate's abort.
        reply.cancel()
        left.cancel()
        await asyncio.gather(reply, left, return_exceptions=True)


def create_app(frontend: Frontend) -> FastAPI:
    """The HTTP application: GET /v1/models and POST /v1/chat/completions."""

    @asynccontextmanager
    async def lifespan(_app):
        """While serving: read scheduler outputs on the event loop, and watch the workers."""
        loop = asyncio.get_running_loop()
        loop.add_reader(frontend.replies.fileno(), frontend.receive)
        watcher = asyncio.create_task(frontend.watch_workers())
        yield
        watcher.cancel()
        loop.remove_reader(frontend.replies.fileno())

    app = FastAPI(title="Nano-SGLang", lifespan=lifespan)
    model = frontend.config.served_model_name or frontend.config.model_path

    @app.get("/v1/models")
    async def models():
        """List the one model this server hosts."""
        card = {"id": model, "object": "model", "created": int(time.time()), "owned_by": "nanosgl"}
        return {"object": "list", "data": [card]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest, http: Request):
        """Generate a reply to a chat or to a raw prompt, streamed or whole."""
        if request.model != model:
            raise HTTPException(404, "This server hosts " + model)
        prompt = request.prompt
        if request.messages:
            prompt = [msg.model_dump(exclude_none=True) for msg in request.messages]
        try:
            prepared = await frontend.tokenize(
                prompt,
                enable_thinking=request.enable_thinking,
                reasoning_effort=request.reasoning_effort,
                preserve_thinking=request.preserve_thinking,
            )
        except MediaQueueFull as error:
            raise HTTPException(503, str(error), headers={"Retry-After": "1"}) from error
        except (ValueError, TemplateError) as error:
            # Invalid input is a client error. Let FastAPI report processor failures as 500.
            raise HTTPException(400, f"Could not tokenize input: {error}") from error
        params = SamplingParams(
            request.temperature,
            request.top_k,
            request.top_p,
            request.ignore_eos,
            request.max_tokens,
        )
        uid = next(frontend.uids)
        stream = frontend.generate(uid, prepared, params)
        del prepared
        if request.stream:
            return StreamingResponse(_sse(stream, uid, model), media_type="text/event-stream")
        try:
            text, reason = await _whole_reply(stream, http)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return {
            "id": f"chatcmpl-{uid}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": reason,
                }
            ],
        }

    return app


def next_reply(replies, workers: list):
    """The scheduler's next message. A dead scheduler never sends one, so stop waiting."""
    while not replies.poll(1):
        if not all(worker.is_alive() for worker in workers):
            raise EOFError
    return replies.recv()


def shell(config: Config, requests, replies, workers: list) -> None:
    """Attach a file with /image PATH QUESTION or /video PATH QUESTION. /reset clears history."""
    import readline  # noqa: F401  Line editing and history for input().

    tokenizer = load_tokenizer(config.model_path)
    encoder = PromptEncoder(config.model_path, tokenizer)
    # The temperature that Qwen3 and Llama 3.2 suggest; one conversation can afford long replies.
    params = SamplingParams(temperature=0.6, max_tokens=2048)
    history = []
    for uid in itertools.count():
        try:
            text = input("$ ").strip()
        except EOFError:
            return
        if text == "/exit":
            return
        if text == "/reset":
            history.clear()
            continue
        if not text:
            continue
        command, *args = text.split(maxsplit=2)
        content = text
        if command in ("/image", "/video"):
            if len(args) != 2:
                print(f"Usage: {command} PATH QUESTION")
                continue
            kind = command[1:]
            content = [
                {"type": kind, kind: os.path.expanduser(args[0])},
                {"type": "text", "text": args[1]},
            ]
        history.append({"role": "user", "content": content})
        try:
            prepared = _prepare_prompt(
                encoder,
                history,
                enable_thinking=config.enable_thinking,
                reasoning_effort=config.reasoning_effort,
                preserve_thinking=config.preserve_thinking,
            )
        except (MediaQueueFull, OSError, ValueError, TemplateError) as error:
            print(f"Error: {error}")
            history.pop()
            continue
        ids = prepared if isinstance(prepared, list) else prepared.input_ids
        requests.put((uid, prepared, params))
        del prepared
        decoder, reply, output = IncrementalDecoder(tokenizer), "", None
        while output is None or not (output.finish_reason or output.error):
            (output,) = next_reply(replies, workers)  # One request: one output a step.
            if not output.error:
                delta = decoder.decode(output)
                reply += delta
                print(delta, end="", flush=True)
        if output.error:  # For example, the conversation outgrew the context.
            print(f"Error: {output.error}")
            history.pop()
        else:
            print()
            # Split only a complete thought. If the token budget ran out mid-thought,
            # keep the partial reply visible even when the template drops old reasoning.
            if "</think>" in reply and tokenizer.decode(ids).endswith("<think>\n"):
                reasoning, _, answer = reply.partition("</think>")
                history.append(
                    {"role": "assistant", "content": answer, "reasoning_content": reasoning}
                )
            else:
                history.append({"role": "assistant", "content": reply})


def _pipeline_message(message):
    """Later stages need the token IDs and positions, but only stage zero runs vision."""
    if message is None or not isinstance(message[1], MediaPrompt):
        return message
    uid, prompt, params = message
    return uid, replace(prompt, inputs={}), params


def _receive(requests, group, idle: bool, *, pipeline: bool = False) -> list[tuple | None]:
    """Receive the same ordered batch of requests and control messages on every rank."""
    messages = []
    if requests is not None:  # Rank 0 reads the queue.
        with suppress(queue.Empty):
            if idle:
                # Sleep until work arrives, but for a second at most. The other ranks
                # wait in the broadcast below, which fails after a timeout, and the
                # caller checks that the frontend is still there.
                messages.append(requests.get(timeout=1))
            while True:  # Until queue.Empty.
                messages.append(requests.get_nowait())
    if group is not None:
        # Keep all TP or PP ranks in lockstep. An empty step broadcasts only a count.
        count = torch.tensor(len(messages))
        torch.distributed.broadcast(count, src=0, group=group)
        if int(count):
            packet = [messages]
            if pipeline:  # Every tensor-parallel rank still needs the full visual input.
                packet[0] = [_pipeline_message(message) for message in messages]
            torch.distributed.broadcast_object_list(packet, src=0, group=group)
            if requests is None:  # Rank zero keeps its original media.
                messages = packet[0]
    return messages


@torch.inference_mode()
def run_scheduler(config: Config, requests, replies) -> None:
    """One GPU rank's whole life: build the engine, then step it until the frontend says stop.

    Only rank 0 has the queue and the pipe. It relays each message to the other ranks.
    """
    from nanosgl.scheduler import Scheduler

    # A terminal's Ctrl-C, `kill %1`, `timeout`, and systemd signal every process of the
    # server. The frontend handles the signal, and stops us with a message.
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, signal.SIG_IGN)
    scheduler = Scheduler(config)
    group = scheduler.engine.cpu_group
    if group is not None:
        group.barrier().wait()
    if replies is not None:
        replies.send("ready")
    if config.shell:
        logging.disable(logging.INFO)
    # A frontend that was killed sends no stop message. Its schedulers would keep the GPU.
    while mp.parent_process().is_alive():
        if scheduler.idle:
            scheduler.cache_manager.check_integrity()
        for message in _receive(requests, group, scheduler.idle, pipeline=config.pp_info.size > 1):
            if message is None:  # Every rank reads this at the same step, and stops.
                scheduler.shutdown()
                return
            uid, prompt, params = message
            if prompt is None:
                scheduler.abort(uid)
            else:
                scheduler.submit(uid, prompt, params)
            del message, prompt  # Do not pin the last request's media through decode or idle.
        outputs = scheduler.step()
        if replies is not None and outputs:
            with suppress(BrokenPipeError):  # The frontend reads no more. Its stop comes next.
                replies.send(outputs)


def launch_server() -> None:
    """The frontend process: start a scheduler per rank, serve, then stop them cleanly.

    Serving is HTTP, or the terminal chat with --shell. Ctrl-C and SIGTERM end in
    the same cleanup.
    """
    config = parse_args(sys.argv[1:])
    # Tokenizer and workers must use one snapshot, even if the Hub revision
    # changes during startup. Clients still address the original model name.
    config = replace(
        config,
        model_path=download_hf_weight(config.model_path),
        served_model_name=config.model_path,
    )
    context = mp.get_context("spawn")  # A forked child cannot use CUDA.
    requests = context.Queue()
    requests.cancel_join_thread()  # At exit, do not wait for a scheduler that reads no more.
    replies, replies_writer = context.Pipe(duplex=False)
    parallel = "pp_info" if config.pp_info.size > 1 else "tp_info"
    workers = [
        context.Process(
            target=run_scheduler,
            args=(
                replace(config, **{parallel: DistributedInfo(rank, config.world.size)}),
                *((requests, replies_writer) if rank == 0 else (None, None)),
            ),
            name=f"scheduler-{rank}",
        )
        for rank in range(config.world.size)
    ]
    ready = stopping = False

    def stop(signum, frame):
        """Raise KeyboardInterrupt for the first stop signal, and ignore every later one."""
        # Ctrl-C or SIGTERM, once. A launcher that forwards the signal, as `uv run` does,
        # delivers one stop twice: the second would kill a scheduler during its cleanup.
        nonlocal stopping
        if not stopping:
            stopping = True
            raise KeyboardInterrupt

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop)  # Uvicorn replays the signal after it serves.
    try:
        for worker in workers:
            worker.start()
        replies_writer.close()  # Ours is a copy. Without it, a dead scheduler reads as EOF.
        # Rank 0 reports once every rank has loaded the model.
        logger.info(f"Scheduler {next_reply(replies, workers)}")
        ready = True
        if config.shell:
            shell(config, requests, replies, workers)
        else:
            uvicorn.run(
                create_app(Frontend(config, requests, replies, workers)),
                host=config.server_host,
                port=config.server_port,
                timeout_graceful_shutdown=5,  # Open streams must not hold Ctrl-C up.
            )
    except EOFError:
        raise SystemExit("A scheduler process exited") from None
    except KeyboardInterrupt:
        pass
    finally:
        stopping = True  # From here on a signal changes nothing. The cleanup is short.
        if ready:
            # Ask the schedulers to stop, and wait for them. A killed process would
            # skip its cleanup: NCCL, CUDA graphs, and multiprocessing locks.
            replies.close()  # Rank 0 may be waiting for us to read outputs nobody wants.
            requests.put(None)
            for worker in workers:
                worker.join(timeout=5)
        for worker in workers:
            if worker.is_alive():  # Still loading the model, or stuck.
                worker.kill()
