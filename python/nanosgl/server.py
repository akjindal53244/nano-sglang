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
from typing import Annotated, Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from jinja2 import TemplateError
from nanosgl.config import Config, parse_args
from nanosgl.core import Output, SamplingParams
from nanosgl.distributed import DistributedInfo
from nanosgl.media import MediaPrompt, PromptEncoder
from nanosgl.utils import align_ceil, init_logger, resolve_model_path
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

logger = init_logger(__name__)
_shared_memory_lock = threading.Lock()


class MediaTooLarge(ValueError):
    """The prompt can never fit in the shared-memory queue on this host."""


def _prepare_prompt(encoder: PromptEncoder, prompt, **template_options) -> list[int] | MediaPrompt:
    """Reserve shared storage before the queue's background thread sees the tensors."""
    prepared_prompt = encoder.encode(prompt, **template_options)
    if not isinstance(prepared_prompt, MediaPrompt):
        return prepared_prompt

    # A cancelled HTTP handler can leave its worker thread running. Keep the
    # check and allocation together so two workers cannot spend the same space.
    with _shared_memory_lock:
        try:
            mount_stats = os.statvfs("/dev/shm")
        except FileNotFoundError:  # macOS has no Linux tmpfs mount to budget.
            return prepared_prompt
        prompt_tensors = [prepared_prompt.rotary_positions, *prepared_prompt.inputs.values()]
        # PyTorch shares the entire backing storage, even for a small view.
        # Each storage occupies a whole number of shared-memory blocks.
        required_bytes = sum(
            align_ceil(tensor.untyped_storage().nbytes(), mount_stats.f_frsize)
            for tensor in prompt_tensors
            if not tensor.is_shared()
        )
        # Leave one eighth of the mount free for other users. The OS counts
        # these bytes until the last reference disappears, even after an abort.
        available_bytes = (mount_stats.f_bavail - mount_stats.f_blocks // 8) * mount_stats.f_frsize
        capacity = (mount_stats.f_blocks - mount_stats.f_blocks // 8) * mount_stats.f_frsize
        if required_bytes > capacity:
            raise MediaTooLarge("Media exceeds shared memory capacity. Reduce the input size.")
        if required_bytes > available_bytes:
            # The media queue is bounded by bytes in shared memory.
            raise queue.Full(
                "Insufficient shared memory for media. Retry later or reduce the input."
            )
        for tensor in prompt_tensors:
            tensor.share_memory_()
    return prepared_prompt


class IncrementalDecoder:
    """Turn one request's token stream into text deltas.

    Decoding tokens one at a time is wrong: a token can hold part of a UTF-8
    character, and leading spaces depend on the previous token. So decode a small
    overlapping window twice and emit only the text the new token added.
    """

    def __init__(self, tokenizer):
        """Start with no tokens and nothing delivered."""
        self.tokenizer = tokenizer
        self.window: list[int] = []  # Previous text for context, then tokens waiting for UTF-8.
        self.context_size = 0

    def decode(self, output: Output) -> str:
        """Add one output's token. Return the text that is now complete, which may be empty."""
        if output.finish_reason != "stop":  # A stopping EOS is not output text.
            self.window.append(output.token_id)
        delivered = self.tokenizer.decode(self.window[: self.context_size])
        new_text = self.tokenizer.decode(self.window)[len(delivered) :]
        # U+FFFD means the last token ended inside a character, so wait for the
        # next token. A final token has no successor: flush what we have.
        if new_text and (output.finish_reason or not new_text.endswith("�")):
            # The newly completed tokens become the next window's context.
            del self.window[: self.context_size]
            self.context_size = len(self.window)
            return new_text
        return ""


class Frontend:
    """Start requests on the queue, and hand each output from the pipe to its client."""

    def __init__(self, config: Config, request_queue, reply_pipe, workers: list):
        """Keep the queue to the schedulers and the pipe from them, and load the tokenizer."""
        self.config = config
        self.request_queue = request_queue
        self.reply_pipe = reply_pipe
        self.workers = workers
        self.encoder = PromptEncoder(config.model_path)
        self.streams: dict[int, asyncio.Queue[Output]] = {}  # uid -> its client's outputs
        self._request_ids = itertools.count()
        self._text_lock, self._media_lock = asyncio.Lock(), asyncio.Lock()

    async def prepare(
        self, prompt: str | list[dict], **template_options
    ) -> list[int] | MediaPrompt:
        """Serialize expensive media work without blocking unrelated text requests."""
        has_media = isinstance(prompt, list) and any(
            isinstance(turn["content"], list)
            and any(part["type"] != "text" for part in turn["content"])
            for turn in prompt
        )
        async with self._media_lock if has_media else self._text_lock:
            await asyncio.sleep(0)  # Submit the previous request before preparing the next.
            return await asyncio.to_thread(
                _prepare_prompt, self.encoder, prompt, **template_options
            )

    def receive(self) -> None:
        """Called by the event loop whenever the scheduler has sent a step's outputs."""
        try:
            outputs = self.reply_pipe.recv()
        except EOFError:  # The scheduler died; watch_workers stops the server.
            asyncio.get_running_loop().remove_reader(self.reply_pipe.fileno())
            return
        for output in outputs:
            if output.uid in self.streams:  # Otherwise its client has left.
                self.streams[output.uid].put_nowait(output)

    async def generate(self, uid: int, prompt: list[int] | MediaPrompt, params: SamplingParams):
        """Yield (text delta, finish reason) until the request ends. Abort it if the caller leaves."""
        self.streams[uid] = output_queue = asyncio.Queue()
        decoder, request_active = IncrementalDecoder(self.encoder.tokenizer), False
        try:
            self.request_queue.put((uid, prompt, params))
            del prompt  # Only the queue and scheduler need the visual tensors now.
            request_active = True
            while request_active:
                output = await output_queue.get()
                request_active = not (output.error or output.finish_reason)
                if output.error:
                    raise ValueError(output.error)
                yield decoder.decode(output), output.finish_reason
        finally:
            del self.streams[uid]
            if request_active:  # The client left first: a disconnect cancels this generator.
                self.request_queue.put((uid, None, None))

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
            media_type = self.type.removesuffix("_url")
            if set(content) != {"url"} or not content["url"].startswith(f"data:{media_type}/"):
                raise ValueError(f"Use an inline {media_type} data URI in {self.type}.url")
        return self


class ChatMessage(BaseModel):
    """A chat turn. Only user turns may attach media or provide structured content."""

    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    name: str | None = None
    content: str | Annotated[list[ContentPart], Field(max_length=1024)]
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
    enable_thinking: StrictBool | None = None
    chat_template_kwargs: (
        dict[Literal["enable_thinking", "preserve_thinking"], StrictBool] | None
    ) = None
    reasoning_effort: Literal["low", "medium", "xhigh"] | None = None
    preserve_thinking: StrictBool | None = None
    # KV for the whole budget is reserved at admission, so keep the default finite.
    max_tokens: int = Field(default=SamplingParams.max_tokens, gt=0)
    temperature: float = Field(default=1.0, ge=0, le=SamplingParams.MAX_TEMPERATURE)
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
    def check_request(self):
        """Resolve the model card's nested flag and the original top-level shorthand."""
        if bool(self.messages) == bool(self.prompt):
            raise ValueError("Provide either messages or a nonempty prompt")
        for option, value in (self.chat_template_kwargs or {}).items():
            if getattr(self, option) not in (None, value):
                raise ValueError(f"Conflicting {option} values")
            setattr(self, option, value)
        return self


async def _stream_chat_events(stream, uid: int, model: str):
    """Format (text delta, finish reason) pairs as server-sent chat-completion chunks."""

    def encode_event(data: dict) -> bytes:
        """One server-sent event with a JSON payload."""
        return f"data: {json.dumps(data)}\n\n".encode()

    first_chunk = True
    try:
        async for text, finish_reason in stream:
            delta = {"content": text}
            if first_chunk:
                delta["role"], first_chunk = "assistant", False
            yield encode_event(
                {
                    "id": f"chatcmpl-{uid}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
            )
    except ValueError as error:
        yield encode_event({"error": {"message": str(error), "type": "invalid_request_error"}})
    yield b"data: [DONE]\n\n"


async def _collect_reply(stream, http_request: Request) -> tuple[str, str | None]:
    """Collect a nonstreaming reply until it finishes or the client disconnects.

    Starlette watches disconnects for streaming responses. Watch here too, even
    while a request waits in the queue or processes a long prompt.
    """

    async def collect_text():
        """Join the text deltas and keep the last token's finish reason."""
        deltas, finish_reason = [], None
        async for delta, finish_reason in stream:
            deltas.append(delta)
        return "".join(deltas), finish_reason

    async def wait_for_disconnect():
        """Wait for the ASGI disconnect event independently of token delivery."""
        while (await http_request.receive())["type"] != "http.disconnect":
            pass

    reply_task = asyncio.create_task(collect_text())
    disconnect_task = asyncio.create_task(wait_for_disconnect())
    try:
        await asyncio.wait((reply_task, disconnect_task), return_when=asyncio.FIRST_COMPLETED)
        if reply_task.done():
            return reply_task.result()
        disconnect_task.result()  # Propagate any receive error.
        return "", None  # The client is gone.
    finally:
        # Cancelling collect_text while it waits for a token runs generate's abort.
        reply_task.cancel()
        disconnect_task.cancel()
        await asyncio.gather(reply_task, disconnect_task, return_exceptions=True)


# Eight base64-encoded 32 MiB attachments fit, with space for text and JSON.
MAX_BODY_BYTES = 384 << 20


def limit_request_size(app):
    """Bound the body before FastAPI parses it, including chunked uploads."""

    async def handle(scope, receive, send):
        if scope["type"] != "http":
            return await app(scope, receive, send)
        remaining = MAX_BODY_BYTES
        if int(dict(scope["headers"]).get(b"content-length", 0)) > remaining:
            return await JSONResponse({"detail": "Request too large"}, 413)(scope, receive, send)

        async def read_chunk():
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413, "Request too large")
            return message

        return await app(scope, read_chunk, send)

    return handle


def create_app(frontend: Frontend) -> FastAPI:
    """The HTTP application: GET /v1/models and POST /v1/chat/completions."""

    @asynccontextmanager
    async def lifespan(_app):
        """While serving: read scheduler outputs on the event loop, and watch the workers."""
        loop = asyncio.get_running_loop()
        loop.add_reader(frontend.reply_pipe.fileno(), frontend.receive)
        worker_monitor = asyncio.create_task(frontend.watch_workers())
        yield
        worker_monitor.cancel()
        loop.remove_reader(frontend.reply_pipe.fileno())

    app = FastAPI(title="Nano-SGLang", lifespan=lifespan)
    app.add_middleware(limit_request_size)
    model = frontend.config.served_model_name or frontend.config.model_path

    @app.get("/v1/models")
    async def models():
        """List the one model this server hosts."""
        model_info = {
            "id": model,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "nanosgl",
        }
        return {"object": "list", "data": [model_info]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest, http: Request):
        """Generate a reply to a chat or to a raw prompt, streamed or whole."""
        if request.model != model:
            raise HTTPException(404, "This server hosts " + model)
        prompt = request.prompt
        if request.messages:
            prompt = [message.model_dump(exclude_none=True) for message in request.messages]
        try:
            prepared_prompt = await frontend.prepare(
                prompt,
                enable_thinking=request.enable_thinking,
                reasoning_effort=request.reasoning_effort,
                preserve_thinking=request.preserve_thinking,
            )
        except MediaTooLarge as error:
            raise HTTPException(413, str(error)) from error
        except queue.Full as error:
            raise HTTPException(503, str(error), headers={"Retry-After": "1"}) from error
        except (ValueError, TemplateError) as error:
            # Invalid input is a client error. Let FastAPI report processor failures as 500.
            raise HTTPException(400, f"Could not tokenize input: {error}") from error
        sampling_params = SamplingParams(
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            ignore_eos=request.ignore_eos,
            max_tokens=request.max_tokens,
        )
        uid = next(frontend._request_ids)
        stream = frontend.generate(uid, prepared_prompt, sampling_params)
        del prepared_prompt
        if request.stream:
            return StreamingResponse(
                _stream_chat_events(stream, uid, model), media_type="text/event-stream"
            )
        try:
            text, finish_reason = await _collect_reply(stream, http)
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
                    "finish_reason": finish_reason,
                }
            ],
        }

    return app


def read_next_reply(reply_pipe, workers: list):
    """The scheduler's next message. A dead scheduler never sends one, so stop waiting."""
    while not reply_pipe.poll(1):
        if not all(worker.is_alive() for worker in workers):
            raise EOFError
    return reply_pipe.recv()


def run_shell(config: Config, request_queue, reply_pipe, workers: list) -> None:
    """Attach a file with /image PATH QUESTION or /video PATH QUESTION. /reset clears history."""
    import readline  # noqa: F401  Line editing and history for input().

    encoder = PromptEncoder(config.model_path)
    # The shell serves one conversation at a time and can afford longer replies.
    sampling_params = SamplingParams(temperature=0.6, max_tokens=2048)
    history = []
    for uid in itertools.count():
        try:
            user_input = input("$ ").strip()
        except EOFError:
            return
        if user_input == "/exit":
            return
        if user_input == "/reset":
            history.clear()
            continue
        if not user_input:
            continue
        command, *arguments = user_input.split(maxsplit=2)
        content = user_input
        if command in ("/image", "/video"):
            if len(arguments) != 2:
                print(f"Usage: {command} PATH QUESTION")
                continue
            media_path, question = arguments
            media_type = command[1:]
            content = [
                {"type": media_type, media_type: os.path.expanduser(media_path)},
                {"type": "text", "text": question},
            ]
        history.append({"role": "user", "content": content})
        try:
            prepared_prompt = _prepare_prompt(
                encoder,
                history,
                enable_thinking=config.enable_thinking,
                reasoning_effort=config.reasoning_effort,
                preserve_thinking=config.preserve_thinking,
            )
        except (queue.Full, OSError, ValueError, TemplateError) as error:
            print(f"Error: {error}")
            history.pop()
            continue
        prompt_ids = (
            prepared_prompt if isinstance(prepared_prompt, list) else prepared_prompt.input_ids
        )
        request_queue.put((uid, prepared_prompt, sampling_params))
        del prepared_prompt
        decoder, reply_text = IncrementalDecoder(encoder.tokenizer), ""
        while True:
            (output,) = read_next_reply(reply_pipe, workers)  # One request: one output a step.
            if output.error:
                break
            delta = decoder.decode(output)
            reply_text += delta
            print(delta, end="", flush=True)
            if output.finish_reason:
                break
        if output.error:  # For example, the conversation outgrew the context.
            print(f"Error: {output.error}")
            history.pop()
            continue
        print()
        # A truncated thought is still visible even when the template drops old reasoning.
        assistant = {"role": "assistant", "content": reply_text}
        if "</think>" in reply_text and encoder.tokenizer.decode(prompt_ids).endswith("<think>\n"):
            assistant["reasoning_content"], _, assistant["content"] = reply_text.partition(
                "</think>"
            )
        history.append(assistant)


def _receive_scheduler_messages(
    request_queue, group, idle: bool, *, pipeline: bool = False
) -> list[tuple | None]:
    """Receive the same ordered batch of requests and control messages on every rank."""
    messages = []
    if request_queue is not None:  # Rank 0 reads the queue.
        with suppress(queue.Empty):
            if idle:
                # Sleep until work arrives, but for a second at most. The other ranks
                # wait in the broadcast below, which fails after a timeout, and the
                # caller checks that the frontend is still there.
                messages.append(request_queue.get(timeout=1))
            while True:  # Until queue.Empty.
                messages.append(request_queue.get_nowait())
    if group is None:
        return messages
    # Busy schedulers usually have no new work. Broadcast one count to skip
    # serializing a Python list on every such step.
    message_count = torch.tensor(len(messages))
    torch.distributed.broadcast(message_count, src=0, group=group)
    if not int(message_count):
        return []

    # Only the first pipeline stage runs vision. Send the others the same
    # token IDs and positions without serializing large pixel tensors.
    outgoing = messages
    if pipeline and request_queue is not None:
        outgoing = messages.copy()
        for index, message in enumerate(messages):
            if message is not None and isinstance(message[1], MediaPrompt):
                uid, prompt, params = message
                outgoing[index] = uid, replace(prompt, inputs={}), params
    # broadcast_object_list replaces entries in place. One packet per rank
    # suffices regardless of the number of requests in the batch.
    packet = [outgoing]
    torch.distributed.broadcast_object_list(packet, src=0, group=group)
    return messages if request_queue is not None else packet[0]


@torch.inference_mode()
def run_scheduler(config: Config, request_queue, reply_pipe) -> None:
    """One GPU rank's whole life: build the engine, then step it until the frontend says stop.

    Only rank 0 has the queue and the pipe. It relays each message to the other ranks.
    """
    from nanosgl.scheduler import Scheduler

    # A terminal's Ctrl-C, `kill %1`, `timeout`, and systemd signal every process of the
    # server. The frontend handles the signal, and stops us with a message.
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, signal.SIG_IGN)
    scheduler = Scheduler(config)
    cpu_group = scheduler.engine.cpu_group
    if cpu_group is not None:
        cpu_group.barrier().wait()
    if reply_pipe is not None:
        reply_pipe.send("ready")
    if config.shell:
        logging.disable(logging.INFO)
    # A frontend that was killed sends no stop message. Its schedulers would keep the GPU.
    while mp.parent_process().is_alive():
        if scheduler.idle:
            scheduler.cache_manager.check_integrity()
        for message in _receive_scheduler_messages(
            request_queue, cpu_group, scheduler.idle, pipeline=config.pp_info.size > 1
        ):
            if message is None:  # Every rank reads this at the same step, and stops.
                scheduler.shutdown()
                return
            uid, prompt, sampling_params = message
            if prompt is None:
                scheduler.abort(uid)
            else:
                scheduler.submit(uid, prompt, sampling_params)
            del message, prompt  # Do not pin the last request's media through decode or idle.
        outputs = scheduler.step()
        if reply_pipe is not None and outputs:
            with suppress(BrokenPipeError):  # The frontend reads no more. Its stop comes next.
                reply_pipe.send(outputs)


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
        model_path=resolve_model_path(config.model_path),
        served_model_name=config.model_path,
    )
    process_context = mp.get_context("spawn")  # A forked child cannot use CUDA.
    request_queue = process_context.Queue()
    request_queue.cancel_join_thread()  # At exit, do not wait for a scheduler that reads no more.
    reply_reader, reply_writer = process_context.Pipe(duplex=False)
    parallel_field = "pp_info" if config.pp_info.size > 1 else "tp_info"
    workers = [
        process_context.Process(
            target=run_scheduler,
            args=(
                replace(config, **{parallel_field: DistributedInfo(rank, config.world.size)}),
                *((request_queue, reply_writer) if rank == 0 else (None, None)),
            ),
            name=f"scheduler-{rank}",
        )
        for rank in range(config.world.size)
    ]
    schedulers_ready = shutdown_started = False

    def handle_stop_signal(_signum, _frame):
        """Raise KeyboardInterrupt for the first stop signal, and ignore every later one."""
        # Ctrl-C or SIGTERM, once. A launcher that forwards the signal, as `uv run` does,
        # delivers one stop twice: the second would kill a scheduler during its cleanup.
        nonlocal shutdown_started
        if not shutdown_started:
            shutdown_started = True
            raise KeyboardInterrupt

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, handle_stop_signal)  # Uvicorn replays the signal after it serves.
    try:
        for worker in workers:
            worker.start()
        reply_writer.close()  # Ours is a copy. Without it, a dead scheduler reads as EOF.
        # Rank 0 reports once every rank has loaded the model.
        logger.info(f"Scheduler {read_next_reply(reply_reader, workers)}")
        schedulers_ready = True
        if config.shell:
            run_shell(config, request_queue, reply_reader, workers)
        else:
            uvicorn.run(
                create_app(Frontend(config, request_queue, reply_reader, workers)),
                host=config.server_host,
                port=config.server_port,
                timeout_graceful_shutdown=5,  # Open streams must not hold Ctrl-C up.
            )
    except EOFError:
        raise SystemExit("A scheduler process exited") from None
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_started = True  # From here on a signal changes nothing. The cleanup is short.
        if schedulers_ready:
            # Ask the schedulers to stop, and wait for them. A killed process would
            # skip its cleanup: NCCL, CUDA graphs, and multiprocessing locks.
            reply_reader.close()  # Rank 0 may be waiting for us to read outputs nobody wants.
            request_queue.put(None)
            for worker in workers:
                worker.join(timeout=5)
        for worker in workers:
            if worker.is_alive():  # Still loading the model, or stuck.
                worker.kill()
