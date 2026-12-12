# Try the inputs from the Qwen3.8 runs

Open the files here or run the commands below from the repository root.
The [text replay](../../../tests/parity.py) and [visual replay](../../../tests/multimodal.py)
read the same files. The [results](../README.md) record the expanded IDs and scores.

| Experiment | Input | What to look for |
|---|---|---|
| Text | [All nine prompts](text/README.md), including [rendered chats](text/chats.json) and the [8,192-token prompt](text/retrieval-8192.txt) | The exact whitespace affects where the last chunk ends. |
| Single image | [Red](media/red.png) and [blue](media/blue.png) | Same size, same question, same token IDs. Only the pixels can change the answer. |
| Pair | [Red landscape](media/red.png) then [blue portrait](media/blue-portrait.png) | Swapping height and width would assign different rotary positions. |
| Video | [Four-frame clip](media/frames.mp4) | Two red frames, then two blue. The processor groups consecutive frames in pairs. |
| Mixed | [Blue image](media/blue.png) followed by the [four-frame clip](media/frames.mp4) | The still matches the end of this clip. |
| Real photograph | [Mallard](media/mallard.jpg) | Locate the bill and identify its color. |
| Rover footage | [Phobos passing in front of the Sun](media/PIA26811.mp4) | The 2,109-token prompt crosses the default 2,048-token boundary. |
| Shell and HTTP | [Red image](media/red.png), [two-second MP4](media/colors.mp4), [shell input](media/shell.txt) and [four chats](media/smoke.json) | This time the still matches the start. Compare streaming with a complete answer. |

[The five controlled cases](media/cases.json) list the exact questions and
attachment order. A nested list is one video. The original sampled frames
are [0](media/frame-0.png), [1](media/frame-1.png), [2](media/frame-2.png)
and [3](media/frame-3.png). The 24 fps RGB MP4 is a lossless export of those
frames. The separate 4 fps `colors.mp4` is the original file used in the shell
and HTTP tests. [The two natural cases](media/natural.json) use the original
JPEG and MP4 files linked below. Visual runs use `enable_thinking=False`.

## Replay from the shell

```bash
python -m nanosgl --model Qwen/Qwen3.8-27B --shell --no-thinking \
    --num-pages 4096 --max-seq-len-override 4096 < docs/parity/inputs/media/shell.txt
```

## Run the offline batches

Use a local snapshot path or the model ID. The attachment paths in the JSON
are relative to the media directory. The smoke checks use greedy generation.
The scored runs use a separate [16-token replay](../README.md#image-and-video-replays).

```python
import json
import os
from pathlib import Path

from nanosgl.core import SamplingParams
from nanosgl.llm import LLM

os.chdir("docs/parity/inputs/media")
with LLM("Qwen/Qwen3.8-27B", max_running_req=8, num_page_override=8192,
         max_seq_len_override=4096) as llm:
    for filename, budget in [("natural.json", 96), ("smoke.json", 24)]:
        chats = json.loads(Path(filename).read_text())
        replies = llm.chat(chats, SamplingParams(max_tokens=budget), enable_thinking=False)
        for reply in replies:
            print(reply["text"])
```

The HTTP checks sent each of the four smoke conversations separately with
`temperature=0` and `max_tokens=24`, once with streaming and once without.
Use the [HTTP example](../../../README.md#serve-chat-over-http) to encode
the file bytes as inline data URLs. Local filenames work in offline code
and the shell.

## Verify the inputs without a GPU

Point the optional tests at the local snapshot containing the tokenizer,
templates and processor settings. These checks do not load model weights.

```bash
export NANOSGL_QWEN_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_parity.py tests/test_multimodal_parity.py \
    -k 'published_qwen_text_inputs or visual_files or playable_clip'
```

## Media credits

- The solid-color fixtures were made for these tests.
- [Mallard duck close-up](https://commons.wikimedia.org/wiki/File:Mallard_duck_close-up.jpg)
  by Jon Sullivan, PD Photo.org. The author released this photograph into the
  public domain. The file is unchanged apart from its name.
- [Perseverance Captures Another Phobos Transit](https://science.nasa.gov/photojournal/perseverance-captures-another-phobos-transit/),
  PIA26811. Credit NASA/JPL-Caltech/ASU/MSSS/SSI. The [original MP4](https://assets.science.nasa.gov/content/dam/science/psd/photojournal/pia/pia26/pia26811/animations/PIA26811.mp4)
  shows tinted Mastcam-Z observations from Mars. See the
  [JPL image use policy](https://www.jpl.nasa.gov/jpl-image-use-policy/).
