# Six shared inputs for Qwen3.8-27B and Inkling-2-Mini

[inputs.py](../../../tests/replay/inputs.py) holds the exact messages, including
the three system instructions, alongside the expected answers. All libraries
receive the same conversations with thinking enabled and `reasoning_effort="xhigh"`.
Each question runs independently.

| Case | User task | System role | Expected answer |
|---|---|---|---|
| `france` | Name the capital of France. | Geography tutor | Paris |
| `kv-cache` | Explain KV caching in one sentence. | None | Open ended |
| `alice` | Compare two heights in [chapters I–V](alice.txt). | Use only the supplied chapters | 7 |
| `mallard` | Identify the bill color in the [photo](media/mallard.jpg). | Describe visible evidence only | Yellow |
| `border-collie` | Does the dog run toward or away from the camera in the [video](media/border_collie_running.mp4)? | None | TOWARD |
| `candy` | Identify the animal on the teal candy in the [photo](media/candy.JPG). | None | Turtle |

The long question needs two facts. In chapter I, Alice measures ten inches
after drinking from the bottle. In chapter V, the upright Caterpillar measures
three inches. The difference is seven inches. In the video the dog runs toward
the camera, getting larger as it approaches.

Qwen receives the video. Inkling accepts still images, so all three
Inkling runs use frames 0, 43, 85, 128, 171, 214, 256 and 299 from the
same file in that order. Each library applies its own image processor.
For the candy photograph, the runner applies the file's EXIF rotation
before passing the image to each Inkling processor.

List the prompts without loading weights. The next two commands compare
Qwen with Transformers on a GPU. For Inkling, follow the
[setup instructions](../../../tests/README.md#inkling-checkpoint-comparison)
and add `--model thinkingmachines/Inkling-2-Mini` to the example command.

```bash
python tests/parity.py example list
python tests/parity.py example alice --output-dir .parity/alice-run
python tests/parity.py example border-collie --output-dir .parity/dog-run
```

## Sources

- [Alice’s Adventures in Wonderland](https://huggingface.co/datasets/rwcitek/gutenberg/tree/74d5a84e340611efc71b115afe0410ac8bb26352/gutenberg) by Lewis Carroll. Chapters I–V from `cache/epub/11/pg11.txt` in the Hugging Face archive. [Public domain in the US](https://www.gutenberg.org/ebooks/11).
- [Border collie running](https://huggingface.co/datasets/linoyts/repo-to-space-example-videos/blob/86e25b33e628cb085107fa3e3f2843fa143dd84c/border_collie_running.mp4) from linoyts. The [dataset card](https://huggingface.co/datasets/linoyts/repo-to-space-example-videos) lists CC0 1.0 and the clip metadata says “free-to-use (CC0-style)”.
- [Mallard duck close-up](https://commons.wikimedia.org/wiki/File:Mallard_duck_close-up.jpg) by Jon Sullivan, PD Photo.org. Public domain.
- [Candy](https://huggingface.co/datasets/huggingface/documentation-images/blob/e1ea84a888f97c3a54652fc13f81f8802bf63077/p-blog/candy.JPG) from [Hugging Face documentation images](https://huggingface.co/datasets/huggingface/documentation-images). Original pixels, location and device metadata removed. [CC BY-NC-SA 4.0 (noncommercial)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
