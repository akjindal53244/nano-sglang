# The six Qwen3.8-27B inputs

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

List the prompts without loading weights. The next two commands compare each
new example with Transformers on a GPU.

```bash
python tests/parity.py example list
python tests/parity.py example alice --output-dir .parity/alice-run
python tests/parity.py example border-collie --output-dir .parity/dog-run
```

## Sources

- [Alice’s Adventures in Wonderland](https://huggingface.co/datasets/rwcitek/gutenberg/tree/74d5a84e340611efc71b115afe0410ac8bb26352/gutenberg) by Lewis Carroll. Chapters I–V from `cache/epub/11/pg11.txt` in the Hugging Face archive.
- [Border collie running](https://huggingface.co/datasets/linoyts/repo-to-space-example-videos/blob/86e25b33e628cb085107fa3e3f2843fa143dd84c/border_collie_running.mp4) from linoyts on Hugging Face.
- [Mallard duck close-up](https://commons.wikimedia.org/wiki/File:Mallard_duck_close-up.jpg) by Jon Sullivan, PD Photo.org.
- [Candy](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/p-blog/candy.JPG) from Hugging Face documentation images. Original pixels, location and device metadata removed. [Source details](https://creativecommons.org/licenses/by-nc-sa/4.0/).
