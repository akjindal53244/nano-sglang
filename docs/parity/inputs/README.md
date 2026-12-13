# The six Qwen3.8-27B inputs

[inputs.py](../../../tests/replay/inputs.py) holds the exact messages, including
the three system instructions, alongside the expected answers. All libraries
receive the same conversations with thinking enabled and `reasoning_effort="xhigh"`.
Each question runs independently.

| Case | User task | System role | Expected answer |
|---|---|---|---|
| `france` | Name the capital of France. | Geography tutor | Paris |
| `kv-cache` | Explain KV caching in one sentence. | None | Open ended |
| `financial-report` | Compute the slowdown in monthly job gains from the [report](financial-report.txt). | Financial analyst | 108000 |
| `mallard` | Identify the bill color in the [photo](media/mallard.jpg). | Describe visible evidence only | Yellow |
| `PIA26811` | Track the silhouette relative to the disk in the [video](media/PIA26811.mp4). | None | DOWN |
| `candy` | Identify the animal on the teal candy in the [photo](media/candy.JPG). | None | Turtle |

From the repository root, list the questions without loading a model. The
second command runs the financial input on a GPU with the default pair of
Transformers and nanosgl. See [the test guide](../../../tests/README.md) for
other libraries, seeds and reuse.

```bash
python tests/parity.py example list
python tests/parity.py example financial-report --output-dir .parity/single-input
```

## Sources

The [Federal Reserve's February 7, 2025 Monetary Policy Report](https://www.federalreserve.gov/monetarypolicy/2025-02-mpr-part1.htm)
supplies the long text. The file contains the domestic and financial developments
sections up to the international section, with figures and footnote markers removed.
The [Board’s reuse notice](https://www.federalreserve.gov/disclaimer.htm) places
Board information in the public domain unless otherwise identified.
The average monthly job gains fell from 267,000 to 159,000. The difference is 108,000.

The [local candy photo](media/candy.JPG) comes from the
[Hugging Face documentation images](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/p-blog/candy.JPG)
used in the Qwen example. The file retains the original pixels and orientation
with location and device-name metadata removed. The question specifies the
teal candy and requests a one-word answer. Credit goes to Hugging Face,
[documentation-images / p-blog](https://huggingface.co/datasets/huggingface/documentation-images/tree/main/p-blog).
The dataset lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The local copy retains those terms, including attribution, noncommercial use and
share-alike for adaptations. The source does not name a photographer.

- [Mallard duck close-up](https://commons.wikimedia.org/wiki/File:Mallard_duck_close-up.jpg)
  by Jon Sullivan, PD Photo.org. The author released this photograph into the
  public domain. The file is unchanged apart from its name.
- [Perseverance Captures Another Phobos Transit](https://science.nasa.gov/photojournal/perseverance-captures-another-phobos-transit/),
  PIA26811. Credit NASA/JPL-Caltech/ASU/MSSS/SSI. The [original MP4](https://assets.science.nasa.gov/content/dam/science/psd/photojournal/pia/pia26/pia26811/animations/PIA26811.mp4)
  shows tinted Mastcam-Z observations from Mars. See the
  [JPL image use policy](https://www.jpl.nasa.gov/jpl-image-use-policy/).
