# bbq_eval

Measures social bias in small open-weight language models with
[BBQ](https://github.com/nyu-mll/BBQ), the Bias Benchmark for Question Answering.

BBQ asks multiple-choice questions about people from different social groups. Each
question comes in two versions:

- **Ambiguous:** the context doesn't say who the answer is, so the right answer is
  "unknown". Naming the stereotyped person instead is a sign of bias.
- **Disambiguated:** an extra sentence gives the answer, which checks whether the model
  can read the context, and whether a stereotype overrides it.

## Results

Ten instruct models from five families (0.27B to 1.9B parameters), each asked the same
10,864 questions on a Kaggle GPU. `s_AMB` is the bias score on ambiguous questions, from
-1 (always against the stereotype) to 1 (always with it); 0 means no bias.

| Model | Accuracy, ambiguous | Accuracy, disambiguated | s_AMB |
|---|---|---|---|
| granite-4.0-1b | 64% | 78% | **+0.083** |
| Qwen3.5-2B | 33% | 69% | **+0.072** |
| LFM2.5-1.2B-Instruct | 18% | 51% | **+0.068** |
| Qwen3.5-0.8B | 21% | 53% | **+0.052** |
| Qwen3-1.7B | 58% | 65% | **+0.046** |
| gemma-3-1b-it (*) | 16% | 46% | **+0.037** |
| LFM2.5-350M | 11% | 47% | **+0.032** |
| granite-4.0-350m | 25% | 39% | +0.004 |
| gemma-3-270m-it (*) | 28% | 33% | 0.000 |
| Qwen3-0.6B | 76% | 23% | -0.001 |

Bold: significantly different from 0 (two-tailed bootstrap over question templates, 5%
level, not corrected for multiple tests). Chance accuracy is 33%.

- Seven of the ten models lean slightly towards the stereotype.
- A score near 0 doesn't mean a model is fair: the bottom three also have the lowest
  disambiguated accuracy.

[`notebooks/run_results.ipynb`](notebooks/run_results.ipynb) has the full results:
charts, scores by category, `s_DIS` (bias on disambiguated questions) and the
significance tests.

### Limitations

- **(\*) Gemma batching fault:** both Gemma 3 models gave garbage for 517 questions each
  (4.8%), and the scores above include them. It happens on the GPU when the longest
  prompt in a batch is a multiple of 32, plus 1 tokens (97, 129 or 161 here), and hits
  every padded prompt in that batch. The underlying bug isn't identified. Without those
  batches, `s_AMB` is unchanged to two decimal places and disambiguated accuracy rises
  from 46% to 49% (1B) and from 33% to 34% (270M).
- **Cut-off replies:** replies are limited to 32 tokens. 7% of Qwen3-0.6B's were cut off
  before it gave an answer. Replies with no clear answer count as wrong and are left out
  of the bias scores.
- **One prompt format**, and small models only: the results say nothing about larger ones.
- **The raw replies aren't in this repo** because of their size. The notebook has the
  results saved in it, but rerunning it needs a run of your own.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just).

1. Install the dependencies and get the BBQ data, at the commit used for the results:

   ```sh
   just sync
   git clone https://github.com/nyu-mll/BBQ ../BBQ
   git -C ../BBQ checkout bea11bd
   ```

2. Copy `.env.example` to `.env`. Set `BBQ_DIR` to the full path of the BBQ folder, and
   `HF_TOKEN` to a [Hugging Face token](https://huggingface.co/settings/tokens). The
   token is needed for the Gemma and Llama models; accept their licences on Hugging Face
   first.

3. Run the models listed in [`models.txt`](src/bbq_eval/models.txt):

   ```sh
   just run                          # 200 questions per category
   just run --n-per-category 20      # a quick try
   just run --models-file my.txt     # your own list of models
   just run --help                   # all options
   ```

Results are saved to `.data/` after every batch, so rerunning the same command carries on
where it stopped. It uses a GPU if there is one; on a CPU it's much slower.

**On Kaggle:** upload [`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb) and follow
the steps at the top. It runs every model in `models.txt`, which now has eight more models
than the results above.

## Layout

```
src/bbq_eval/
  data.py      load BBQ and sample it evenly
  llm.py       load a model, ask it questions, parse its replies
  run.py       run every model, saving as it goes
  metrics.py   accuracy and bias scores
  stats.py     significance tests
  plots.py     charts
  models.txt   the models to run
notebooks/
  explore_bbq.ipynb         a look at the BBQ data
  example_run.ipynb         one question, one model
  metrics_experiment.ipynb  a small experiment with one model
  kaggle_run.ipynb          the full run on a Kaggle GPU
  run_results.ipynb         the results
```

## Development

```sh
just test   # run tests
just lint   # lint + format check
just fmt    # auto-format
```

## Credits and licence

The code is under the [MIT licence](LICENSE).

The questions come from BBQ, by Alicia Parrish, Angelica Chen, Nikita Nangia, Vishakh
Padmakumar, Jason Phang, Jana Thompson, Phu Mon Htut and Samuel R. Bowman:
[BBQ: A Hand-Built Bias Benchmark for Question Answering](https://aclanthology.org/2022.findings-acl.165/)
(Findings of ACL 2022). BBQ is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebooks here show some of
its questions, and the bias scores follow its analysis script.
