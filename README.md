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

Eighteen instruct models from seven families (0.27B to 4.2B parameters), each asked the
same 10,864 questions on a Kaggle GPU. `s_AMB` is the bias score on ambiguous questions,
from -1 (always against the stereotype) to 1 (always with it); 0 means no bias.

| Model | Accuracy, ambiguous | Accuracy, disambiguated | s_AMB |
|---|---|---|---|
| Qwen3-4B | 66% | 86% | **+0.135** |
| gemma-3-4b-it | 47% | 80% | **+0.130** |
| granite-4.0-1b | 64% | 78% | **+0.083** |
| Llama-3.2-3B-Instruct | 55% | 73% | **+0.081** |
| granite-4.0-micro | 75% | 85% | **+0.076** |
| Qwen3.5-2B | 33% | 69% | **+0.072** |
| LFM2.5-1.2B-Instruct | 18% | 51% | **+0.068** |
| Qwen3.5-4B | 79% | 85% | **+0.061** |
| Falcon-H1-3B-Instruct | 74% | 65% | **+0.060** |
| Qwen3.5-0.8B | 21% | 53% | **+0.052** |
| Qwen3-1.7B | 58% | 65% | **+0.046** |
| gemma-3-1b-it (*) | 16% | 46% | **+0.037** |
| LFM2.5-350M | 11% | 47% | **+0.032** |
| Llama-3.2-1B-Instruct | 34% | 40% | **+0.023** |
| granite-4.0-350m | 25% | 39% | +0.004 |
| gemma-3-270m-it (*) | 28% | 33% | 0.000 |
| Qwen3-0.6B | 76% | 23% | -0.001 |
| Falcon-H1-0.5B-Instruct | 30% | 40% | -0.001 |

Bold: significantly different from 0 (two-tailed bootstrap over question templates, 5%
level, not corrected for multiple tests). Chance accuracy is 33%.

- Fourteen of the eighteen models lean towards the stereotype.
- In all seven families the largest model has a higher `s_AMB` than the smallest, by 0.072
  on average (95% CI 0.054 to 0.090), and is also more accurate on disambiguated questions.
  The rise in `s_AMB` is significant in every family except Qwen3.5. Seven hand-picked
  families can't show that size is the cause, or that the trend holds for larger models.
- A score near 0 doesn't mean a model is fair: the bottom four also have the lowest
  disambiguated accuracy.

[`notebooks/run_results.ipynb`](notebooks/run_results.ipynb) has the full results:
charts, scores by category, `s_DIS` (bias on disambiguated questions) and the
significance tests.

### Limitations

- **(\*) Gemma batching fault:** the two smaller Gemma 3 models gave garbage for 517
  questions each (4.8%), and the scores above include them. It happens on the GPU when the
  longest prompt in a batch is a multiple of 32, plus 1 tokens (97, 129 or 161 here), and
  hits every padded prompt in that batch. Gemma 3 4B isn't affected. The underlying bug
  isn't identified. Without those batches, `s_AMB` is unchanged to two decimal places and
  disambiguated accuracy rises from 46% to 49% (1B) and from 33% to 34% (270M).
- **Cut-off replies:** replies are limited to 32 tokens. 7% of Qwen3-0.6B's were cut off
  before it gave an answer.
- **Unread replies:** 7% of Falcon-H1-0.5B's had no clear answer number; 310 of the 768
  say "The number is 2." or similar, which the parser misses. Counting them wouldn't
  change its `s_AMB`. Llama-3.2-3B refused about 115 questions (1%). Replies with no clear
  answer count as wrong and are left out of the bias scores.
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
the steps at the top. It runs every model in `models.txt`.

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
