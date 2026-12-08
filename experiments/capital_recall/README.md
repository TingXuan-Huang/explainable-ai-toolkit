# Experiment plan: how does Qwen3-0.6B recall a capital city?

**Status: a plan. Nothing in it has been run on the model yet.** What was checked while writing it is
listed [at the end](#what-is-checked-and-what-is-not).

One model, one behaviour, five experiments. The behaviour is completing `The capital of France is`
with `" Paris"`. The experiments are the five questions of the [project README](../../README.md), each
asked about that one behaviour, so every result can be checked against the others. Behaviour comes
first because the other four build on it.

| # | Question | What we do | Tools | What comes out |
|---|---|---|---|---|
| 1 | How does the model behave? | Run 32 capital prompts in three wordings | `forward_pass` | Which capitals it knows; the baseline numbers for 2–5 |
| 2 | Which input tokens matter? | Score each token with three gradient methods; check them against blanking each token | `token_saliency`, `integrated_gradients`, occlusion (to build) | One score per token per method |
| 3 | Where is the answer readable? | Decode the last position after every layer; train one probe per layer | `logit_lens`, `probe_each_layer` | Two curves over the 28 layers |
| 4 | Where is the information used? | Copy one piece of the France run into the Italy run; switch off each MLP and each head | `activation_patching`, `mlp_ablation`, `head_ablation` | What each layer, position and part contributes |
| 5 | Which parts do the computing? | Rank all 448 heads and 28 MLPs, then test the top few together | `attribution_patching`, `patch_circuit`, `attention_maps` | A short list of parts, tested as a group |

Background on each method and its known weaknesses is in
[the report](../../reports/Interpretability%20methods%20and%20improvements.md).

## The model

| Property | Value |
|---|---|
| Checkpoint | `Qwen/Qwen3-0.6B` at commit `c1899de289a04d12100db370d81485cdf75e47ca`, the pin already noted in [settings.yaml](../../settings.yaml) |
| Layers | 28, each one attention block followed by one MLP block |
| Attention | standard softmax attention in every layer; 16 heads per layer, 448 in all |
| MLP | expected 3072 neurons per layer |
| Notepad width (`d_model`) | expected 1024 numbers per position |
| Vocabulary | about 152,000 tokens |
| Loading | float32, eager attention, frozen weights: the `loading` block of settings.yaml as it is |

**Why this model.** In Qwen3.5-0.8B, the toolkit's current default, three layers in four use linear
attention, which gives the toolkit no attention map and no per-head output to address. Head ablation,
attention maps and head-level circuit tracing therefore see one layer in four. In Qwen3-0.6B they see
every layer. The price is one piece of work: the loader does not load text-only checkpoints yet (see
[what to build](#before-running-what-to-build)).

Two things to know about it:

- The 16 heads of a layer share 8 sets of keys and values, two heads per set (grouped-query
  attention). Each head still has its own queries and its own slice of the output, and that slice is
  what `head_switch` and the circuit tools address, so they are 16 separate heads to every experiment.
- It is chat-tuned, and the prompts here are raw text without the chat template, as in `demo.py`. If
  Experiment 1 shows that it answers raw prompts badly, use the Base checkpoint
  (`Qwen/Qwen3-0.6B-Base`, the same architecture before chat training) and repeat Experiment 1.

## The inputs

Every experiment draws on the same small set of inputs.

**Facts.** 32 pairs of country and capital. In the Qwen vocabulary every country and every capital
below is a single token (with its leading space), so all main prompts have the same length.

> France→Paris, Italy→Rome, Germany→Berlin, Spain→Madrid, Japan→Tokyo, China→Beijing,
> Russia→Moscow, Egypt→Cairo, Greece→Athens, Austria→Vienna, Ireland→Dublin, Portugal→Lisbon,
> Poland→Warsaw, England→London, Norway→Oslo, Sweden→Stockholm, Denmark→Copenhagen,
> Finland→Helsinki, Canada→Ottawa, Australia→Canberra, Thailand→Bangkok, Indonesia→Jakarta,
> Turkey→Ankara, Iran→Tehran, Iraq→Baghdad, Syria→Damascus, Cuba→Havana, Peru→Lima, Kenya→Nairobi,
> Belgium→Brussels, Hungary→Budapest, Netherlands→Amsterdam

Reserves, also single tokens: Philippines→Manila, Afghanistan→Kabul, Lebanon→Beirut, Bulgaria→Sofia,
Pakistan→Islamabad, Chile→Santiago.

**Prompts.** Each fact is written in three wordings. T1 is the main one. T2 and T3 exist to test
whether a result survives rewording.

| Name | Template | Tokens, for France | Used in |
|---|---|---|---|
| T1 | `The capital of {country} is` | `["The", " capital", " of", " France", " is"]`: 5 | every experiment |
| T2 | `The capital city of {country} is` | `["The", " capital", " city", " of", " France", " is"]`: 6 | 1 and 3 |
| T3 | `Q: What is the capital of {country}? A:` | `["Q", ":", " What", " is", " the", " capital", " of", " France", "?", " A", ":"]`: 11 | 1 and 3 |

The tokenizer adds no start token, so in T1 position 0 is `"The"`, position 3 is the country and
position 4, `" is"`, is the last. As a check when loading: `encode(tok, "The capital of France is")`
should give the ids `[785, 6722, 315, 9625, 374]`, and `" Paris"` should be id `12095`.

**Target.** The capital with its leading space, for example `" Paris"`: the one token the model
should produce next. `token_id(tok, " Paris")` gives its id.

**Clean and corrupt pairs.** Experiments 4 and 5 compare two runs that differ in one token:

```
clean     The capital of France is     the model should say " Paris"
corrupt   The capital of Italy is      the model should say " Rome"
```

Both runs are scored on the clean prompt's answer, `" Paris"`. Because the prompts differ only at
position 3, any difference inside the two runs is caused by that one token. Each fact is paired with
the next fact in the list (the last with the first), so every fact is the clean prompt once and the
corrupt prompt once.

**Control prompts.** Eight prompts that have nothing to do with capitals: `The opposite of hot is`,
`Two plus two equals`, `The color of the sky is`, `Monday, Tuesday, Wednesday,`,
`The first month of the year is`, `Once upon a`, `A, B, C, D,`, `Thank you very`. The target of each is
whatever token the model itself puts first. They are used in Experiment 4 to tell "this part matters
for capitals" from "this part matters for everything".

**The number every experiment reads.** `log p(target)`: the log of the probability the model gives the
target as the next token. 0 is certain, −0.7 is about 50%, −2.3 about 10%, −4.6 about 1%. Four uses
of it recur:

| Name | Definition | Meaning |
|---|---|---|
| ceiling | `log p(" Paris")` on the clean prompt, unedited | how sure the model normally is |
| floor | `log p(" Paris")` on the corrupt prompt, unedited | how likely Paris is when the prompt says Italy |
| recovery | (edited corrupt run − floor) / (ceiling − floor) | 0: the edit changed nothing; 1: it brought the clean answer back in full |
| change | edited clean run − ceiling | what the ablation tools return; negative means the part mattered |

A worked example with made-up numbers: with a ceiling of −0.2 and a floor of −9.0, an edited corrupt
run that reads −1.1 has a recovery of (−1.1 + 9.0) / (−0.2 + 9.0) = 7.9 / 8.8 = 0.90.

## What happens in one run

Every experiment either reads something from this process or edits one step of it.

```
 text           "The capital of France is"
                   │  tokenizer: text → tokens
                   ▼
 position          0        1         2        3        4
 token            The    capital     of     France     is
                   │  embedding: each token becomes a vector of 1024 numbers
                   ▼
 notepad           ■        ■         ■        ■        ■     one vector per position

 layer 0           attention (16 heads): each position copies information from itself and
                   from EARLIER positions, never later ones, and adds it to its notepad
                   MLP (3072 neurons): works on each position alone and adds its result
 layer 1           the same again
   ...
 layer 27          the same again
                   ▼
 notepad           ■        ■         ■        ■        ■     after the last layer
                                                        │  only the last position predicts
                                                        ▼  the next token
                       final norm, then unembedding: 1024 numbers → one score per
                       vocabulary token; softmax turns the scores into probabilities
                                                        ▼
                       p(" Paris"), p(" Rome"), ...     we read log p(" Paris")
```

- **Token, position.** A token is the unit the model reads; the toolkit's docstrings say "word". Its
  position is its place in the prompt, counted from 0.
- **Notepad.** The residual stream: one vector per position that every layer adds to and no layer
  overwrites. "The notepad after layer 12 at position 4" is one vector of 1024 numbers.
- **Head.** One of a layer's 16 attention units. It is the only way information moves between
  positions.
- **MLP, neuron.** The other half of a layer. A neuron is one of the MLP's 3072 inner numbers.
- **Earlier positions only.** Positions 0–2 can never see the country at position 3, so they are
  identical in the clean and corrupt runs. Only positions 3 and 4 can differ.

| Experiment | Reads | Edits |
|---|---|---|
| 1 Behaviour | the output probabilities | only the prompt text |
| 2 Input attribution | how the output responds to each token's embedding (a gradient) | for the check, one token at a time |
| 3 Representation | the last position's notepad after every layer | nothing |
| 4 Causal | `log p(target)` | one notepad cell, or one MLP, or one head |
| 5 Mechanism | every head's and MLP's output at the last position, and its gradient | a chosen group of heads and MLPs |

## The experiments

Each one is written the same way: question, input, process, output, how to read it, and a check that
must hold before the result is believed. The predictions come from studies of other models, chiefly
GPT-2 XL ([Meng et al. 2022](https://arxiv.org/abs/2202.05262),
[Geva et al. 2023](https://arxiv.org/abs/2304.14767)). Whether Qwen3-0.6B behaves the same way is what
the experiments find out.

### Experiment 1. Behaviour: does the model know the capitals?

*In one sentence: ask the question 96 times and write down what it says.*

**Question.** Does the model complete each prompt with the right capital, how sure is it, and does
that survive rewording?

**Input.** All 32 facts in all three templates (96 prompts), and the 8 control prompts.

**Process.**

1. Tokenize each prompt and check its length is 5, 6 or 11 tokens. Check each capital is one token.
2. Run each prompt once, unedited: `forward_pass(model, tok, prompt)` from
   [model/inference.py](../../model/inference.py).
3. From the result read the five likeliest next tokens (`"top"`), and from `"probs"` the probability
   and rank of the right capital. Keep the T1 `"probs"`: the floor of a pair is the clean fact's
   capital looked up in the corrupt prompt's probabilities.
4. For each control prompt, take its top token as its target.

**Output.** One row per fact: the model's top token and `log p(capital)` under T1, T2 and T3. One line
per template: how many of 32 it gets right.

**How to read it.**

- The **working set** is every fact whose capital is the top token under T1. Experiments 2–5 use only
  these: a part cannot be shown to matter for an answer the model does not give. Call its size N.
- Each pair's ceiling and floor come from this table.
- If T2 or T3 does much worse than T1, the behaviour depends on wording, and what Experiments 2, 4 and
  5 find holds for T1 only.
- The misses are a result too. The likeliest are facts where a more famous city competes with the
  capital: Canada (Toronto), Australia (Sydney), Turkey (Istanbul).

**Check.** Token counts and ids match [the inputs](#the-inputs). At least 16 facts are in the working
set; if not, add the reserves, or make the best-scoring template the main one, or switch to the Base
checkpoint.

### Experiment 2. Input attribution: which tokens does the answer depend on?

*In one sentence: give each of the five tokens a score for how much it drove the answer, four ways,
and see whether the cheap ways agree with the direct one.*

**Question.** Which tokens does the answer depend on, and do the gradient methods find them?

**Input.** Each working-set fact as a T1 prompt, with its target id. No corrupt prompt.

**Process.** Four scores for each of the 5 tokens.

1. *Gradient × input*: `token_saliency(model, tok, prompt, target_id)`. One forward pass, then one
   backward pass that gives, for every number in every token's embedding, how much `log p(target)`
   would change if that number changed slightly (the gradient). Multiply each gradient by the number
   it belongs to and add up per token. Signed: + means the token pushes toward the target.
2. *Gradient norm*: the same call with `method="grad_norm"`. The length of each token's gradient.
   Unsigned: how sensitive the answer is to that token.
3. *Integrated gradients*: `integrated_gradients(model, tok, prompt, target_id)`. Start from a blank
   prompt (every token replaced by the pad token), walk to the real prompt in 32 equal steps, average
   the gradient over the steps, multiply by (real embedding − blank embedding) and add up per token.
   The 32 steps run as one batch.
4. *Occlusion, the yardstick* (to build): replace one token with the pad token, run, and record the
   change in `log p(target)`. Repeat for each of the 5 positions, as one batch of 5.

**Output.** Per prompt a 5 × 4 table: one row per token, one column per method. All T1 prompts have
the same shape, so average over the working set by position: `"The"`, `" capital"`, `" of"`,
COUNTRY, `" is"`.

**How to read it.**

- Occlusion is the only one of the four that changes the input and measures what happens, so it is the
  reference. A gradient method earns trust on this model if it orders the tokens as occlusion does.
  Report, per method, in how many prompts its top token is occlusion's top token.
- Prediction: under occlusion COUNTRY and `" capital"` matter most among positions 0–3. The last
  position is a special case: blanking it removes the place the prediction is made, so judge the
  methods mainly on positions 0–3.
- Gradient × input may well disagree. On a test with known right answers it scored 0.262 on GPT-2
  small, where the best method scored 0.867 (the report's input-attribution section).

**Check.** The five integrated-gradients scores must add up to about
`log p(target | prompt) − log p(target | blank prompt)`. If the sum is off by more than a tenth of
that gap, raise `steps` to 64 or 128.

### Experiment 3. Representation: where can the answer be read?

*In one sentence: look at the last position's notepad after every layer and ask what can be read off
it, first with the model's own output layer, then with a small trained classifier.*

**Question.** At the last position, from which layer on can the country be read, and from which layer
the answer?

**Input.** For 3a, each working-set fact as a T1 prompt with its target id. For 3b, every working-set
fact in all three templates: 3N prompts, each labelled with the number of its country, 0 to N−1.

**3a. Logit lens**: `logit_lens(nn_model, tok, prompt)`.

1. Run the prompt once and copy the last position's notepad after each of the 28 layers: 28 vectors of
   1024 numbers. The run stops there.
2. Send all 28 through the model's own final norm and unembedding, as if each were the last layer's
   notepad. That gives 28 probability distributions over the vocabulary.
3. Per layer, read the top token and its probability (what the tool returns today), and the target's
   log-probability and rank (to build).

**3b. Probe**: `probe_each_layer(nn_model, train_prompts, train_labels, test_prompts, test_labels)`.

1. Run all 3N prompts and keep the last position's notepad after every layer: 3N × 28 × 1024 numbers.
2. For each layer, train a linear classifier from the 1024 numbers to N country scores, using the
   prompts of two templates (2N examples).
3. Test each layer's classifier on the third template (N prompts it never saw). Hold out each template
   in turn and average the three accuracies. Keep the three apart as well: holding out T3 is the
   hardest test, because its last token is `":"` where the other two end in `" is"`.
4. Control: repeat with the training labels shuffled.

**Output.** Two curves over layers 0–27, averaged over the working set: `log p(target)` under the
lens, and probe accuracy with the shuffled-label accuracy beside it.

**How to read it.**

- The lens answers "if the model stopped after this layer, what would it say?". The **lens layer** is
  the first layer where the target is the top token.
- The probe answers "is the country's identity at the last position in a form one linear layer can
  read?". The **probe layer** is the first layer where accuracy passes 90%. Chance is 1/N.
- Neither shows that the model uses what can be read. The probe also cannot tell "knows the country"
  from "knows the capital", because the two have the same labels. Experiment 4 is there for that.
- Prediction: the probe layer comes well before the lens layer. The country is readable long before
  the answer is.

**Check.** The lens at layer 27 equals the model's real prediction from Experiment 1. The
shuffled-label probe stays near 1/N at every layer.

### Experiment 4. Causal: where is the information used?

*In one sentence: transplant one piece of the France run into the Italy run and see whether Paris
comes back; then switch parts off and see whether Paris goes away.*

**Question.** Layer by layer, where does the information that decides the answer sit, and which MLPs
and heads does the answer need?

**Input.** For 4a, each clean/corrupt pair with the clean target id. For 4b and 4c, each working-set
T1 prompt with its target id. For 4b also the 8 control prompts with their own targets.

**4a. Activation patching**: `activation_patching(nn_model, clean, corrupt, target_id)`, once for the
last position (what the tool does today) and once for the country position (to build). For one pair,
also for positions 0–2, as a check.

1. Run the clean prompt. Save the chosen position's notepad after each of the 28 layers: 28 vectors.
2. Run the corrupt prompt 28 times as one batch. In copy *i*, overwrite that position's notepad after
   layer *i* with the saved clean vector, then let the run go on as normal.
3. Read `log p(target)` from each copy and convert it to a recovery.

Each cell of this grid is one such copy, and the number in it is the recovery:

```
                    after layer    0    1    2   ...   26   27
 position 0   The                  0    0    0   ...    0    0    the same in both runs: these come
 position 1   capital              0    0    0   ...    0    0    before the country and cannot see
 position 2   of                   0    0    0   ...    0    0    it, so overwriting changes nothing
 position 3   France / Italy       ?    ?    ?   ...    ?    0
 position 4   is                   ?    ?    ?   ...    ?    1
```

Some cells are known before running, which makes them checks. Rows 0–2 are 0 everywhere. Position 3 at
layer 27 is 0, because the output is read from position 4 alone. Position 4 at layer 27 is 1, because
its notepad is then exactly the clean one.

**4b. MLP ablation**: `mlp_ablation(nn_model, prompt, target_id)`.

1. Run 29 copies of the clean prompt as one batch: one unedited, and 28 that each have one layer's MLP
   output set to zero at every position.
2. Return each edited copy's `log p(target)` minus the unedited one: 28 changes.
3. Do the same for the 8 control prompts, each with its own target.

**4c. Head ablation**: `head_ablation(nn_model, spec, prompt, layer, target_id)`, for each layer.

1. Run 17 copies of the clean prompt: one unedited, and 16 that each have one head's output set to
   zero at every position.
2. Return 16 changes. Over the 28 layers that is a 28 × 16 table.

**Output.** Averaged over the working set: recovery per layer for positions 3 and 4 (2 × 28); change
per MLP on capital prompts and on control prompts (2 × 28); change per head (28 × 16).

**How to read it.**

- Patching asks "is this piece enough?". A recovery near 1 means the clean answer came back from that
  one cell.
- Prediction: row 3 starts near 1 and falls, row 4 starts near 0 and rises. Where they cross, the
  model has moved what it needs from the country to the last position. The **patching layer** is the
  first layer where row 4 passes 0.5.
- Ablation asks "is this part needed?". A large negative change means the answer suffered without it.
- Compare each MLP's change on capital prompts with its change on control prompts. An MLP that hurts
  both alike is needed for everything, which is common in the first layers. One that hurts capitals
  far more is specific to this task.
- Zeroing puts the model in a state it never met in training, and later layers partly make up for a
  missing part, so one ablation can overstate or understate. Treat 4b and 4c as a first map. Patching
  (4a and Experiment 5) is the stronger evidence.

**Check.** The known cells of the grid. If any is wrong, stop: the patch is landing in the wrong place.

### Experiment 5. Mechanism: which parts do the computing?

*In one sentence: find the few heads and MLPs that write the answer into the last position, then
prove it by transplanting only those.*

**Question.** Which heads and MLPs carry the answer into the last position, and are a few of them
enough?

**Input.** Each clean/corrupt pair with the clean target id. A part is named `("head", layer, head)`
or `("mlp", layer)`, and a circuit is a list of parts.

**Process.**

1. *Rank every part*: `attribution_patching(nn_model, spec, clean, corrupt, target_id)`. Testing 476
   parts one at a time would take 476 runs per pair. This estimates all of them from two runs:
   - run the clean prompt and save every head's and every MLP's output at the last position;
   - run the corrupt prompt, save the same outputs, and with one backward pass get how `log p(target)`
     would change if each output changed slightly (the gradient);
   - score = (clean output − corrupt output) × gradient, added up over the part's numbers. It is the
     estimated rise in `log p(target)` if that part alone were swapped to its clean value.
2. *Average the scores over all pairs* and take the top k parts: the candidate circuit.
3. *Test it for real*: `patch_circuit(nn_model, spec, clean, corrupt, target_id, circuit)`. Run the
   corrupt prompt with those k parts' outputs at the last position replaced by their clean values, all
   at once, and return the recovery.
4. *Sweep* k = 1, 2, 5, 10, 20, 50. For comparison, patch 10 randomly chosen parts, ten times with
   different draws.
5. *Look at the top heads*: `attention_maps(model, tok, clean)`, then
   `top_attended_words(maps, tokens, layer, head, 5)`. Which positions does the last position look at
   through that head?

**Output.** The ranked list of 476 parts; recovery against k with the random-parts recovery beside it;
for each top head, its attention from the last position.

**How to read it.**

- A steep curve (most of the answer back from 10 or 20 of 476 parts) means a small group carries it. A
  slow, even climb means it is spread out.
- Prediction: the top heads look from the last position at the country token. Those are the ones
  moving the country's information across; MLPs in the list act on what has arrived.
- Compare with 4c. Heads that rank high both here (enough) and under ablation (needed) are the firmest
  findings.
- Everything here concerns the last position. Parts that work on the country token itself are out of
  its sight; row 3 of the patching grid is what shows they exist.

**Check.** Patching all 476 parts gives recovery 1.000, since the last position then holds exactly the
clean notepad. Random parts recover close to 0. For the top 20 parts, patch each alone and compare
with its estimate (recovery × (ceiling − floor) is the real rise); where the two orders disagree,
re-rank by the real one.

## How the results fit together

Experiments 3 and 4 each give a layer number for the last position. Their order is the first thing to
look at.

| Name | From | The last position's notepad... |
|---|---|---|
| probe layer | 3b | lets a linear classifier read which country it is |
| patching layer | 4a | is enough, on its own, to produce the answer |
| lens layer | 3a | already decodes to the answer |

Prediction: the probe layer comes first, and the patching and lens layers come later and close
together. Information can be readable long before there is enough of it to fix the answer. Which of
the other two comes first is open. If late layers keep reading the country token, the corrupt run can
still overwrite a transplanted notepad that already decodes to Paris, and the patching layer then
falls after the lens layer.

The write-up is this paragraph with the blanks filled. Each blank is one number from one experiment.

> On `The capital of X is`, Qwen3-0.6B names the right capital for __ of 32 countries, and for __ and
> __ under the two rewordings (1). Blanking a token hurts most at __ and __, and __ of the three
> gradient methods agree (2). At the last position the country is readable from layer __, the notepad
> is enough to produce the answer from layer __, and the answer is the top guess from layer __ (3, 4).
> Before layer __ what the model needs still sits at the country token (4). The MLPs whose removal
> hurts capitals far more than other prompts are in layers __ (4). Heads __ carry the information
> across, and patching the top __ of 476 parts brings back __% of the answer, against __% for the same
> number of random parts (5).

## Optional add-ons

Small, and none is needed for the paragraph above.

- **Do the most active neurons matter most?** This is the question written as a comment in
  `top_neurons` in [ablation.py](../../tools/causal/ablation.py). In the MLP that ranks highest in
  Experiment 5, take three groups of 20 neurons: the most active (`top_neurons`), the strongest direct
  push toward the target (`neuron_direct_effect`), and 20 at random. Switch each group off with
  `ablate_group` and compare the changes. If the second group hurts far more than the first,
  activation size is not importance.
- **Why Paris rather than Rome?** Run the signed methods of Experiment 2 (gradient × input, integrated
  gradients, occlusion) twice, for `" Paris"` and for `" Rome"`, and subtract. That asks which tokens
  favour one answer over the other, and COUNTRY should stand alone.
- **Steering.** `steering_vector(nn_model, " Paris", " Rome", layer)` at the patching layer, then
  `scale_sweep` on the corrupt prompt. Write both words with the leading space: without it `"Rome"`
  splits into two tokens (`"R"`, `"ome"`) in this vocabulary and `"Paris"` does not. A flip shows the
  direction is enough to change the answer, which is weak evidence that the model uses it.

## Before running: what to build

Four small changes to the toolkit and one runner. Everything else is already in `tools/` and tested
on the tiny model. By the repo's convention each new function gets 2–4 tests on the tiny transformer.

| # | Change | Where | Needed for |
|---|---|---|---|
| 1 | Load text-only checkpoints: `AutoModelForCausalLM` and `AutoTokenizer`, wrapped with `TransformersModel(model, tokenizer=tok, task="text-generation")` as `wrap` in [tests/tiny_transformer.py](../../tests/tiny_transformer.py) already does. Point `model.name` and `model.revision` in settings.yaml at Qwen3-0.6B. `anatomy.py` already knows the Qwen3 layout. | [tools/core/loader.py](../../tools/core/loader.py) (its TODO), settings.yaml | everything |
| 2 | Let `activation_patching` take a position; today it is fixed at the last one | [tools/causal/patching.py](../../tools/causal/patching.py) | 4a, the country row |
| 3 | Let `logit_lens` also return the target's probability and rank at each layer | [tools/representation/logit_lens.py](../../tools/representation/logit_lens.py) | 3a, the curve |
| 4 | Occlusion: replace one token at a time with the pad token and read `log p(target)` | new file in `tools/input_attribution/` | 2, the yardstick |
| 5 | A runner that loops the tools over the facts, fixes the random seed (probe training, random parts) and saves each experiment's numbers together with `describe(model, revision)`; the facts and templates in a YAML file, since settings are written once | this folder | all five |

## Order, gates and cost

| Step | Needs | Model runs for N = 24 | Stop unless |
|---|---|---|---|
| 0. Build, run `pytest tests`, load the model | the five changes | a few | tests pass; `describe` shows 28 layers; token ids match [the inputs](#the-inputs) |
| 1. Behaviour | step 0 | about 100 | at least 16 facts in the working set |
| 2. Input attribution | step 1 | about 100 | integrated gradients adds up |
| 3. Representation | step 1 | about 40, plus probe training | lens at layer 27 = real prediction; shuffled probe at chance |
| 4. Causal | step 1 | about 800, of which head ablation is 672 | the known cells of the patching grid |
| 5. Mechanism | step 1; step 4 for the comparison | about 1,850, nearly all `patch_circuit` | all parts → 1.000; random parts → about 0 |

N = 24 is an example; the real N comes out of Experiment 1. Experiments 2 to 5 depend only on
Experiment 1, so they can run in any order. A run is one prompt, or one batch of up to 32 copies of
one prompt; every prompt is 3 to 11 tokens long. No timing has been measured.

This is also the first time the tools meet a real model. The "stop unless" column is there for that:
each check is something that must be true whatever the model does, so a failure means a bug in a tool,
not a discovery.

## Limits

- **Narrow.** One relation, at most 32 facts, one model, and for Experiments 2, 4 and 5 one sentence
  shape. The findings describe this task on this model.
- **Zeroing is blunt.** A switched-off part leaves the model in a state it never saw, and later layers
  partly compensate. Ablation results are a map to test, which is why the control prompts and the
  patching experiments sit beside them.
- **Readable is not used.** The lens and the probe show what can be read from the notepad, not what
  the model goes on to use. Only Experiments 4 and 5 intervene.
- **The lens is weakest early.** It reads early layers with an output layer built for the last one, so
  a miss in early layers does not show the information is absent.
- **Experiment 5 sees the last position only.** What happens at the country token is visible only
  through row 3 of the patching grid.
- **Attribution patching is an estimate.** It is a straight-line guess, so its ranking counts only
  after `patch_circuit` confirms it.
- **Raw prompts on a chat-tuned model.** The behaviour studied is text completion, not chat.

Left out on purpose: sparse autoencoders, which need activations from a large body of text and answer
a different question (which concepts exist), and a second model. Repeating this set on Qwen3.5-0.8B
is the natural next set once this one works.

## What is checked and what is not

Checked while writing this plan:

- **Token splits.** Every prompt and fact above was tokenized with the Qwen vocabulary file
  `qwen.tiktoken` (151,643 tokens, the copy shipped in the `dashscope` 1.20.14 package). The
  [Qwen3 technical report](https://arxiv.org/abs/2505.09388) says Qwen3 uses this tokenizer. It was
  not checked against the tokenizer files of the checkpoint itself; step 0 does that.
- **Layers and heads.** Table 1 of the same report: 28 layers, 16 query heads over 8 key/value heads.
- **What each tool does, returns and costs.** Read from the code in `tools/`.

Not checked:

- **Anything the model outputs.** The model was not run. Every prediction above is a guess from other
  models.
- **The widths** 1024 and 3072, and the exact size of the output layer. `describe` and `model.config`
  print them.
- **The pad token** used as the blank in Experiment 2. `tok.pad_token` prints it.
- **The Hub.** The checkpoint was not downloaded, so the pinned commit, the Base checkpoint's name and
  the checkpoint's own tokenizer files are unconfirmed.
