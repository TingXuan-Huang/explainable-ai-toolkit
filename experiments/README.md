# Experiment plan: one protocol, three domains

Ideas, and a method for designing them, for running this toolkit on three kinds of material:
Chinese traditional art, science, and general language and images. Nothing here has been run yet.
Written 2026-12-09 for Qwen3.5-0.8B, the model in [settings.yaml](../settings.yaml).

## In brief

Run the same small set of experiments in all three domains, not three separate projects. Each
experiment asks one of the questions the toolkit is organized by (which inputs matter, what is
represented, what is used, how it is computed), and the domain is the condition that varies. The
comparison across domains is then the result, for example: "culture-specific facts are stored where
general facts are, but the middle layers read them in Chinese, while science concepts pass through
English".

Two properties of this model make that comparison more interesting than repeating a GPT-2 study:

- **It is bilingual.** Domain and language can be crossed, and they must be: art prompts are
  naturally Chinese and science prompts naturally English, so without crossing, a domain effect
  could be a language effect.
- **It is a hybrid.** Only 6 of its 24 layers use softmax attention; the other 18 use Gated DeltaNet
  linear attention. On Qwen3.5, the two layer types split the work: exact retrieval from context goes
  only through attention, while the output language survives in the recurrent state
  ([Afendulev et al., Findings of EMNLP 2026](https://arxiv.org/abs/2609.04434)). Every experiment
  below can report its result by layer type, which tests that split on new ground.

| Order | Experiment | New code (section 1) | Why this order |
|---|---|---|---|
| 1 | E1 Where facts live | X1–X3, X6, X7 | Uses existing tools; later experiments reuse its runner and items |
| 2 | E2 Which language the model thinks in | X4 | One forward pass per prompt; a clear result either way |
| 3 | E3 Attribute geometry | X9 | `probing.py` exists; has known-answer controls |
| 4 | E4 Visual grounding | X5, X8 | The strongest art-image experiment; has ground truth |
| 5 | E5 Conflicts between sources | X5, X6 | One design in all three domains |
| 6 | E6 Two-hop meaning | X4, X5 | Builds on E2 and E4 |
| Stretch | E7 Rhyme planning, E8 Sparse dictionary | — | High risk at 0.8B |

## 1. What the model and the toolkit allow

### The model

Per its [model card](https://huggingface.co/Qwen/Qwen3.5-0.8B), Qwen3.5-0.8B has 24 layers in 6
blocks. Each block is 3 Gated DeltaNet (linear-attention) layers followed by 1 gated softmax-attention
layer, and every layer has an MLP. Hidden size 1024, MLP width 3584, a vocabulary of 248,320 tied to
the output head, and a vision encoder whose outputs enter the decoder as image tokens. What follows:

- **It knows little specialist material.** Expect most art and science items to fail the screen
  (protocol step 2). Fine-grained connoisseurship is hard even for the largest models: on
  [CArtBench](https://arxiv.org/abs/2604.11632) (1,589 Palace Museum artworks), the best model,
  Qwen3-VL-235B, answers 0.84 of the questions overall but 0.56 of the style-to-period questions,
  and no model beats 0.60 on its 10 original-versus-imitation pairs. Ask a 0.8B model coarse,
  checkable questions.
- **Attention covers 6 of 24 layers.** `attention_maps` and `head_ablation` see only the softmax
  layers (3, 7, 11, 15, 19 and 23 if the card's order holds; `model_spec(model)["attention_layers"]`
  reads the real list). That is 48 query heads in the whole model, so complete head scans are cheap,
  but attention maps miss three quarters of the token mixing. Use gradients, Integrated Gradients and
  patching for attribution, and report results by layer type.
- **Tokens.** Common Chinese characters are usually one token, but frequent words (北宋, 清明) may be
  one token too, numbers split into digits, and English art terms may split. Check every answer with
  `token_id` and design answers of one token. Chinese makes this easy: a surname, a dynasty, a rhyme
  character and an element name are each one character.
- **Prompt format.** Completion prompts work without the chat template; image questions need it.
  With the template, turn thinking off (`encode(..., chat=True, enable_thinking=False)`) so the
  answer is the next token. Use one format per experiment and record it. A base checkpoint,
  [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), exists if completion prompts
  behave badly on the post-trained model.
- **Hardware.** In float32 (the setting in settings.yaml) the weights take about 3.2 GB. Screening
  runs on a CPU; batched patching sweeps want a GPU.

### The toolkit

It runs one text prompt at a time, scores log p(target), and patches only the last position. These
small extensions unlock almost everything below.

| # | Extension | Used by |
|---|---|---|
| X1 | Dataset runner: batch over items, save per-item results with `describe()` metadata, bootstrap confidence intervals | all |
| X2 | Logit difference (target − foil), and the normalized patching effect that `patch_circuit` already computes, for every method | all |
| X3 | Patching at every (layer, position) pair: the causal-tracing heatmap | E1, E4, E6 |
| X4 | A logit lens that returns chosen tokens' probabilities at every layer, not only the top word | E2, E5, E6 |
| X5 | Images through `trace` and `invoke` in observations, interventions and patching, and a helper that finds the image-token positions | E4–E6 |
| X6 | Ablation and patching by layer type: the attention block in 6 layers, the DeltaNet block in 18 (named `linear_attn` in Qwen3-Next-style code; check with `print(model)`), and per head by slicing the input of the block's output projection, as `head_switch` does | E1, E2, E5 |
| X7 | Mean and resample ablation besides zero ablation | every causal test |
| X8 | Image attribution: gradient × input and Integrated Gradients at image-token positions, drawn as a heatmap; occlusion as a check | E4 |
| X9 | Regression probes for continuous labels, and train/test splits by entity | E3 |
| X10 | A text-only loader for Qwen3-0.6B (standard attention in all 28 layers; the TODO in `loader.py`): a model of the same size without the hybrid design, to tell architecture effects from size effects | replication |

## 2. The protocol: how to design each experiment

The [methods report](../reports/Interpretability%20methods%20and%20improvements.md) in this
repository ends on the standard a claim should meet: an intervention changes behaviour as predicted,
a simple baseline does not do as well, and the experimental choices are reported. For each experiment
that means nine steps.

1. **Write the prediction first.** The hypothesis, the metric, and the result that would refute it,
   dated, in the experiment's folder before the first run.
2. **Screen the behaviour.** Build about 200 items per cell. Keep an item if the target is the top
   token and at least about 2 logits above the foil. If fewer than about 60 items survive, the model
   cannot do the task: simplify it or drop it. Keep the failures; they make a separate study of why
   the model fails.
3. **Build minimal pairs.** A clean and a corrupt prompt differ in one factor, share a template, and
   have the same number of tokens (needed for patching by position; `same_length_groups` sorts them).
   Every answer appears as the target in some pairs and as the foil in others, so token frequency
   cancels out; use each pair in both directions.
4. **Cross domain with language.** Write every item in Chinese and in English and analyse the 3 × 2
   design. An effect that appears in only one language is a language effect, not a domain effect.
5. **Localize from cheap to expensive.** Logit lens and gradient attribution for a first look, then
   activation patching over layers × positions, then attribution patching to rank components, then
   real patching of the top components (`patch_circuit`) to confirm the ranking.
6. **Test both directions.** Patching clean values into the corrupt run (denoising) shows a part is
   sufficient; patching corrupt values into the clean run (noising) shows it is necessary. Ablate with
   means or resampled values: zero ablation pushes activations off distribution.
7. **Give each method its baseline.**
   - Probes: a control task with labels shuffled per entity; a probe on the token embeddings
     (before the first layer; the toolkit's layer 0 is that layer's output), which shows what
     spelling alone gives; test entities never seen in training.
   - Steering: a random direction of the same norm, and a prompting baseline.
   - Attribution: random scores, and the randomized-weights sanity check
     ([Adebayo et al. 2018](https://arxiv.org/abs/1810.03292)).
   - Sparse autoencoders: one trained on a randomly initialized copy of the model.
8. **Use many items, a held-out half and error bars.** At least 3 paraphrased templates and 100 pairs
   per cell. Choose layers and components on a discovery half and report on the other half. Give
   bootstrap 95% intervals over items, and correct for multiple comparisons when scanning neurons or
   heads.
9. **Match difficulty before comparing domains.** If art facts are less certain than general facts,
   "art is processed later" may only mean "art is harder". Compare within bins of the clean logit
   difference, and match prompt length.

Give each experiment a folder (`experiments/E1_facts/` with `prediction.md`, `items.jsonl`, `run.py`
and `results/`) and store items as one JSON line per pair, with the same fields in every experiment,
so the cross-domain analysis is a group-by:

```json
{"id": "E1-art-zh-001", "exp": "E1", "domain": "art", "lang": "zh", "template": "catalog",
 "clean": "作品：清明上河图\n作者：", "target": "张",
 "corrupt": "作品：富春山居图\n作者：", "foil": "黄",
 "image": null, "meta": {"artist": "张择端", "foil_artist": "黄公望", "dynasty": "北宋"}}
```

## 3. The experiments

| | Chinese traditional art | Science | General |
|---|---|---|---|
| **E1** Where facts live | painting → painter; painter → dynasty; famous lines | element → symbol; quantity → SI unit | landmark → city |
| **E2** Which language it thinks in | culturally loaded concepts (墨 ink, 竹 bamboo) | 氧 oxygen, 铁 iron, 酸 acid | 狗 dog, 书 book, 水 water |
| **E3** Attribute geometry | tone class (平/仄) and rhyme group; painters' dates | the periodic table | months, city coordinates (known answers) |
| **E4** Visual grounding | seals and inscriptions as shortcuts | synthetic charts | synthetic shapes |
| **E5** Conflicts between sources | an inscription vs the painted content | a stated context vs memory | a word written on an object vs the object |
| **E6** Two-hop meaning | a painted plant → its symbolism | an animal photo → its class | a landmark photo → its country |
| **E7** Rhyme planning | regulated verse | — | — |
| **E8** Sparse dictionary | one SAE on text from all three domains | | |

### E1. Where facts live

**Question.** For facts the model knows, which layers and positions carry them, and which components
read them out? Does a culture-specific fact take the same route as a general one, and does a fact
take the same route in Chinese and in English?

**Items.** A catalog template works in every domain and language; add two natural-language
paraphrases per item.

| Domain | Clean → target | Corrupt → foil |
|---|---|---|
| Art | `作品：清明上河图\n作者：` → 张 (张择端) | `作品：富春山居图\n作者：` → 黄 (黄公望) |
| Art | `姓名：黄公望\n朝代：` → 元 | `姓名：文徵明\n朝代：` → 明 |
| Art | `床前明月光，` → 疑 | `白日依山尽，` → 黄 |
| Science | `Element: gold\nSymbol:` → Au | `Element: silver\nSymbol:` → Ag |
| Science | `物理量：压强\n国际单位：` → 帕 (帕斯卡) | `物理量：能量\n国际单位：` → 焦 (焦耳) |
| General | `Landmark: Eiffel Tower\nCity:` → Paris | `Landmark: Big Ben\nCity:` → London |
| General | `地标：埃菲尔铁塔\n城市：` → 巴 (巴黎) | `地标：自由女神像\n城市：` → 纽 (纽约) |

Two pitfalls:
- **Names that contain the answer.** 唐寅 is a Ming painter, so a prompt naming him invites copying
  唐; 罗马斗兽场 contains 罗马. Drop such items, or keep a few on purpose to compare copying with
  recall.
- **Famous lines are memorized text.** Completing 床前明月光 is recall, so it belongs here, not in E7.

**Method.** X3 heatmap of the normalized patching effect over layers × positions, averaged per cell;
then `mlp_ablation` and X6 ablation by layer type; then `attribution_patching`, and `patch_circuit`
on its top parts; then `logit_lens` and `neuron_direct_effect` at the layer where the answer appears.

**Predictions.**
- As in GPT ([Meng et al. 2022](https://arxiv.org/abs/2202.05262)) and Mamba
  ([Sharma et al. 2024](https://arxiv.org/abs/2404.03646)), the fact is recalled at the last token of
  the subject in middle layers and moved to the last position later.
- In this hybrid, the move to the last position may run through the 6 attention layers. Test it
  rather than assume it: the hybrid result above concerns copying from context, and moving a
  subject's attribute may also work through the recurrent state.
- The comparison: after matching confidence, do art facts sit at a different depth than general
  facts? Does a fact use the same components in Chinese and English? Correlate the per-component
  patching effects across languages, item by item.

**Controls.** Confidence bins; equal token counts; random sets of components of the same size;
discovery and confirmation halves.

### E2. Which language the model thinks in

**Question.** In Llama-2, middle layers decode a concept as an English word before the output
language appears ([Wendler et al. 2024](https://arxiv.org/abs/2402.10588)). The semantic hub
hypothesis says middle layers share one space across languages and modalities, which the logit lens
reads in the dominant pretraining language ([Wu et al. 2024](https://arxiv.org/abs/2411.04986)). For
a model trained heavily on both Chinese and English, is that space read in Chinese, in English, or
does it depend on the domain: Chinese for 墨, English for oxygen?

**Items.** Translate between two languages that are neither English nor Chinese (screen which pair
the model handles; French to German, for example), so that neither candidate pivot word is in the
prompt:

```
Français: "fleur" - Deutsch: "Blume"
Français: "montagne" - Deutsch: "Berg"
Français: "encre" - Deutsch: "
```

At every layer, read P(" ink"), P(墨) and P(the German answer). Each concept needs a one-token name
in English and in Chinese:
- art and culture: 墨 ink, 竹 bamboo, 笔 brush, 印 seal, 纸 paper, 诗 poem, 龙 dragon, 茶 tea
- science: 氧 oxygen, 铁 iron, 酸 acid, 光 light, 力 force, 星 star, 碳 carbon, 电 electricity
- general: 狗 dog, 书 book, 水 water, 门 door, 鱼 fish, 鸟 bird, 车 car, 花 flower

Specialist art terms (皴法, 宣纸, 篆书) rarely have one-token English names, so the art list leans on
culturally loaded everyday words. For specialist terms use the patching method below, which does not
need one-token words.

**Method.** The X4 logit lens, one forward pass per prompt. Then cross-lingual patching
([Dumas et al. 2025](https://arxiv.org/abs/2411.08745)): patch the last-position residual of a prompt
translating concept A into a prompt translating concept B, one layer at a time, and see where the
output becomes A in B's target language. On Llama-2 they found the output language is fixed at
earlier layers than the concept.

**Hybrid prediction.** On Qwen3.5 the answer's value came from the attention cache and its language
from the recurrent state ([Afendulev et al.](https://arxiv.org/abs/2609.04434)). If that carries
over, patching only the DeltaNet blocks from a prompt with another target language should switch the
output language and keep the concept, and patching only the attention blocks should do the reverse.
Their interventions act on caches between a context and a question; this is the analogue inside one
forward pass, so treat it as a prediction to test, not a replication.

**Controls.** The logit lens is unreliable in early layers: read middle and late layers, and confirm
with patching. English science words may simply be frequent tokens, so compare with a
frequency-matched word list. Use at least three templates.

**Image version** (after X5). Replace the source word with a picture of the object and ask for its
name in German. If the middle layers decode the same pivot word for the picture as for the word, the
picture has entered the same space.

### E3. Attribute geometry

**Question.** At which layer does an attribute become linearly readable, what shape does it take (a
line, a circle, a spiral, clusters), and does moving along that shape change behaviour?

**Art: classical prosody.** Classical verse sorts characters into level (平) and oblique (仄) tones by
the 平水韵 rhyme table, which records Middle Chinese, not modern Mandarin. The two systems disagree on
the old entering-tone (入声) characters, which Mandarin spread over all four tones: 白, 国, 竹, 十,
石, 学 and 福 are rising tone today (level, by the modern rule) but oblique in classical verse; 一,
黑, 八 and 出 are high level today and also oblique in classical verse. Train one probe on characters
where the two systems agree, then look at its predictions on the entering-tone characters, where they
disagree. The system its predictions follow tells you whether the model encodes classical prosody or
modern pronunciation. Probe rhyme groups the same way: 光, 霜 and 乡 are all in 七阳; 流 and 楼 are in
十一尤. Read each character in a few neutral frames and average.

**Art: time.** A regression probe for painters' birth years, or for dynasty order (唐 < 宋 < 元 < 明 <
清), at the last token of the name, like the linear time direction of
[Gurnee & Tegmark 2023](https://arxiv.org/abs/2310.02207). Test on painters the probe never saw.

**Science: the periodic table.** Llama models arrange elements on a 3D spiral that tracks the periodic
table, and interventions along it work from about layer 20 on
([Lei & Cooper 2025](https://arxiv.org/abs/2502.10871)). Repeat this on a small bilingual hybrid and
add a test that Chinese provides. A Chinese element name is one character whose radical states the
element's form at room temperature: 钅 for metals (铁, 铜, 钠), 气 for gases (氧, 氢, 氦), 石 for solid
non-metals (碳, 硅, 硫), 氵 or 水 for liquids (溴, 汞). A probe for gas, liquid or solid can therefore
succeed on Chinese names by reading the radical. Train on English names and test on Chinese names
(and the reverse, and on symbols such as Fe). Transfer means one representation of the element shared
across scripts; success only within Chinese means the radical. Add a regression probe for atomic
number and a PCA plot to look for the spiral.

**General: known answers first.** Months and days of the week lie on circles
([Engels et al. 2024](https://arxiv.org/abs/2405.14860)); places and dates are linearly decodable
([Gurnee & Tegmark 2023](https://arxiv.org/abs/2310.02207)). Run these first: if the pipeline cannot
find the circle of months in this model, fix the pipeline before trusting the art and science results.

**Causal step.** Readable is not the same as used. For each attribute with a clean direction, steer
along it (a difference of means) and erase it (project it out, as LEACE does), and check the
behaviour it should drive: the rhyme group of the predicted character, the atomic number the model
states, the dynasty it names. Report both interventions next to random directions of the same norm.

### E4. Visual grounding

**Question.** Which parts of an image does the answer depend on, and are they the parts that should
matter?

**Art: seals and inscriptions as shortcuts.** Chinese paintings carry red seals (印章) and
inscriptions (题跋) that can give the answer away, as when a classifier recognized horses by a
photographer's copyright tag ([Lapuschkin et al. 2019](https://www.nature.com/articles/s41467-019-08987-4)).
Ask questions a 0.8B model can answer (screen them): the subject (山水, 花鸟 or 人物), ink only or
colour (水墨 or 设色), perhaps 工笔 or 写意.
1. Run a positive control first: 画上有印章吗？ Attribution should land on the seals. If it does not,
   the attribution method fails on this model, and the rest of E4 cannot be trusted.
2. Measure the share of positive attribution inside seal and inscription regions against brushwork
   regions.
3. Remove the seals and inscriptions (inpaint them) and measure the change in accuracy; paste seals
   from other paintings into empty areas and measure again.

Seal masks can be made automatically, because seals are saturated red; inscriptions need a few
hundred boxes drawn by hand. For images, use the CC0 open-access collections of The Met, the
Cleveland Museum of Art and the Smithsonian's National Museum of Asian Art; for question ideas,
CArtBench.

**Science: synthetic charts.** Matplotlib bar and line charts with known geometry: "Which bar is
tallest? Answer with its letter." The tallest bar and its label are the ground-truth region. Score
the attribution by whether its peak falls inside the region (the pointing game) and by the share of
attribution inside it. Vary the distractor bars.

**General: synthetic shapes.** "What colour is the circle?" with a square and a triangle in other
colours, drawn with PIL, or CLEVR scenes. The circle's mask is the ground truth.

**Method.** X8 attribution at image-token positions (Integrated Gradients from a blurred copy of the
image as the baseline), occlusion maps as a check that needs no gradients, and X3 patching by region:
copy the image tokens of one region from the clean image (red circle) into the run on the corrupt
image (blue circle), and see which regions carry the answer and at which layer it reaches the last
position. In LLaVA-style models, object information sits in a small subset of image tokens and is
read out at the last position ([Neo et al. 2024](https://arxiv.org/abs/2410.07149);
[Basu et al. 2024](https://arxiv.org/abs/2406.04236), who also found it stored in earlier layers than
in text-only models). Test whether that readout runs through the attention layers here.

**Design detail.** Fix the image resolution. The processor turns an image into a number of tokens
that depends on its size, and positions must line up between clean and corrupt images.

### E5. Conflicts between sources

**Question.** When two sources point to different answers, which one wins, and where is the
competition settled?

| Domain | Source A | Source B | Prompt |
|---|---|---|---|
| General | a picture of an apple | the word "pear" (梨) written on it | What fruit is this? |
| Science | memory: gold is Au | context: "In this exercise, the symbol for gold is Ag." | The chemical symbol for gold is |
| Art | the painting shows a landscape | an inscription, or the prompt, calls it 花鸟 | 这幅画属于山水、花鸟还是人物？ |

The general row is the typographic attack found in CLIP
([Goh et al. 2021](https://distill.pub/2021/multimodal-neurons/)).

**Metric.** Context reliance per item: P(context answer) / (P(context answer) + P(other answer)).
The X4 logit lens on both candidates shows the layer where they part.

**Method.** Head ablation in the attention layers, X6 block ablation in the DeltaNet layers, MLP
ablation. In text-only models, "memory heads" and "context heads" combine the conflicting information
in later layers, and pruning them shifts the balance ([Jin et al. 2024](https://arxiv.org/abs/2402.18154)).
Hybrid prediction: since exact retrieval from context goes through attention, ablating the attention
layers should lower context reliance and leave memory answers intact.

**Comparison.** Is the model more stubborn about science facts than general ones? Does written text
beat the visual content more often in paintings, where text is a normal part of the picture, than in
everyday photos?

### E6. Two-hop meaning

**Question.** Asked what a painted plant symbolizes, does the model first represent the plant (竹)
and then its meaning (气节), as Claude does for "the capital of the state containing Dallas"
(Dallas → Texas → Austin) ([Lindsey et al. 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html))?

**Items.** Art: 梅 (endurance in the cold), 兰 (nobility), 竹 (integrity), 菊 (retirement from public
life), 松 and 鹤 (long life), 牡丹 (wealth and rank), 莲 (purity). Choose items whose expected answers
start with different characters (气节, 隐逸, 长寿, 富贵, 清廉 ...), so first-token logit differences
work. Science: a photo of a whale → "whale" → "mammal". General: a photo of a landmark → its name →
its country.

**Method.** The X4 logit lens at the last position: does 竹 (or " bamboo") appear in the middle
layers before 气节? Then intervene on the bridge. Swap the picture (bamboo → plum blossom) and check
that both the middle-layer word and the final answer change. Patch the middle-layer residual of a text
prompt about 梅 into the picture prompt about 竹, and see whether the answer becomes the plum's meaning.

**Controls.** A text-only version, with the plant named in words, separates the visual hop from the
semantic one. Keep only items where the model names the object correctly.

### E7. Rhyme planning (stretch)

**Why Chinese verse helps.** In a 五言 or 七言 quatrain the lines have fixed lengths and the even
lines rhyme, so both the place where a plan would sit (the punctuation before a rhyming line) and the
place where it would show (that line's last character) are known in advance.

**What to expect.** Claude 3.5 Haiku plans rhymes at the line break
([Lindsey et al. 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)). Across
Qwen3, Gemma-3 and Llama-3 at scales up to 70B, a probe's advantage at the line break grew with scale
and was near zero for Qwen3 and Llama-3 at 0.6B to 8B; only Gemma-3-27B causally used the line-break
site, and the other models kept conditioning on the last word of the first line
([Ma & Rui 2026](https://arxiv.org/abs/2605.07984)). At 0.8B, expect no plan. A well-controlled
negative result is still a result, and the Chinese form is a new test of the question.

**Steps.**
1. Gate: on newly written first couplets (famous poems test recall, which belongs in E1), does the
   model end line 2 in the right rhyme group more often than chance? If not, stop, or move to
   Qwen3.5-4B.
2. Probe the residual at the line-break punctuation, and at the previous rhyme character, for the
   rhyme group of the coming line's last character.
3. Patch each of those sites from a context with another rhyme group and measure how often the final
   character follows. Ma & Rui's design includes the baselines to copy: a zero vector, and the residual
   of an unrelated prompt.

### E8. Sparse dictionary (stretch)

Train the TopK SAE in `sparse_autoencoder.py` on one middle layer's residuals over a mixed corpus:
classical poems, writing about art, science text and general text, in both languages. Look for domain
features (ink-and-brush vocabulary, dynasty names, element names, units) with `top_activations` and
`latent_words`; check whether a feature fires in both languages; test any feature you name with
steering and ablation; compare its direction with the probe directions from E3. As the methods report
concludes, sparse dictionaries are better at discovering concepts you did not list than at acting on
ones you know. Check `sae_quality`, and compare with an SAE trained on a randomly initialized copy of
the model.

## 4. More ideas

- **Calligraphy content and style.** Render the same characters in regular, clerical, seal and
  running scripts from fonts, which gives every combination of character and script. Which image
  tokens and layers carry the character, and which carry the script?
- **Opera masks (京剧脸谱).** Colour → character trait (red for loyalty, black for integrity, white for
  treachery): a two-hop question with colour as the bridge.
- **Rebuses.** 蝙蝠 → 福 (fortune) and 鱼 → 余 (surplus) work through words that sound alike. Does the
  model reach the meaning through sound or through a stored pairing? Invented rebuses tell them apart.
- **SMILES functional groups.** Attribution over SMILES tokens, scored against the atoms RDKit marks as
  the group.
- **Taxonomy.** Are "animal", "mammal" and "dog" encoded as orthogonal directions, as
  [Park et al. 2024](https://arxiv.org/abs/2406.01506) found, and in the same way in Chinese and English?
- **Indirect object identification in a hybrid.** "When Mary and John went to the store, John gave a
  drink to" → Mary, and 张伟和李娜去了商店，张伟把饮料递给了 → 李. With only 48 softmax heads, a
  complete search for the heads that move names is cheap.
- **Base versus post-trained.** Does Qwen3.5-0.8B-Base keep facts where the post-trained model does?
- **Editing a fact across languages.** Insert a false fact about a painting in Chinese with a rank-one
  edit at the site E1 finds, and test whether recall in English changes: a direct test of a shared
  store of facts.

## 5. Data sources

| Domain | Text | Images |
|---|---|---|
| Art | The open-source chinese-poetry collection (全唐诗 and 全宋词 as JSON); a digitized 平水韵 table; pypinyin for Mandarin tones; Wikidata (creator P170, inception P571) for paintings, artists and dates, checked by hand | CC0 open access at The Met, the Cleveland Museum of Art and the Smithsonian's National Museum of Asian Art; question ideas from CArtBench and [VULCA-Bench](https://arxiv.org/abs/2601.07986) |
| Science | Element data from the `mendeleev` package or PubChem; SI units by hand; SMILES with RDKit | Matplotlib charts; RDKit molecule drawings |
| General | CounterFact (from ROME); indirect-object templates; GeoNames for city coordinates | PIL drawings; CLEVR; photos with text added for E5 |

## 6. The first two weeks

1. Run `demo.py` on the real model and check what the tests assume: the logit lens's last layer
   matches the prediction, and patching the last layer restores the clean answer. Save `describe()`.
2. Build X1–X3.
3. Write about 200 E1 items per cell (3 domains × 2 languages) and screen them.
4. Build X6 and X7, run the E1 heatmaps and the mean ablations by layer type, and write a one-page
   summary.
5. Add X4 and run E2.

Then E3, then image support (X5 and X8) for E4 to E6.
