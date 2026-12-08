# Causal intervention methods for interpreting transformer language models, and how each has been improved (state of the field as of December 2026)

Provenance legend used on every bullet:
- **[V]** = the source page or a search result for it was opened/checked in this research session (Dec 2026).
- **[R]** = cited from the researcher's prior knowledge of a well-known paper; the URL was not re-fetched this session. Paper identity is high-confidence, but exact numbers should be spot-checked before being quoted in a final report.

Dates are given per claim. "Older" = 2020-2023 foundational results; "recent" = 2024-2026.

---

## Key Question 1 — For each method: what is the original formulation and what question does it answer?

### Takeaway
All six method families answer variants of one counterfactual question ("if I change this internal quantity, does the output change?"), but they differ in what is changed (a whole component, a path, a subspace, or a direction) and what it is changed to (zero, a mean, a resample, a counterfactual run's value, or an added vector). Ablation asks "is this component necessary?", patching asks "does this component carry the information that distinguishes two inputs?", causal abstraction/DAS asks "does this subspace implement a named high-level variable?", and steering asks "does adding this direction produce the behaviour?".

### Cited Findings

**Ablation (knockout)**
- Zero ablation (set a head/neuron/layer output to 0) is inherited from pruning-style analyses such as Michel, Levy & Neubig, "Are Sixteen Heads Really Better than One?" (2019), which masked attention heads and measured the performance drop. It answers "does performance survive removal of this component?" **[R]** — [Michel et al. 2019](https://arxiv.org/abs/1905.10650)
- Mean ablation (replace the activation with its mean over a reference distribution) was popularised for circuits by Wang, Variengien, Conmy, Shlegeris & Steinhardt, "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small" (2022), which knocked out components with means over a reference ("ABC") distribution rather than zeros, arguing zero is an arbitrary point. **[R]** — [Wang et al. 2022](https://arxiv.org/abs/2211.00593)
- Resample ablation (replace the activation with the value it takes on a different, randomly drawn input) is the core operation of causal scrubbing: Chan, Garriga-Alonso, Goldowsky-Dill, Greenblatt, Nitishinskaya, Radhakrishnan, Shlegeris & Thomas, "Causal Scrubbing: a method for rigorously testing interpretability hypotheses" (Redwood Research, Dec 2022). It tests a hypothesis by resampling every activation the hypothesis says should not matter. **[R]** — [Chan et al. 2022, Alignment Forum](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing)
- Optimal ablation (OA): Li & Janson, "Optimal ablation for interpretability" (arXiv Sept 2024; NeurIPS 2024 spotlight). Replaces a component's value with the single constant that minimises the expected loss of the ablated model; component importance = the remaining loss gap. **[V]** — [Li & Janson 2024](https://arxiv.org/abs/2409.09951); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c55e6792923cc16fd6ed5c3f672420a5-Abstract.html)

**Activation patching / causal tracing / interchange interventions**
- Causal mediation analysis for neural LMs: Vig, Gehrmann, Belinkov, Qian, Nevo, Singer & Shieber, "Investigating Gender Bias in Language Models Using Causal Mediation Analysis" (NeurIPS 2020). Changes the input (e.g. swaps a gendered word), then holds or sets a mediator (neuron/head) to measure total, direct and indirect effects. **[R]** — [Vig et al. 2020](https://arxiv.org/abs/2004.12265). The direct/indirect-effect definitions come from Pearl, "Direct and Indirect Effects" (2001). **[R]** — [Pearl 2001](https://arxiv.org/abs/1301.2300)
- Interchange interventions: Geiger, Richardson & Potts, "Neural Natural Language Inference Models Partially Embed Theories of Lexical Entailment and Negation" (2020) and Geiger, Lu, Icard & Potts, "Causal Abstractions of Neural Networks" (NeurIPS 2021). Run the model on a base input, overwrite a representation with its value from a source input, and check whether the output matches what a high-level causal model predicts. **[R]** — [Geiger et al. 2020](https://arxiv.org/abs/2004.14623); [Geiger et al. 2021](https://arxiv.org/abs/2106.02997)
- Causal tracing: Meng, Bau, Andonian & Belinkov, "Locating and Editing Factual Associations in GPT" (ROME, 2022). Corrupts subject-token embeddings with Gaussian noise, then restores the clean hidden state at one (layer, token) site at a time and measures recovery of the correct answer's probability (an indirect effect). **[R]** — [Meng et al. 2022](https://arxiv.org/abs/2202.05262)
- Path patching: introduced in the IOI paper (Wang et al. 2022) and formalised in Goldowsky-Dill, MacLeod, Sato & Arora, "Localizing Model Behavior with Path Patching" (2023). Patches only along a specified sender-to-receiver path, freezing all other paths, to isolate direct from mediated effects. **[R]** — [Goldowsky-Dill et al. 2023](https://arxiv.org/abs/2304.05969)
- A unifying history of these as one causal-mediation framework with different choices of mediator is Mueller et al., "The Quest for the Right Mediator: A History, Survey, and Theoretical Grounding of Causal Interpretability" (2024). **[R]** — [Mueller et al. 2024](https://arxiv.org/abs/2408.01416)

**Attribution patching**
- Nanda, "Attribution Patching: Activation Patching At Industrial Scale" (blog, 2023): a first-order Taylor approximation to activation patching, effect ≈ (a_corrupt − a_clean) · ∂metric/∂a, so every component is scored with two forward passes and one backward pass. **[R]** — [Nanda 2023](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching)
- Edge attribution patching (EAP): Syed, Rager & Conmy, "Attribution Patching Outperforms Automated Circuit Discovery" (2023) applies the same approximation to edges of the computational graph. **[V, title via search]** — [Syed et al. 2023](https://arxiv.org/abs/2310.10348)

**Automated circuit discovery**
- ACDC: Conmy, Mavor-Parker, Lynch, Heimersheim & Garriga-Alonso, "Towards Automated Circuit Discovery for Mechanistic Interpretability" (NeurIPS 2023). Walks the computational graph from output to input, patching each edge with a corrupted value and deleting it if the KL divergence to the full model rises by less than a threshold. **[R]** — [Conmy et al. 2023](https://arxiv.org/abs/2304.14997)
- Edge Pruning: Bhaskar, Wettig, Friedman & Chen, "Finding Transformer Circuits with Edge Pruning" (NeurIPS 2024). Frames circuit discovery as gradient-based optimisation of continuous masks over edges with a sparsity penalty. **[R]** — [Bhaskar et al. 2024](https://arxiv.org/abs/2406.16778)

**Causal abstraction and DAS**
- Geiger et al., "Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability" (arXiv 2023; JMLR 2025) gives the formal account: a network implements an algorithm if interchange interventions on aligned low-level variables reproduce the high-level model's counterfactual behaviour. **[R]** — [Geiger et al. 2023](https://arxiv.org/abs/2301.04709)
- Distributed Alignment Search (DAS): Geiger, Wu, Potts, Icard & Goodman, "Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations" (2023). Finds the alignment by gradient descent over a learned rotation rather than brute-force search, and drops the assumption that each high-level variable lives in a disjoint set of neurons. **[V]** — [Geiger et al. 2023, DAS](https://arxiv.org/abs/2303.02536)
- Boundless DAS: Wu, Geiger, Icard, Potts & Goodman, "Interpretability at Scale: Identifying Causal Mechanisms in Alpaca" (NeurIPS 2023). Learns the subspace boundaries (dimensionality) as well as the rotation, scaling DAS to a 7B model. **[R]** — [Wu et al. 2023](https://arxiv.org/abs/2305.08809)

**Activation steering / representation engineering**
- Optimised steering vectors: Subramani, Suresh & Peters, "Extracting Latent Steering Vectors from Pretrained Language Models" (2022). **[R]** — [Subramani et al. 2022](https://arxiv.org/abs/2205.05124)
- Activation Addition (ActAdd): Turner, Thiergart, Leech, Udell, Vazquez, Mini & MacDiarmid, "Steering Language Models With Activation Engineering" (2023; first as a LessWrong post, May 2023). Adds the scaled activation difference of one prompt pair (e.g. "Love" minus "Hate") to the residual stream at one layer. **[R]** — [Turner et al. 2023](https://arxiv.org/abs/2308.10248); [LessWrong post](https://www.lesswrong.com/posts/5spBue2z2tw4JuDCx/steering-gpt-2-xl-by-adding-an-activation-vector)
- Inference-Time Intervention (ITI): Li, Patel, Viégas, Pfister & Wattenberg (2023) shifts activations of probe-selected attention heads along "truthful" directions. **[R]** — [Li et al. 2023](https://arxiv.org/abs/2306.03341)
- Representation Engineering (RepE): Zou et al., "Representation Engineering: A Top-Down Approach to AI Transparency" (2023) derives reading/control vectors from contrastive stimuli (e.g. PCA over activation differences). **[R]** — [Zou et al. 2023](https://arxiv.org/abs/2310.01405)
- Contrastive Activation Addition (CAA): Rimsky (Panickssery), Gabrieli, Schulz, Tong, Hubinger & Turner, "Steering Llama 2 via Contrastive Activation Addition" (2023; ACL 2024). Averages residual-stream differences over many positive/negative behaviour examples and adds the mean vector at all post-prompt positions. **[R]** — [Rimsky et al. 2023](https://arxiv.org/abs/2312.06681)
- Function vectors: Todd, Li, Sharma, Mueller, Wallace & Bau, "Function Vectors in Large Language Models" (2023; ICLR 2024). Uses causal mediation over in-context-learning prompts to find a few attention heads whose summed output, when added in a zero-shot context, triggers the task. **[R]** — [Todd et al. 2023](https://arxiv.org/abs/2310.15213). Parallel work: Hendel, Geva & Globerson, "In-Context Learning Creates Task Vectors" (2023). **[R]** — [Hendel et al. 2023](https://arxiv.org/abs/2310.15916)
- SAE feature steering: Templeton et al., "Scaling Monosemanticity" (Anthropic, May 2024) clamps sparse-autoencoder features to high values to change behaviour (the "Golden Gate" demonstration). **[R]** — [Templeton et al. 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/)
- ReFT: Wu, Arora, Wang, Geiger, Jurafsky, Manning & Potts, "ReFT: Representation Finetuning for Language Models" (NeurIPS 2024). Trains small interventions on hidden representations (LoReFT edits a low-rank subspace) with base weights frozen, derived directly from the DAS/interchange-intervention formalism. **[R]** — [Wu et al. 2024](https://arxiv.org/abs/2404.03592)
- Conditional Activation Steering (CAST): Lee, Padhi, Ramamurthy, Miehling, Dognin, Nagireddy & Dhurandhar, "Programming Refusal with Conditional Activation Steering" (Sept 2024; ICLR 2025 spotlight). Checks the input's activation pattern against a "condition vector" at inference and applies the steering vector only when it matches; no weight optimisation. **[V]** — [Lee et al. 2024](https://arxiv.org/abs/2409.05907)

### Inferences
- The methods form a ladder of specificity: ablation (necessity of a component) → patching (information carried between two specific inputs) → path patching (which route carries it) → DAS (which subspace encodes which variable) → steering (sufficiency of a direction for a behaviour). A report can present later methods as answering sharper versions of the earlier question.
- ReFT and CAST are best described as descendants of interchange interventions and CAA respectively, not independent inventions; ReFT in particular reuses the DAS intervention form as a fine-tuning primitive.

### Gaps
- Zero ablation has no single "original paper" in the transformer-interpretability literature; Michel et al. 2019 is a representative early use, not a definitional source.
- I did not re-open the Vig, Geiger, Meng, Wang, Conmy or Turner papers this session; descriptions are from prior knowledge and are standard, but verbatim details should be spot-checked.

---

## Key Question 2 — What are the documented failure modes?

### Takeaway
The failure modes cluster into four groups: (a) the replacement value takes the model off-distribution (zero ablation, Gaussian noising, large steering coefficients); (b) the model compensates downstream, so measured total effects understate importance (backup heads, hydra effect, self-repair); (c) results depend on analyst choices that are rarely reported (ablation type, metric, corruption, patching direction, granularity); and (d) cheap approximations or expressive learned interventions give misleading answers (attribution patching's linearisation, subspace-patching illusions, non-linear alignment maps, steering vectors that reverse or fail on many inputs).

### Cited Findings

**Ablation**
- Off-distribution values: the causal-scrubbing authors argue zero and mean ablation put the model in activation regimes it never sees in training, so a performance drop may reflect the disruption rather than the lost information; they recommend resampling instead (Dec 2022). **[R]** — [Chan et al. 2022](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing)
- Li & Janson (2024) argue that zero, mean and resample ablation all conflate "information removed" with "arbitrary perturbation injected", motivating OA. **[V]** — [Li & Janson 2024](https://arxiv.org/abs/2409.09951)
- Backup behaviour: the IOI paper (2022) reported "backup name mover" heads that take over when primary name-mover heads are knocked out. **[R]** — [Wang et al. 2022](https://arxiv.org/abs/2211.00593)
- Hydra effect: McGrath, Rahtz, Kramár, Mikulik & Legg, "The Hydra Effect: Emergent Self-repair in Language Model Computations" (Google DeepMind, July 2023). Ablating one attention layer causes a later layer to compensate; late MLP layers also act to down-regulate the top token. The paper notes total effect usually still drops on average and sometimes only one head grows in importance. **[V]** — [McGrath et al. 2023](https://arxiv.org/abs/2307.15771)
- Self-repair across the full distribution: Rushing & Nanda, "Explorations of Self-Repair in Language Models" (ICML 2024) measured it for individual heads on the pretraining distribution; self-repair is imperfect and noisy, LayerNorm rescaling accounts for up to roughly 30% of it, and sparse "anti-erasure" neurons contribute. **[V]** — [Rushing & Nanda 2024](https://arxiv.org/abs/2402.15390)
- Sensitivity to methodology: Miller, Chughtai & Saunders, "Transformer Circuit Faithfulness Metrics Are Not Robust" (July 2024; COLM 2024) show circuit faithfulness scores change substantially with small changes in six ablation choices (granularity, component type, ablation value such as zero/mean/resample, token positions, direction, and the set ablated), and conclude that the task a circuit must perform depends on the ablation used to test it. **[V]** — [Miller et al. 2024](https://arxiv.org/abs/2407.08734); [LessWrong discussion](https://www.lesswrong.com/posts/kp5h6khwrK47psMaA/transformer-circuit-faithfulness-metrics-are-not-robust)

**Activation patching / causal tracing**
- Corruption and metric sensitivity: Zhang & Nanda, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods" (Sept 2023; ICLR 2024) show that Gaussian-noise corruption (as in causal tracing) versus symmetric token replacement, and probability versus logit-difference metrics, can yield different localisation conclusions; Gaussian noising can push the model off-distribution. **[R]** — [Zhang & Nanda 2023](https://arxiv.org/abs/2309.16042)
- Direction asymmetry: Heimersheim & Nanda, "How to use and interpret activation patching" (April 2024) stress that denoising (clean activations patched into a corrupted run) tests sufficiency while noising (corrupted activations patched into a clean run) tests necessity, and that the two are not interchangeable (e.g. for AND- versus OR-like circuits). The guide says patching has many subtleties in application and interpretation. **[V, existence and framing via search; details R]** — [Heimersheim & Nanda 2024](https://arxiv.org/abs/2404.15255)
- Localisation does not imply editability: Hase, Bansal, Kim & Ghandeharioun, "Does Localization Inform Editing?" (2023) found causal-tracing localisation does not predict which layer is best to edit. **[R]** — [Hase et al. 2023](https://arxiv.org/abs/2301.04213)
- Limits of counterfactual dependence itself: Mueller, "Missed Causes and Ambiguous Effects: Counterfactuals Pose Challenges for Interpreting Neural Networks" (2024) argues counterfactual tests miss overdetermined causes and are not transitive. **[R]** — [Mueller 2024](https://arxiv.org/abs/2407.04690)

**Attribution patching**
- Kramár, Lieberum, Shah & Nanda, "AtP*: An efficient and scalable method for localizing LLM behaviour to components" (Google DeepMind, March 2024) identify two classes of false negatives: (1) attention saturation, where a gradient is a poor approximation when a query/key feeds a saturated softmax; (2) cancellation, where direct and indirect effects nearly cancel so small errors make the estimated total effect look far too small. **[V]** — [Kramár et al. 2024](https://arxiv.org/abs/2403.00745)
- The 2025 open-problems review (Sharkey, Chughtai and 27 co-authors, Jan 2025) flags that attribution patching's gradients give only a first-order approximation to the effect of ablating a component, leaving reliability an open issue. **[V]** — [Sharkey et al. 2025](https://arxiv.org/abs/2501.16496)
- A stark example of the linearisation error: for GPT-2 Large MLP outputs on IOI, plain attribution patching's correlation with true activation patching is reported as 0.006 (Jafari, Eberle, Khakzar & Nanda, Aug 2025). **[V]** — [Jafari et al. 2025](https://arxiv.org/abs/2508.21258)

**Automated circuit discovery**
- Overlap is not faithfulness: Hanna, Pezzelle & Belinkov, "Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms" (March 2024; COLM 2024) show that a circuit can overlap strongly with a reference circuit without reproducing the model's behaviour. **[V, title/venue framing via search; details R]** — [Hanna et al. 2024](https://arxiv.org/abs/2403.17806)
- Speed/faithfulness trade-off stated in a 2025 paper: attribution patching is fast but unfaithful to the full model, while edge pruning is faithful but expensive ("Discovering Transformer Circuits via a Hybrid Attribution and Pruning Framework", Oct 2025). **[V, via search summary]** — [HAP 2025](https://arxiv.org/abs/2510.03282)
- Circuits may not be task-specific (recent, 2026): Li & Subramani, "How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits" (May 2026, revised Oct 2026), across six tasks and five models: component-level circuits (heads, MLP blocks) are consistent within a task but ablating another task's circuit hurts about as much as ablating the task's own; neuron-level circuits are more specific but less consistent. **[V]** — [Li & Subramani 2026](https://arxiv.org/abs/2605.08348)
- Statistical tests of circuit claims: Shi, Beltran-Velez, Nazaret, Zheng, Garriga-Alonso, Jesson, Makar & Blei, "Hypothesis Testing the Circuit Hypothesis in LLMs" (NeurIPS 2024) test mechanism preservation, localisation and minimality and find discovered circuits satisfy them to varying degrees. **[R]** — [Shi et al. 2024](https://arxiv.org/abs/2410.13032)
- Non-identifiability: Méloux, Maniu, Portet & Peyrard, "Everything, Everywhere, All at Once: Is Mechanistic Interpretability Identifiable?" (2025) show multiple incompatible circuits/algorithm alignments can pass the same tests. **[R]** — [Méloux et al. 2025](https://arxiv.org/abs/2502.20914)

**Causal abstraction / subspace patching**
- Interpretability illusion: Makelov, Lange & Nanda, "Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching" (Nov 2023; ICLR 2024). A learned direction can change the output by activating a normally dormant pathway while correlating with, but not being, the model's actual feature. **[R]** — [Makelov et al. 2023](https://arxiv.org/abs/2311.17030)
- Rebuttal: Wu, Geiger, Huang, Arora, Icard, Potts & Goodman, "A Reply to Makelov et al. (2023)'s 'Interpretability Illusion' Arguments" (Jan 2024) argue the "illusion" cases reflect ordinary non-orthogonal distributed representations and overly strict criteria, not a defect peculiar to DAS. **[R]** — [Wu et al. 2024 reply](https://arxiv.org/abs/2401.12631)
- Non-linear maps make causal abstraction vacuous: Sutter, Minder, Hofmann & Pimentel, "The Non-Linear Representation Dilemma: Is Causal Abstraction Enough for Mechanistic Interpretability?" (July 2025; NeurIPS 2025 spotlight) prove that sufficiently powerful non-linear alignment maps can map any network to any algorithm, and show randomly initialised LMs that cannot solve IOI reaching 100% interchange-intervention accuracy under such maps. **[V]** — [Sutter et al. 2025](https://arxiv.org/abs/2507.08802)

**Steering** (detailed reliability evidence is under Key Question 5)
- Tan, Chanin, Lynch, Kanoulas, Paige, Garriga-Alonso & Kirk, "Analysing the Generalisation and Reliability of Steering Vectors" (July 2024; NeurIPS 2024): steering effect varies widely across inputs, sometimes with the opposite sign, and for several concepts breaks under reasonable prompt changes. **[V]** — [Tan et al. 2024](https://arxiv.org/abs/2407.12404)

### Inferences
- The hydra/self-repair findings imply that single-component ablation estimates a lower bound on importance; reporting direct effect alongside total effect is the natural mitigation.
- Miller et al. (2024) and Li & Subramani (2026) together imply that a "circuit" is defined relative to an ablation scheme and a granularity, not absolutely; a circuit claim without those two specifications is under-determined.
- Sutter et al. (2025) partly vindicates Makelov et al.'s concern in a more general form: the more expressive the learned intervention, the weaker the evidence that the model natively uses the discovered structure.

### Gaps
- I did not find a 2025-2026 paper that quantifies how often the hydra effect materially changes circuit conclusions in frontier-scale models; evidence remains from 2023-2024 small/medium models.
- The Makelov-vs-Wu disagreement has no agreed resolution in the sources found; both positions are still cited.

---

## Key Question 3 — Which follow-up methods fixed which failure mode, and what evidence shows the improvement?

### Takeaway
The clearest fix-to-failure mappings are: optimal ablation for off-distribution ablation values; symmetric token replacement and logit-difference metrics for causal tracing's noise/probability problems; AtP*, EAP-IG and RelP for attribution patching's linearisation errors; Edge Pruning and hybrid/ensemble methods for ACDC's cost and EAP's unfaithfulness; Boundless DAS, MDAS/RAVEL and HyperDAS for DAS's search cost and disentanglement; and CAA, mean-centring, SAE-targeted steering, feature selection, ReFT-r1/RePS and CAST for single-pair ActAdd's noise, side effects and indiscriminateness. Independent benchmarking (MIB, ICML 2025) confirms EAP-IG and DAS as the strongest in their tracks but does not confirm optimal ablation's advantage for circuit discovery.

### Cited Findings

**Ablation value → mean/resample → optimal ablation**
- Zero → mean: IOI (2022) used reference-distribution means. **[R]** — [Wang et al. 2022](https://arxiv.org/abs/2211.00593). Zero/mean → resample: causal scrubbing (2022). **[R]** — [Chan et al. 2022](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing)
- Optimal ablation (2024): authors report OA-based circuit discovery yields smaller, lower-loss circuits than prior ablation types, and benefits for factual-recall localisation and latent prediction ("OCA lens"). **[V]** — [Li & Janson 2024](https://arxiv.org/abs/2409.09951)
- Conflicting independent evidence (2025): MIB compared mean, counterfactual (CF) and optimal ablation inside edge attribution patching and found circuits discovered with CF ablations outperform those found with mean or optimal ablations, which scored similarly to each other; the authors attribute CF's edge to discovery matching the evaluation setting. **[V]** — [Mueller et al. 2025, MIB](https://arxiv.org/abs/2504.13151); contradicts the circuit-discovery advantage claimed in [Li & Janson 2024](https://arxiv.org/abs/2409.09951)

**Causal tracing → best-practice patching**
- Gaussian noising → symmetric token replacement; probability → logit difference (Zhang & Nanda, 2023/ICLR 2024). **[R]** — [Zhang & Nanda 2023](https://arxiv.org/abs/2309.16042)
- Whole-component patching → path patching to separate direct from mediated effects (2022-2023). **[R]** — [Goldowsky-Dill et al. 2023](https://arxiv.org/abs/2304.05969)

**Attribution patching → AtP*, EAP-IG, RelP**
- AtP* (March 2024) adds (1) a "QK fix": recompute attention weights from the patched query/key and multiply the change in attention by the gradient with respect to attention weights; (2) GradDrop: zero the gradient through one layer's residual contribution at a time, recompute, and average absolute estimates, to catch cancelling effects. Cost: the QK fix is under two extra forward passes; GradDrop adds on the order of L backward passes (reducible to about (L+1)/2). The paper reports plain AtP already beats iterative, subsampling, blocks and hierarchical baselines and AtP* improves further, and supplies a diagnostic bounding the probability of remaining false negatives. **[V]** — [Kramár et al. 2024](https://arxiv.org/abs/2403.00745)
- EAP-IG (March 2024): Hanna, Pezzelle & Belinkov replace the single gradient with integrated gradients along the path between corrupted and clean inputs, yielding more faithful circuits than EAP. **[R for mechanism]** — [Hanna et al. 2024](https://arxiv.org/abs/2403.17806)
- Independent confirmation (April 2025; ICML 2025): on MIB (IOI, arithmetic, MCQA, ARC; GPT-2 Small, Qwen-2.5 0.5B, Gemma-2 2B, Llama-3.1 8B, plus InterpBench), EAP-IG-inputs with CF ablations generally performs best on both circuit metrics; EAP-IG-activations and uniform gradient sampling are competitive on one metric at higher runtime/memory; exact edge activation patching wins only on IOI/GPT-2; node-level methods do poorly; Information Flow Routes beats random but trails attribution methods. **[V]** — [Mueller et al. 2025, MIB](https://arxiv.org/abs/2504.13151); [PMLR v267](https://proceedings.mlr.press/v267/mueller25a.html)
- RelP (Aug 2025; NeurIPS 2025 Mech Interp Workshop spotlight): Jafari, Eberle, Khakzar & Nanda replace local gradients with Layer-wise Relevance Propagation coefficients at the same cost as AtP (two forward, one backward). On GPT-2 Large MLP outputs for IOI the correlation with activation patching rises from 0.006 (AtP) to 0.956 (RelP); authors report faithfulness comparable to IG without IG's extra passes. Caveat: results are from the authors; no independent replication was found. **[V]** — [Jafari et al. 2025](https://arxiv.org/abs/2508.21258)
- IG-style attribution was also adopted for SAE-feature circuits in Marks, Rager, Michaud, Belinkov, Bau & Mueller, "Sparse Feature Circuits" (March 2024). **[R]** — [Marks et al. 2024](https://arxiv.org/abs/2403.19647)

**ACDC → EAP → Edge Pruning → hybrids/ensembles**
- EAP (Oct 2023) claims better circuit recovery than ACDC at a tiny fraction of the cost (two forward passes and one backward pass instead of a pass per edge). **[V, title; R for details]** — [Syed et al. 2023](https://arxiv.org/abs/2310.10348)
- Edge Pruning (June 2024): reported to find GPT-2 circuits with fewer than half the edges of prior methods at equal faithfulness and to scale to CodeLlama-13B. **[R]** — [Bhaskar et al. 2024](https://arxiv.org/abs/2406.16778)
- Hybrid Attribution and Pruning (Oct 2025): uses attribution patching to narrow the graph, then edge pruning on the reduced graph. **[V, via search summary]** — [HAP 2025](https://arxiv.org/abs/2510.03282)
- BlackboxNLP 2025 shared task (findings posted Nov 2025; Arad, Belinkov, Chen, Kim, Mohebbi, Mueller, Sarti & Tutek): three teams, eight methods; gains over MIB baselines came mainly from ensembling and regularisation. One submission's sequential ensemble (EAP-IG scores used to warm-start edge pruning) improved over the EAP-IG-inputs baseline. **[V]** — [Arad et al. 2025](https://arxiv.org/abs/2511.18409); [ACL Anthology paper](https://aclanthology.org/2025.blackboxnlp-1.31.pdf)
- Position-aware circuits: Haklay, Orgad, Bau, Mueller & Belinkov, "Position-aware Automatic Circuit Discovery" (2025) extends edge-based discovery to distinguish token positions. **[R]** — [Haklay et al. 2025](https://arxiv.org/abs/2502.04577)
- Evaluation infrastructure: InterpBench (Gupta et al., 2024) provides semi-synthetic transformers with known circuits. **[R]** — [Gupta et al. 2024](https://arxiv.org/abs/2407.14494). MIB defines faithfulness as a normalised logit-difference ratio and two area metrics: CPR (area under the faithfulness curve, higher is better) and CMD (area between the curve and 1, lower is better). **[V]** — [MIB](https://arxiv.org/abs/2504.13151)
- 2026 additions surfaced by search but not read in full: CIRCUS (uncertainty-aware discovery reporting multiple graphs, arXiv 2603.00523). **[V, search summary only]** — [CIRCUS 2026](https://arxiv.org/pdf/2603.00523)

**DAS → Boundless DAS → MDAS/RAVEL → HyperDAS**
- Boundless DAS (2023) removes the brute-force search over subspace size. **[R]** — [Wu et al. 2023](https://arxiv.org/abs/2305.08809)
- RAVEL (Huang, Wu, Potts, Geva & Geiger, Feb 2024) benchmarks disentanglement of entity attributes and proposes multi-task DAS (MDAS). **[R]** — [Huang et al. 2024](https://arxiv.org/abs/2402.17700)
- HyperDAS (Sun et al., March 2025; ICLR 2025): a transformer hypernetwork that automatically locates the token positions and subspace for a concept; reported state of the art on RAVEL with Llama3-8B. **[V]** — [Sun et al. 2025](https://arxiv.org/abs/2503.10894)
- Independent confirmation (2025): in MIB's causal-variable track (MCQA, ARC-Easy, two-digit addition, RAVEL, IOI), supervised DAS consistently performs best; differentiable binary masking on SAE features does not beat masking on raw dimensions. **[V]** — [MIB](https://arxiv.org/abs/2504.13151)
- BlackboxNLP 2025: the causal-variable submissions gained most from low-dimensional and non-linear projections. **[V]** — [Arad et al. 2025](https://arxiv.org/abs/2511.18409); in tension with the vacuity warning in [Sutter et al. 2025](https://arxiv.org/abs/2507.08802)

**ActAdd → CAA → refinements**
- Single prompt pair → averaged contrast set (CAA, Dec 2023). **[R]** — [Rimsky et al. 2023](https://arxiv.org/abs/2312.06681)
- Mean-centring: Jorgensen, Cope, Schoots & Shanahan, "Improving Activation Steering in Language Models with Mean-Centring" (Dec 2023) subtract the mean activation of a general dataset to remove a shared bias component. **[R]** — [Jorgensen et al. 2023](https://arxiv.org/abs/2312.03813)
- Side effects → SAE-targeted steering: Chalnev, Siu & Conmy, "Improving Steering Vectors by Targeting Sparse Autoencoder Features" (Nov 2024) measure a vector's effect in SAE-feature space and optimise it to hit a target feature with fewer unintended changes. **[R]** — [Chalnev et al. 2024](https://arxiv.org/abs/2411.02193)
- SAE steering weakness → feature selection: Arad, Mueller & Belinkov, "SAEs Are Good for Steering – If You Select the Right Features" (May 2025) report a 2-3x improvement in SAE steering on AxBench after filtering for features with strong output effects. **[V, via search snippet]** — [Arad et al. 2025](https://arxiv.org/abs/2505.20063)
- Indiscriminate steering → CAST (2024/ICLR 2025). **[V]** — [Lee et al. 2024](https://arxiv.org/abs/2409.05907)
- Unsupervised vectors → trained rank-1 interventions: ReFT-r1 (introduced in AxBench, Jan 2025) and RePS (Wu et al., "Improved Representation Steering for Language Models", May 2025; NeurIPS 2025), a bidirectional preference objective for steering and suppression; on Gemma 2B-27B it beats earlier LM-objective methods and narrows the gap with prompting. **[V]** — [Wu et al. 2025, AxBench](https://arxiv.org/abs/2501.17148); [Wu et al. 2025, RePS](https://arxiv.org/abs/2505.20809)

### Inferences
- Best-supported improvement in this whole area: EAP-IG over EAP/ACDC (claimed by authors in 2024, confirmed by the independent MIB benchmark in 2025, used as the baseline to beat in the BlackboxNLP 2025 shared task).
- Optimal ablation is theoretically motivated and well received (NeurIPS spotlight) but its practical advantage for circuit discovery is contested by MIB; a report should present it as "principled alternative, mixed independent evidence".
- The trend in 2025-2026 is away from single algorithms toward pipelines (attribution to shortlist, then mask optimisation or exact patching to verify).

### Gaps
- Exact MIB leaderboard numbers per method were not extracted; the live leaderboard is at https://huggingface.co/spaces/mib-bench/leaderboard.
- Quantitative Edge Pruning and EAP-vs-ACDC numbers are from memory, not re-verified.
- No independent replication of RelP's correlation numbers was found.

---

## Key Question 4 — What are the current recommended practices (2024-2026) for running and reporting patching and ablation experiments?

### Takeaway
There is no single standard, but guidance converges: use counterfactual (clean/corrupt prompt-pair) interventions rather than zero or Gaussian-noise corruption; use logit difference as the default metric; state explicitly whether you are noising or denoising; treat gradient-based attribution as a screening step verified by real patching; and report the full ablation specification and faithfulness across circuit sizes, because results change with those choices.

### Cited Findings
- Prefer in-distribution counterfactual corruption (symmetric token replacement) to Gaussian noise, and logit difference to probability; avoid over-reading sliding-window patching (Zhang & Nanda, ICLR 2024). **[R]** — [Zhang & Nanda 2023](https://arxiv.org/abs/2309.16042)
- State patching direction and interpret accordingly: denoising shows sufficiency, noising shows necessity; conclusions are specific to the prompt distribution and the chosen corrupted baseline (Heimersheim & Nanda, April 2024). **[V/R]** — [Heimersheim & Nanda 2024](https://arxiv.org/abs/2404.15255)
- Report the complete ablation methodology (granularity, component type, value, positions, direction, set); faithfulness numbers are not comparable across papers that differ on these (Miller et al., 2024). The authors released the AutoCircuit library to standardise them. **[V]** — [Miller et al. 2024](https://arxiv.org/abs/2407.08734)
- For circuit discovery in 2025, the benchmark-backed default is EAP-IG-inputs with counterfactual ablations; evaluate with faithfulness integrated over many circuit sizes (CPR and CMD) rather than at one size, and prefer faithfulness to overlap with a hand-found circuit. **[V]** — [MIB](https://arxiv.org/abs/2504.13151); [Hanna et al. 2024](https://arxiv.org/abs/2403.17806)
- For attribution patching (2024): use AtP* for single prompt pairs; AtP with the QK fix for attention nodes over distributions; plain AtP for neurons; run the false-negative diagnostic when misses matter; for coarse units such as whole layers, ordinary activation patching may be preferable. **[V]** — [Kramár et al. 2024](https://arxiv.org/abs/2403.00745)
- Treat attribution scores as hypotheses and confirm causally: a 2026 syntactic-circuit paper uses RelP only as a hypothesis generator and validates candidates with interventions. **[V, via search summary]** — [arXiv 2610.33299](https://arxiv.org/pdf/2610.33299)
- Account for compensation: measure direct and total effects separately, since downstream self-repair masks total effects (2023-2024). **[V]** — [McGrath et al. 2023](https://arxiv.org/abs/2307.15771); [Rushing & Nanda 2024](https://arxiv.org/abs/2402.15390)
- Test circuit claims statistically (mechanism preservation, localisation, minimality) rather than by a single faithfulness number (NeurIPS 2024). **[R]** — [Shi et al. 2024](https://arxiv.org/abs/2410.13032)
- Check specificity, not only necessity/sufficiency (2026): compare ablating the task's circuit against ablating other tasks' circuits. **[V]** — [Li & Subramani 2026](https://arxiv.org/abs/2605.08348)
- For learned-subspace interventions, constrain the alignment map (e.g. linear) and state that assumption; unrestricted maps make interchange-intervention accuracy uninformative (2025). **[V]** — [Sutter et al. 2025](https://arxiv.org/abs/2507.08802)
- Scalable methods are approximate and exhaustive per-component interventions are costly; the 2025 open-problems review lists this as unresolved. **[V]** — [Sharkey et al. 2025](https://arxiv.org/abs/2501.16496)
- A November 2026 survey (Barez and 26 co-authors, "Understanding AI from the Inside: The State of Mechanistic Interpretability for AI Safety") covers circuit discovery and causal verification and proposes a framework for evaluating MI claims. **[V, abstract only]** — [Barez et al. 2026](https://arxiv.org/abs/2611.08438)

### Inferences
- A defensible 2026 reporting checklist, synthesised from the above: (1) clean and corrupted prompt distributions; (2) corruption type; (3) noising vs denoising; (4) metric and normalisation; (5) granularity (node/edge/position/neuron/subspace); (6) ablation value (zero/mean/resample/CF/optimal) and the dataset the mean is computed over; (7) faithfulness across sizes plus a random-circuit baseline; (8) specificity control using another task's circuit; (9) confirmation of gradient-based scores with true patching on the top-k components.
- Zero ablation is now a minority choice for circuit work; it remains defensible when the question is "what happens if this component contributes nothing" (e.g. direct-logit-attribution-style analyses), as argued in the LessWrong discussion of Miller et al. — [LessWrong](https://www.lesswrong.com/posts/kp5h6khwrK47psMaA/transformer-circuit-faithfulness-metrics-are-not-robust)

### Gaps
- I could not read the body of the Nov 2026 survey (arXiv 2611.08438), so its specific recommended practices are not captured.
- No community-agreed reporting standard (a formal checklist adopted by a venue) was found; the checklist above is my synthesis.
- I found no 2026 update to the Heimersheim & Nanda guide.

---

## Key Question 5 — How reliable is activation steering in practice according to recent evaluations, and what techniques improve it?

### Takeaway
Evaluations from 2024 through late 2026 consistently find steering vectors work on average but are unreliable per input, sensitive to prompt phrasing, model family and layer choice, and can degrade safety and coherence; on the main benchmark (AxBench, 2025) prompting and fine-tuning still beat all representation-level steering. Improvements come from supervised/trained interventions (ReFT-r1, RePS), better SAE feature selection, conditional application (CAST), and diagnostic predictors of steerability, but none has closed the gap with prompting.

### Cited Findings

**Reliability evidence**
- Tan et al. (July 2024; NeurIPS 2024): per-input steerability varies widely and often has the opposite sign to the intended effect; spurious biases contribute; out-of-distribution, vectors often transfer but several concepts are brittle to reasonable prompt changes. **[V]** — [Tan et al. 2024](https://arxiv.org/abs/2407.12404)
- Pres, Ruis, Lubana & Krueger, "Towards Reliable Evaluation of Behavior Steering Interventions in LLMs" (Oct 2024) argue earlier evaluations were too narrow (e.g. multiple-choice only) and that under more realistic evaluation some interventions are less effective than reported. **[R]** — [Pres et al. 2024](https://arxiv.org/abs/2410.17245)
- Brumley, Kwon, Krotov, Krishnan et al., "Comparing Bottom-Up and Top-Down Steering Approaches on In-Context Learning Tasks" (Nov 2024): function vectors and in-context vectors each win on different task types; neither is uniformly reliable. **[R]** — [Brumley et al. 2024](https://arxiv.org/abs/2411.07213)
- Anthropic, "Evaluating Feature Steering: A Case Study in Mitigating Social Biases" (Durmus et al., Oct 2024): SAE feature steering has a usable range beyond which capabilities degrade, and produces off-target effects. **[R]** — [Durmus et al. 2024](https://www.anthropic.com/research/evaluating-feature-steering)
- AxBench (Wu, Arora, Geiger, Wang, Huang, Jurafsky, Manning & Potts; Jan 2025; ICML 2025): for steering, prompting outperforms all methods, followed by fine-tuning; among representation methods only ReFT-r1 is competitive; SAEs trail both ReFT-r1 and difference-in-means. For concept detection, difference-in-means performs best. Leaderboard steering scores cited in search: ReFT-r1 0.543, DiffMean 0.239 (live page; may change). **[V]** — [Wu et al. 2025](https://arxiv.org/abs/2501.17148); [AxBench leaderboard](https://stanfordnlp.github.io/axbench/)
- Da Silva, Sethuraman, Rajagopal, Hajishirzi & Kumar, "Steering off Course: Reliability Challenges in Steering Language Models" (April 2025): testing DoLa, function vectors and task vectors on up to 36 models from 14 families (1.5B-70B), effectiveness varies widely; many models show no gain and some get worse. **[V]** — [Da Silva et al. 2025](https://arxiv.org/abs/2504.04635)
- Braun et al., "Understanding (Un)Reliability of Steering Vectors in Language Models" (May 2025; ICLR 2025 workshop): across seven prompt types the average effect is positive but variance is high and steering often goes the wrong way; higher cosine similarity among training activation differences predicts more reliable steering; steering is unreliable when the behaviour is not a coherent direction. Extended in a thesis (arXiv Feb 2026). **[V]** — [Braun et al. 2025](https://arxiv.org/abs/2505.22637); [Braun thesis](https://arxiv.org/abs/2602.17881)
- Safety side effects (2025-2026): "The Rogue Scalpel: Activation Steering Compromises LLM Safety" (Sept 2025). **[V, title via search only]** — [arXiv 2509.22067](https://arxiv.org/html/2509.22067v1). Xiong, He, Chen, Ko & Ho, "Steering Externalities" (Feb 2026): vectors built from benign data (compliance, JSON formatting) erode guardrails, with jailbreak success above 80% on standard benchmarks. **[V]** — [Xiong et al. 2026](https://arxiv.org/abs/2602.04896). Li, Fastowski, Zaradoukas, Prenkaj & Kasneci, "Analysing the Safety Pitfalls of Steering Vectors" (March 2026; ACL 2026 Findings per search): CAA vectors raise jailbreak attack success by up to 57% or lower it by up to 50% depending on behaviour, attributed to overlap with refusal directions. **[V]** — [Li et al. 2026](https://arxiv.org/abs/2603.24543)
- Robustness to input perturbation (2026): Le & Le, "Adversarial Robustness of Activation Steering in Large Language Models" (June 2026, revised Oct 2026): across four extraction methods, three attacks, six personas and five models (1.5B-30B), directional robustness drops by up to 64%, and the optimal layer chosen on clean inputs shifts by up to 17 layers under perturbation; extracting vectors from perturbed inputs only partly helps. **[V]** — [Le & Le 2026](https://arxiv.org/abs/2606.07696)
- Multi-turn and coherence (April 2026): a preprint notes standard steering degrades coherence and unrelated behaviours and had not been evaluated in multi-turn settings. **[V, search summary only]** — [arXiv 2604.08169](https://arxiv.org/html/2604.08169)

**Techniques that improve it**
- Averaging over many contrast pairs (CAA) instead of one pair (ActAdd). **[R]** — [Rimsky et al. 2023](https://arxiv.org/abs/2312.06681)
- Mean-centring. **[R]** — [Jorgensen et al. 2023](https://arxiv.org/abs/2312.03813)
- Trained interventions: ReFT-r1 and RePS; RePS also resists prompt-based jailbreaks that defeat prompt-level suppression. The same group's blog states representation methods (rank-1, LoRA, ReFT) still lag prompting on AxBench. **[V]** — [RePS](https://arxiv.org/abs/2505.20809); [Stanford "On representation steering"](https://nlp.stanford.edu/~wuzhengx/steer/index.html)
- Hypernetwork-generated steering vectors: Sun et al., "HyperSteer: Activation Steering at Scale with Hypernetworks" (2025). **[R; not surfaced by this session's search]** — [Sun et al. 2025](https://arxiv.org/abs/2506.03292)
- SAE feature selection: 2-3x improvement on AxBench (Arad et al., May 2025); and Jørgensen & Hansen, "Steering LLMs? Actually, Sparse Autoencoders can outperform simple baselines" (May 2026) claim near-parity with the LoRA reference on AxBench using a supervised selection and labelling pipeline, and that low L0 may not be crucial. **[V]** — [Arad et al. 2025](https://arxiv.org/abs/2505.20063); [Jørgensen & Hansen 2026](https://arxiv.org/abs/2605.31183); both contest the SAE conclusion of [AxBench](https://arxiv.org/abs/2501.17148)
- SAE-targeted steering to reduce side effects. **[R]** — [Chalnev et al. 2024](https://arxiv.org/abs/2411.02193)
- Conditional application (CAST). **[V]** — [Lee et al. 2024](https://arxiv.org/abs/2409.05907)
- Pre-screening steerability with geometric diagnostics (cosine similarity of activation differences). **[V]** — [Braun et al. 2025](https://arxiv.org/abs/2505.22637)
- Steering during training rather than inference: Chen, Arditi, Sleight, Evans & Lindsey, "Persona Vectors: Monitoring and Controlling Character Traits in Language Models" (Anthropic, July 2025) use trait vectors for monitoring and for "preventative steering" during fine-tuning. **[R]** — [Chen et al. 2025](https://arxiv.org/abs/2507.21509)
- Directional ablation as a steering primitive: Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee & Nanda, "Refusal in Language Models Is Mediated by a Single Direction" (June 2024). **[R]** — [Arditi et al. 2024](https://arxiv.org/abs/2406.11717)

### Inferences
- The reliability picture has not improved between 2024 and 2026 in the sense that every new evaluation axis (cross-model, adversarial input, safety, multi-turn) has exposed a new weakness; what has improved is the strength of trained, supervised interventions relative to unsupervised difference-of-means vectors.
- For interpretability purposes ("is this direction used?"), a successful steering result is evidence of sufficiency along that direction but, given dormant-pathway illusions and off-target effects, weak evidence that the model natively uses it; pairing steering with ablation/patching of the same direction is the more defensible design.
- The SAE-steering question is unsettled as of December 2026: one benchmark paper says simple baselines win, two later papers say properly selected SAE features are competitive.

### Gaps
- The Jørgensen & Hansen (2026) and Arad et al. (2025) abstracts give no absolute scores I could verify; the comparison to AxBench baselines is qualitative here.
- I did not read "The Rogue Scalpel" or arXiv 2604.08169 beyond search summaries.
- No standard benchmark for steering side effects/reliability was found; 2026 work uses ad hoc JailbreakBench-style audits, multi-turn tests and perturbation tests.
- ITI's and ReFT's headline numbers (e.g. truthfulness gains, parameter-efficiency ratios) were not re-verified and are deliberately omitted.

---

## Key Question 6 — Which open-source libraries implement each method?

### Takeaway
General-purpose intervention libraries (TransformerLens, nnsight, pyvene, baukit) cover ablation, patching and steering; method-specific repositories cover circuit discovery (ACDC, auto-circuit, EAP-IG, Edge-Pruning, RelP, MIB) and steering (repeng, steering-vectors, IBM activation-steering, pyreft, AxBench). The main trade-off documented in the literature is TransformerLens's re-implemented architectures versus nnsight's wrapping of the original model code.

### Cited Findings
- **nnsight / NDIF** (Fiotto-Kaufman et al., July 2024): wraps existing PyTorch models with a tracing API and builds intervention graphs that can execute remotely on NDIF-hosted large models; suited to ablation, patching, attribution patching and steering on any Hugging Face model. **[V]** — [NNsight and NDIF paper](https://arxiv.org/abs/2407.14561); [nnsight.net](https://nnsight.net)
- **nnterp** (Nov 2025): wrapper over nnsight that standardises module access across architectures and runs validity checks; its paper notes TransformerLens's re-implementations can diverge numerically from the original models while nnsight preserves exact behaviour. **[V]** — [nnterp paper](https://arxiv.org/abs/2511.14465)
- **TransformerLens** (Nanda & Bloom, 2022-): HookedTransformer with cached activations, hook points and built-in patching helpers; the most common tool for small-model ablation, activation/path/attribution patching. **[R]** — [TransformerLens GitHub](https://github.com/TransformerLensOrg/TransformerLens)
- **pyvene** (Wu, Geiger, Arora, Huang, Wang, Goodman, Manning & Potts, March 2024): interventions as a declarative, serialisable config; supports static and trainable interventions (interchange interventions, DAS, Boundless DAS), multiple locations and decoding steps. **[V]** — [pyvene paper](https://arxiv.org/abs/2403.07809); [GitHub](https://github.com/stanfordnlp/pyvene)
- **pyreft**: ReFT/LoReFT implementation built on pyvene. **[R]** — [GitHub](https://github.com/stanfordnlp/pyreft)
- **baukit** (Bau lab): lightweight Trace/TraceDict hooks used in ROME causal tracing and function-vector code. **[R]** — [GitHub](https://github.com/davidbau/baukit)
- **auto-circuit** (Miller et al., 2024): efficient implementations of many ablation methodologies and circuit-discovery algorithms (ACDC, EAP, edge-level patching). **[V]** — [GitHub](https://github.com/UFO-101/auto-circuit); [paper](https://arxiv.org/abs/2407.08734)
- **ACDC reference code**. **[R]** — [GitHub](https://github.com/ArthurConmy/Automatic-Circuit-Discovery)
- **EAP-IG** (Hanna et al.), also the base of MIB's circuit track. **[R]** — [GitHub](https://github.com/hannamw/eap-ig)
- **Edge-Pruning** (Princeton NLP). **[R]** — [GitHub](https://github.com/princeton-nlp/Edge-Pruning)
- **RelP**: official Apache-2.0 implementation, TransformerLens-based. **[V]** — [GitHub](https://github.com/FarnoushRJ/RelP)
- **MIB**: benchmark code and public leaderboard for circuit and causal-variable localisation. **[V]** — [Leaderboard](https://huggingface.co/spaces/mib-bench/leaderboard); [paper](https://arxiv.org/abs/2504.13151)
- **Optimal ablation code** (Li & Janson). **[R; repository URL not verified]** — [GitHub](https://github.com/maxtli/optimalablation)
- **repeng** (Vogel): control vectors from contrast pairs via PCA, RepE-style. **[R]** — [GitHub](https://github.com/vgel/repeng)
- **steering-vectors** (Chanin/Tan): CAA-style training and application for Hugging Face models. **[R]** — [GitHub](https://github.com/steering-vectors/steering-vectors)
- **IBM activation-steering**: CAST reference implementation (the paper states an open-source release). **[V for existence of release; R for URL]** — [GitHub](https://github.com/IBM/activation-steering); [paper](https://arxiv.org/abs/2409.05907)
- **AxBench**: benchmark and training code for ReFT-r1, DiffMean, SAE steering, RePS. **[V]** — [AxBench site](https://stanfordnlp.github.io/axbench/); [GitHub](https://github.com/stanfordnlp/axbench)
- **SAELens** (SAE loading/training; used with TransformerLens for feature steering). **[R]** — [GitHub](https://github.com/jbloomAus/SAELens)
- The Nov 2026 survey ships a repository of notebooks covering its methods. **[V, abstract only]** — [Barez et al. 2026](https://arxiv.org/abs/2611.08438)

### Inferences
- Suggested mapping for a tools table: ablation and activation patching → TransformerLens (small models), nnsight/nnterp (any HF model, remote large models); interchange interventions/DAS/Boundless DAS → pyvene; attribution patching/EAP/EAP-IG/ACDC → auto-circuit, eap-ig, MIB; edge pruning → Edge-Pruning; steering → repeng, steering-vectors, activation-steering (CAST), pyreft, AxBench; causal tracing/function vectors → baukit.
- For results intended to be exact on the production checkpoint, nnsight-style wrapping is the safer choice per the nnterp paper's numerical-divergence caveat.

### Gaps
- The search found no 2026 release notes for TransformerLens, nnsight or pyvene; current version numbers and any 2026 API changes are unverified.
- Several GitHub URLs above are from memory ([R]); organisation names can change (e.g. repository transfers), so links should be checked before publication.
- I did not verify whether HyperDAS, HAP or CIRCUS have maintained public code.
