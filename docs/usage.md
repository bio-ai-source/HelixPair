# Use HelixPair with your own data

The command-line tool runs on CPU. Install it and run the worked examples from the repository root. [Installation and quick start](../README.md) · [中文使用指南](usage.zh-CN.md)

## Choose a measurement

| What you have | Command | What you learn |
|---|---|---|
| An ordered human TF pair from the published screen | `atlas TF1 TF2` | Reference-bank decision, selected gap, named orientation words, Monte Carlo diagnostics and reference bounds |
| A trimmed, fixed-length, single-end DNA library | `profile reads.fastq.gz` | Observed counts and opportunities by orientation and gap |
| A high-diversity library and fitted single-factor references | `bank references.csv` | Which fitted, two-end-compatible references can reach your count threshold |
| A finite design with known joint input frequencies and separate single-factor measurements | `panel design.json` | Whether a member of the specified independent-binding class can reach the confirmation threshold |
| Four counts for each construct in each reaction replicate | `four-state counts.csv` | Matched total, single-factor and interaction contrasts, plus within-reaction differences from a reference |

### Look up an atlas pair

`helixpair atlas POU4F1 ERG` returns the ordered row with a 0-bp preferred gap. At least one training-compatible independent-binding estimate (maximum 2.12489) reaches the count-support threshold of 0.58427. The bundled table contains 980 ordered labels. A missing pair has no row in the reference-covered set. The command reports reverse-order availability when applicable.

`passed_examined` identifies preferences that exceed the primary bank, which combines training-gated perturbations with the fitted centre and discrete external references. `passed_classification_nested` uses the broader bank that also includes classification-only perturbations. `full_class_upper` is null throughout the 40-base atlas. `mc_targets_met` and `witness_also_passes_held_gates` give separate precision and held-data checks. A null diagnostic is unavailable. `r_star` is the zero-based orientation index into the semicolon-separated `kmers` field. Configuration selection and thresholding in the atlas use the same observations.

In the companion atlas table, `v1` and `v2` identify the two fitted reference directions. `historical_A`, `historical_B` and `historical_max` record the discrete reference combination with the largest examined contrast in that comparison. [Study atlas table](../reproduction/data/binding/atlas_decisions.csv)

### Count configurations in your own FASTQ

Supply unwrapped four-line FASTQ records, optionally gzip-compressed, one trimmed insert per read. Specify the two exact motif words in the orientation you want to count. Repeat `--motif` for additional orientations. To try a minimal example with the installed wheel, save these two illustrative reads as `reads.fastq`.

```text
@forward
AACC
+
IIII
@reverse
GGTT
+
IIII
```

```sh
helixpair profile reads.fastq --length 4 --max-gap 0 --motif AA.CC
```

The output has two eligible reads, two motif-pair occurrences and four strand-specific opportunities, giving a rate of 0.5. For the study FASTQ, run the following from the repository root after installing the tool.

```sh
helixpair profile reproduction/data/binding/example/ERR943321.fastq.gz --length 40 --max-gap 24 --motif TATGCA.ACCGGA --motif ACCGGA.TATGCA --motif TGCATA.ACCGGA --motif TATGCA.TCCGGT --out example-profile.csv
```

The example has 77,771 records, 77,768 eligible reads and 24 motif-pair occurrences summed across 100 orientation/gap cells. Each count records all placements on both strands, including repeated occurrences in a read. The reported rate divides by twice the number of eligible reads times the possible start positions. Reverse-complement copies of a motif pair can describe the same physical event. Inspect orientation rows separately when estimating biological frequencies. Length, ambiguous-base and optional Phred+33 exclusions are reported. Quality filtering defaults to zero to match this example. Process selected and input libraries under identical rules. A high count or rate describes the library and needs a single-factor reference for an interaction interpretation.

### Audit a high-diversity library

For a library whose full inputs cannot be enumerated, use `bank`. The example contains the original centre and two alternative fits for POU4F1–ERG and ATOH1–ERG. The first has an estimated witness. The second remains unresolved. This is the training-feasible reference search described in the atlas analysis.

Supply one CSV row per `pair,reference` with a common `count_threshold` per pair, the predicted independent log rate ratio `contrast`, and changes from the reference fit in both single-factor losses (`kl_left,kl_right,bce_left,bce_right`, measured in nats). A positive rise means worse fit. Use independent data to estimate fit quality when available and record which data supplied the threshold. The example uses the historical atlas threshold and training gates. The `--tau` and `--zeta` budgets apply at both ends. The output retains the best feasible reference and the largest examined contrast even when the latter comes from an infeasible fit. A finite-bank result leaves the full-class upper bound blank.

To compute the predicted contrast from your single-factor scores, omit `contrast` and pass `--opportunities input.csv`. Include `pair,reference,group,opportunity,left_log_weight,right_log_weight` for each pre-selection opportunity. Set `group` to `target` or `background` and provide positive opportunity weights on the appropriate input distribution. The command takes the log ratio of group-weighted mean independent binding weights, using the sum of the two log weights. Sampling error in these estimates remains relevant. A result of `estimated_witness` refers to the supplied threshold and fits.

### Supply a complete finite design

Copy `my-example/panel.json` and replace the template with your design.

| Input | How to supply it |
|---|---|
| `left`, `right` | Ordered state labels, `input` probabilities from the known single-factor input, `selected` probabilities from its selected reads, and optional positive centre weights of input-weighted mean one. Omitted centres are neutral. |
| `target_joint`, `background_joint` | Two separately normalized joint **opportunity** matrices before selection. Rows index the left states and columns the right states. Supply actual joint frequencies for the complete factor inputs in each configuration. Products of marginal frequencies require a measured or designed independence assumption. |
| `tau`, `zeta` | Maximum rise from the supplied centre in count KL divergence and equal-prior binary cross-entropy, respectively, in nats. A candidate must satisfy both constraints at both ends. Choose the budgets using single-factor controls before examining the target. The paper example uses 0.02 and 0.01. |
| `target_count`, `background_count` | Disjoint confirmation counts with one assignment per independent observation. Use separate confirmation observations if the geometry was selected in discovery. |
| `target_exposure`, `background_exposure` | Positive relative input opportunities for the two groups. With equal exposure for each of four configurations, one versus the other three gives 1 and 3. |
| `alpha` | Tail probability of the one-sided exact binomial lower limit, conditional on the total confirmation count. The example uses 0.025. |
| `reference_pairs` | Optional named pairs of normalized, positive single-factor weights. Include justified alternative fits to improve the search. The output records both loss increases and feasibility for each candidate. |

Set `complete_joint_support` to true only when the two matrices cover the full specified inputs and their pre-selection probabilities are known. With incomplete support the tool reports `incomplete_joint_support`. Use `independent_confirmation: false` for reused discovery observations to mark the result exploratory. The confidence limit is conditional on the design and fixed single-factor measurements. It does not propagate sampling error in user-supplied opportunity matrices or correct a search over many reported contrasts.

Read `lower_count` as the lower confirmation log rate ratio, `lower_reference` as the best verified witness, and `upper_reference` as a conservative upper bound. The search includes the centre, a positive single-factor maximum likelihood fit when available, and your named alternatives. The KL-box upper bound is used on small panels (shorter matrix dimension at most ten). The unrestricted cell-ratio bound remains available on larger panels. A null upper bound with `bound_method=unbounded` means the calculation produced no finite limit. The independent class assumes one binding placement per factor and the supplied support. Site exclusion, multiple sites and experimental bias can also generate residual signal.

| Output | Interpretation |
|---|---|
| `independent_excluded` | The confirmation threshold exceeds the conservative upper bound for the specified class. |
| `feasible_witness` | At least one named feasible reference reaches the threshold. Check its fit and both loss increases in the JSON. |
| `unresolved` | The observed lower limit lies between the search result and the upper bound. Additional justified references or better opportunities may resolve it. |
| `below_count_support` | The lower confirmation limit does not support positive enrichment. |
| `exploratory_counts` or `incomplete_joint_support` | Inspect the measurement design before making a class-wide inference. |

To see all three supported decisions, keep the example design fixed and set target/background counts to 170/130, 172/128 or 180/120. These simulated illustrations yield a witness, an unresolved case and an exclusion, respectively.

### Interpret four-state counts

Use one row per `pair,rep,insert`, with nonnegative integer columns `U,S,P,D` for unbound, first-factor-only, second-factor-only and doubly bound. The four fractions must derive from the same construct and reaction. Each row must have all four measurements. Keep distinct reaction replicates separate. The input accepts CSV or CSV.gz.

The output uses natural logs after adding the specified pseudocount to each count. The total term is log(D/U), the single-factor term is log(SP/U²), and the interaction term is log(DU/SP). In the measured example the first row's raw counts are D=425, P=2043, S=1122 and U=848. `--reference INSERT` subtracts that insert's score within the same pair and replicate, cancelling state-specific sampling factors shared across those constructs. Comparing uncalibrated absolute scores across reactions needs additional information about fraction sampling.

By default each raw state needs at least five reads and the pseudocount is 0.5. Rows failing the threshold retain their identifiers and counts with blank effects. If a reference is ineligible, its dependent differences are also blank. Repeat with a stricter minimum or a different prespecified continuity correction to assess sensitivity. Interpret the direction and magnitude across independent replicates.

The human atlas and four-state example use published experimental data. [Xie et al.](https://doi.org/10.1038/s41586-025-08844-z) · [Chang et al.](https://doi.org/10.1093/nar/gkw1198)
