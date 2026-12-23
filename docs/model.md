# Model design v1

Learn conditional distributions over account values given an arbitrary observed subset of a company's history. The first implementation predicts marginal quantiles. Sampling those marginals independently would break accounting relationships. Joint simulation is a subsequent research task.

## Eligibility for pretraining

Use the [discovery decisions](discovery.md#d04--decide-which-tasks-to-run) and real Slovak baselines to choose training tasks. Keep partially observed company histories when a task has valid context, a usable scale and at least one verified target. Build eligibility by task before assembling batches. Record firm counts lost to each constraint. Exclude all validation and test firms from pretraining, including their unlabeled histories.

Keep the full discovery inventory outside the model vocabulary until concepts and leakage masks have been reviewed. The inventory supports coverage analysis even when the network uses a smaller concept set.

## Input and network

- Build one token per visible concept and period, plus explicit query tokens for requested unknowns. Encode concept, statement, year offset, period role, availability and value. Collapse duplicate observations per the [snapshot rules](data.md#logical-outputs). Distinguish a training mask from a genuine omission.
- Use total assets A from the last visible period as the scale. Keep that anchor visible for v1. Encode numeric inputs using asinh(amount/A). Add optional permitted metadata as a context token. Keep raw source identifiers and the existence of hidden labels outside the network. Every derived feature must have only visible ancestors.
- Start with a bidirectional, pre-norm transformer, 6 layers, width 256, 8 heads, feed-forward width 1,024 and dropout 0.1. Use deterministic token ordering, key padding masks and a pooled company token. A shared MLP maps each query representation to three ordered quantiles of amount/A. Use a free median and positive lower and upper gaps for signed concepts. Use nonnegative ordered outputs for v1 sales.
- Keep a maximum of five periods and 512 tokens for the pilot. Reduce the concept set explicitly if needed. Never truncate queries or training targets silently. Version the vocabulary and reject incompatible checkpoints.

## Training loop

Draw one task per training example. For a cohort supporting all four tasks, the initial mixture is 40% coarse disclosure reconstruction, 25% next-period forecasting, 20% random masking of 15–35% of eligible concepts, and 15% whole-statement or historical-period masking. Include sales queries only where eligible. Renormalize weights over supported tasks for each example, skip examples with none and log realized frequencies. Mask duplicated and derived answers across statements. For random masks report arithmetic-solvable targets separately.

Learn only from observed labels and exact derivations with complete evidence. Average the three pinball losses per target and then average targets within example. A missing label has zero weight. Skip an example without eligible targets. Never regress an undisclosed value to zero. Track per-task validation loss. Select on SK validation for zero-shot and CZ validation for adapted models.

Start with AdamW, learning rate 0.0003, weight decay 0.01, gradient clipping at norm 1 and early stopping after five validation checks without improvement. Profile mixed precision, microbatch size and accumulation on one 24 GB GPU. Record peak memory, examples per second, parameter count and estimated epoch time before scaling. CPU smoke tests use a much smaller config.

## Inference and evidence

A case consists of a dated snapshot, a named disclosure mask and a list of (concept, period) queries. Return a separate predictions table keyed by example ID, task, concept and period. Include cutoff, currency, q10/q50/q90 in base units, checkpoint ID, source manifest hash, mask version and estimate status. Return an explicit unsupported reason for invalid scales, inconsistent units or unknown mappings. Keep reported facts immutable.

Acceptance tests cover finite losses on mixed signs and zeros, monotonically ordered quantiles, padding invariance in evaluation mode, loss invariance to unlabeled cells, fixed-seed CPU replay, checkpoint reload parity and consistent scaling when every monetary value is multiplied by the same positive constant. Overfit a tiny clean batch with dropout disabled before a cohort run.

Archive config, dependency lock hash, Git revision, source and split hashes, seeds, training curves, validation selection, model state and predictions locally. The [benchmark](benchmark.md) defines the go/no-go decision. Compare with [Forma and ProForma-20Q](https://github.com/forma-lab-mccombs/proforma-20q) as related work. Test transfer to private SMEs directly.

## Beyond v1

Only after a baseline succeeds, test conditional flow matching over independent economic components with deterministic reconstruction of dependent totals. Evaluate joint dependence, calibration and reconciliation residuals before using samples for scenarios. Distinguish conditioning on a revenue path from estimating the causal effect of a management action.
