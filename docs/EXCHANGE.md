# Exchanging fitted distributions

The `exchange` module supports two different exports. A law-only export carries the fitted parameters. A replayable export also carries the prior, assumptions and observations. **A replayable file includes data.** To share just the parameters, construct a new `Fit::external` from the coordinates and posterior before encoding.

Run `cargo run --example replay` for a complete importer. The independent [Python encoder](../tests/fixtures/independent.py) uses only the standard library. Its output is checked byte for byte on import and export.

## Which operations are available?

| Input | Permitted use |
|---|---|
| Standalone law | Inspect parameters, evaluate supported predictive laws, apply explicit maps to the underlying distribution |
| Replayed fit | All of the above, plus exclusion, conditional updating and fixed discounts |
| Multiple replayed fits | Pool after checking the common latent quantity, coordinates, baseline identifier and parameters, unique observation IDs and an explicit independence declaration |

One ID identifies an indivisible observed partition in a shared namespace. It must follow the evidence across file copies and changes of observation design. Splitting, aggregating or renaming the same observations can hide a collision. The library cannot infer that two differently named intervals overlap. Use `Dependence::Unknown` or `Overlapping` to refuse independent pooling. An explicit `DisjointIndependent` declaration with a reason is retained in the output. An imported history is the producer's declaration that its own rows factor conditionally.

The checked path is `Fit::decode` → `pool` or `Fit::extend` → `Fit::without`. Raw distribution methods operate without metadata. Extracting a law and using those methods bypasses the checks. Removing a partition rebuilds the fit from the stored baseline. It cannot undo data that were used to train the baseline itself.

Pooling starts at the first active baseline and replays all active rows in source order. If all powers are zero, the first fit supplies the prior. A zero source power skips its records. Otherwise the effective exponent is the product of the row and source powers. Only unit-weight histories expose joint log evidence. Scoring each original row retains its sample-space constants, which would generally change if the observations were collapsed into one count.

## Rate interpretation

Count and duration rows can coexist only under a shared homogeneous intensity with independent observation intervals. The rate is events per declared time unit. The caller chooses the conversion factor. For example, `rescale_time("minute", 60.)` converts hours to minutes by multiplying exposure, durations and the Gamma rate parameter by 60. Counts and survival probabilities are unchanged. Each complete wait contributes a density, so its log score changes by the log Jacobian.

A censored duration means that no event occurred before a fixed cutoff, or that censoring is independent of the event process. Its likelihood is survival to the cutoff. With informative stopping, use a joint observation model instead. Using counts and reconstructed waits from the same window as independent records would double count data.

## BTKF version 1

This experimental format is local to this library. Integers are unsigned little-endian. Real numbers are finite IEEE 754 binary64 in little-endian byte order. A string is a single byte length followed by 1–255 UTF-8 bytes, with no control characters or leading or trailing whitespace. String matching is exact. There is no implicit unit conversion or category permutation.

1. Write the four ASCII bytes `BTKF` and version byte 1.
2. Write latent name and unit as strings, dimension d as u32, then d distinct axis names as strings. Scalars use d = 0. Category vectors use one axis per category. Beta and Dirichlet units must equal `1`.
3. Write a law tag string followed by the fields below. All law fields are binary64. Vectors have d entries. Matrices have d² entries in row-major order.
4. Write byte 0 to finish a standalone law or 1 for a replayable law.
5. For replay, write a baseline ID string and baseline law, a u32 count of assumptions followed by those strings, then a u32 count of observation rows followed by those rows.
6. Each row consists of ID string, binary64 power in [0,1], design tag string and the indicated payload.

| Law tag | Parameters in order |
|---|---|
| `normal:variance` | mean, variance |
| `beta:success-failure` | success shape, failure shape |
| `count:shape-rate`, `wait:shape-rate` | shape, rate |
| `nig:shape-scale` | mean, kappa, shape, inverse-gamma scale |
| `dirichlet` | concentration vector |
| `niw:scale` | mean vector, kappa, degrees of freedom, scale matrix |
| `gaussian:covariance` | mean vector, covariance matrix, optional linear history |
| `student:scale` | location, scale, degrees of freedom, law only |

| Design tag | Payload |
|---|---|
| `estimate` | value, sampling variance |
| `trials` | successes, total trials, both u64 |
| `events` | events as u64, exposure |
| `wait`, `censored`, `scalar` | one binary64 value |
| `histogram` | d counts as u64 |
| `vector` | d binary64 values |
| `linear:variance` | d feature values, response, known noise variance, all binary64 |

The experimental `linear:variance` tag adds [Gaussian regression](REGRESSION.md) to version 1. Existing encodings are unchanged. Readers predating this extension reject records that contain the new tag. Supply ordered coefficient names in the axes and use a consistent response unit. The design values must use the stated coefficient convention. Include a constant feature for an intercept. A vector of independent response values under the unknown-covariance model still uses `vector`.

The reader accepts at most 4 MiB, 128 axes, 4096 assumptions and 4096 rows. It also limits vector-scale and linear Gaussian replay to 64 million units of row count × d³. Unknown tags or versions, trailing bytes, invalid support, inconsistent dimensions, missing declarations and duplicate IDs fail. The caller supplies expected coordinates separately. A replayable file must reproduce its posterior using exact parameter equality in the declared row order. For foreign fits computed with different rounding, import the law alone or explicitly replay the observations and compare outside the decoder. A convention mislabeled by the producer cannot always be detected.

The format does not encode arbitrary transfer graphs, mixtures, learned priors, Dirichlet trees or approximation histories. It provides no authentication or encryption.
