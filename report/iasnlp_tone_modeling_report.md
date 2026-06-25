# Speaker-Normalized Tone Modeling from Stylized Pitch Contours

**Authors:** _Add participant names_  
**Repository footnote for first page:** _Replace with final GitHub repository URL before submission._

## Abstract

Pitch contours encode useful information about emphasis, prominence, and tonal movement, but raw pitch varies strongly across speakers because of pitch range and speaking style. We study a compact tone-modeling pipeline that normalizes F0 contours, stylizes voiced regions with piecewise polynomial approximation, assigns simple tonal labels, and visualizes the resulting speaker-normalized representations. On the provided pitch-contour set, we process 233 files and 909 voiced regions. Most regions are captured by one polynomial piece, suggesting that local tone movement is often simple after stylization. With the current movement threshold, rising/falling labels dominate, indicating that threshold calibration is the key next step before supervised evaluation. The pipeline produces interpretable segment features, pitch-prominence candidates, PCA/t-SNE visualizations, and reproducible outputs for future annotation-based validation.

## 1. Introduction

Speech pitch, or F0, is the fundamental frequency of voiced speech. It carries cues about tone, emphasis, and prominence, but absolute F0 in Hertz is not directly comparable across speakers. A pitch rise spoken by one speaker around 100 Hz may correspond to a similar perceptual pattern spoken by another speaker around 220 Hz. Therefore, the goal is not to model raw pitch values directly, but to preserve speaker-independent contour shape: high/low level and rising/falling movement.

This project investigates a pipeline for converting frame-level pitch contours into compact tonal representations. The focus is exploratory: the repository contains extracted pitch contours and segment metadata, but no raw audio or manual tone labels. Hence, we report real descriptive results and analysis, not supervised accuracy.

## 2. Related Work

Pitch stylization reduces noisy frame-level F0 contours into smoother, interpretable patterns. Ghosh and Narayanan proposed dynamic-programming based piecewise polynomial approximation for pitch-contour stylization, minimizing approximation error for a chosen number of pieces and polynomial order. We adapt this idea to generate compact tone features from voiced regions. We also use PCA and t-SNE as standard dimensionality-reduction tools for inspecting feature relationships.

## 3. Methodology

Each pitch file is treated as a sequence:

`X = [x_0, x_1, ..., x_N]`

where `x_i` is the pitch value in Hz at frame `i`. The frame shift is 10 ms. A value of `0` denotes an unvoiced frame and is treated as missing pitch.

### 3.1 Speaker Normalization

For each file, we compute a voiced-pitch reference:

`r = median({x_i : x_i > 0})`

Every voiced frame is converted to semitone deviation:

`y_i = 12 log2(x_i / r)`

This makes pitch values relative to the speaker/file range. A value near `0` means median pitch for that file; positive values are relatively high, and negative values are relatively low.

### 3.2 Pitch Stylization

The file `k_values.txt` provides voiced segment boundaries and `K_used`, the number of polynomial pieces for each region. For each region, we fit a piecewise polynomial contour using dynamic programming. With polynomial degree 1, each piece is a line segment. The objective is to minimize squared reconstruction error:

`SSE = sum_i (y_i - z_i)^2`

where `y_i` is normalized pitch and `z_i` is the stylized pitch. Dynamic programming searches over possible internal boundaries and keeps the minimum-error segmentation.

### 3.3 Tone Labeling

For each stylized region, we compute:

`delta = z_last - z_first`

If `delta > theta`, the region is labeled rising (`r`). If `delta < -theta`, it is labeled falling (`f`). Otherwise, the mean level determines high (`h`) or low (`l`):

- `r`: significant upward pitch movement
- `f`: significant downward pitch movement
- `h`: level region above the file reference
- `l`: level region below the file reference

The default movement threshold is `theta = 0.16` semitones.

### 3.4 Pitch-Prominence Proxy

Because the repository lacks energy and raw audio, prominence is estimated only from pitch. A region is scored using normalized maximum pitch, pitch range, absolute movement, slope magnitude, and duration. The top 20% by this score are marked as pitch-prominent candidates.

## 4. Results and Insights

| Quantity | Result |
|---|---:|
| Pitch files | 233 |
| Total represented duration | 342.49 s |
| Voiced duration | 171.51 s |
| Voiced/stylized regions | 909 |
| Median voiced pitch | 161.24 Hz |
| Pitch range, 5th to 95th percentile | 71.88-328.43 Hz |
| Pitch-prominent candidates | 182 / 909 (20.0%) |
| Segment PCA variance, first two axes | 59.7% |
| Utterance PCA variance, first two axes | 35.1% |

**Tone distribution.** With `theta = 0.16`, the model predicts 562 falling regions, 309 rising regions, 21 high-level regions, and 17 low-level regions. Thus, 95.8% of regions are labeled dynamic (`r` or `f`). This is a useful insight: the current threshold is sensitive to small pitch changes and should be tuned using human labels.

**Stylization complexity.** The `K_used` distribution is heavily concentrated at `K=1`: 654 of 909 regions use one polynomial piece. This suggests that after segmentation, most local pitch regions can be represented by a single line while preserving broad tonal movement.

**Pitch prominence.** The pitch-only prominence proxy identifies 182 candidate regions. The strongest candidates have large stylized pitch movement, with top ranges above 18-26 semitones. Since prominence is not only pitch-based, these should be treated as candidates until energy and duration from raw speech are added.

**Dimensionality reduction.** PCA separates many rising and falling regions along the main axes because features such as `delta`, slope, and range dominate the representation. t-SNE shows local neighborhoods of similar movement patterns, but should be interpreted only as visualization, not as proof of class separability.

![Key results](../outputs/report_key_results.png)

## 5. Future Work

1. Add raw speech recordings and extract F0 consistently with a 10 ms frame shift.
2. Add syllable boundaries and manual tone/prominence annotations.
3. Tune the movement threshold against human labels.
4. Add energy, duration, and spectral features for better prominence detection.
5. Implement the continuity-constrained version of the piecewise polynomial method.
6. Evaluate tone sequences using Levenshtein distance once references are available.
7. Test speaker independence explicitly using train/test splits by speaker.

## 6. Conclusion

We built a compact and interpretable tone-modeling pipeline for pitch contours. The current analysis shows that speaker-normalized stylized contours produce meaningful rising/falling patterns and pitch-prominence candidates. The main research insight is that stylization makes tonal shape compact, but threshold selection and annotation-based validation are essential before making accuracy claims. The project is therefore ready for the next stage: adding labels, tuning thresholds, and evaluating speaker-independent tone modeling quantitatively.

## References

Prasanta Kumar Ghosh and Shrikanth S. Narayanan. 2009. Pitch Contour Stylization Using an Optimal Piecewise Polynomial Approximation. *IEEE Signal Processing Letters*, 16(9):810-813.

Laurens van der Maaten and Geoffrey Hinton. 2008. Visualizing Data using t-SNE. *Journal of Machine Learning Research*, 9:2579-2605.

Vladimir I. Levenshtein. 1966. Binary Codes Capable of Correcting Deletions, Insertions, and Reversals. *Soviet Physics Doklady*, 10(8):707-710.
