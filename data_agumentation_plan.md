## Data Augmentation Plan

Focus on augmentations that preserve the causal structure of the task and create more realistic online detection scenarios.

1. **Random online-prefix truncation**

   * Train on many different observed prefixes rather than only full online segments.
   * Oversample timesteps near the true breakpoint:

     $$
     t-\tau \in \{-32,-16,-8,-4,-2,-1,0,1,2,4,8,16,32,64\}
     $$
   * This emphasizes the hardest distinction: just before vs. just after the break.

2. **Shift the historical/online boundary**

   * When enough clean pre-break data exist, redefine where the online segment begins.
   * If the original breakpoint is at absolute position \(\tau\) and the new online boundary is \(b\), then:

     $$
     \tau'=\tau-b.
     $$
   * This generates examples where the same structural break appears early, medium, or late in the online segment.
   * Apply the same idea to no-break series to create additional valid negative examples.

3. **Random historical cropping**

   * Train with different clean historical lengths/windows, for example:

     $$
     1000,\ 1500,\ 2500,\ 4000
     $$

     observations.
   * This makes the model robust to the variable historical lengths seen at test time.

4. **Breakpoint-centric sampling**

   * Sample more training timesteps close to the breakpoint while still retaining:

     * early pre-break negatives,
     * immediate post-break positives,
     * later post-break examples.
   * This should be especially useful for the GRU/CNN models.

5. **Whole-series affine augmentation**

   * Apply the same transformation to both history and online data:

     $$
     x'_t=ax_t+b.
     $$
   * Test moderate:

     * scaling,
     * shifts,
     * sign flips.
   * This preserves the underlying break while increasing variation in absolute level and scale.

6. **Small noise perturbation**

   * Add mild noise to generate slightly different realizations of the same process.
   * Keep noise small enough that the original structural break remains the dominant signal.

7. **Break-magnitude perturbation**

   * For clearly identifiable mean/variance changes, generate weaker and stronger versions of the break.
   * Example for a mean shift:

     $$
     \delta'=\alpha\delta
     $$

     with several values of \(\alpha\).
   * This can help the model learn both subtle and obvious breaks.

### Validation rule

Split by **original series before augmentation**.

All augmented variants derived from the same original series must stay in the same fold to avoid leakage.

### Recommended initial pipeline

```text
Original series
    |
    +-- choose historical crop / shifted online boundary
    |
    +-- choose online prefix endpoint
    |
    +-- optionally apply affine/noise augmentation
    |
    +-- compute causal model input
    |
    +-- assign y_t = 1 if break already occurred else 0
```

The highest-priority augmentations are:

**online-prefix truncation + boundary shifting + historical cropping + breakpoint-focused sampling**.
