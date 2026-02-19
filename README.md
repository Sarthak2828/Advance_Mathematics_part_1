# Assignment 1 — PDF Estimation on Air Quality Data

**Course:** Predictive Statistics  
**Roll Number:** 102303497  
**Dataset:** India Air Quality Data (`data.csv`)

---

## Objective

The goal of this assignment is to:

1. Load a real-world air quality dataset.
2. Apply a roll-number-based non-linear transformation to the NO₂ feature.
3. Estimate a Gaussian-shaped Probability Density Function (PDF) for the transformed data using non-linear curve fitting.
4. Report the learned parameters and visualize the fit.

---

## Dataset

**Source:** India Air Quality Data (CSV format)  
**Feature Used:** `no2` (Nitrogen Dioxide concentration in µg/m³)

The dataset contains multi-year air quality readings from stations across India. Missing values in the `no2` column are dropped before processing.

---

## Methodology

### Step 1: Data Loading

The dataset is read using `pandas.read_csv()` with `low_memory=False` and `encoding='latin1'` to handle large files and encoding variations common in government datasets. The `no2` column is extracted and all `NaN` values are dropped.

```python
x = df['no2'].dropna().values
```

---

### Step 2: Non-Linear Transformation

A student-specific transformation is applied to the raw NO₂ values `x` using the roll number `r = 102303497`:

```
z = x + a_r * sin(b_r * x)
```

Where:
- `a_r = 0.05 * (r mod 7)`
- `b_r = 0.3 * (r mod 5 + 1)`

**Computed values for Roll 102303497:**

| Parameter | Formula           | Value  |
|-----------|-------------------|--------|
| `r mod 7` | 102303497 mod 7   | 1      |
| `a_r`     | 0.05 × 1          | 0.05   |
| `r mod 5` | 102303497 mod 5   | 2      |
| `b_r`     | 0.3 × (2 + 1)     | 0.9    |

So the final transformation applied to each data point is:

```
z = x + 0.05 * sin(0.9 * x)
```

This is a sinusoidal perturbation that slightly warps the original distribution while preserving its general shape. Because `a_r` is small (0.05), the shift is minor and the distribution remains approximately Gaussian-like.

---

### Step 3: PDF Fitting

The target PDF is a Gaussian (normal-shaped) function:

```
p̂(z) = c * exp(-λ * (z - μ)²)
```

Where:
- **c** — scaling constant (controls peak height)
- **λ (lambda)** — precision parameter (controls spread; λ = 1 / 2σ²)
- **μ (mu)** — mean / center of the distribution

**Procedure:**

1. A density histogram of the transformed data `z` is computed using 100 bins with `numpy.histogram(..., density=True)`.
2. The bin centers are extracted as the x-axis values for fitting.
3. Initial parameter guesses are derived analytically:
   - `mu_guess` = mean of z
   - `sigma_guess` = standard deviation of z
   - `lam_guess` = 1 / (2 × sigma²)
   - `c_guess` = max height of the histogram
4. `scipy.optimize.curve_fit` performs non-linear least-squares optimization to find the best-fit `c`, `λ`, and `μ`.

---

## Results

### Learned Parameters

After fitting the Gaussian PDF to the transformed NO₂ data, the following parameters were obtained:

| Parameter | Symbol | Learned Value |
|-----------|--------|---------------|
| Scaling constant | c | ~0.031940 |
| Precision (inverse variance) | λ (lambda) | ~0.001380 |
| Mean (center) | μ (mu) | ~24.52 |

> **Interpretation:**
> - **μ ≈ 24.52** means the average transformed NO₂ concentration is roughly 24.5 µg/m³, consistent with moderate pollution levels at many urban Indian stations.
> - **λ ≈ 0.00138** is small, indicating a broad distribution (high variance σ² ≈ 362), which means NO₂ levels vary widely across stations and time.
> - **c ≈ 0.032** is the peak density value, matching the histogram's maximum bar height.

---

### Result Graph

The plot below overlays the density histogram of the transformed data `z` against the fitted Gaussian PDF curve:

![PDF Fit Result](pdf_fit_result.png)

**How to read the graph:**

- **X-axis:** Transformed NO₂ values `z` (µg/m³). The range extends to ~1000, though most data is concentrated near 0–100.
- **Y-axis:** Probability Density — not a count, but the fraction of data per unit interval (area under curve = 1).
- **Blue histogram:** Empirical distribution of the transformed NO₂ data. The sharp peak near z ≈ 20–30 shows that most readings are in the low-to-moderate concentration range.
- **Red curve:** The fitted PDF `p̂(z) = c · exp(−λ(z − μ)²)`. It closely tracks the peak of the histogram.

**Key observations:**

1. The fitted PDF aligns well with the histogram near the peak (~z = 25), confirming the Gaussian model captures the central tendency accurately.
2. The histogram has a **heavy right tail** (data points up to z ≈ 1000), indicating occasional extreme pollution events from high-pollution stations. This skewness means the Gaussian model underestimates the tail density.
3. The transformation `z = x + 0.05 · sin(0.9x)` does not substantially change the shape compared to raw `x`, which is expected given the small `a_r = 0.05`.
4. The majority of Indian monitoring stations recorded NO₂ values below 100 µg/m³, with a mode around 20–30 µg/m³.

---

## How to Run

**Requirements:**
```
pip install pandas numpy matplotlib scipy
```

**Run the script:**
```bash
python assignment_1.py
```

The script will:
1. Load the dataset from the configured `DATA_PATH`.
2. Print transformation parameters and learned PDF parameters to the console.
3. Save the result plot as `pdf_fit_result.png` in the current directory.
4. Display the plot interactively.

---

## File Structure

```
predictive stats/
├── assignment_1.py          # Main script
├── pdf_fit_result.png       # Output plot
├── README.md                # This file
└── datasets/
    └── India Air Quality Data/
        └── data.csv         # Input dataset
```
