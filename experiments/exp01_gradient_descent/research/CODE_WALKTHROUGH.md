# Detailed code walkthrough

Read this with the [research report](../README.md). Source files are the executable implementation; line numbers below refer to this release. Comments, blank lines and docstrings explain or separate statements but do not update model parameters.

## 1. `experiments/exp01_gradient_descent/gradient_descent.py` — every executable block

| Lines | Code / statement | Purpose and mathematical connection |
| --- | --- | --- |
| 1–6 | Module docstring | Scope and supported run command; promises no hidden optimizer. |
| 8 | `from __future__ import annotations` | Defers evaluation of annotations; has no numerical effect. |
| 10–16 | `argparse`, `csv`, `json`, `math`, `platform`, `dataclasses`, `Path` | Respectively parse CLI options, serialize CSV, serialize metadata, test finite values, record environment, define immutable state records and manage paths. |
| 18 | `import numpy as np` | Array arithmetic, mean and symmetric eigendecomposition. Not an ML estimator or optimizer. |
| 20–26 | `X`, `Y`, primary rates, boundary rates, default epochs, root | Store the five observed pairs as float64, two preselected rate sets, 60 updates, and a path computed from the source location. The training data contain the example relationship but the optimizer does not use the known 3 and 2 as update constants. |
| 29–38 | Frozen `Step` dataclass | Six fields record epoch, both parameters, MSE and both evaluated gradients. Frozen means snapshots cannot be mutated after recording. |
| 41–45 | `loss_function` | Compute prediction array, residuals, elementwise squares, average, convert NumPy scalar to Python float. Formula: L = mean((wX+b−Y)²). |
| 48–54 | `calculate_gradients` | Compute predictions and residuals, then weight derivative 2·mean(X × errors) and bias derivative 2·mean(errors). Return Python floats. These are exactly the chain-rule derivatives in README §3. |
| 57–62 | Signature and input checks | Require finite positive rate and a nonnegative integer number of steps. Reject bool even though Python treats bool as an int subtype. |
| 64–65 | Initialization | Assign old w and b to zero and create empty history. |
| 66–68 | `range(epochs + 1)`, loss, gradients | Evaluate state at epoch 0 and after every update, using the same old parameters for both derivatives. |
| 69–70 | Finite check | Reject non-finite results with an informative epoch instead of reporting invalid evidence. |
| 71 | Append state | Record the current state and both gradients. No update yet. |
| 72–74 | Conditional simultaneous update | Only update if another epoch is required. Evaluate both right-hand sides before assigning, so w and b use the same gradient. Implements θ ← θ − η∇L(θ). |
| 75 | Return history | A list of length epochs+1. Final state is history[-1]. |
| 78–84 | Closed form | Calculate w = 3[1−(1−4η)^t], b = 2[1−(1−2η)^t], and L = 18(1−4η)^(2t)+4(1−2η)^(2t). Uses known analytical solution only for verification, not training. |
| 87–93 | Numerical gradient check | Validate h; evaluate the loss at symmetric positive and negative perturbations in one parameter while holding the other fixed; divide by 2h. Each difference approximates the corresponding derivative without using the analytic gradient. |
| 96–99 | Hessian | `column_stack` creates A = [X, ones]; `design.T @ design` multiplies transpose by design; factor 2/n corresponds to MSE Hessian. |
| 102–105 | Convergence limit | `eigvalsh` obtains ascending real eigenvalues of symmetric H; take largest and calculate 2/λmax. For this dataset, H = diag(4,2) so limit is 0.5. |
| 108–115 | Theoretical regime | Rates below the bound converge, equality (exact for the preselected decimal 0.5) is non-convergent at the given start, larger rates diverge. Called only with positive rates in the experiment. |
| 118–123 | CSV writer | Open UTF-8 file in write mode with CSV-safe newline handling. Use first record keys as headers; output every record. |
| 126–135 | Runner and plot backend | Load Matplotlib inside runner. Choose Agg (headless raster backend). Relative import for module execution; direct import if script launched by path. |
| 137–140 | Evidence initialization | Create destination, dictionary for all runs, lists for histories and summaries. |
| 141–144 | Loop over distinct rates | Sort combined primary and boundary rates, execute training for each, store history, initialize discrepancy list. |
| 145–148 | Independent reference | For each state, derive expected tuple analytically and build comparable arrays. |
| 149–154 | Theory verification tolerances | Compare weight/loss with tight mixed tolerance, bias with separate tolerance to reflect cancellation in divergent states; raise rather than silently accepting a mismatch. The research log documents the original strict-check failure. |
| 155–156 | Discrepancy and complete record | Scaled discrepancy is max absolute difference divided by max(1, abs(reference)) componentwise. Append it and serialize the state with the rate. This is a numerical diagnostic, not a statistical confidence measure. |
| 157–168 | Run summary | Retrieve final state; include rate, primary/boundary classification, epoch budget, theoretical label, final parameters, initial/final loss and largest scaled discrepancy. |
| 170–182 | Central difference comparison | Evaluate both independent methods at four points, compare to declared tolerance, fail on mismatch, and log both estimates and the maximum absolute error. |
| 184–186 | Write evidence tables | Output trajectory, summary and gradient-check CSVs. |
| 187–203 | Reproducibility metadata | Store dataset, zero initialization, epochs, rates, Hessian, strict upper bound, runtime package versions, system, verification outcome and numerical tolerances. |
| 204–206 | JSON output | Serialize metadata with indent=2, final newline, UTF-8. |
| 207 | Figures | Pass recorded histories to plotting module; no training logic in chart code. |
| 209–216 | Console report | Print run header, theoretical bound, compact numeric summary, checks PASS and destination. |
| 219–224 | CLI | Define parser, allow epoch count and output destination, parse arguments, then call runner. |
| 227–228 | Main guard | Run CLI only when executed as script/module; importing for tests does not trigger experiments. |

### The optimizer loop in elementary pseudocode

```text
w, b = 0, 0
record epoch 0
repeat exactly 60 times:
    predict each output from current w and b
    calculate error for each output
    average the squared errors (measure loss)
    calculate dw and db from all observations
    simultaneously set w = w - learning_rate * dw and b = b - learning_rate * db
    record the new state
```

The code evaluates and records each state before the following update, so it computes the final state's gradient as evidence even though no 61st update is made. NumPy arrays use elementwise multiplication for `X * errors`, not an outer product; taking their mean is equivalent to dot product divided by n.

## 2. `experiments/exp01_gradient_descent/visualize.py` — derived figures

- Imports Path for typed output location, pyplot for charting and NumPy for vector construction.
- Color constants ensure consistent use of teal (convergent reference), blue (slower trial), red (divergence) and orange (parameter path / bias multiplier). `FLOOR` is 1e-15 for logarithmic display; it does not modify stored losses.
- `_style(ax)` sets white axis backgrounds, subtle grid, removes unnecessary spines and sets label color. `_save(fig, directory, name)` renders PNG with 170 DPI, tight bounding box and consistent figure background; closes figures to avoid leaking memory.
- `render_figures` configures fonts, figure background and colors. The first figure iterates through primary rates, reads epoch and loss from `Step` objects, applies `np.maximum` for the log-display floor, and plots each with `semilogy`. Labels explain axes and legend. The helper saves the PNG.
- For prediction progress, choose states 0, 1 (if available), and last of 0.1. Construct an x grid, plot observed points and the known data-generating line, then compute each predicted line from that state's w and b. No fabricated predictions. The figure can show overlapping final/true lines because convergence is close.
- For stability analysis, build a grid of w and b, compute analytical L=2(w−3)²+(b−2)² at every grid cell, draw labeled contours, overlay the actual 0.1 path, and mark start and optimum. The second panel evaluates |1−4η| and |1−2η| across a rate grid. Shade the convergent interval, draw the unit line and rate 0.5 boundary, label and save. Shading represents the open interval; endpoint markers are explained by the proof.

## 3. `experiments/exp01_gradient_descent/tests/test_gradient_descent.py` — verification design

The test module imports the numerical public API, unittest and NumPy. Each method checks one contract without mutating shared data.

| Test | What it verifies |
| --- | --- |
| test_dataset | Fixed observations equal y=3x+2. |
| test_initial_loss | Sum of squared initial errors / 5 equals 22. |
| test_exact_optimum | Exact zero MSE and both zero gradients at (3,2). |
| test_initial_gradients | Manual calculation gives (-12,-4). |
| test_central_difference | Derivatives at four points agree with finite-difference approximation. |
| test_first_update | Epoch numbering and updated w, b, L equal 1.2, 0.4, 9.04. |
| test_sixty_updates_and_primary_regimes | 61 records, quick convergence of 0.1, slower 0.01 and growth of 0.6; monotonic fast-trial loss. |
| test_closed_form_all_rates_and_epochs | Compares both parameters and loss for every rate and epoch; explicit precision tolerances. |
| test_hessian_and_limit | Matrix diag(4,2), convergence limit 0.5. |
| test_boundary_oscillates | Expected weight cycle [0,6,0,6,0] and loss 18; exact theoretical labels. |
| test_zero_updates | Zero iterations return exactly the initialization state. |
| test_invalid_configuration | Nonpositive and nonfinite rates, invalid epoch types and invalid finite-difference step are rejected. |

`if __name__ == "__main__": unittest.main()` supports direct execution; discovery is recommended from the project root.

## 4. `docs/exp01_gradient_descent/index.html` — full browser implementation

The self-contained page contains three source layers: semantic HTML (section structure, controls, output fields and data tables), CSS (responsive grids, typography, colors, focus styles and small transitions), and JavaScript (mathematics, coordinate mapping, controls and state).

No data are fetched: the JS code independently calculates all curves and tables. SVG elements are generated in the browser with data-derived coordinates. This is why opening the supplied HTML directly works without a server.

| JavaScript function or state | What each block does |
| --- | --- |
| `X, Y, N, MAX_EPOCH`, `C` | Fixed dataset, number of observations, update budget and consistent plot colors. |
| `$`, `v`, `put` | Look up DOM element by ID, read numeric control value, assign text safely. |
| `fmt` | Display finite values compactly, using scientific notation for very small/large magnitudes; preserves underlying numbers. |
| `state` | Compute predictions, residuals, MSE, dw, db, and return epoch and parameters. |
| `nextState` | Uses same previous state's gradients for both parameter updates, then recalculates all metrics at the resulting state. |
| `run` | Build an array of 61 states from zero by applying nextState 60 times. |
| `closed` | Analytical parameter recurrence used as a cross-check only. |
| `regime`, `status` | Theoretical stability label and visible feedback. |
| `chart` | Define SVG viewBox/margins, convert numeric values to screen coordinates via linear maps, draw grids, tick labels and optional stable-region shading, clip plot content, add data polylines/markers and axis labels. |
| `range` | Create evenly spaced samples of a continuous mathematical curve for visual plotting. |
| `regressionChart` | Use a fixed scale to display known observations, true dashed line and current predicted line. Divergent predictions may be clipped; numeric fields remain visible. |
| `logPlot` | Compute log10(MSE) with floor 1e-15 for plotting only; choose tick bounds, draw each supplied trajectory. |
| `updateManual` | Read weight/bias sliders, compute state, update equation and gradients, regenerate plot and per-sample table, highlight optimum or prompt exploration. |
| `updateTangent` | Evaluate the separate scalar loss (w−3)², derivative 2(w−3), proposed next weight and new loss; plot curve, tangent and current/next points. Adapt the axis to show overshoot; report change. |
| `history`, `timer` | Current training trace initialized at epoch 0; timer handle is null when paused. |
| `stop` | Clear running timer and restore Play label; avoids concurrent runs. |
| `updateTraining` | Display epoch, progress, params, gradients, MSE and formula check; redraw line/loss charts; display recent states and theoretical regime; disable controls at the 60-step limit. |
| `advance` | Apply one or ten exact iterative updates, never beyond 60; refresh display. |
| `resetTraining` | Stop playback and restore exactly one initialization state before refreshing. |
| `compare` | Independently run all seven rates, plot the primary three, plot exact stability multipliers and fill comparison table. |
| Event registrations | Input listeners update manual and scalar sections; reset buttons set intended values. Selecting a training rate resets the trace to ensure comparable conditions; Next and +10 advance it; Play/Pause controls a 180-ms interval; Reset stops and reinitializes. |
| Final calls | Initialize the sections and results on page load. |

HTML ranges declare their min, max, step and defaults. Labels are associated with inputs; buttons can be accessed by keyboard. The training chart uses a genuine iterative calculation, not the independent closed form. Exact recurrence is shown separately. A browser is responsible for rendering the visuals, while the CSS layout adapts to smaller screens.

## 5. `experiments/exp01_gradient_descent/tests/browser_logic_test.js`

Optional Node.js check with no third-party imports. Node's assert verifies numeric/UI outputs; fs and path read the single HTML file; vm evaluates its inline script in a mock document context. The mock extracts actual element IDs/defaults, attaches event listeners, stores attributes and HTML, supplies preset buttons and simulates interval/pause. Assertions exercise manual sliders, optimum/reset, scalar derivative and overshoot, first gradient update, +10, simulated playback, reset, 0.5 oscillations, 0.6 divergence, 60-step cap, convergent trial, seven result records and finite generated chart coordinates. It explicitly does not verify real browser layout or animation rendering.

## 6. Configuration and generated evidence

- `requirements.txt`: pinned direct versions used by the reference run; pip resolves transitive dependencies on the host.
- `.gitignore`: excludes virtual environments, IDE/OS caches, credentials and local research scratch. It deliberately does **not** ignore evidence under `results/`.
- `.github/workflows/verify.yml`: CI on main push, pull request or manual dispatch; checkout, provision Python 3.12 and Node 22, install, run Python tests, JS logic check and experiment into a distinct folder, upload evidence artifact. It has not run remotely yet.
- `docs/.nojekyll`: empty marker to serve the static site directly.
- `results/`: observed execution evidence, not source. Regenerate using the module runner; `test_report.txt` is the captured unit-test output.
- `README.md` and `RESEARCH_LOG.md`: full derivations, controlled design, analysis, limitation, usage and verification record. The research log has explicit placeholders for your own local reproduction.

The code, equations, tests and interactive visualizations all address the same scientific question: how does the derivative-driven update interact with the learning rate for this defined quadratic?
