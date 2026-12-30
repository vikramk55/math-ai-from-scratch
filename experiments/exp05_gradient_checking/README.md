# Experiment 05 — Numerical Gradient Checking and Optimization Validation

[← Research collection](../../README.md) · [Interactive laboratory](https://vikramk55.github.io/math-ai-from-scratch/exp05_gradient_checking/) · [Source code](gradient_checking.py) · [Code walkthrough](research/CODE_WALKTHROUGH.md)

> **A reproducible mathematical machine learning study.** Derive numerical differentiation from Taylor series, quantify truncation and floating-point error, audit the analytical gradients of the four earlier experiments, deliberately inject implementation faults, and test the local loss change predicted by the gradient.

| Scope | Method | Evidence |
| :--- | :--- | :--- |
| Scalar calculus | Forward, central and Richardson-extrapolated differences in binary32 and binary64 | 204 sweep rows |
| Multivariable calculus | Independent centered loss evaluations for real prior-study objectives | 80 model-step rows; 344 coordinate comparisons |
| Fault diagnosis | Sign error, scaling mismatch and suppressed component | 10 correct audits; 30 deliberately faulty audits |
| Directional derivatives | Three unit directions per candidate | 120 directional comparisons |
| Optimization validation | First-order Taylor prediction versus actual loss change | 8 descent/ascent observations |
| Reproducibility | NumPy, Matplotlib, independent JavaScript | 34 automated Python tests; four figures |

This is a first-principles verification and diagnostic study using deterministic synthetic data. It does not claim that numerical gradient checking is a new algorithm, that these few probes establish global correctness, or that results benchmark modern neural networks.

**Contents:** [Quick start](#1-quick-start) · [Research questions](#2-research-questions-and-setup) · [Mathematical foundations](#3-mathematical-foundations) · [Floating-point error](#4-floating-point-error-and-step-size) · [Multivariable auditing](#5-multivariable-gradient-auditing) · [Experimental design](#6-experimental-design) · [Results](#7-results-and-analysis) · [Verification](#8-verification-and-reproducibility) · [Interactive lab](#9-interactive-laboratory) · [Repository layout](#10-repository-layout) · [Limitations](#11-limitations-and-next-steps)

## 1. Quick start

Run all commands from the **repository root**, containing `requirements.txt` and the `experiments/` directory. Experiment 05 intentionally imports the existing implementations from Experiments 01–04; it does not copy or replace their source. All five experiments must be present in the same repository.

Python 3.12 is recommended. NumPy supplies arithmetic and Matplotlib creates the figures. No GPU, API key, TensorFlow, PyTorch, automatic differentiation library or web backend is required.

### Windows PowerShell

Reuse an existing virtual environment, or create one if needed:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Run the experiment-specific tests, numerical study, figures and JavaScript logic test:

~~~powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp05_gradient_checking.tests.test_gradient_checking -v
.\.venv\Scripts\python.exe -m experiments.exp05_gradient_checking.gradient_checking --output-dir local_runs/exp05_gradient_checking/verification
.\.venv\Scripts\python.exe -m experiments.exp05_gradient_checking.visualize --evidence-dir local_runs/exp05_gradient_checking/verification --output-dir local_runs/exp05_gradient_checking/verification
node experiments/exp05_gradient_checking/tests/browser_logic_test.js
Start-Process .\docs\exp05_gradient_checking\index.html
~~~

Expected output (timings and absolute paths will vary):

~~~text
Ran 34 tests
OK
Completed 204 scalar sweep rows, 80 model step rows, 344 coordinate checks and 120 directional checks.
Correct audits: 10/10; injected faults detected: 30/30.
Finite differences, gradient fault detection and descent validation: PASS
Generated four evidence figures.
Browser logic, 344 coordinate and 120 directional parity checks, scalar validity, descent and textbook notation: PASS
~~~

The browser logic test requires Node.js (22 recommended) and exercises the actual JavaScript through a DOM mock. Opening the HTML laboratory does not require Node.js. View the lab in an actual browser to verify its visual layout.

### macOS / Linux

~~~bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m unittest experiments.exp05_gradient_checking.tests.test_gradient_checking -v
./.venv/bin/python -m experiments.exp05_gradient_checking.gradient_checking --output-dir local_runs/exp05_gradient_checking/verification
./.venv/bin/python -m experiments.exp05_gradient_checking.visualize --evidence-dir local_runs/exp05_gradient_checking/verification --output-dir local_runs/exp05_gradient_checking/verification
node experiments/exp05_gradient_checking/tests/browser_logic_test.js
~~~

Open `docs/exp05_gradient_checking/index.html` directly in the browser. The local output directory keeps regenerated data separate from the tracked reference results.

## 2. Research questions and setup

### 2.1 Why numerical gradient checking?

Experiments 01–04 derived analytical gradients for mean squared error, matrix least squares, logistic regression and neural network backpropagation. Analytical expressions may be correct on paper but incorrectly implemented in software.

Typical errors include:

- An incorrect sign in a partial derivative.
- A missing sample-count division or an inconsistent sum/mean reduction.
- A missing contribution to a shared parameter.
- A transposed matrix or an incorrectly reduced bias gradient.
- A nonlinear activation derivative omitted from a chain-rule calculation.
- Evaluating derivatives at a different parameter state from the loss.

Numerical gradient checking provides an independent measurement of a local derivative by changing the input parameter and reevaluating the scalar loss. It uses no analytical gradient in the finite-difference calculation.

The purpose is to compare two independent routes to a local derivative, not to replace efficient analytical backpropagation during training.

### 2.2 Research questions

1. How are forward, backward and central finite differences derived from the definition of a derivative?
2. How can Richardson extrapolation cancel a leading truncation error?
3. Why does an excessively small step make numerical estimates unreliable?
4. How does binary32 differ from binary64 arithmetic?
5. Do the implemented gradients of Experiments 01–04 agree with independent finite differences?
6. Can a coordinate check detect deliberately injected gradient faults?
7. When may a directional check miss an incorrect gradient?
8. Does a measured loss change match the local Taylor prediction?
9. What happens at a nondifferentiable point?

### 2.3 Scalar functions

Two scalar functions are selected because their exact derivatives are known and their behavior differs.

```math
\begin{aligned}
f_1(x)&=e^x, &\qquad f_1'(x)&=e^x,\\
f_2(x)&=x^2, &\qquad f_2'(x)&=2x.
\end{aligned}
```

The exponential has nonzero derivatives of every order; the quadratic has zero third and higher derivatives. This lets us distinguish truncation error from floating-point error.

The nominal evaluation point is

```math
x_0=0.7.
```

For each precision, the reference derivative is evaluated at the actually encoded input, not at a different ideal point. For binary32, the stored input is approximately

```math
\widehat x_{32}=0.699999988079071.
```

The reference is evaluated in binary64 at this stored point. It is a high-precision comparator relative to binary32, not arbitrary-precision ground truth.

## 3. Mathematical foundations

### 3.1 Difference quotient and derivative

For a differentiable scalar function, the derivative describes the local rate of change.

```math
\boxed{
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}.
}
```

Here $`h`$ is a perturbation, not a training learning rate. For a positive finite $`h`$, the quotient is a secant slope rather than the exact tangent slope.

For example, with $`f(x)=x^2`$:

```math
\begin{aligned}
\frac{f(x+h)-f(x)}{h}
&=\frac{(x+h)^2-x^2}{h}\\
&=\frac{x^2+2xh+h^2-x^2}{h}\\
&=2x+h.
\end{aligned}
```

Taking the limit gives

```math
\lim_{h\to0}(2x+h)=2x.
```

For a finite step, the result differs from the analytical derivative by $`h`$.

### 3.2 Taylor expansion

Taylor expansion approximates the function around the evaluation point. For a sufficiently smooth function,

```math
\begin{aligned}
f(x+h)
={}&f(x)+hf'(x)+\frac{h^2}{2!}f''(x)\\
&+\frac{h^3}{3!}f^{(3)}(x)
+\frac{h^4}{4!}f^{(4)}(x)\\
&+\frac{h^5}{5!}f^{(5)}(x)+O(h^6).
\end{aligned}
```

For a negative perturbation:

```math
\begin{aligned}
f(x-h)
={}&f(x)-hf'(x)+\frac{h^2}{2!}f''(x)\\
&-\frac{h^3}{3!}f^{(3)}(x)
+\frac{h^4}{4!}f^{(4)}(x)\\
&-\frac{h^5}{5!}f^{(5)}(x)+O(h^6).
\end{aligned}
```

Notice that the sign alternates for odd powers of $`h`$, while even powers retain the same sign. This is the basis of the centered derivative and extrapolation.

The notation $`O(h^p)`$ means that the magnitude of the remainder is bounded by a constant times $`|h|^p`$ for sufficiently small $`h`$. It describes an asymptotic order, not the exact error magnitude for every finite step.

### 3.3 Forward finite difference

Start from the Taylor expansion through second order:

```math
f(x+h)=f(x)+hf'(x)+\frac{h^2}{2}f''(x)+O(h^3).
```

Subtract the original function value:

```math
f(x+h)-f(x)=hf'(x)+\frac{h^2}{2}f''(x)+O(h^3).
```

Divide each term by nonzero $`h`$:

```math
\frac{f(x+h)-f(x)}{h}
=f'(x)+\frac{h}{2}f''(x)+O(h^2).
```

Define the forward estimate

```math
\boxed{D_F(h)=\frac{f(x+h)-f(x)}{h}.}
```

Hence its signed truncation error is

```math
D_F(h)-f'(x)=\frac{h}{2}f''(x)+O(h^2).
```

In general, if the leading coefficient is nonzero,

```math
\boxed{D_F(h)=f'(x)+O(h).}
```

It is a first-order method. Under ideal truncation-dominated conditions, reducing the step by ten reduces the leading error roughly tenfold.

### 3.4 Backward finite difference

Start from the negative Taylor expansion:

```math
f(x-h)=f(x)-hf'(x)+\frac{h^2}{2}f''(x)+O(h^3).
```

Subtract this from the original value and divide by $`h`$:

```math
\begin{aligned}
D_B(h)&=\frac{f(x)-f(x-h)}{h}\\
&=f'(x)-\frac{h}{2}f''(x)+O(h^2).
\end{aligned}
```

Therefore

```math
\boxed{D_B(h)=f'(x)+O(h).}
```

The two one-sided methods have opposite leading error terms. Backward difference is derived here and is used in the nondifferentiable edge case; the main scalar sweep compares forward, central and Richardson methods.

### 3.5 Central finite difference — cancellation of even powers

Subtract the negative Taylor expansion from the positive expansion:

```math
\begin{aligned}
f(x+h)-f(x-h)
={}&[f(x)-f(x)]\\
&+[hf'(x)+hf'(x)]\\
&+\left[\frac{h^2}{2}f''(x)-\frac{h^2}{2}f''(x)\right]\\
&+\left[\frac{h^3}{6}f^{(3)}(x)+\frac{h^3}{6}f^{(3)}(x)\right]\\
&+\cdots
\end{aligned}
```

The constant and even-order terms cancel. With sufficient smoothness,

```math
f(x+h)-f(x-h)
=2hf'(x)+\frac{h^3}{3}f^{(3)}(x)
+\frac{h^5}{60}f^{(5)}(x)+O(h^7).
```

Divide by $`2h`$:

```math
\boxed{
D_C(h)=\frac{f(x+h)-f(x-h)}{2h}.
}
```

```math
\begin{aligned}
D_C(h)
&=f'(x)+\frac{h^2}{6}f^{(3)}(x)
+\frac{h^4}{120}f^{(5)}(x)+O(h^6),\\
D_C(h)-f'(x)&=\frac{h^2}{6}f^{(3)}(x)+O(h^4).
\end{aligned}
```

Therefore

```math
\boxed{D_C(h)=f'(x)+O(h^2).}
```

This is a second-order method. When truncation dominates and the leading coefficient is nonzero, decreasing the step by ten reduces the leading error roughly one hundredfold.

There is also a useful interpretation as the average of the two one-sided slopes:

```math
\begin{aligned}
\frac{D_F(h)+D_B(h)}{2}
&=\frac{1}{2}
\left[\frac{f(x+h)-f(x)}{h}
+\frac{f(x)-f(x-h)}{h}\right]\\
&=\frac{f(x+h)-f(x-h)}{2h}\\
&=D_C(h).
\end{aligned}
```

Averaging cancels the opposite first-order errors in exact arithmetic.

### 3.6 Richardson extrapolation — fourth-order estimate

Write the centered estimate in abbreviated form:

```math
D_C(h)=f'(x)+Ah^2+Bh^4+O(h^6),
```

where

```math
A=\frac{f^{(3)}(x)}{6},
\qquad B=\frac{f^{(5)}(x)}{120}.
```

Using half the step gives

```math
D_C(h/2)=f'(x)+\frac{Ah^2}{4}+\frac{Bh^4}{16}+O(h^6).
```

Multiply this equation by four:

```math
4D_C(h/2)=4f'(x)+Ah^2+\frac{Bh^4}{4}+O(h^6).
```

Subtract the estimate at the original step:

```math
\begin{aligned}
4D_C(h/2)-D_C(h)
&=3f'(x)+Ah^2-Ah^2\\
&\quad+\left(\frac14-1\right)Bh^4+O(h^6)\\
&=3f'(x)-\frac34 Bh^4+O(h^6).
\end{aligned}
```

Divide by three:

```math
\boxed{
D_R(h)=\frac{4D_C(h/2)-D_C(h)}{3}.
}
```

Its expansion becomes

```math
\begin{aligned}
D_R(h)
&=f'(x)-\frac{B}{4}h^4+O(h^6)\\
&=f'(x)-\frac{h^4}{480}f^{(5)}(x)+O(h^6).
\end{aligned}
```

Therefore

```math
\boxed{D_R(h)=f'(x)+O(h^4).}
```

The leading second-order truncation error has been eliminated. Provided the remaining coefficient is nonzero and rounding is negligible, a tenfold step reduction decreases the leading fourth-order error roughly ten thousandfold.

Substituting the central differences explicitly produces a four-point stencil:

```math
D_R(h)=
\frac{-f(x+h)+8f(x+h/2)-8f(x-h/2)+f(x-h)}{6h}.
```

The implementation uses the two central estimates directly, not the expanded stencil, so the floating-point rounding sequence can differ.

### 3.7 Comparison of formulas and computation costs

| Method | Approximation | General truncation order | Loss evaluations |
| :--- | :--- | :--- | ---: |
| Forward | $`(f(x+h)-f(x))/h`$ | $`O(h)`$ | 2 |
| Backward (edge-case diagnostic) | $`(f(x)-f(x-h))/h`$ | $`O(h)`$ | 2 |
| Central | $`(f(x+h)-f(x-h))/(2h)`$ | $`O(h^2)`$ | 2 |
| Richardson | $`(4D_C(h/2)-D_C(h))/3`$ | $`O(h^4)`$ | 4 |

Evaluation counts exclude the analytical reference and assume no cached shared values. Higher formal order does not guarantee better floating-point accuracy at every step.

### 3.8 Why the quadratic is special

For $`f(x)=x^2`$, expansion gives

```math
\begin{aligned}
D_C(h)
&=\frac{(x+h)^2-(x-h)^2}{2h}\\
&=\frac{x^2+2xh+h^2-(x^2-2xh+h^2)}{2h}\\
&=\frac{4xh}{2h}\\
&=\boxed{2x}.
\end{aligned}
```

Thus central difference is mathematically exact for any nonzero step in exact arithmetic. The third derivative of the quadratic vanishes.

Richardson extrapolation also equals the exact derivative in exact arithmetic:

```math
D_R(h)=\frac{4(2x)-2x}{3}=2x.
```

In floating-point arithmetic, the separately evaluated terms may be rounded. Exact symbolic cancellation is not the same thing as exact computed cancellation.

### 3.9 Worked numerical example — exponential

At $`x=0.7`$, the analytical derivative is

```math
f'(0.7)=e^{0.7}\approx2.01375270747048.
```

Choose $`h=0.1`$. The forward estimate is

```math
\begin{aligned}
D_F(0.1)
&=\frac{e^{0.8}-e^{0.7}}{0.1}\\
&\approx\frac{2.2255409285-2.0137527075}{0.1}\\
&\approx2.1178822102.
\end{aligned}
```

Its measured absolute error is

```math
|D_F-f'|\approx0.1041295027.
```

For the centered estimate,

```math
\begin{aligned}
D_C(0.1)
&=\frac{e^{0.8}-e^{0.6}}{0.2}\\
&\approx\frac{2.2255409285-1.8221188004}{0.2}\\
&\approx2.0171106405.
\end{aligned}
```

The measured error is

```math
|D_C-f'|\approx3.35793\times10^{-3}.
```

The Richardson result is

```math
\begin{aligned}
D_R(0.1)
&=\frac{4D_C(0.05)-D_C(0.1)}{3}\\
&\approx2.0137522878,\\
|D_R-f'|&\approx4.19657\times10^{-7}.
\end{aligned}
```

The values are taken from the actual binary64 computation, not constructed to fit the theoretical order.

| Method | Error at h = 0.1 | Error at h = 0.01 | Approximate reduction |
| :--- | ---: | ---: | ---: |
| Forward | $`1.04130\times10^{-1}`$ | $`1.01024\times10^{-2}`$ | 10× |
| Central | $`3.35793\times10^{-3}`$ | $`3.35627\times10^{-5}`$ | 100× |
| Richardson | $`4.19657\times10^{-7}`$ | $`4.19624\times10^{-11}`$ | 10,000× |

The experiment verifies the expected asymptotic trends using test bounds rather than demanding exact theoretical ratios.

## 4. Floating-point error and step size

### 4.1 Why decreasing the perturbation is not always desirable

The Taylor analysis assumes exact function evaluations. A computer represents most real numbers approximately with a finite number of bits.

An idealized floating-point model for a rounded operation is

```math
\mathrm{fl}(a\circ b)
=(a\circ b)(1+\delta),
\qquad |\delta|\leq u,
```

where $`u`$ denotes the unit roundoff, with assumptions of rounding to nearest and a normal finite result without exceptional overflow or underflow.

For the common IEEE binary formats:

| Precision | Significand precision | Machine epsilon near 1 | Unit roundoff |
| :--- | ---: | :--- | :--- |
| binary32 | 24 bits | $`2^{-23}\approx1.19209\times10^{-7}`$ | $`2^{-24}\approx5.96046\times10^{-8}`$ |
| binary64 | 53 bits | $`2^{-52}\approx2.22045\times10^{-16}`$ | $`2^{-53}\approx1.11022\times10^{-16}`$ |

Machine epsilon is the gap between one and the next representable number; unit roundoff is half that gap under rounding to nearest. The spacing changes with the magnitude of the stored value.

### 4.2 Error amplification in subtraction

Suppose the true values of two function evaluations are $`a=f(x+h)`$ and $`b=f(x)`$. Their computed values contain errors:

```math
\widehat a=a+\epsilon_a,
\qquad
\widehat b=b+\epsilon_b.
```

The numerical forward difference approximately becomes

```math
\begin{aligned}
\widehat D_F(h)
&\approx\frac{(a+\epsilon_a)-(b+\epsilon_b)}{h}\\
&=\frac{a-b}{h}+\frac{\epsilon_a-\epsilon_b}{h}\\
&=D_F(h)+\frac{\epsilon_a-\epsilon_b}{h}.
\end{aligned}
```

The error is magnified by the reciprocal of the step. The same issue appears in the centered difference, with a factor $`2h`$ in the denominator. When the nearby function values are nearly equal, subtraction may lose most of the useful significant digits.

For a rough scale analysis, with $`M`$ bounding the magnitude of function values,

```math
E_{\mathrm{round}}(h)\sim C\frac{uM}{h}.
```

This is a heuristic scaling relation, not a guaranteed exact bound for arbitrary function implementations. Input perturbation rounding and the conditioning of the function evaluation also contribute.

### 4.3 Truncation versus rounding: the error trade-off

For a method of order $`p`$ with a nonzero leading truncation term, model the error by

```math
E(h)\approx A h^p+\frac{B u}{h},
\qquad A,B>0.
```

The first term decreases as the step becomes smaller. The second term increases as the step becomes smaller.

To find the positive minimizer of this simplified model, differentiate with respect to $`h`$:

```math
\frac{dE}{dh}=pAh^{p-1}-\frac{Bu}{h^2}.
```

Set the derivative to zero:

```math
\begin{aligned}
pAh^{p-1}&=\frac{Bu}{h^2},\\
pAh^{p+1}&=Bu,\\
h^{p+1}&=\frac{Bu}{pA}.
\end{aligned}
```

Thus

```math
\boxed{
h_*\approx\left(\frac{Bu}{pA}\right)^{1/(p+1)}.
}
```

The model's second derivative at a positive step is

```math
E''(h)=p(p-1)Ah^{p-2}+2Bu h^{-3}>0
```

for $`p\geq1`$. Thus the stationary point of this simplified model is a minimum.

Ignoring scale constants, the usual characteristic scalings are

```math
\begin{aligned}
h_{F,*}&\propto u^{1/2},\\
h_{C,*}&\propto u^{1/3},\\
h_{R,*}&\propto u^{1/5}.
\end{aligned}
```

These are not universal implementation defaults. For a quadratic, the leading central truncation coefficient is zero; the simplified two-term model with positive $`A`$ does not apply. A model with large parameters or a poorly scaled objective can require a different perturbation size.

### 4.4 Collapsed perturbations

A nominal positive step can be too small to change a floating-point input:

```math
\mathrm{fl}(x+h)=x.
```

When that happens, a forward difference can produce zero even when the true derivative is nonzero. Similarly, central or extrapolated difference requires distinct evaluation points. The implementation checks that the necessary perturbed points and base point are all distinct before calculating an estimate.

For the scalar function and binary32 in the reference sweep, the smallest proposed steps are rejected. A rejected row has an empty estimate and error in CSV, rather than a fabricated zero masquerading as a valid derivative.

By contrast, even distinct input points can produce identical rounded output values. The computed estimate may then be zero but inaccurate. Valid representability is a necessary check, not an accuracy guarantee.

### 4.5 Nominal and realized steps

If the stored point is $`\widehat x`$, the realized positive step is

```math
\widehat h_+
=\mathrm{fl}(\widehat x+h)-\widehat x.
```

Likewise,

```math
\widehat h_-
=\widehat x-\mathrm{fl}(\widehat x-h).
```

The scalar implementation uses the encoded requested step in the denominator (and its encoded half for extrapolation). The standard model-coordinate implementation uses a binary64 nominal denominator. It does not silently replace the denominator by a realized unequal-grid correction; the discrepancy is part of the measured floating-point behavior.

A production checker may use scale-aware perturbations, unequal-step formulas or other safeguards, but those would be a different numerical method.

### 4.6 Error metrics

For exact/reference scalar derivative $`g`$ and numerical estimate $`\widehat g`$, define

```math
\begin{aligned}
E_{\mathrm{abs}}&=|\widehat g-g|,\\
E_{\mathrm{rel}}&=\frac{|\widehat g-g|}{\max(|g|,\epsilon_{\mathrm{tiny}})}.
\end{aligned}
```

The tiny denominator guard in code is the least positive normal binary64 number. The scalar study has nonzero reference derivatives. Relative error alone is unsuitable for comparison near zero; Section 5 derives the mixed-tolerance test used for multi-parameter audits.

## 5. Multivariable gradient auditing

### 5.1 Partial derivatives and parameter coordinates

Consider a scalar loss depending on $`d`$ parameters:

```math
L(\theta_1,\theta_2,\ldots,\theta_d),
\qquad
\theta=
\begin{bmatrix}
\theta_1\\\theta_2\\\vdots\\\theta_d
\end{bmatrix}.
```

Its gradient is a column vector of partial derivatives:

```math
\boxed{
\nabla L(\theta)=
\begin{bmatrix}
\dfrac{\partial L}{\partial\theta_1}\\[5pt]
\dfrac{\partial L}{\partial\theta_2}\\[5pt]
\vdots\\[5pt]
\dfrac{\partial L}{\partial\theta_d}
\end{bmatrix}.
}
```

When calculating a partial derivative, the other coordinates are fixed. In a numerical experiment this means copying the entire vector and perturbing only one coordinate, while leaving every other coordinate unchanged.

Let $`e_j`$ be the unit basis vector having a one at coordinate $`j`$ and zeros elsewhere:

```math
(e_j)_k=
\begin{cases}
1,&k=j,\\
0,&k\ne j.
\end{cases}
```

Then

```math
\theta+h e_j=
\begin{bmatrix}
\theta_1\\
\vdots\\
\theta_j+h\\
\vdots\\
\theta_d
\end{bmatrix}.
```

### 5.2 Deriving the central coordinate gradient

Define the scalar slice of the loss

```math
\phi_j(s)=L(\theta+s e_j).
```

By the multivariable chain rule,

```math
\begin{aligned}
\phi_j'(s)
&=\sum_{k=1}^{d}
\frac{\partial L(\theta+s e_j)}{\partial\theta_k}
\frac{d(\theta_k+s(e_j)_k)}{ds}\\
&=\sum_{k=1}^{d}
\frac{\partial L(\theta+s e_j)}{\partial\theta_k}(e_j)_k\\
&=\frac{\partial L(\theta+s e_j)}{\partial\theta_j}.
\end{aligned}
```

At zero,

```math
\phi_j'(0)=\frac{\partial L(\theta)}{\partial\theta_j}.
```

Applying the scalar central difference to this slice yields

```math
\boxed{
g_j^{\mathrm{num}}(\theta;h)=
\frac{L(\theta+h e_j)-L(\theta-h e_j)}{2h}.
}
```

In exact arithmetic and with sufficient smoothness,

```math
g_j^{\mathrm{num}}(\theta;h)
=
\frac{\partial L}{\partial\theta_j}
+\frac{h^2}{6}\frac{\partial^3 L}{\partial\theta_j^3}
+O(h^4).
```

The key independence requirement is that the loss routine, not the analytical gradient routine, is evaluated at both perturbed parameters.

### 5.3 Worked example using Experiment 01

The previous gradient descent study used five observations from $`y=3x+2`$:

```math
X=\begin{bmatrix}-2&-1&0&1&2\end{bmatrix}^T,
\qquad
y=\begin{bmatrix}-4&-1&2&5&8\end{bmatrix}^T.
```

For slope $`w`$ and intercept $`b`$, the mean squared loss is

```math
L(w,b)=\frac15\sum_{i=1}^{5}(wx_i+b-y_i)^2.
```

Since $`y_i=3x_i+2`$,

```math
wx_i+b-y_i=(w-3)x_i+(b-2).
```

Expand the square:

```math
\begin{aligned}
L(w,b)
={}&(w-3)^2\frac15\sum_i x_i^2\\
&+2(w-3)(b-2)\frac15\sum_i x_i\\
&+(b-2)^2.
\end{aligned}
```

The centered design has

```math
\frac15\sum_i x_i=0,
\qquad
\frac15\sum_i x_i^2=2.
```

Therefore

```math
\boxed{L(w,b)=2(w-3)^2+(b-2)^2.}
```

Take partial derivatives:

```math
\begin{aligned}
\frac{\partial L}{\partial w}&=4(w-3),\\
\frac{\partial L}{\partial b}&=2(b-2).
\end{aligned}
```

At the first probe $`(w,b)=(0.6,-0.4)`$,

```math
\begin{aligned}
L(0.6,-0.4)&=17.28,\\
\nabla L(0.6,-0.4)&=
\begin{bmatrix}-9.6\\-4.8\end{bmatrix}.
\end{aligned}
```

Now verify the slope derivative without calling the analytical gradient. For the illustrative step $`h=0.1`$,

```math
\begin{aligned}
L(0.7,-0.4)&=16.34,\\
L(0.5,-0.4)&=18.26.
\end{aligned}
```

Then

```math
\begin{aligned}
g_w^{\mathrm{num}}
&=\frac{16.34-18.26}{0.2}\\
&=\frac{-1.92}{0.2}\\
&=\boxed{-9.6}.
\end{aligned}
```

For the bias, keep the slope fixed:

```math
\begin{aligned}
L(0.6,-0.3)&=16.81,\\
L(0.6,-0.5)&=17.77,\\
g_b^{\mathrm{num}}
&=\frac{16.81-17.77}{0.2}\\
&=\boxed{-4.8}.
\end{aligned}
```

These values agree with the analytical gradient. The actual default audit uses a smaller step of $`10^{-5}`$ and records the floating-point discrepancy.

### 5.4 Experiment 02 — multivariable least squares

Reuse the correlated eight-observation design from Experiment 02, with intercept included in the augmented design $`A`$.

```math
L(\theta)=\frac{1}{n}\|A\theta-y\|_2^2.
```

Let the residual be

```math
r=A\theta-y.
```

Then

```math
\begin{aligned}
L(\theta)&=\frac{1}{n}\sum_{i=1}^{n}r_i^2,\\
\frac{\partial L}{\partial\theta_j}
&=\frac{2}{n}\sum_{i=1}^{n}r_i
\frac{\partial r_i}{\partial\theta_j}\\
&=\frac{2}{n}\sum_{i=1}^{n}A_{ij}r_i.
\end{aligned}
```

In matrix notation,

```math
\boxed{\nabla L(\theta)=\frac{2}{n}A^T(A\theta-y).}
```

The loss is quadratic, so for exact arithmetic the central coordinate estimate is exact. The correlated, differently scaled features illustrate why componentwise absolute and relative tolerances are preferable to using a single unscaled absolute-error limit for every model.

### 5.5 Experiment 03 — regularized logistic regression

Reuse the overlapping dataset from Experiment 03 and its ridge objective, with unpenalized intercept. Let

```math
z=A\theta,
\qquad p_i=\sigma(z_i)=\frac{1}{1+e^{-z_i}}.
```

Define

```math
P=
\begin{bmatrix}
0&0&0\\
0&1&0\\
0&0&1
\end{bmatrix},
\qquad \lambda=0.1.
```

The stable binary cross-entropy plus penalty is

```math
L(\theta)=
\frac1n\sum_i\log(1+e^{(1-2y_i)z_i})
+\frac{\lambda}{2}\theta^TP\theta.
```

The chain rule gives the loss derivative with respect to the logit:

```math
\frac{\partial\ell_i}{\partial z_i}=p_i-y_i.
```

Using the symmetry of $`P`$,

```math
\begin{aligned}
\nabla_\theta\left(\frac{\lambda}{2}\theta^TP\theta\right)
&=\frac{\lambda}{2}(P+P^T)\theta\\
&=\lambda P\theta.
\end{aligned}
```

Therefore

```math
\boxed{
\nabla L(\theta)=\frac1n A^T(p-y)+\lambda P\theta.
}
```

A numerical gradient must perturb the *same complete scalar objective*, including the ridge penalty. Comparing a regularized gradient against unregularized numerical loss would introduce a false mismatch.

### 5.6 Experiment 04 — neural network backpropagation

Reuse the 2–4–1 network from Experiment 04 with 17 parameters.

```math
\begin{aligned}
Z_1&=XW_1+\mathbf{1}_n b_1,\\
H&=f(Z_1),\\
z_2&=HW_2+\mathbf{1}_n b_2,\\
p&=\sigma(z_2).
\end{aligned}
```

Backpropagation computes

```math
\boxed{
\begin{aligned}
D_2&=\frac{p-y}{n},\\
\nabla_{W_2}L&=H^T D_2,\\
\nabla_{b_2}L&=\mathbf{1}_n^T D_2,\\
D_1&=(D_2W_2^T)\odot f'(Z_1),\\
\nabla_{W_1}L&=X^TD_1,\\
\nabla_{b_1}L&=\mathbf{1}_n^T D_1.
\end{aligned}
}
```

For a coordinate check, flatten the weights and biases in the same row-major order as Experiment 04:

```math
\theta=
\begin{bmatrix}
\mathrm{vec}(W_1)\\
\mathrm{vec}(b_1)\\
\mathrm{vec}(W_2)\\
\mathrm{vec}(b_2)
\end{bmatrix}
\in\mathbb R^{17}.
```

The order and shapes are

```math
\underbrace{2\cdot4}_{W_1}
+\underbrace{1\cdot4}_{b_1}
+\underbrace{4\cdot1}_{W_2}
+\underbrace{1\cdot1}_{b_2}
=17.
```

Each loss evaluation reconstructs the parameter arrays from the perturbed vector. The two configurations are XOR with tanh and the linear dataset with sigmoid hidden activation. Two probes per configuration cover initialization and the state after three simultaneous updates with learning rate 0.3.

The coordinate labels in CSV use zero-based row and column indices (for example, `W1_1_1`). Equations in this document use conventional mathematical indices.

### 5.7 Mixed tolerance and pass/fail criterion

Let $`a_j`$ denote an analytical candidate gradient and $`n_j`$ the independent numerical estimate.

Absolute discrepancy:

```math
E_j=|a_j-n_j|.
```

A pure absolute tolerance may be too strict for large gradients, while a pure relative tolerance becomes unreliable near zero. Use the symmetric mixed criterion

```math
\boxed{
T_j=\tau_a+\tau_r\max(|a_j|,|n_j|),
}
```

with

```math
\tau_a=10^{-7},
\qquad \tau_r=10^{-5}.
```

A component passes when

```math
\boxed{E_j\leq T_j.}
```

Define the dimensionless tolerance ratio

```math
R_j=\frac{E_j}{T_j}.
```

The complete audit passes if every component is within tolerance:

```math
\boxed{\max_jR_j\leq1.}
```

If both gradients are exactly zero, the error is zero and the positive absolute tolerance prevents division by zero. If one or both gradients are large, the relative term permits modest scale-appropriate differences.

The worst coordinate is the one with the maximum tolerance ratio, not necessarily the largest absolute discrepancy.

### 5.8 Deliberate gradient faults

To establish that a checker can reject a known error rather than just accept a correct implementation, create three wrong gradient hypotheses. Let $`g`$ be the actual analytical gradient and choose

```math
|g_{j_*}|=\max_{1\le j\le d}|g_j|.
```

For ties, the implementation chooses the first coordinate.

**Fault A — sign flip:**

```math
\widetilde g_j=
\begin{cases}
-g_j,&j=j_*,\\
g_j,&j\ne j_*.
\end{cases}
```

**Fault B — scale mismatch:**

```math
\widetilde g=n g.
```

For a pure mean loss, this simulates confusing a sum with a mean. For the ridge objective, the entire candidate gradient is deliberately scaled, including the penalty; it is a synthetic scaling fault rather than an exact reconstruction of a specific missing reduction.

**Fault C — zero component:**

```math
\widetilde g_j=
\begin{cases}
0,&j=j_*,\\
g_j,&j\ne j_*.
\end{cases}
```

The third case models a missing derivative contribution or suppressed coordinate. The fault generator modifies only a copied candidate vector. It never changes the prior implementations or the loss, which keeps the numerical comparator independent.

Selecting the largest absolute coordinate makes the single-coordinate injected faults deliberately observable. This is a deterministic diagnostic, not an unbiased empirical fault-detection benchmark.

### 5.9 Directional derivatives

Full coordinate checking requires two loss evaluations per parameter. In high-dimensional models this can be expensive.

Let $`v`$ be a unit direction:

```math
\|v\|_2=1.
```

Define

```math
\psi(s)=L(\theta+s v).
```

The chain rule gives

```math
\begin{aligned}
\psi'(0)
&=\sum_j\frac{\partial L}{\partial\theta_j}v_j\\
&=\boxed{\nabla L(\theta)^T v}.
\end{aligned}
```

The corresponding finite difference requires only two loss evaluations:

```math
\boxed{
d^{\mathrm{num}}(\theta,v;h)=
\frac{L(\theta+hv)-L(\theta-hv)}{2h}.
}
```

Compare the projections with the same mixed tolerance as for a coordinate.

The three deterministic unit directions are

```math
\begin{aligned}
v_1&=\frac{(1,1,\ldots,1)^T}{\sqrt d},\\
v_2&=\frac{(1,-1,1,-1,\ldots)^T}{\sqrt d},\\
v_3&=\frac{(1,2,\ldots,d)^T}{\sqrt{\sum_{j=1}^{d}j^2}}.
\end{aligned}
```

For the 17-parameter network:

```math
\begin{aligned}
\mathrm{Cost}_{\mathrm{coordinate}}&=2d=34,\\
\mathrm{Cost}_{\mathrm{one\ direction}}&=2,\\
\mathrm{Cost}_{\mathrm{three\ directions}}&=6.
\end{aligned}
```

These are loss evaluation counts, not measured wall-clock speedups. The implementation also computes the analytical candidate and records evidence.

### 5.10 Why directional checks can miss a fault

Suppose a wrong gradient is

```math
\widetilde g=g+\Delta g.
```

Its directional error is

```math
\widetilde g^Tv-g^Tv=(\Delta g)^Tv.
```

If the error is perpendicular to the checked direction, this is zero even though the gradient vector is wrong:

```math
\Delta g\ne0,
\qquad (\Delta g)^Tv=0.
```

A concrete example is the quadratic loss

```math
L(x,y)=x^2+y^2.
```

At $`(1,2)`$,

```math
g=\begin{bmatrix}2\\4\end{bmatrix},
\qquad
\widetilde g=\begin{bmatrix}3\\3\end{bmatrix},
\qquad
v=\frac1{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix}.
```

Then

```math
\begin{aligned}
g^Tv&=\frac{2+4}{\sqrt2}=3\sqrt2,\\
\widetilde g^Tv&=\frac{3+3}{\sqrt2}=3\sqrt2.
\end{aligned}
```

Both projections equal about $`4.2426406871`$, so this directional check passes, while checking the two coordinates rejects the faulty gradient.

This exact blind spot is included in the recorded edge cases.

### 5.11 Nondifferentiability: central difference is not proof of a derivative

Consider

```math
f(x)=|x|.
```

At zero, for positive $`h`$,

```math
\begin{aligned}
D_F(h)&=\frac{|h|-|0|}{h}=1,\\
D_B(h)&=\frac{|0|-|-h|}{h}=-1,\\
D_C(h)&=\frac{|h|-|-h|}{2h}=0.
\end{aligned}
```

The one-sided limits disagree. Therefore the ordinary derivative at zero does not exist, even though centered difference returns zero.

```math
\lim_{h\to0^+}D_F(h)\ne\lim_{h\to0^+}D_B(h).
```

At kinks in network activation functions or losses, numerical checks may disagree with a valid subgradient convention. The prior-study objective configurations in the main audit are smooth; this failure case deliberately isolates the assumption.

### 5.12 Taylor validation of gradient descent

A correct gradient also predicts the local change in the objective. The first-order expansion in a unit direction $`v`$ is

```math
L(\theta+hv)=L(\theta)+h\nabla L(\theta)^Tv+O(h^2).
```

Choose the normalized negative gradient if the gradient is nonzero:

```math
v_-=-\frac{g}{\|g\|_2}.
```

Its directional derivative is

```math
\begin{aligned}
g^Tv_-
&=g^T\left(-\frac{g}{\|g\|_2}\right)\\
&=-\frac{g^Tg}{\|g\|_2}\\
&=-\|g\|_2.
\end{aligned}
```

The reverse direction is

```math
v_+=\frac{g}{\|g\|_2},
\qquad g^T v_+=\|g\|_2.
```

Consequently,

```math
\boxed{
\begin{aligned}
L(\theta+hv_-)-L(\theta)&=-h\|g\|_2+O(h^2),\\
L(\theta+hv_+)-L(\theta)&=h\|g\|_2+O(h^2).
\end{aligned}
}
```

For a sufficiently small positive step at a smooth nonstationary point, the first expression is negative and the second is positive.

The normalized step relates to the ordinary gradient descent update through

```math
\theta+hv_-=\theta-\frac{h}{\|g\|_2}g,
\qquad
\eta=\frac{h}{\|g\|_2}.
```

The Taylor remainder measured in this experiment is

```math
\boxed{
R(h)=\left|
L(\theta+hv)-L(\theta)-h g^T v
\right|.
}
```

If the loss has sufficiently smooth second derivatives near the probe, then $`R(h)=O(h^2)`$. Halving or reducing the step should decrease the remainder in the local truncation-dominated regime.

## 6. Experimental design

### 6.1 Scalar error study

For both functions, sweep the following nominal steps:

```math
h\in\{10^0,10^{-1},10^{-2},\ldots,10^{-16}\}.
```

Use two arithmetic precisions and three numerical methods. The count is

```math
2\times2\times3\times17=\boxed{204}.
```

Each row contains the encoded input and step, reference derivative, numerical estimate, absolute and relative errors, distinct-point validity and nominal evaluation count. A rejected row does not perform the planned function calls; the evaluation count field describes the method's cost when valid.

The selected best step is the first tested valid step achieving the minimum measured absolute error on that finite grid. It is not an optimized continuous value.

Python uses NumPy binary32 or binary64 scalar operations, including subtraction, division and extrapolation. The browser emulates binary32 operation rounding with `Math.fround`; JavaScript and NumPy transcendental functions need not produce bit-identical results.

### 6.2 Prior-study objectives and probe states

Five objective configurations are bound directly to the existing Python loss and analytical gradient functions.

| Objective | Dimensions | Observations | Probe 0 | Probe 1 |
| :--- | ---: | ---: | :--- | :--- |
| Experiment 01 scalar MSE | 2 | 5 | (0.6, −0.4) | (2.4, 1.1) |
| Experiment 02 correlated raw MSE | 4 | 8 | (0.3, −0.4, 0.2, 0.1) | (1.2, 1.4, −0.6, 2.0) |
| Experiment 03 ridge logistic | 3 | 24 | (0.2, −0.3, 0.5) | (−0.1, 0.9, 0.7) |
| Experiment 04 XOR tanh | 17 | 4 | Fixed initialization | 3 updates at 0.3 |
| Experiment 04 linear sigmoid | 17 | 4 | Fixed initialization | 3 updates at 0.3 |

The first three probe pairs are fixed parameter choices, not necessarily actual training states. The last two reuse the fixed neural network initialization:

```math
W_1=
\begin{bmatrix}
0.19&-0.32&-0.64&-0.68\\
0.44&0.58&0.15&0.32
\end{bmatrix},
\qquad
b_1=\begin{bmatrix}0.04&0.44&0.32&-0.50\end{bmatrix},
```

```math
W_2=\begin{bmatrix}0.50\\-0.65\\0.32\\-0.45\end{bmatrix},
\qquad b_2=0.10.
```

The four earlier experiments and their datasets remain unchanged.

### 6.3 Model step-size sweep

For each of the ten model/probe pairs, use central differences in binary64 with

```math
h\in\{10^{-1},10^{-2},\ldots,10^{-8}\}.
```

The candidate is the original analytical gradient. For each step, record the maximum absolute component discrepancy, maximum tolerance ratio and pass/fail status.

```math
5\times2\times8=\boxed{80\ \text{model-step rows}}.
```

This separate sweep tests whether changing the nominal step could create misleading audit failures even with a correct gradient.

### 6.4 Primary coordinate and directional audits

At the declared reference step

```math
h=10^{-5},
```

compare the correct gradient and all three fault hypotheses using the same numerical reference.

The number of original candidate gradient coordinates across all probes is

```math
2(2+4+3+17+17)=\boxed{86}.
```

Including all four candidate hypotheses gives

```math
4\times86=\boxed{344\ \text{coordinate comparisons}}.
```

The number of complete audits is

```math
5\times2\times4=40,
```

of which ten are correct and thirty are deliberately faulty.

For every audit, check three unit directions:

```math
5\times2\times4\times3
=\boxed{120\ \text{directional comparisons}}.
```

These counts refer to recorded comparisons, not unique loss evaluations. Numerical coordinate references are reused across hypotheses at a given model/probe; directional calculations are evaluated independently for each candidate in the reference implementation.

### 6.5 Local descent/ascent and deliberate edge cases

At the fixed XOR tanh network initialization, test two opposite unit directions with four step sizes:

```math
h\in\{0.1,0.01,0.001,0.0001\}.
```

This yields

```math
2\times4=8\ \text{observations}.
```

No parameter-training trajectory is created; each perturbation starts independently from the same fixed probe. The two edge cases in Section 5.10 and 5.11 are additional independent diagnostics.

### 6.6 Acceptance criteria

- All ten correct primary audits pass the stated mixed component criterion.
- All thirty injected fault audits fail at least one coordinate comparison.
- All thirty correct directional comparisons pass; faulty directional comparisons are measured, not assumed to fail.
- The reference descent direction decreases loss at all four tested steps, and its reverse increases loss.
- The explicit blind-spot direction passes while its coordinate audit fails.
- The kink's forward and backward estimates disagree.
- Unit tests verify the theoretical scalar order in a truncation-dominated regime, distinct-point handling and all expected record counts.

The workflow evaluates these criteria programmatically before reporting PASS.

## 7. Results and analysis

### 7.1 Scalar step-size results

![Measured scalar error sweep](results/scalar_error_sweep.png)

**Figure 1.** Absolute errors for two scalar functions and two arithmetic precisions. Curves run from larger steps at left to smaller steps at right. Invalid perturbations are omitted; exact zero is placed at a visual floor and marked with a triangle. That floor is a plotting convention and does not modify the stored values.

Measured results for the exponential on the selected grid:

| Precision | Method | Best tested h | Minimum absolute error | Invalid steps |
| :--- | :--- | ---: | ---: | ---: |
| binary64 | Forward | $`10^{-8}`$ | $`1.26609\times10^{-8}`$ | 0 |
| binary64 | Central | $`10^{-6}`$ | $`4.35962\times10^{-12}`$ | 0 |
| binary64 | Richardson | $`10^{-3}`$ | $`3.03313\times10^{-13}`$ | 1 |
| binary32 | Forward | $`10^{-3}`$ | $`8.84310\times10^{-4}`$ | 9 |
| binary32 | Central | $`10^{-2}`$ | $`3.79240\times10^{-5}`$ | 9 |
| binary32 | Richardson | $`10^{-1}`$ | $`2.16120\times10^{-6}`$ | 9 |

The complete twelve-configuration summary, including the quadratic, is in [scalar_best.csv](results/scalar_best.csv).

For the binary64 quadratic at the largest step, the central method matches the binary64 reference exactly in the recorded run. This is consistent with its exact-arithmetic property, but other steps show nonzero floating-point errors.

In total:

- 204 requested scalar sweep rows.
- 148 rows with valid derivative estimates.
- 56 rejected rows with collapsed perturbations.

In the measured exponential binary64 sweep, decreasing the central step from $`10^{-5}`$ to $`10^{-15}`$ worsened the error:

```math
\begin{aligned}
E_C(10^{-5})&\approx2.65641\times10^{-11},\\
E_C(10^{-15})&\approx1.53513\times10^{-2}.
\end{aligned}
```

This is a concrete example of cancellation/rounding dominating truncation, so the smallest representable step is not always the best step.

### 7.2 Sensitivity of the actual model gradients

![Measured model step-size sensitivity](results/model_step_sensitivity.png)

**Figure 2.** Maximum component error divided by its tolerance for each of the five real objectives at two probes. Ratios at or below one pass. The vertical dashed/dotted audit-step marker identifies the primary step. The quadratic objectives do not have central truncation error in exact arithmetic; nonlinear logistic and neural-network objectives exhibit clear large-step errors.

Some coarse steps reject the otherwise correct gradients because numerical truncation error is too large for the selected tolerance. A single mismatch is not proof of an analytical bug; inspect several steps, component scales, loss consistency and differentiability before diagnosing.

At the reference step, all correct audits pass.

### 7.3 Correct audit maximum absolute errors and ratios

| Objective | Probe | Maximum absolute error | Maximum tolerance ratio |
| :--- | ---: | ---: | ---: |
| Experiment 01 scalar MSE | 0 | $`9.84191\times10^{-11}`$ | $`1.02413\times10^{-6}`$ |
| Experiment 01 scalar MSE | 1 | $`1.35025\times10^{-11}`$ | $`5.60271\times10^{-7}`$ |
| Experiment 02 correlated MSE | 0 | $`1.07397\times10^{-9}`$ | $`1.90421\times10^{-4}`$ |
| Experiment 02 correlated MSE | 1 | $`9.89835\times10^{-11}`$ | $`4.37412\times10^{-5}`$ |
| Experiment 03 ridge logistic | 0 | $`7.02685\times10^{-12}`$ | $`1.24202\times10^{-5}`$ |
| Experiment 03 ridge logistic | 1 | $`8.20027\times10^{-12}`$ | $`3.14849\times10^{-5}`$ |
| Experiment 04 XOR tanh | 0 | $`6.20759\times10^{-12}`$ | $`2.87396\times10^{-5}`$ |
| Experiment 04 XOR tanh | 1 | $`9.30174\times10^{-12}`$ | $`2.22371\times10^{-5}`$ |
| Experiment 04 linear sigmoid | 0 | $`8.11808\times10^{-12}`$ | $`3.59067\times10^{-5}`$ |
| Experiment 04 linear sigmoid | 1 | $`8.75967\times10^{-12}`$ | $`4.92879\times10^{-5}`$ |

The maximum across all 86 original-gradient coordinate comparisons is

```math
\boxed{
E_{\max}\approx1.07397\times10^{-9},
\qquad
R_{\max}\approx1.90421\times10^{-4}<1.
}
```

The absolute discrepancy and tolerance ratio are different quantities; their maxima need not be at the same coordinate in a general audit. These results validate the actual prior-study implementation functions at the tested probes. Last digits can vary across platforms.

### 7.4 Fault detection

![Measured gradient fault detection matrix](results/fault_detection.png)

**Figure 3.** The audit status for each of ten model/probe pairs under four hypotheses; color encodes the logarithm of the worst tolerance ratio. A FAIL in a deliberately faulty column is the desired diagnostic outcome.

| Candidate | Complete audits | Passed | Rejected |
| :--- | ---: | ---: | ---: |
| Correct analytical gradient | 10 | 10 | 0 |
| Sign-flipped coordinate | 10 | 0 | 10 |
| Scaling mismatch | 10 | 0 | 10 |
| Suppressed coordinate | 10 | 0 | 10 |

Thus the checker correctly accepts every tested original gradient and rejects every injected fault. The coordinate-level evidence identifies the failing components and the worst mismatch for each hypothesis.

These are targeted faults chosen for observability, not a claim about every conceivable implementation bug.

### 7.5 Directional comparisons

Of the 120 measured directional comparisons:

| Candidate group | Comparisons | Passed | Rejected |
| :--- | ---: | ---: | ---: |
| Correct | 30 | 30 | 0 |
| Deliberately faulty | 90 | 0 | 90 |

The three chosen directions expose all tested faults in this particular design. However, the explicit independent blind-spot example demonstrates that a wrong gradient can pass a directional check.

The recorded [edge_cases.json](results/edge_cases.json) includes the wrong gradient, numerical directional derivative, successful projection test and failed coordinate test; it also records the nondifferentiable absolute-value example.

### 7.6 Local descent/ascent validation

For the fixed tanh XOR initialization, the observed mean loss is

```math
L_0\approx0.705255464657.
```

The measured gradient norm is approximately

```math
\|g\|_2\approx0.162921917106.
```

For $`h=0.1`$, the predicted descent change is

```math
-h\|g\|_2\approx-0.016292191711.
```

The actual loss change is

```math
L(\theta+0.1v_-)-L(\theta)\approx-0.015270800306.
```

The first-order approximation differs by a second-order remainder:

```math
R(0.1)\approx1.02139\times10^{-3}.
```

The reference data for all descent steps:

| Step h | Predicted change | Actual change | Absolute remainder |
| ---: | ---: | ---: | ---: |
| 0.1 | −0.01629219 | −0.01527080 | $`1.02139\times10^{-3}`$ |
| 0.01 | −0.00162922 | −0.00161907 | $`1.01447\times10^{-5}`$ |
| 0.001 | $`-1.62922\times10^{-4}`$ | $`-1.62821\times10^{-4}`$ | $`1.01367\times10^{-7}`$ |
| 0.0001 | $`-1.62922\times10^{-5}`$ | $`-1.62912\times10^{-5}`$ | $`1.01359\times10^{-9}`$ |

All four measured descent changes are negative. All four measured ascent changes are positive. The remainder decreases by about one hundredfold for each decade reduction, consistent with a second-order Taylor remainder in this local regime.

![Measured descent and ascent validation](results/descent_validation.png)

**Figure 4.** First-order predicted and measured change in the original neural-network loss. The remainder curves nearly overlap and follow the reference quadratic scaling. This verifies the local behavior at a particular probe; no global convergence theorem follows.

### 7.7 Practical diagnostic workflow

The results support an approach to debugging gradient implementations:

1. Fix deterministic input data and a reproducible parameter state.
2. Verify the forward loss matches the intended scalar objective.
3. Compute an analytical gradient once at this state.
4. Calculate central numerical derivatives using independent loss calls.
5. Try a range of steps rather than blindly using the smallest value.
6. Compare every component using a mixed tolerance.
7. Identify mismatched components and inspect their associated algebra, reductions, transposes and parameter ordering.
8. Repeat on several states, including nonzero gradients; do not rely only on stationary points.
9. Use directional checks as a cheaper additional diagnostic for large vectors.
10. Inspect nonsmooth operations and numerical precision explicitly.
11. Validate a proposed gradient-update direction by measuring the local change in the actual loss.

Passing a gradient check establishes agreement between the implemented loss and candidate gradient within a tolerance at the selected point. It does not establish that the implemented loss matches every desired business or research requirement. Independent model/data checks remain necessary.

## 8. Verification and reproducibility

### 8.1 What to verify after execution

1. Confirm the CLI reports 204 scalar rows, 80 model-step rows, 344 coordinate checks and 120 directional checks.
2. Inspect 10 of 10 correct audits passing and 30 of 30 faulty audits being detected.
3. Confirm the scalar sweep contains explicit invalid rows rather than interpreting collapsed steps as correct zero derivatives.
4. Open the model-step sensitivity figure and observe that excessively coarse or fine steps can worsen numerical agreement.
5. Inspect the gradient fault matrix and drill down into coordinate-level discrepancies.
6. Confirm descent and ascent have opposite loss-change signs and the remainder has the expected local trend.
7. Run the JavaScript logic test, then open the browser laboratory manually.
8. Confirm the tracked reference evidence was not overwritten; regenerated results belong under `local_runs/`.

### 8.2 Recorded artifacts

| File | Contents | Data records |
| :--- | :--- | ---: |
| [scalar_sweep.csv](results/scalar_sweep.csv) | Scalar estimates, errors, encoded precision and validity | 204 |
| [scalar_best.csv](results/scalar_best.csv) | Best valid grid step per scalar configuration | 12 |
| [model_step_sweep.csv](results/model_step_sweep.csv) | Model-step sensitivity and tolerances | 80 |
| [coordinate_checks.csv](results/coordinate_checks.csv) | Full coordinate checks and injected hypotheses | 344 |
| [audit_summary.csv](results/audit_summary.csv) | Maximum errors, failed coordinates and audit outcome | 40 |
| [directional_checks.csv](results/directional_checks.csv) | Directional projection comparisons | 120 |
| [descent_validation.csv](results/descent_validation.csv) | First-order vs measured loss changes | 8 |
| [edge_cases.json](results/edge_cases.json) | Kink and directional-check blind spot | 2 diagnostics |
| [run_metadata.json](results/run_metadata.json) | Counts, tolerances, maximum errors and verification status | — |
| [test_report.txt](results/test_report.txt) | Recorded Python test output | 34 tests |

CSV/JSON and terminal logs preserve machine-readable numeric values, including programming-style scientific notation where appropriate. The human-facing Markdown and browser report render powers in textbook form.

### 8.3 Automated tests and combined verification

The Python tests verify numerical formulas, empirical order, extreme step behavior, float32 encoding, input validation, coordinate and directional calculation, evaluation counts, injected faults, mixed tolerances, edge cases, local Taylor behavior and output counts.

Run all tests for Experiments 01–05 from the repository root:

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
~~~

Expected for the five reference experiment versions:

~~~text
Ran 115 tests
OK
~~~

The browser test independently compares all 344 coordinate decisions and 120 directional comparisons with Python, verifies scalar perturbation validity and moderate-step binary64 estimates, checks descent values, handles controls and charts, and checks textbook scientific notation.

The CI workflow runs every experiment's unit tests, browser logic checks and reproduction commands. It uploads regenerated numerical evidence separately. It does not automatically overwrite recorded reference figures. To generate the four plots, run the explicit visualization command in Section 1.

For detailed acceptance checks, see [VERIFICATION.md](research/VERIFICATION.md).

## 9. Interactive laboratory

[Open the public laboratory](https://vikramk55.github.io/math-ai-from-scratch/exp05_gradient_checking/) after deployment, or [open the local HTML file](../../docs/exp05_gradient_checking/index.html) in a browser.

The standalone browser laboratory supports:

- Selection of the scalar function, arithmetic precision and nominal step on a logarithmic slider.
- Forward, central and Richardson estimates, validity and errors.
- Measured error curves and best-step summaries.
- Five real objective configurations, two probes and four candidate-gradient hypotheses.
- Interactive component diagnosis, ranked tolerance ratios and directional comparison.
- Independent reference audit counts, local descent/ascent calculations and two failure-case explanations.
- Textbook scientific notation with superscript exponents and offline operation.

Suggested investigation:

1. Select exponential and binary64. Change the scalar step from 0.1 toward small values; compare the three error curves.
2. Select binary32 and move to the smallest steps. Observe the explicit collapsed-perturbation status.
3. Select quadratic and observe the central difference behavior.
4. Choose the XOR tanh audit with the correct candidate at the default step. Inspect the 17 coordinate rows.
5. Inject a sign flip, scaling mismatch and zero-component fault one at a time. Compare the worst mismatches.
6. Choose the ridge logistic objective and deliberately coarsen the step. A correct gradient may fail if the numerical approximation is too coarse.
7. Compare the directional results and the independent blind-spot example.
8. Inspect measured descent/ascent changes and Taylor remainders.

The browser calculates its own values rather than displaying a fixed screenshot, but binary32 emulation and floating-point libraries can differ from NumPy at very small step sizes.

## 10. Repository layout

~~~text
math-ai-from-scratch/
├── .github/workflows/verify.yml
├── README.md
├── requirements.txt
├── docs/
│   ├── index.html
│   └── exp05_gradient_checking/
│       └── index.html
└── experiments/
    └── exp05_gradient_checking/
        ├── __init__.py
        ├── README.md
        ├── gradient_checking.py
        ├── visualize.py
        ├── research/
        │   ├── CODE_WALKTHROUGH.md
        │   ├── RESEARCH_LOG.md
        │   └── VERIFICATION.md
        ├── results/
        │   ├── scalar_error_sweep.png
        │   ├── model_step_sensitivity.png
        │   ├── fault_detection.png
        │   ├── descent_validation.png
        │   ├── scalar_sweep.csv
        │   ├── scalar_best.csv
        │   ├── model_step_sweep.csv
        │   ├── coordinate_checks.csv
        │   ├── audit_summary.csv
        │   ├── directional_checks.csv
        │   ├── descent_validation.csv
        │   ├── edge_cases.json
        │   ├── run_metadata.json
        │   └── test_report.txt
        └── tests/
            ├── __init__.py
            ├── browser_logic_test.js
            └── test_gradient_checking.py
~~~

Experiments 01–04 and their laboratories remain in their original directories. The [code walkthrough](research/CODE_WALKTHROUGH.md) maps the implementation to the mathematical formulas. The [research log](research/RESEARCH_LOG.md) records hypotheses, observations and limitations.

## 11. Limitations and next steps

- Gradient verification is local: a passing finite set of smooth probes is not a formal proof of general correctness.
- Scalar references are binary64 comparators; the study does not use arbitrary-precision arithmetic or guarantee bitwise agreement between math libraries.
- The scalar sweep uses nominal step denominators. Ill-conditioned problems may need parameter-scaled or adaptive perturbations.
- The mixed tolerance is chosen for these deterministic objectives, not a guaranteed universal tolerance. Investigate discrepancies at multiple scales.
- Injected errors are deterministic, deliberately observable and do not cover all possible software defects.
- Directional checks can be blind to gradient errors perpendicular to the tested directions. The number of function evaluations is not a wall-clock training benchmark.
- Nondifferentiable objectives require additional analysis of one-sided derivatives and subgradient conventions.
- Local loss descent does not establish arbitrary-rate stability or global convergence for neural networks.
- No algorithmic novelty or generalization is claimed.
- Next: Experiment 06 — SVD and dimensionality reduction; Experiment 07 — comparative research report. These are planned rather than completed.

### Conceptual references

Standard numerical analysis and calculus topics used here include Taylor's theorem, finite-difference approximation, extrapolation, floating-point roundoff, vector gradients, directional derivatives and local optimization. For background, consult *Numerical Analysis* (Burden and Faires) and *Numerical Optimization* (Nocedal and Wright), alongside the earlier mathematical reports. All code and measured evidence in this experiment are independently reproducible.
