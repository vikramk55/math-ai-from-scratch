# Experiment 04 — Neural Network Backpropagation from First Principles

[← Research collection](../../README.md) · [Interactive laboratory](https://vikramk55.github.io/math-ai-from-scratch/exp04_neural_network_backpropagation/) · [Source code](neural_network_backpropagation.py) · [Code walkthrough](research/CODE_WALKTHROUGH.md)

> **A reproducible mathematical machine learning study.** Derive, implement and verify full-batch forward and backward propagation in a two-layer neural network using only NumPy. Investigate nonlinear representational capacity, optimization, initialization and activation saturation through controlled numerical experiments.

| Scope | Method | Evidence |
| :--- | :--- | :--- |
| Binary classification | XOR and linearly separable control; 2–4–1 architecture | 7 runs × 501 states |
| Differential calculus | Multivariable chain rule, product rule, matrix derivatives | 204 central-difference components; 12 independent scalar forward checks |
| Optimization | Full-batch gradient descent, fixed parameters | 26 automated Python tests; JavaScript cross-implementation checks |
| Interpretation | Nonlinear activations, zero initialization, saturation | CSV/JSON, four figures and an interactive browser laboratory |

This study reproduces established mathematics. Four noiseless training observations are sufficient to demonstrate XOR representability, but not to establish generalization or new AI research findings.

**Contents:** [Quick start](#1-quick-start) · [Problem definition](#2-problem-definition) · [Mathematical foundations](#3-mathematical-foundations) · [Forward propagation](#4-forward-propagation) · [Backward propagation](#5-backward-propagation) · [Experimental design](#6-experimental-design) · [Results](#7-results-and-analysis) · [Verification](#8-verification-and-reproducibility) · [Interactive laboratory](#9-interactive-laboratory) · [Repository layout](#10-repository-layout) · [Limitations](#11-limitations-and-next-steps)

## 1. Quick start

Run commands from the **repository root**, where the shared requirements file and the experiments directory are located. Python 3.12 is recommended. The numerical work uses NumPy; Matplotlib produces the figures. No PyTorch, TensorFlow, API key, GPU or backend is required.

### Windows PowerShell

Reuse the existing project virtual environment if already created. Otherwise:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Run the study without overwriting recorded reference artifacts:

~~~powershell
.\.venv\Scripts\python.exe -m unittest experiments.exp04_neural_network_backpropagation.tests.test_neural_network_backpropagation -v
.\.venv\Scripts\python.exe -m experiments.exp04_neural_network_backpropagation.neural_network_backpropagation --output-dir local_runs/exp04_neural_network_backpropagation/verification
.\.venv\Scripts\python.exe -m experiments.exp04_neural_network_backpropagation.visualize --evidence-dir local_runs/exp04_neural_network_backpropagation/verification --output-dir local_runs/exp04_neural_network_backpropagation/verification
node experiments/exp04_neural_network_backpropagation/tests/browser_logic_test.js
Start-Process .\docs\exp04_neural_network_backpropagation\index.html
~~~

Expected:

~~~text
Ran 26 tests
OK
Completed 7 runs, 3507 recorded states, 204 gradient checks and 12 scalar forward checks.
Numerical gradients, scalar forward propagation and constructive XOR reference: PASS
Generated four evidence figures.
Browser logic, 7-run Python parity, first update, controls, chart coordinates and textbook notation: PASS
~~~

The JavaScript command requires Node.js (22 recommended). Opening the HTML file itself does not require Node.js. The browser test checks DOM-mock logic, not real browser layout.

### macOS / Linux

~~~bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m unittest experiments.exp04_neural_network_backpropagation.tests.test_neural_network_backpropagation -v
./.venv/bin/python -m experiments.exp04_neural_network_backpropagation.neural_network_backpropagation --output-dir local_runs/exp04_neural_network_backpropagation/verification
./.venv/bin/python -m experiments.exp04_neural_network_backpropagation.visualize --evidence-dir local_runs/exp04_neural_network_backpropagation/verification --output-dir local_runs/exp04_neural_network_backpropagation/verification
node experiments/exp04_neural_network_backpropagation/tests/browser_logic_test.js
~~~

Open `docs/exp04_neural_network_backpropagation/index.html` directly in a modern browser.

## 2. Problem definition

### 2.1 Research questions

1. How does the multivariable chain rule produce weight and bias gradients in a network?
2. Does a vectorized implementation agree with independent scalar forward propagation and finite differences?
3. Why is a nonlinear hidden layer necessary for XOR in this architecture?
4. What happens when every parameter is zero, when hidden units are saturated, or when the learning rate changes?
5. Can the same implementation solve a linearly separable positive control?

### 2.2 Deterministic data

The inputs have two features, with each feature taking the values $`-1`$ or $`1`$. XOR is positive exactly when the feature signs differ. The linear control is positive exactly when the first feature is positive.

| Observation | x₁ | x₂ | XOR target | Linear target |
| :--- | ---: | ---: | ---: | ---: |
| 1 | −1 | −1 | 0 | 0 |
| 2 | −1 | 1 | 1 | 0 |
| 3 | 1 | −1 | 1 | 1 |
| 4 | 1 | 1 | 0 | 1 |

```math
X=
\begin{bmatrix}
-1&-1\\
-1&1\\
1&-1\\
1&1
\end{bmatrix},
\qquad
y_{\mathrm{XOR}}=
\begin{bmatrix}0\\1\\1\\0\end{bmatrix},
\qquad
y_{\mathrm{linear}}=
\begin{bmatrix}0\\0\\1\\1\end{bmatrix}.
```

The same input matrix is used in every run. There is no data split, sampling, normalization or random augmentation.

### 2.3 Why a single affine classifier cannot solve XOR

Suppose an affine logit is

```math
z=a x_1+b x_2+c.
```

For exact XOR classification with positive logits for the positive class and negative logits for the negative class:

```math
\begin{aligned}
-a+b+c&>0,\\
a-b+c&>0,\\
-a-b+c&<0,\\
a+b+c&<0.
\end{aligned}
```

Adding the first two inequalities gives $`2c>0`$. Adding the last two gives $`2c<0`$. These cannot both hold. The impossibility also holds if positive classification permits equality and negative classification is strict. Our implemented numerical tie convention shifts the effective threshold by a tiny constant and does not alter this argument.

A network with only affine layers still has an affine output logit. A nonlinear hidden activation can create a non-affine decision boundary.

## 3. Mathematical foundations

### 3.1 Partial differentiation: holding variables fixed

Consider $`F(a,b)=(2a+b)^2`$. When differentiating with respect to the first parameter, the second is fixed, not substituted with zero.

```math
\begin{aligned}
F(a,b)&=4a^2+4ab+b^2,\\
\frac{\partial F}{\partial a}
&=8a+4b+0,\\
\frac{\partial F}{\partial b}
&=0+4a+2b.
\end{aligned}
```

A constant coefficient multiplying a variable survives differentiation. Its own derivative is zero, but the product still changes with the variable.

### 3.2 Chain rule — a single computational path

Let

```math
u=3w+2,
\qquad v=u^2,
\qquad L=\frac{1}{2}v.
```

The dependence is $`w\to u\to v\to L`$. Repeated application of the chain rule gives

```math
\begin{aligned}
\frac{dL}{dw}
&=\frac{dL}{dv}\frac{dv}{du}\frac{du}{dw}\\
&=\frac{1}{2}\cdot 2u\cdot 3\\
&=3(3w+2).
\end{aligned}
```

We multiply local derivatives along a path because each derivative measures the response of its next variable to a small change. Backpropagation reuses these intermediate derivatives, moving from the loss toward earlier parameters.

### 3.3 Multivariable chain rule — branching paths

When a parameter affects the loss through two intermediate variables,

```math
L=F(u(w),v(w)),
```

a small change in the parameter affects both paths:

```math
\frac{dL}{dw}
=
\frac{\partial L}{\partial u}\frac{du}{dw}
+
\frac{\partial L}{\partial v}\frac{dv}{dw}.
```

For a network with many neurons and observations, the same principle becomes a sum of products. Matrix multiplication implements precisely those sums.

### 3.4 Derivative of the sigmoid

```math
\sigma(z)=\frac{1}{1+e^{-z}}.
```

Use the power rule and the chain rule:

```math
\begin{aligned}
\sigma'(z)
&=-(1+e^{-z})^{-2}\cdot(-e^{-z})\\
&=\frac{e^{-z}}{(1+e^{-z})^2}\\
&=\frac{1}{1+e^{-z}}
\left(1-\frac{1}{1+e^{-z}}\right)\\
&=\boxed{\sigma(z)(1-\sigma(z))}.
\end{aligned}
```

The implementation uses an equivalent stable product $`\sigma(z)\sigma(-z)`$ for hidden sigmoid derivatives.

### 3.5 Derivative of hyperbolic tangent

```math
\tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}}.
```

Write the numerator as $`u=e^z-e^{-z}`$ and the denominator as $`v=e^z+e^{-z}`$. Their derivatives are respectively $`v`$ and $`u`$. The quotient rule gives

```math
\begin{aligned}
\frac{d}{dz}\tanh(z)
&=\frac{v^2-u^2}{v^2}\\
&=1-\left(\frac{u}{v}\right)^2\\
&=\boxed{1-\tanh^2(z)}.
\end{aligned}
```

An algebraically equivalent stable form avoids subtracting two nearly equal floating-point numbers:

```math
\tanh'(z)=\frac{4e^{-2|z|}}{(1+e^{-2|z|})^2}.
```

### 3.6 Activation alternatives and local saturation

| Activation | Function | Derivative | Behavior |
| :--- | :--- | :--- | :--- |
| tanh | $`\tanh(z)`$ | $`1-\tanh^2(z)`$ | Nonlinear; centered output |
| sigmoid | $`\sigma(z)`$ | $`\sigma(z)(1-\sigma(z))`$ | Nonlinear; output between 0 and 1 |
| identity | $`z`$ | $`1`$ | Affine composition retains affine capacity |

```math
0<\sigma'(z)\leq\frac14,
\qquad
0<\tanh'(z)\leq 1.
```

These derivatives approach zero when the corresponding nonlinear activation saturates at large absolute preactivation. In a backward pass, a small local derivative scales the incoming gradient down. This is not sufficient on its own to predict a network's final performance: weights, residuals and other paths matter.

![Activation derivatives and measured initial slopes](results/activation_saturation.png)

**Figure 1.** Analytic activation derivative curves and measured mean initial hidden derivatives for four controlled configurations.

### 3.7 Bernoulli likelihood and binary cross-entropy

Experiment 03 derived logistic regression from the Bernoulli distribution. Here replace its affine logit with a neural network logit. For target $`y_i\in\{0,1\}`$ and output probability $`p_i`$:

```math
P(y_i\mid p_i)=p_i^{y_i}(1-p_i)^{1-y_i}.
```

Under the usual independent-observation likelihood assumption, the likelihood is

```math
\mathcal{L}=\prod_{i=1}^{n}p_i^{y_i}(1-p_i)^{1-y_i}.
```

Minimizing the mean negative log-likelihood gives

```math
\boxed{
L=-\frac{1}{n}\sum_{i=1}^{n}
\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right].
}
```

Throughout this study, logarithms are natural. The mean is over observations, not over neurons or parameters.

## 4. Forward propagation

### 4.1 Architecture and dimensions

Each row is an observation. There are two input features, four hidden neurons, and one output neuron. Hidden neurons use one of the three activations from Section 3.6. The output activation is always sigmoid.

| Symbol | Shape | Meaning |
| :--- | :--- | :--- |
| $`X`$ | $`n\times 2`$ | Input matrix |
| $`W_1`$ | $`2\times 4`$ | Input-to-hidden weights |
| $`b_1`$ | $`1\times 4`$ | Hidden biases |
| $`Z_1,H`$ | $`n\times 4`$ | Hidden preactivations and activations |
| $`W_2`$ | $`4\times 1`$ | Hidden-to-output weights |
| $`b_2`$ | $`1\times 1`$ | Output bias |
| $`z_2,p,y`$ | $`n\times 1`$ | Logits, probabilities, labels |

The trainable scalar parameter count is

```math
\underbrace{2\cdot4}_{W_1}+
\underbrace{4}_{b_1}+
\underbrace{4\cdot1}_{W_2}+
\underbrace{1}_{b_2}=\boxed{17}.
```

### 4.2 Hidden affine transformation

For observation $`i`$ and hidden neuron $`j`$:

```math
z_{ij}^{(1)}=\sum_{k=1}^{2}X_{ik}(W_1)_{kj}+(b_1)_j.
```

Define the column of ones $`\mathbf{1}_n\in\mathbb{R}^{n\times1}`$ so that broadcasting the bias is an ordinary matrix product:

```math
\boxed{Z_1=XW_1+\mathbf{1}_n b_1.}
```

The shapes are

```math
(n\times2)(2\times4)+(n\times1)(1\times4)
\longrightarrow n\times4.
```

### 4.3 Hidden nonlinear transformation

```math
h_{ij}=f(z_{ij}^{(1)}),
\qquad H=f(Z_1).
```

The activation is elementwise, not a matrix multiplication.

### 4.4 Output affine transformation and sigmoid

For one observation,

```math
z_i^{(2)}=\sum_{j=1}^{4}h_{ij}(W_2)_j+b_2,
\qquad p_i=\sigma(z_i^{(2)}).
```

In matrix form,

```math
\boxed{
\begin{aligned}
z_2&=HW_2+\mathbf{1}_n b_2,\\
p&=\sigma(z_2).
\end{aligned}
}
```

Each logit is real-valued; its sigmoid is a probability. The prediction threshold is nominally one half, equivalently a zero logit. For deterministic tie handling in code, logits greater than or equal to $`-10^{-12}`$ are classified as 1 (a numerical tie tolerance).

### 4.5 Stable loss directly from logits

Substitute $`p=\sigma(z)`$ into the per-observation negative log-likelihood.

```math
\begin{aligned}
\log p&=z-\log(1+e^z),\\
\log(1-p)&=-\log(1+e^z),\\
\ell(z,y)&=-y\log p-(1-y)\log(1-p)\\
&=\log(1+e^z)-yz.
\end{aligned}
```

With binary targets, another equivalent expression is

```math
\boxed{\ell(z,y)=\log\left(1+e^{(1-2y)z}\right).}
```

To avoid overflow at large logits, define $`s=(1-2y)z`$ and evaluate

```math
\log(1+e^s)=\max(0,s)+\log(1+e^{-|s|}).
```

Python uses `np.logaddexp(0, s)`; JavaScript uses the expression above with `Math.log1p`. There is no arbitrary probability clipping. For a wrong prediction with a logit of magnitude 1000, the mathematical loss is approximately 1000 rather than an overflow or infinite logarithm.

### 4.6 Actual numerical forward pass at initialization

Every fixed-initialization run uses the same explicitly stored parameters:

```math
W_1=
\begin{bmatrix}
0.19&-0.32&-0.64&-0.68\\
0.44&0.58&0.15&0.32
\end{bmatrix},
\quad
b_1=\begin{bmatrix}0.04&0.44&0.32&-0.50\end{bmatrix}.
```

```math
W_2=\begin{bmatrix}0.50\\-0.65\\0.32\\-0.45\end{bmatrix},
\qquad b_2=0.10.
```

For the first observation $`x=(-1,-1)`$, the first hidden preactivation is

```math
z_{11}^{(1)}
=(-1)(0.19)+(-1)(0.44)+0.04=-0.59.
```

The complete hidden preactivation row and its tanh activation are

```math
\begin{aligned}
z_1&=\begin{bmatrix}-0.59&0.18&0.81&-0.14\end{bmatrix},\\
h&\approx\begin{bmatrix}-0.529896&0.178081&0.669590&-0.139092\end{bmatrix}.
\end{aligned}
```

Then

```math
\begin{aligned}
z^{(2)}
&=0.5h_1-0.65h_2+0.32h_3-0.45h_4+0.1\\
&\approx-0.00383988,\\
p&=\sigma(z^{(2)})\approx0.499040.
\end{aligned}
```

The full batch of measured probabilities at step zero is

```math
p\approx\begin{bmatrix}
0.499040\\
0.431392\\
0.632548\\
0.564411
\end{bmatrix}.
```

The mean XOR loss is approximately $`0.705255`$. The network has not yet learned XOR.

## 5. Backward propagation

### 5.1 Starting at the loss: output error

For one observation, separate the derivative with respect to probability from the derivative with respect to logit.

```math
\ell=-y\log p-(1-y)\log(1-p).
```

Because the observed label is constant,

```math
\begin{aligned}
\frac{\partial\ell}{\partial p}
&=-\frac{y}{p}+\frac{1-y}{1-p}\\
&=\frac{p-y}{p(1-p)}.
\end{aligned}
```

By the chain rule and the sigmoid derivative:

```math
\begin{aligned}
\frac{\partial\ell}{\partial z^{(2)}}
&=\frac{\partial\ell}{\partial p}
\frac{\partial p}{\partial z^{(2)}}\\
&=\frac{p-y}{p(1-p)}\,p(1-p)\\
&=\boxed{p-y}.
\end{aligned}
```

This simplification is specific to the sigmoid output paired with binary cross-entropy. Numerically, evaluating the derivative from the stable logit loss yields the same expression while avoiding division by zero when a sigmoid rounds to 0 or 1.

For the mean loss, define

```math
\boxed{D_2=\frac{p-y}{n}.}
```

The implementation computes the residual for positive labels as $`-\sigma(-z)`$ rather than $`\sigma(z)-1`$ to retain small gradients in saturated positive logits.

### 5.2 Output weight gradient: scalar derivation

For output weight associated with hidden unit $`j`$:

```math
z_i^{(2)}=h_{i1}(W_2)_1+\cdots+h_{ij}(W_2)_j+\cdots+b_2.
```

During this partial derivative, the hidden activations and other weights are held constant. Thus

```math
\frac{\partial z_i^{(2)}}{\partial (W_2)_j}=h_{ij}.
```

Apply the chain rule to every observation:

```math
\begin{aligned}
\frac{\partial L}{\partial (W_2)_j}
&=\sum_{i=1}^{n}
\frac{\partial L}{\partial z_i^{(2)}}
\frac{\partial z_i^{(2)}}{\partial (W_2)_j}\\
&=\sum_{i=1}^{n}(D_2)_i h_{ij}.
\end{aligned}
```

This sum is exactly the inner product of column $`j`$ of $`H`$ with $`D_2`$. Therefore

```math
\boxed{\frac{\partial L}{\partial W_2}=H^T D_2.}
```

Shape: $`(4\times n)(n\times1)=4\times1`$.

### 5.3 Output bias gradient

The output bias is added equally to every logit. Its derivative with respect to itself is one:

```math
\frac{\partial z_i^{(2)}}{\partial b_2}=1.
```

Hence

```math
\boxed{
\frac{\partial L}{\partial b_2}
=\sum_{i=1}^{n}(D_2)_i
=\mathbf{1}_n^T D_2.
}
```

Shape: $`(1\times n)(n\times1)=1\times1`$.

### 5.4 Propagating the error back to the hidden activations

The earlier hidden activation affects the output logit through its corresponding output weight:

```math
\frac{\partial z_i^{(2)}}{\partial h_{ij}}=(W_2)_j.
```

Then

```math
\frac{\partial L}{\partial h_{ij}}
=(D_2)_i (W_2)_j.
```

Stacking all observations and all hidden neurons gives

```math
\boxed{\frac{\partial L}{\partial H}=D_2W_2^T.}
```

Shape: $`(n\times1)(1\times4)=n\times4`$.

### 5.5 Hidden preactivation gradient

Because $`h_{ij}=f(z_{ij}^{(1)})`$, each hidden preactivation is connected to the loss through its activation:

```math
\begin{aligned}
\frac{\partial L}{\partial z_{ij}^{(1)}}
&=\frac{\partial L}{\partial h_{ij}}
\frac{\partial h_{ij}}{\partial z_{ij}^{(1)}}\\
&=(D_2)_i(W_2)_j f'(z_{ij}^{(1)}).
\end{aligned}
```

Define the Hadamard product of equal-shaped matrices by

```math
(A\odot B)_{ij}=A_{ij}B_{ij}.
```

Consequently,

```math
\boxed{D_1=(D_2 W_2^T)\odot f'(Z_1).}
```

This is an elementwise multiplication, not a matrix product. Both factors have shape $`n\times4`$.

### 5.6 Input-to-hidden weight gradient: full chain rule

Let $`(W_1)_{kj}`$ be the weight connecting input feature $`k`$ to hidden neuron $`j`$. The hidden preactivation is

```math
z_{ij}^{(1)}
=X_{i1}(W_1)_{1j}+X_{i2}(W_1)_{2j}+(b_1)_j.
```

Take its partial derivative with respect to one weight:

```math
\frac{\partial z_{ij}^{(1)}}{\partial (W_1)_{kj}}=X_{ik}.
```

The entire chain, from the loss to that weight, is

```math
\begin{aligned}
\frac{\partial L}{\partial(W_1)_{kj}}
&=\sum_{i=1}^{n}
\frac{\partial L}{\partial z_i^{(2)}}
\frac{\partial z_i^{(2)}}{\partial h_{ij}}
\frac{\partial h_{ij}}{\partial z_{ij}^{(1)}}
\frac{\partial z_{ij}^{(1)}}{\partial(W_1)_{kj}}\\
&=\sum_{i=1}^{n}
\frac{p_i-y_i}{n}(W_2)_j
f'(z_{ij}^{(1)})X_{ik}\\
&=\sum_{i=1}^{n}X_{ik}(D_1)_{ij}.
\end{aligned}
```

So the complete weight gradient is

```math
\boxed{\frac{\partial L}{\partial W_1}=X^T D_1.}
```

Shape: $`(2\times n)(n\times4)=2\times4`$.

Notice that input values, output weights and activation derivatives all remain in the expression. They may be held fixed in a local derivative, but they still scale the effect of the parameter being differentiated.

### 5.7 Hidden bias gradient

As the hidden bias is added once per observation to its associated hidden neuron,

```math
\frac{\partial z_{ij}^{(1)}}{\partial(b_1)_j}=1.
```

Therefore

```math
\boxed{
\frac{\partial L}{\partial b_1}
=\mathbf{1}_n^T D_1
}
```

with shape $`1\times4`$.

### 5.8 Complete vectorized backpropagation

```math
\boxed{
\begin{aligned}
D_2&=\frac{p-y}{n},\\
\nabla_{W_2}L&=H^T D_2,\\
\nabla_{b_2}L&=\mathbf{1}_n^T D_2,\\
D_1&=(D_2W_2^T)\odot f'(Z_1),\\
\nabla_{W_1}L&=X^T D_1,\\
\nabla_{b_1}L&=\mathbf{1}_n^T D_1.
\end{aligned}
}
```

| Expression | NumPy implementation | Shape |
| :--- | :--- | :--- |
| Output error | `d2 = residual / len(x)` | n × 1 |
| Hidden error | `d1 = (d2 @ theta.W2.T) * activation_derivative(z1, kind)` | n × 4 |
| Output weight gradient | `h.T @ d2` | 4 × 1 |
| Output bias gradient | `d2.sum(axis=0, keepdims=True)` | 1 × 1 |
| Hidden weight gradient | `x.T @ d1` | 2 × 4 |
| Hidden bias gradient | `d1.sum(axis=0, keepdims=True)` | 1 × 4 |

The factor $`1/n`$ is applied exactly once, in $`D_2`$. Dividing each gradient by the sample count again would be mathematically incorrect.

### 5.9 Why gradient descent subtracts the gradient

Flatten all parameters into a vector $`\theta\in\mathbb{R}^{17}`$. For a small perturbation $`\Delta\theta`$, the first-order Taylor expansion is

```math
L(\theta+\Delta\theta)
=
L(\theta)+\nabla L(\theta)^T\Delta\theta
+o(\|\Delta\theta\|).
```

Choose a negative-gradient perturbation:

```math
\Delta\theta=-\eta\nabla L(\theta),
\qquad \eta>0.
```

Substituting gives

```math
L(\theta-\eta\nabla L)
=
L(\theta)-\eta\|\nabla L\|_2^2+o(\eta).
```

For a nonzero gradient and sufficiently small positive learning rate, the first-order term is negative. Thus the update decreases loss locally.

```math
\boxed{\theta_{t+1}=\theta_t-\eta\nabla L(\theta_t).}
```

This is a local argument, not a guarantee for an arbitrary learning rate or a nonconvex network. Unlike the fixed quadratic from Experiment 01 and convex logistic regression from Experiment 03, the joint loss in the neural network's parameters is generally nonconvex.

### 5.10 Simultaneous update of every parameter

All gradients must be evaluated at the **old** parameters:

```math
\begin{aligned}
W_{1,t+1}&=W_{1,t}-\eta\nabla_{W_1}L(\theta_t),\\
b_{1,t+1}&=b_{1,t}-\eta\nabla_{b_1}L(\theta_t),\\
W_{2,t+1}&=W_{2,t}-\eta\nabla_{W_2}L(\theta_t),\\
b_{2,t+1}&=b_{2,t}-\eta\nabla_{b_2}L(\theta_t).
\end{aligned}
```

Updating the output weights before calculating the hidden-layer gradient would mix states and no longer implement the specified batch gradient descent step. The Python implementation creates new arrays rather than mutating the old parameter object.

### 5.11 Worked first update using the recorded network

At initialization with tanh and XOR, the output error vector is approximately

```math
D_2=\frac{1}{4}
\begin{bmatrix}
0.499040\\
-0.568608\\
-0.367452\\
0.564411
\end{bmatrix}
\approx
\begin{bmatrix}
0.124760\\
-0.142152\\
-0.091863\\
0.141103
\end{bmatrix}.
```

For the first hidden neuron and first observation,

```math
\begin{aligned}
(D_1)_{11}
&=(D_2)_1(W_2)_1[1-\tanh^2(-0.59)]\\
&\approx(0.124760)(0.50)(0.719211)\\
&\approx0.044864.
\end{aligned}
```

Summing contributions from all four observations (not only the first) produces the measured complete gradient matrices, displayed to six decimal places:

```math
\nabla_{W_1}L\approx
\begin{bmatrix}
0.022999&0.046779&0.014177&-0.020497\\
-0.019910&-0.006167&0.029521&0.065179
\end{bmatrix},
```

```math
\nabla_{b_1}L\approx
\begin{bmatrix}
-0.018109&-0.065880&0.026065&-0.029993
\end{bmatrix},
```

```math
\nabla_{W_2}L\approx
\begin{bmatrix}
-0.004661\\
0.023094\\
-0.014266\\
-0.098138
\end{bmatrix},
\qquad
\nabla_{b_2}L\approx0.031848.
```

With learning rate one, the first input-to-hidden weight updates as

```math
(W_1)_{11,\mathrm{new}}
=0.19-1(0.02299856)
\approx0.16700144.
```

The full new first-layer matrix is

```math
W_{1,\mathrm{new}}\approx
\begin{bmatrix}
0.167001&-0.366779&-0.654177&-0.659503\\
0.459910&0.586167&0.120479&0.254821
\end{bmatrix}.
```

The new loss is evaluated after **all 17 parameters** are updated:

```math
L_0\approx0.70525546,
\qquad
L_1\approx0.68143300.
```

This one-step decrease is measured, not assumed. The first update can also be inspected in the interactive laboratory and the trajectories CSV.

## 6. Experimental design

### 6.1 Controlled runs

The reference run performs 500 full-batch gradient updates for each configuration. State zero is recorded before the first update, so each run has 501 states.

| Run ID | Dataset | Hidden activation | Initialization | Learning rate |
| :--- | :--- | :--- | :--- | ---: |
| xor_tanh | XOR | tanh | Fixed | 1.00 |
| xor_tanh_slow | XOR | tanh | Fixed | 0.05 |
| xor_sigmoid | XOR | sigmoid | Fixed | 1.00 |
| xor_identity | XOR | identity | Fixed | 1.00 |
| xor_zero | XOR | tanh | All zero | 1.00 |
| xor_saturated | XOR | tanh | Hidden weights and biases × 10 | 1.00 |
| linear_identity | Linear | identity | Fixed | 1.00 |

There is no adaptive learning-rate scheduler, regularization, momentum, minibatching or seed-dependent runtime initialization. Fixed parameters are explicitly specified in Section 4.6. The selected initialization is a demonstration configuration, not a randomized benchmark or a claim of typical performance.

The count of stored states is

```math
7(500+1)=\boxed{3507}.
```

### 6.2 Accuracy and loss

```math
\widehat y_i=
\begin{cases}
1,&z_i^{(2)}\geq-10^{-12},\\
0,&z_i^{(2)}<-10^{-12}.
\end{cases}
```

```math
\mathrm{Accuracy}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}(\widehat y_i=y_i).
```

Accuracy on four training points changes in steps of 25 percentage points. Loss provides additional information even after accuracy becomes 100%. A first perfect epoch means the earliest recorded state classifying all four points correctly, not necessarily sustained perfect performance thereafter.

### 6.3 Gradient-flow metrics

The layer norms combine both weight and bias gradients:

```math
\begin{aligned}
G_1&=\sqrt{\|\nabla_{W_1}L\|_F^2+\|\nabla_{b_1}L\|_2^2},\\
G_2&=\sqrt{\|\nabla_{W_2}L\|_F^2+\|\nabla_{b_2}L\|_2^2}.
\end{aligned}
```

The Frobenius norm is the square root of the sum of squared matrix elements. The initial mean hidden derivative summarizes 16 individual local derivatives:

```math
\overline{f'}=\frac{1}{4n}\sum_{i=1}^{n}\sum_{j=1}^{4}f'(z_{ij}^{(1)}).
```

A small gradient may indicate convergence, saturation, cancellation or a stationary point; it is not by itself evidence of a successful solution.

### 6.4 Central finite differences

Each of the 17 analytical gradient components is independently checked using a central finite difference on the scalar loss:

```math
g_k^{\mathrm{num}}
=\frac{
L(\theta+\varepsilon e_k)-L(\theta-\varepsilon e_k)
}{2\varepsilon},
\qquad \varepsilon=10^{-5}.
```

Here $`e_k`$ is a unit vector selecting parameter $`k`$. Taylor expansion about the unperturbed point explains why a central difference is useful:

```math
\begin{aligned}
L(\theta+\varepsilon e_k)
&=L(\theta)+\varepsilon g_k
+\frac{\varepsilon^2}{2}H_{kk}+O(\varepsilon^3),\\
L(\theta-\varepsilon e_k)
&=L(\theta)-\varepsilon g_k
+\frac{\varepsilon^2}{2}H_{kk}+O(\varepsilon^3).
\end{aligned}
```

Subtracting cancels the even quadratic term:

```math
\frac{L(\theta+\varepsilon e_k)-L(\theta-\varepsilon e_k)}{2\varepsilon}
=g_k+O(\varepsilon^2).
```

This local truncation statement assumes sufficient smoothness. Extremely small perturbations can also suffer floating-point cancellation. A systematic analysis of step size and numerical error is reserved for Experiment 05.

The check is repeated for three activations, two datasets and two parameter states (initialization and three updates at learning rate 0.3):

```math
3\cdot2\cdot2\cdot17=\boxed{204}.
```

Accept each component only when

```math
|g_k^{\mathrm{analytical}}-g_k^{\mathrm{num}}|<10^{-7}.
```

### 6.5 Independent scalar forward verification

For the same twelve probes, an independent implementation uses explicit loops and scalar math rather than vectorized matrix multiplication. It checks $`Z_1,H,z_2,p`$ elementwise. The largest absolute discrepancy per probe must be less than $`10^{-12}`$.

These checks validate the implementation at tested points; they are not a formal proof of correctness for every possible floating-point input.

## 7. Results and analysis

### 7.1 Measured training results

Values below are rounded for presentation; the full precision is in [summary.csv](results/summary.csv).

| Configuration | Initial loss | Final loss | Training accuracy | First perfect update |
| :--- | ---: | ---: | ---: | ---: |
| XOR, tanh | 0.705255 | 0.002176 | 100% | 13 |
| XOR, tanh (slow) | 0.705255 | 0.183901 | 100% | 243 |
| XOR, sigmoid | 0.694646 | 0.016544 | 100% | 114 |
| XOR, identity | 0.724177 | 0.693147 | 50% | — |
| XOR, zero initialization | 0.693147 | 0.693147 | 50% | — |
| XOR, scaled tanh | 0.651085 | 0.006018 | 100% | 2 |
| Linear, identity | 0.522077 | $`1.27088\times10^{-4}`$ | 100% | 1 |

![Measured loss curves](results/learning_curves.png)

**Figure 2.** Actual mean binary cross-entropy across 500 updates for all seven configurations. The horizontal line is the XOR affine-loss floor derived below.

The fixed tanh run reaches perfect training classification earlier than fixed sigmoid and slow tanh. These are observations for the selected initial parameters and learning rates, not universal conclusions about the best activation.

### 7.2 Why stacking linear layers fails: algebraic proof

With identity activation,

```math
H=XW_1+\mathbf{1}_n b_1.
```

Substitute into the output logit:

```math
\begin{aligned}
z_2
&=(XW_1+\mathbf{1}_n b_1)W_2+\mathbf{1}_n b_2\\
&=X(W_1W_2)+\mathbf{1}_n(b_1W_2+b_2).
\end{aligned}
```

Define effective parameters

```math
w_{\mathrm{eff}}=W_1W_2,
\qquad b_{\mathrm{eff}}=b_1W_2+b_2.
```

Then $`z_2=Xw_{\mathrm{eff}}+\mathbf{1}_n b_{\mathrm{eff}}`$, which is exactly an affine logit, regardless of hidden width. Therefore the XOR contradiction in Section 2.3 still holds.

### 7.3 Exact XOR affine loss floor

The loss of a model with affine logit, regarded as a function of the effective parameters, is convex. For the balanced XOR dataset,

```math
\sum_i(\tfrac12-y_i)=0,
\qquad
X^T(\tfrac12\mathbf{1}_n-y)=\begin{bmatrix}0\\0\end{bmatrix}.
```

At zero effective weights and bias, every probability is one half and the gradient of convex logistic regression vanishes. Its Hessian is positive semidefinite because, with augmented design matrix $`A=[X\;\mathbf{1}_n]`$,

```math
\nabla^2L=\frac1n A^T\mathrm{diag}(p_i(1-p_i))A.
```

For any vector $`v`$,

```math
v^T\nabla^2L\,v
=\frac1n\sum_i p_i(1-p_i)(A_i v)^2\geq0.
```

A stationary point of a differentiable convex function is a global minimum. Thus the exact affine minimum on this dataset is

```math
\boxed{L_{\mathrm{affine,min}}=-\log(1/2)=\log 2\approx0.693147.}
```

This convexity argument applies to effective affine parameters, not necessarily to the factorized weights of the identity network. The measured identity run reaches the affine floor. The near-zero logit convention makes equal-probability classification deterministic; the accuracy here is 50%.

### 7.4 Constructive nonlinear XOR reference

Capacity can be shown independently of a training algorithm. Consider $`s=x_1+x_2`$ and a tanh network with two active hidden neurons:

```math
h_1=\tanh(2(s+1)),
\qquad
h_2=\tanh(2(s-1)).
```

Use the output logit

```math
z=5(h_1-h_2-1).
```

XOR positives have $`s=0`$ and negatives have $`s=\pm2`$.

For a positive observation,

```math
z=5(2\tanh 2-1)>0.
```

For either negative observation,

```math
z=5(\tanh 6-\tanh 2-1)<0,
```

since $`\tanh 6<1`$ and $`\tanh 2>0`$.

The remaining two hidden units can have zero output weights. This constructive solution exactly classifies the four points, verified by [constructive_reference.csv](results/constructive_reference.csv). It is not the result of gradient descent and does not claim a finite global minimizer of unregularized cross-entropy. Scaling a separating logit by a large positive factor drives the classification loss toward zero.

![Measured probability surfaces](results/decision_boundaries.png)

**Figure 3.** Probability surfaces generated from the recorded last parameter state of six configurations (the saturated run is included in the learning curves and gradient plots). Markers are the four training points. For near-constant probabilities within $`10^{-10}`$ of one half, the plot shows a flat surface rather than roundoff-induced contour artifacts. Shading away from these observations illustrates model behavior, not test accuracy.

### 7.5 Zero initialization: a stationary failure

For zero hidden weights and biases with tanh, all hidden activations vanish:

```math
Z_1=0,\quad H=0,\quad W_2=0,\quad p=\tfrac12\mathbf{1}_n.
```

Using the backpropagation identities,

```math
\begin{aligned}
\nabla_{W_2}L&=H^TD_2=0,\\
\nabla_{b_2}L&=\mathbf{1}_n^TD_2=0,\\
D_1&=(D_2W_2^T)\odot f'(Z_1)=0,\\
\nabla_{W_1}L&=X^TD_1=0,\\
\nabla_{b_1}L&=\mathbf{1}_n^TD_1=0.
\end{aligned}
```

The output bias gradient is zero specifically because the labels are balanced. Every parameter update is zero. This run remains at loss $`\log2`$ despite $`\tanh'(0)=1`$. The cause is zero weights and balanced residuals, not saturated hidden units. Independently initialized hidden neurons can break symmetry; zero initialization in this specific network cannot.

### 7.6 Gradient flow and saturation

| Configuration | Mean initial hidden derivative | Initial hidden gradient norm |
| :--- | ---: | ---: |
| Fixed tanh | 0.691288 | 0.123043 |
| Fixed sigmoid | 0.221443 | 0.013458 |
| Zero tanh | 1.000000 | 0 |
| Scaled tanh | 0.032246 | 0.024119 |

Scaling the hidden weights and biases by ten reduces the measured mean tanh derivative by a factor of approximately

```math
\frac{0.691288}{0.032246}\approx21.44.
```

The measured initial hidden gradient norm also decreases. However, scaled tanh still classifies all points by update 2 and finishes at low loss; it starts at a different function and its geometry happens to favor classification early. It is **not** valid to conclude from this controlled run that saturation always slows training or always causes failure.

![Measured layer gradient norms](results/gradient_flow.png)

**Figure 4.** Measured hidden and output gradient norms, with a symmetric logarithmic scale that preserves exact zeros. The network is shallow; this is a local saturation experiment, not a demonstration of depth-dependent vanishing gradients in a deep architecture.

### 7.7 Numerical verification results

| Independent check | Count | Maximum absolute discrepancy | Required tolerance |
| :--- | ---: | ---: | ---: |
| Central-difference gradient components | 204 | $`1.23819\times10^{-11}`$ | $`10^{-7}`$ |
| Scalar versus vectorized forward probes | 12 | $`2.22045\times10^{-16}`$ | $`10^{-12}`$ |

Both checks pass. The NumPy reference, analytical derivations, and JavaScript browser computation agree within their test tolerances. Small variations in the last floating-point digits across platforms are expected.

## 8. Verification and reproducibility

### 8.1 What to verify after execution

1. Confirm the experiment command reports all seven runs and all 216 numerical checks passing (204 gradient components and 12 forward probes).
2. Inspect the generated summary, trajectories and metadata in the local output directory.
3. Verify the fixed tanh and sigmoid configurations classify all four XOR observations; the identity and zero controls fail to classify them all.
4. Confirm the identity loss is close to the mathematical affine floor and the zero run has exactly zero layer norms.
5. Open the four regenerated figures and compare them with the recorded plots.
6. Run the JavaScript logic test and manually open the interactive lab to inspect control behavior and rendering.

### 8.2 Recorded evidence

| File | Contents | Expected data records |
| :--- | :--- | ---: |
| [dataset_xor.csv](results/dataset_xor.csv) | XOR points | 4 |
| [dataset_linear.csv](results/dataset_linear.csv) | Linear-control points | 4 |
| [summary.csv](results/summary.csv) | Final metrics, first perfect epoch and initial derivative/norm | 7 |
| [trajectories.csv](results/trajectories.csv) | Every state, metrics and 17 parameters | 3,507 |
| [predictions.csv](results/predictions.csv) | Final logits, probabilities and target comparisons | 28 |
| [gradient_checks.csv](results/gradient_checks.csv) | Analytical vs finite-difference components | 204 |
| [forward_checks.csv](results/forward_checks.csv) | Scalar vs vectorized errors | 12 |
| [constructive_reference.csv](results/constructive_reference.csv) | Explicit nonlinear XOR solution | 4 |
| [run_metadata.json](results/run_metadata.json) | Configuration, counts, tolerances and pass status | — |
| [test_report.txt](results/test_report.txt) | Recorded Python unit-test output | 26 tests |

CSV files, JSON and terminal logs intentionally preserve machine-readable numeric literals, including scientific notation where software uses it. Human-facing mathematical reports and the interactive lab use textbook exponents.

### 8.3 Automated validation

The Python tests cover data, parameter shapes, stable loss/sigmoid, activation derivatives, matrix/scalar agreement, finite differences, bias reduction, simultaneous updates, the XOR reference, learning controls, invalid inputs, and evidence counts. The JavaScript test runs the browser script against a small DOM mock, checks every reference row against the Python summary, tests controls and finite SVG coordinates, and checks textbook scientific-number formatting.

Run all four experiments from the repository root:

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s experiments -t . -v
~~~

For the reference versions of Experiments 01–04, expect 81 tests and OK. The shared GitHub Actions workflow runs all four experiment tests and reproduces their numerical evidence. It does not deploy or replace reference data.

For a more detailed audit checklist, see [VERIFICATION.md](research/VERIFICATION.md).

## 9. Interactive laboratory

[Open the public laboratory](https://vikramk55.github.io/math-ai-from-scratch/exp04_neural_network_backpropagation/) after deployment, or [open the local HTML file](../../docs/exp04_neural_network_backpropagation/index.html) in an actual browser. A GitHub source view of HTML is not a running web page.

The single-file browser lab supports:

- XOR and linear datasets; tanh, sigmoid and identity hidden activations.
- Fixed, zero and scaled initializations with adjustable learning rate.
- Single-step updates, ten updates, run to 500, playback and reset.
- Live network weight connections and probability surface, loss and gradient curves.
- Per-observation outputs, first-observation hidden activations and errors, and all 17 parameter gradients and proposed updates.
- A separately computed seven-run comparison and textbook scientific notation.

**Suggested procedure:** start with fixed tanh, inspect the first update against Section 5.11, run to 500, then reset and test identity and zero initialization. Repeat with sigmoid and scaled tanh; finish with the linear positive control. Changing the configuration resets the interactive trajectory. The learning rate is restricted to 0.001–2 in the browser; this is an interface range, not a mathematically proven stability interval.

## 10. Repository layout

~~~text
math-ai-from-scratch/
├── .github/workflows/verify.yml
├── README.md
├── requirements.txt
├── docs/
│   ├── index.html
│   └── exp04_neural_network_backpropagation/
│       └── index.html
└── experiments/
    └── exp04_neural_network_backpropagation/
        ├── __init__.py
        ├── README.md
        ├── neural_network_backpropagation.py
        ├── visualize.py
        ├── research/
        │   ├── CODE_WALKTHROUGH.md
        │   ├── RESEARCH_LOG.md
        │   └── VERIFICATION.md
        ├── results/
        │   ├── activation_saturation.png
        │   ├── decision_boundaries.png
        │   ├── gradient_flow.png
        │   ├── learning_curves.png
        │   ├── constructive_reference.csv
        │   ├── dataset_linear.csv
        │   ├── dataset_xor.csv
        │   ├── forward_checks.csv
        │   ├── gradient_checks.csv
        │   ├── predictions.csv
        │   ├── run_metadata.json
        │   ├── summary.csv
        │   ├── test_report.txt
        │   └── trajectories.csv
        └── tests/
            ├── __init__.py
            ├── browser_logic_test.js
            └── test_neural_network_backpropagation.py
~~~

Earlier experiment directories are retained in the root project and omitted from this experiment-focused tree. The [code walkthrough](research/CODE_WALKTHROUGH.md) maps the code to the equations. The [research log](research/RESEARCH_LOG.md) records hypotheses, observations and limitations.

## 11. Limitations and next steps

- This is a shallow neural network with four deterministic points. No held-out data, real-world task, statistical inference or large-scale performance claim is made.
- The study verifies established backpropagation mathematics. It is not evidence of a novel architecture or optimizer.
- The chosen fixed initialization was selected for illustrative behavior; multiple seeds, systematic hyperparameter sweeps and statistical reporting would be needed for robustness claims.
- The gradients are checked at twelve probes using one central difference step; later work will investigate precision, directional derivatives, gradient checking across step sizes and failure diagnosis.
- The identity comparison establishes an exact affine representational limit on XOR. It does not assert that all nonlinear networks learn XOR or that arbitrary learning rates converge.
- Future studies: Experiment 05 — numerical gradient checking; Experiment 06 — SVD and dimensionality reduction; Experiment 07 — comparative research report. They remain planned until implemented and verified.

### Conceptual references

The mathematics uses standard multivariable calculus, Bernoulli maximum likelihood, the chain rule for computational graphs, and elementary convex analysis. For background, see *Deep Learning* (Goodfellow, Bengio and Courville, 2016), Chapters 6 and 8, and *Convex Optimization* (Boyd and Vandenberghe, 2004), Chapters 3 and 4. All calculations and recorded evidence in this project are independently generated.
