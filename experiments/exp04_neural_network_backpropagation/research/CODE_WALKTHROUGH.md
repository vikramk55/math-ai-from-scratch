# Experiment 04 — Code walkthrough

[← Mathematical report](../README.md) · [Python implementation](../neural_network_backpropagation.py) · [Verification](VERIFICATION.md)

## 1. Entry points and responsibilities

| File or function | Responsibility |
| :--- | :--- |
| `main()` | Parse the evidence location and epoch count |
| `run_experiment()` | Execute seven controlled runs, perform independent verification, export measured evidence |
| `Parameters` | Store four arrays with explicit dimensions; flatten/reconstruct in a fixed order |
| `dataset()` / `initialize()` | Deterministic data and parameters |
| `forward()` | Validate dimensions, compute/capture preactivations and activations |
| `loss_from_logits()` | Stable mean binary cross-entropy |
| `gradients()` | Full vectorized backpropagation using the forward cache |
| `update()` | Simultaneous nonmutating parameter update |
| `train()` | Record state 0 and each updated state |
| `scalar_forward()` | Independent loop-based forward calculation |
| `finite_difference()` | Central numerical loss derivative for each coordinate |
| `verification()` | Execute 12 forward probes and 204 gradient comparisons |
| `visualize.py` | Plot recorded CSV evidence; no retraining |
| [Python tests](../tests/test_neural_network_backpropagation.py) | 26 independent test cases |
| [Browser lab](../../../docs/exp04_neural_network_backpropagation/index.html) | Independently implemented JavaScript network and interactive visualizations |

## 2. Parameters and shapes

```math
W_1\in\mathbb R^{2\times4},\quad
b_1\in\mathbb R^{1\times4},\quad
W_2\in\mathbb R^{4\times1},\quad
b_2\in\mathbb R^{1\times1}.
```

The flat order is row-major W1 (8), b1 (4), W2 (4), b2 (1). `Parameters.from_flat()` checks the length and finiteness and makes copies. The frozen data class prevents rebinding fields; NumPy arrays themselves are mutable, so the implementation explicitly avoids mutating them during training.

## 3. Forward pass

```math
\begin{aligned}
Z_1&=XW_1+\mathbf{1}_n b_1,\\
H&=f(Z_1),\\
z_2&=HW_2+\mathbf{1}_n b_2,\\
p&=\sigma(z_2).
\end{aligned}
```

~~~python
z1 = x @ theta.W1 + theta.b1
h = activate(z1, kind)
z2 = h @ theta.W2 + theta.b2
return Forward(z1, h, z2, sigmoid(z2))
~~~

NumPy broadcasts each bias along the observation axis, implementing multiplication by a column of ones. The four arrays in the cache correspond directly to the mathematical forward graph; no autograd engine is invoked.

### Stable sigmoid and loss

```math
\sigma(z)=
\begin{cases}
1/(1+e^{-|z|}),&z\geq0,\\
e^{-|z|}/(1+e^{-|z|}),&z<0.
\end{cases}
```

Both branches use nonpositive exponents, avoiding exponential overflow for finite logits.

~~~python
return float(np.mean(np.logaddexp(0., (1 - 2*y) * z)))
~~~

The loss is equivalent to Bernoulli negative log-likelihood, but computed without taking the logarithm of a rounded probability.

## 4. Backward pass

```math
D_2=\frac{p-y}{n},
\qquad
D_1=(D_2W_2^T)\odot f'(Z_1).
```

~~~python
d2 = np.where(y == 1, -sigmoid(-cache.z2), cache.p) / len(x)
d1 = (d2 @ theta.W2.T) * activation_derivative(cache.z1, kind)
return Parameters(x.T @ d1, d1.sum(axis=0, keepdims=True),
                  cache.h.T @ d2, d2.sum(axis=0, keepdims=True))
~~~

There is exactly one division by the observation count. The transpose routes the output error to each hidden neuron; elementwise multiplication applies the local activation derivative. Summing along axis 0 reverses forward-pass bias broadcasting.

```math
\begin{aligned}
\nabla_{W_1}L&=X^TD_1,&\quad\nabla_{b_1}L&=\mathbf{1}_n^TD_1,\\
\nabla_{W_2}L&=H^TD_2,&\quad\nabla_{b_2}L&=\mathbf{1}_n^TD_2.
\end{aligned}
```

## 5. Update and recording

~~~python
return Parameters(*(a - eta*g for a, g in zip(theta.arrays(), grad.arrays())))
~~~

```math
\theta_{t+1}=\theta_t-\eta\nabla L(\theta_t).
```

All gradients come from one state; the new arrays are created together. `train()` performs a forward pass and gradient calculation at each recorded state, including the final one. It does not update after recording the last state.

In the fixed tanh run, state 0 loss is 0.70525546 and state 1 is 0.68143300. The first parameter changes from 0.19 to approximately 0.16700144.

## 6. Independent verification

Numerical gradient checking perturbs one scalar parameter at a time and recomputes loss:

```math
g_k^{\mathrm{num}}=
\frac{L(\theta+\varepsilon e_k)-L(\theta-\varepsilon e_k)}{2\varepsilon}.
```

The finite difference routine never calls `gradients()`. It shares the forward loss function, so an independent scalar forward check is also performed. Twelve probes cover both datasets and all activations at two states, and all 17 gradient coordinates are tested per probe.

Measured maximum discrepancies:

- Gradient components: $`1.23819\times10^{-11}`$.
- Forward computation: $`2.22045\times10^{-16}`$.

## 7. JavaScript calculation

The browser has its own flat parameter vector. `infer()` calculates a single observation using loops. `evaluate()` accumulates the four observation gradients and metrics. `next()` creates the simultaneous update. The interactive session records local history; `simulate()` separately calculates seven reference runs. The Node DOM-mock test compares those runs with the Python summary and checks all controls. The browser has no Python backend.

## 8. Common implementation errors

| Error | Diagnostic |
| :--- | :--- |
| Missing transpose | Shape mismatch or numerical gradient check failure |
| Dividing by n twice | Analytical gradient is systematically too small |
| Bias gradient taken over neurons | Bias shape mismatch |
| Updating W2 before computing D1 | Hidden gradient computed at inconsistent parameter state |
| Differentiating a rounded probability via log | Infinite or undefined values in saturation |
| Applying sigmoid derivative twice with BCE | Wrong output gradient |
| Using matrix multiply for activation derivative | Wrong operation; use Hadamard product |
| Concluding a zero gradient implies an optimum | Zero initialization shows a stationary failure |

