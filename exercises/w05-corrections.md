# W05 Written Drill Corrections & Reference Alignment

## (A) Perceptron Geometric Update
- Verified prediction rule: $\hat{y} = \text{sign}(\mathbf{w}^T \mathbf{x} + b)$ with $y \in \{-1, +1\}$.
- Update rule: On error $y_i(\mathbf{w}^T \mathbf{x}_i + b) \le 0$, update $\mathbf{w} \leftarrow \mathbf{w} + \eta y_i \mathbf{x}_i$ and $b \leftarrow b + \eta y_i$.
- Confirmed geometry: The weight vector rotates toward false negatives and away from false positives.

## (B) Linear Separability & Novikoff Bound
- Bound formulation confirmed: $k \le (R / \gamma)^2$, where $R = \max \|\mathbf{x}_i\|$ and $\gamma$ is the geometric margin.
- XOR non-separability: Confirmed that diagonally intersecting classes in $\mathbb{R}^2$ cannot be separated by a single linear hyperplane without non-linear feature maps or hidden layers.

## (C) Backpropagation & Chain Rule Dynamics
- Error sensitivity recurrence: $\boldsymbol{\delta}^{(l)} = \left((\mathbf{W}^{(l+1)})^T \boldsymbol{\delta}^{(l+1)}\right) \odot \sigma'(\mathbf{z}^{(l)})$.
- Weight gradient: $\nabla_{\mathbf{W}^{(l)}} \mathcal{L} = \boldsymbol{\delta}^{(l)} (\mathbf{a}^{(l-1)})^T$.
- Vanishing gradient: Reverified that saturating activations (Sigmoid derivative $\le 0.25$) cause exponential degradation across layers.