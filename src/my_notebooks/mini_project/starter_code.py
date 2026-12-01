import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Mini-Project: Regularized Linear Models

    ## Student Starter — DSC 40A

    **Please read `Mini Project.pdf` carefully before starting.**

    Complete the TODO cells with your own implementations. Do not modify the provided data-loading or input/output helper functions.

    **Setup:** Run this notebook from the project directory containing the `data/` folder.

    **Important:** The initial demonstration cells are provided only to show how to load the data and generate prediction files in the required format. They use dummy predictions and **do not implement the required models**. You must complete the TODO cells to train your own models and generate your final predictions.

    ### Submission Requirements

    Submit exactly the following four files:

    1. `report.pdf`

    2. `regression_predictions.txt` — 100 predictions, one per line

    3. `classification_predictions.txt` — 200 predictions, one per line

    4. `training_script.ipynb` — your completed Jupyter notebook

    **Do not submit the `demo_submissions/` folder or its contents.**

    Use the provided features as-is. Do not add an intercept term or apply any feature preprocessing.
    """)


@app.cell
def _():
    # Run this cell first after restarting the kernel.
    # These small problems often run faster with one BLAS thread.
    import os
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    try:
        from threadpoolctl import threadpool_limits
        _blas_limit = threadpool_limits(limits=1, user_api='blas')
    except ImportError:
        pass  # Optional; environment settings above usually suffice in a fresh kernel.
    return Path, np, plt


@app.cell
def _(Path, np):
    # REQUIRED PROVIDED HELPERS: use unchanged.
    def _read_matrix(path, expected_shape):
        a = np.loadtxt(path, delimiter=',', dtype=float, ndmin=2)
        if a.shape != expected_shape or not np.isfinite(a).all():
            raise ValueError(f'{path}: expected finite array of shape {expected_shape}; got {a.shape}')
        return a

    def load_project_data(data_dir='data'):
        """Load the released CSV files. Each test row keeps its original position."""
        data_dir = Path(data_dir)
        out = {}
        for task, n, d, n_test in [('regression', 300, 60, 100),
                                  ('classification', 600, 30, 200)]:
            X = _read_matrix(data_dir / f'{task}_X.csv', (n, d))
            y = _read_matrix(data_dir / f'{task}_y.csv', (n, 1))[:, 0]
            X_test = _read_matrix(data_dir / f'{task}_X_test.csv', (n_test, d))
            if task == 'classification':
                if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
                    raise ValueError('Classification targets must contain both 0 and 1.')
                y = y.astype(int)
            out[task] = {'X': X, 'y': y, 'X_test': X_test}
        return out

    def _finite_vector(values, n, name):
        a = np.asarray(values, dtype=float)
        if a.shape != (n,):
            raise ValueError(f'{name} must have shape ({n},), not {a.shape}.')
        if not np.isfinite(a).all():
            raise ValueError(f'{name} contains NaN or infinity.')
        return a

    def probabilities_to_labels(probabilities):
        """One-dimensional probabilities -> integer labels; exactly 0.5 maps to 1."""
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Provide a finite 1-D probability array with values in [0, 1].')
        return (p >= 0.5).astype(int)

    def write_regression_predictions(predictions, output_dir='submissions'):
        """Write exactly 100 lines, retaining the supplied prediction order."""
        pred = _finite_vector(predictions, 100, 'Regression predictions')
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / 'regression_predictions.txt'
        np.savetxt(path, pred, fmt='%.17g')
        return path

    def write_classification_predictions(probabilities, output_dir='submissions'):
        """Accept 200 probabilities and write exactly 200 integer binary labels."""
        p = _finite_vector(probabilities, 200, 'Classification probabilities')
        labels = probabilities_to_labels(p)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / 'classification_predictions.txt'
        np.savetxt(path, labels, fmt='%d')
        return path

    def check_prediction_files(output_dir='submissions'):
        """Validate the two prediction files. Does not evaluate their accuracy."""
        output_dir = Path(output_dir)
        result = {}
        for name, n, binary in [('regression_predictions.txt', 100, False),
                                ('classification_predictions.txt', 200, True)]:
            lines = (output_dir / name).read_text().splitlines()
            if len(lines) != n or any(not line.strip() for line in lines):
                raise ValueError(f'{name}: expected exactly {n} nonblank lines.')
            if any(len(line.split()) != 1 or ',' in line for line in lines):
                raise ValueError(f'{name}: use exactly one number on each line, without commas.')
            if binary and any(line not in ('0', '1') for line in lines):
                raise ValueError(f'{name}: each line must be exactly 0 or 1.')
            a = np.array([float(line) for line in lines])
            if not np.isfinite(a).all():
                raise ValueError(f'{name}: predictions must be finite.')
            result[name] = f'OK: {n} rows'
        return result

    return (
        check_prediction_files,
        probabilities_to_labels,
        write_classification_predictions,
        write_regression_predictions,
    )


@app.cell
def _(np):
    # Problem 1: Ridge Regression
    X_reg = np.loadtxt("regression_X.csv", delimiter=",")
    y_reg = np.loadtxt("regression_y.csv", delimiter=",")
    X_reg_test = np.loadtxt("regression_X_test.csv", delimiter=",")

    # Problem 2: Logistic Regression
    X_cls = np.loadtxt("classification_X.csv", delimiter=",")
    y_cls = np.loadtxt("classification_y.csv", delimiter=",")
    X_cls_test = np.loadtxt("classification_X_test.csv", delimiter=",")

    print('Regression:', X_reg.shape, y_reg.shape, X_reg_test.shape)
    print('Classification:', X_cls.shape, y_cls.shape, X_cls_test.shape)
    return X_cls, X_cls_test, X_reg, X_reg_test, y_cls, y_reg


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stable calculations and plotting
    The cross-entropy helper returns the **mean data loss only**. Add the squared L2 penalty separately when evaluating the regularized objective. A loss at iteration `t` and the accuracy at iteration `t` must both use the same `w^(t)` and the same fixed training subset.
    """)


@app.cell
def _(np, plt, probabilities_to_labels):
    # PROVIDED NUMERICAL UTILITIES: use these for stable evaluation.
    def sigmoid(scores):
        z = np.asarray(scores, dtype=float)
        p = np.empty_like(z)
        positive = z >= 0
        p[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
        ez = np.exp(z[~positive])
        p[~positive] = ez / (1.0 + ez)
        return p

    def mean_cross_entropy_from_scores(scores, y):
        z = np.asarray(scores, dtype=float)
        y = np.asarray(y, dtype=float)
        if z.ndim != 1 or z.shape != y.shape:
            raise ValueError('scores and y must be 1-D arrays with equal shapes.')
        if not np.isfinite(z).all() or not np.isin(y, [0, 1]).all():
            raise ValueError('Use finite scores and binary targets.')
        # For binary y, this avoids subtracting two large, nearly equal numbers.
        # Equivalent to mean(logaddexp(0, z) - y*z).
        return float(np.mean(np.logaddexp(0.0, (1.0 - 2.0 * y) * z)))

    def classification_accuracy(scores, y):
        assert np.ndim(scores) == 1 and np.ndim(y) == 1, "scores and y must be 1D arrays"
        return float(np.mean(probabilities_to_labels(sigmoid(scores)) == y))

    def plot_training_history(history, title):
        """history keys: iteration, train_accuracy, train_ce; all refer to one fixed subset."""
        t = np.asarray(history['iteration'])
        acc = np.asarray(history['train_accuracy'])
        ce = np.asarray(history['train_ce'])
        if t.ndim != 1 or t.size < 2 or acc.shape != t.shape or ce.shape != t.shape:
            raise ValueError('Provide equal-length 1-D arrays including iteration 0 and the final iterate.')
        if t[0] != 0 or np.any(np.diff(t) <= 0) or not np.isfinite(np.r_[t, acc, ce]).all():
            raise ValueError('Iterations must start at 0 and increase; all values must be finite.')
        if np.any((acc < 0) | (acc > 1)) or np.any(ce < 0):
            raise ValueError('Accuracy must be a fraction in [0,1]; cross-entropy must be nonnegative.')
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        ax[0].plot(t, acc, color='#167D9A')
        ax[0].set(xlabel='GD iteration', ylabel='Training accuracy', ylim=(0, 1))
        ax[1].plot(t, ce, color='#C55A2E')
        ax[1].set(xlabel='GD iteration', ylabel='Training mean cross-entropy (no penalty)')
        for a in ax:
            a.grid(alpha=0.25)
        fig.suptitle(title)
        return fig, ax

    return (sigmoid,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Run this format demonstration
    These constant dummy predictors use the mean development target and the fraction of development labels equal to 1. They do not implement the required models or validation procedure. Their files go into **`demo_submissions/`**, with the exact required basenames. Do not submit them, it's only for format demonstration.
    """)


@app.cell
def _(
    check_prediction_files,
    np,
    probabilities_to_labels,
    write_classification_predictions,
    write_regression_predictions,
    y_cls,
    y_reg,
):
    dummy_regression = np.full(100, y_reg.mean())
    dummy_probabilities = np.full(200, y_cls.mean())
    demo_reg = write_regression_predictions(dummy_regression, 'demo_submissions')
    demo_cls = write_classification_predictions(dummy_probabilities, 'demo_submissions')
    print(check_prediction_files('demo_submissions'))
    for path in (demo_reg, demo_cls):
        print('\n' + str(path) + ' — first five lines:')
        print('\n'.join(path.read_text().splitlines()[:5]))
    print('Threshold example:', probabilities_to_labels(np.array([0.2, 0.5, 0.8])))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Problem 1: Ridge regression

    This problem uses the closed-form ridge regression solution. Complete the steps below in order. For hyperparameter selection, you may use a holdout validation split or 3–5-fold cross-validation, as described in the assignment.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 1(b): Implement ridge regression

    Complete `fit_ridge(X, y, lam)` below using the closed-form solution from **1(a)**. The function should accept a feature matrix, target vector, and regularization parameter $\lambda$, then return the fitted weight vector.

    **Hint:** Use the number of rows in the input `X` as the training-set size; it will change when you fit on a validation split. You may use `np.linalg.solve` or `np.linalg.inv`.
    """)


@app.cell
def _(np):
    # ============================================================
    # Problem 1(b): Implement the closed-form ridge regression
    # ============================================================
    def fit_ridge(X, y, lam):
        """Return ridge weights of shape (d,) for this training subset.

        X: (n, d) training features; y: (n,) training targets.
        lam: positive regularization parameter.
        """
        n, d = X.shape

        # Form the d-by-d matrix A and length-d vector b
        # from the closed-form expression in the problem statement.
        # Hint: X.T @ X, X.T @ y, np.eye(d); use the current n.
        A = (X.T @ X + n * lam * np.eye(d))
        b = (X.T @ y)

        # Solve A @ w = b and return w.
        # Hint: np.linalg.solve(A, b) or np.linalg.inv(A) @ b.
        w = np.linalg.solve(A, b)
        return w

    return (fit_ridge,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 1(c), Step 1: Prepare the validation data

    Choose a validation procedure to evaluate candidate values of $\lambda$. The code below gives a starting point for **holdout validation**: randomly divide the labeled regression examples into a training subset (70–85%) and a validation subset. You may instead use 3–5-fold cross-validation with hint below.

    **Hints:** Shuffle row indices using a fixed random seed, and use the **same indices** to select rows from `X_reg` and `y_reg`. Keep the split or folds fixed when comparing candidate values.
    """)


@app.cell
def _(X_reg, np, y_reg):
    # ============================================================
    # Problem 1(c), Step 1: Choose a holdout training/validation split
    # ============================================================
    # This is ONE permitted procedure. You may instead implement 3–5-fold CV.
    seed = 0   
    train_fraction = .80

    # Shuffle row indices, then divide them into training and
    # validation indices. Keep X and y aligned by using the SAME indices.
    # Hint: np.random.default_rng(seed).permutation(len(y_reg))
    perm = np.random.default_rng(seed).permutation(len(y_reg))
    n_train = int(train_fraction * len(y_reg))

    # There should be 240 elements in train_idx since .80 * 300 = 240 and the 
    # remaining 60 elements should be in val_idx
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    # Index the provided regression data using your two index arrays.
    # Hint: X_reg[train_idx], y_reg[train_idx], etc.
    X_train = X_reg[train_idx]
    y_train = y_reg[train_idx]
    X_val = X_reg[val_idx]
    y_val = y_reg[val_idx]
    return X_train, X_val, y_train, y_val


@app.cell
def _():
    # Hints for cross-validation:

    # 1. Split the labeled data into 3–5 folds.
    # 2. For each candidate lambda, use each fold as the validation set once,
    #    and the remaining folds as the training set.
    # 3. Fit the ridge model on the training folds and compute the validation MSE.
    # 4. Pool the squared errors across all validation examples to obtain
    #    one overall validation MSE for each lambda.
    # 5. Select the lambda with the lowest overall validation MSE.
    #    If there is an exact tie, choose the larger lambda.
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 1(c), Step 2: Tune the regularization parameter

    Now use your `fit_ridge` function from **1(b)** to compare candidate $\lambda$ values on the validation data from **1(c), Step 1**. Choose at least six distinct positive values spanning several orders of magnitude; `np.logspace` may help.

    For each candidate, fit on the **training** subset and calculate the **unregularized mean squared error** on the validation subset. Select the $\lambda$ with the lowest validation MSE; if there is an exact tie, choose the larger $\lambda$. Record your candidate values and validation scores.

    **Hint:** The code below illustrates a holdout workflow. If you chose cross-validation, replace the single validation score with pooled out-of-fold MSE.
    """)


@app.cell
def _(X_train, X_val, fit_ridge, np, y_train, y_val):
    # ============================================================
    # Problem 1(c), Step 2: Compare candidate lambda values
    # ============================================================
    # Create at least six DISTINCT POSITIVE lambda candidates
    # spanning several orders of magnitude.
    # Hint: np.logspace(start_exponent, end_exponent, num_candidates)
    reg_lambda_grid = np.logspace(-4, 3, 15)
    reg_validation_results = []  # Store (lambda, validation_MSE) pairs.

    # For each candidate lambda:
    #   1. Fit the regression using fit_ridge()
    #   2. Predict on X_val with validation set
    #   3. Compute validation MSE, WITHOUT the penalty. 
    #      For cross-validation, compute pooled out-of-fold MSE.
    #   4. Append (lam, validation_MSE) to reg_validation_results.
    # Use the SAME training/validation split for all candidates.
    for lam in reg_lambda_grid: 
        w = fit_ridge(X_train, y_train, lam)
        predictions = X_val @ w
        val_mse = np.mean((predictions - y_val) ** 2)
        reg_validation_results.append((lam, val_mse))

    # Choose the lambda with smallest validation MSE.
    # If scores tie exactly, select the LARGER lambda.
    all_mse = []
    for lam, val_mse in reg_validation_results: 
        all_mse.append(val_mse)
    best_mse = min(all_mse)

    all_lam = []
    for lam, val_mse in reg_validation_results: 
        if val_mse == best_mse:
            all_lam.append(lam)
    best_reg_lambda = max(all_lam)

    # Display or print your candidate lambdas and validation scores
    # so you can include them in report.pdf.
    print(f"{'lambda':>12} {'val MSE':>12}")
    for lam, val_mse in reg_validation_results:
        print(f"{lam:12.5f} {val_mse:12.4f}")
    print("\nBest lambda:", best_reg_lambda, "with best validation MSE:", best_mse)
    return (best_reg_lambda,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 1(d): Fit the final model

    After selecting $\lambda$ in **1(c)**, call `fit_ridge` **again using all 300 labeled regression examples** (`X_reg`, `y_reg`).

    **Hint:** Save the final weights as `w_reg_final` so that the provided export cell later in the notebook can write the predictions. Preserve the test-row order.
    """)


@app.cell
def _(X_reg, best_reg_lambda, fit_ridge, y_reg):
    # ============================================================
    # Problem 1(d): Refit on ALL labeled data 
    # ============================================================
    w_reg_final = fit_ridge(X_reg, y_reg, best_reg_lambda)
    return (w_reg_final,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Problem 2: Regularized binary classification

    Complete each subquestion in its own section, as in Problem 1. Follow the **Shared tuning procedure** in `mini_project.pdf`: use either a 70–85% holdout split or 3–5-fold cross-validation, keep the same validation partition(s) for all candidates, and try at least six distinct positive values of $\lambda$ spanning several orders of magnitude.

    Select $\lambda$ using **unregularized validation mean cross-entropy** (pooled out-of-fold cross-entropy for CV), and also report validation accuracy. **Progress plots are optional**, not required in `report.pdf`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 2(a): Derive the gradient

    **Written task (no code required).** Derive the gradient of the regularized binary cross-entropy objective in `report.pdf`. Use your derivation to implement the full-batch gradient-descent update in 2(b). The objective is mean binary cross-entropy plus $\lambda\lVert w\rVert_2^2$.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 2(b): Implement full-batch gradient descent

    Implement a reusable function that fits **only the data passed to it**. Initialize $w^{(0)}=0$ for every call; do not use an optimizer or automatic differentiation. Record and describe your learning rate, iteration budget, and stopping rule. The provided `sigmoid` and cross-entropy helpers may be used for stable calculations.

    A possible learning rate is `0.9 / (np.linalg.norm(X, 2)**2 / (4*n) + 2*lam)`, where `n = len(y)` for **this** training subset. Compute the operator norm outside the gradient-descent loop.
    """)


@app.cell
def _(np, sigmoid):
    # ============================================================
    # Problem 2(b): Implement full-batch gradient descent
    # ============================================================
    def fit_logistic_gd(X, y, lam, eta, max_iter=2000):
        """Return weights (d,) fitted on the supplied training subset.

        X: (m, d) features; y: (m,) binary labels; lam > 0.
        eta: learning rate; max_iter: maximum number of GD updates.
        """
        m, d = X.shape
    
        # Initialize w to zeros (length d).
        w = np.zeros(d)

        tol = 1e-8

        # Implement full-batch gradient descent using the gradient
        # derived in 2(a). Use n, not a hard-coded 600.
        # Hint: scores = X @ w; probabilities = sigmoid(scores).
        # Include the derivative of the regularization term.
        # Document your stopping rule (or fixed iteration budget).

        for t in range(max_iter):
            scores = X @ w
            probabilities = sigmoid(scores)
            gradient = (X.T @ (probabilities - y)) / m + 2 * lam * w
            if np.linalg.norm(gradient) < tol: 
                break
            w = w - eta * gradient

        return w

    return (fit_logistic_gd,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 2(c), Step 1: Prepare validation data

    Choose **one** procedure independently of Problem 1: (i) a random 70–85% training holdout split, or (ii) 3–5-fold cross-validation. For classification, **stratification is recommended** so the class proportions remain similar. Record the seed and subset sizes or fold count in your report.

    The scaffold below illustrates **holdout validation**. If you prefer cross-validation, replace it with your own fold construction and evaluate every candidate on the same folds. Keep feature rows and labels aligned using shared indices.
    """)


@app.cell
def _(X_cls, np, y_cls):
    # ============================================================
    # Problem 2(c), Step 1: Choose holdout validation or CV folds
    # ============================================================
    cls_seed = 0            
    cls_train_fraction = .80

    rng = np.random.default_rng(cls_seed)

    # Row numbers for each class
    idx0 = np.where(y_cls == 0)[0]
    idx1 = np.where(y_cls == 1)[0]

    # Shuffle each class
    idx0 = rng.permutation(idx0)
    idx1 = rng.permutation(idx1)

    # Take the same fraction for training
    n0_train = int(cls_train_fraction * len(idx0))
    n1_train = int(cls_train_fraction * len(idx1))

    # Construct your fixed split or 3–5 folds using X_cls, y_cls.
    # For a stratified holdout, shuffle class-0 and class-1 indices
    # separately, then assign approximately the same fraction of each
    # class to training. Reuse this split for ALL candidate lambdas.
    cls_train_idx = np.concatenate([idx0[:n0_train], idx1[:n1_train]])
    cls_val_idx = np.concatenate([idx0[n0_train:], idx1[n1_train:]])
    cls_train_idx = rng.permutation(cls_train_idx)
    cls_val_idx = rng.permutation(cls_val_idx)

    # Create training/validation arrays with shared indices.
    X_cls_train = X_cls[cls_train_idx]
    y_cls_train = y_cls[cls_train_idx]
    X_cls_val = X_cls[cls_val_idx]
    y_cls_val = y_cls[cls_val_idx]
    return X_cls_train, X_cls_val, y_cls_train, y_cls_val


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 2(c), Step 2: Tune the regularization parameter

    Choose **at least six distinct positive** candidate values of $\lambda$ spanning several orders of magnitude. For each candidate, start a **fresh model from zero** and fit only on the training subset of each split/fold. Compute **unregularized** validation cross-entropy and classification accuracy. Use the supplied `mean_cross_entropy_from_scores(scores, y)` and `classification_accuracy(scores, y)` helpers.

    For cross-validation, concatenate the held-out losses/predictions from all folds (or weight fold means by their validation sizes) before calculating **pooled out-of-fold** metrics. Select the $\lambda$ with the **lowest cross-entropy**, not the highest accuracy. Report the metrics for **every** candidate in `report.pdf`.
    """)


@app.cell
def _(X_cls_train, X_cls_val, fit_logistic_gd, np, y_cls_train, y_cls_val):
    # ============================================================
    # Problem 2(c), Step 2: Compare candidate lambdas
    # ============================================================
    cls_lambda_grid = np.logspace(-4, 1, 11)
    cls_validation_results = []  

    cls_n_tr = X_cls_train.shape[0]
    cls_op_norm = np.linalg.norm(X_cls_train, 2)

    # For each candidate lambda:
    # 1. Fit from w = 0 on the training subset(s) from Step 1.
    # 2. Choose eta for EACH training subset; if using the suggested
    #    formula, calculate its spectral norm outside GD iterations.
    # 3. Obtain held-out scores using X_cls_val @ w.
    # 4. Evaluate UNREGULARIZED validation cross-entropy and accuracy.
    # 5. For CV, pool held-out metrics over all examples, not just one fold.
    # 6. Save and display the result for every lambda.
    # Never use validation examples when calculating the gradient.
    for _lam in cls_lambda_grid:
        _eta = 0.9 / (cls_op_norm**2 / (4 * cls_n_tr) + 2 * _lam)
        _w = fit_logistic_gd(X_cls_train, y_cls_train, _lam, _eta)
        _z = X_cls_val @ _w
        _ce = np.mean(np.logaddexp(0.0, _z) - y_cls_val * _z)
        _predictions = (_z >= 0).astype(int)
        _acc = np.mean(_predictions == y_cls_val)
        cls_validation_results.append((_lam, _ce, _acc))

    cls_best_ce = float("inf")
    best_cls_lambda = None
    for _lam, _ce, _acc in cls_validation_results:
        if _ce <= cls_best_ce:
            cls_best_ce = _ce
            best_cls_lambda = _lam

    print(f"{'lambda':>12} {'val CE':>10} {'val acc':>10}")
    for _lam, _ce, _acc in cls_validation_results:
        print(f"{_lam:12.2e} {_ce:10.4f} {_acc:10.4f}")
    print("\nBest lambda:", best_cls_lambda, "with validation CE:", cls_best_ce)
    return (best_cls_lambda,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Problem 2(d): Fit the final model and make test predictions

    Once you have selected $\lambda$ in 2(c), initialize a **new** model at $w^{(0)}=0$ and train on **all 600 labeled classification examples**. Keep your chosen optimization rule, but recompute any data-dependent learning-rate bound using the **full** training matrix. Predict probabilities for the 200 test rows in their original order; the provided export helper converts probabilities to labels using the 0.5 threshold.
    """)


@app.cell
def _(X_cls, best_cls_lambda, fit_logistic_gd, np, y_cls):
    # ============================================================
    # Problem 2(d): Refit on ALL labeled data and predict test data
    # ============================================================
    # Compute eta for X_cls and best_cls_lambda (if data-dependent).
    _n_full = X_cls.shape[0]
    _op_norm_full = np.linalg.norm(X_cls, 2)
    cls_final_eta = 0.9 / (_op_norm_full**2 / (4 * _n_full) + 2 * best_cls_lambda)

    # Fit a fresh model from zero using all labeled examples.
    w_cls_final = fit_logistic_gd(X_cls, y_cls, best_cls_lambda, cls_final_eta)

    # Compute test probabilities in original row order.

    # Hint: sigmoid(X_cls_test @ w_cls_final)
    return (w_cls_final,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Optional: Check gradient-descent convergence

    **Not required for the PDF report.** If helpful, track training accuracy and unregularized training cross-entropy during one run on a fixed training subset, and plot the metrics against the iteration number. This is a debugging/sanity check only; it does **not** replace the validation table in 2(c), and you should not mix validation examples into gradient updates.
    """)


@app.cell
def _():
    # OPTIONAL ONLY: if you recorded training history during gradient descent,
    # you can use the provided plot_training_history(history, title) helper.
    # No progress plot is required by Problem 2(c).
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Export your fitted models' final predictions

    After completing both models, uncomment and run the cell below.
    The provided helpers save your final prediction files inside the `submissions/` directory.

    Submit the two `.txt` files individually, not the entire folder.

    **Important:**
    - Do not submit files from `demo_submissions/`.
    - Preserve the original test-row order.
    - Classification probabilities are converted to binary labels using the threshold $p \geq 0.5$.
    """)


@app.cell
def _(
    X_cls_test,
    X_reg_test,
    check_prediction_files,
    sigmoid,
    w_cls_final,
    w_reg_final,
    write_classification_predictions,
    write_regression_predictions,
):
    regression_test_predictions = X_reg_test @ w_reg_final
    classification_test_probabilities = sigmoid(X_cls_test @ w_cls_final)
    write_regression_predictions(regression_test_predictions)
    write_classification_predictions(classification_test_probabilities)
    print(check_prediction_files())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Final checklist
    - `report.pdf` includes:
      - **Required derivations** for Problems 1 and 2.
      - **Validation method:** State whether you used holdout validation or cross-validation for each task.
      - **Split details:**
        - For holdout validation, report the random seed, training/validation split ratio, and number of examples in each subset.
        - For cross-validation, report the random seed, number of folds, and how the data was divided into folds.
      - **Hyperparameter tuning tables:** For each task, list all candidate λ values and their corresponding validation performance:
        - **Problem 1 (Ridge Regression):** Unregularized validation MSE.
        - **Problem 2 (Logistic Regression):** Unregularized validation mean cross-entropy and classification accuracy.
        - If using cross-validation, report the pooled out-of-fold metric.
      - **Selected λ:** Identify the optimal λ for each task based on its validation metric.
      - **Final model:** Briefly describe how you refitted each model using all labeled training examples.
    - `regression_predictions.txt` has 100 finite real values, one per line.
    - `classification_predictions.txt` has 200 integer labels, one per line.
    - `training_script.ipynb` includes your completed starter notebook containing the training, validation, and final prediction code for both tasks.
    - Files contain no headers, indices, blank lines, or extra columns and follow the original test-row order.
    - Both final models were refitted on all labeled examples after model selection.
    - Submit report.pdf to Gradescope. Upload a ZIP containing regression_predictions.txt, classification_predictions.txt, and training_script.ipynb to Canvas. No extra files or name prefixes.
    """)


if __name__ == "__main__":
    app.run()
