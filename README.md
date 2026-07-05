# Machine-Learning Algorithms from Scratch

Readable NumPy implementations of foundational machine-learning algorithms:

- linear regression trained with gradient descent;
- binary logistic regression;
- K-nearest-neighbors classification.

The project consolidates and corrects the original classroom regression and KNN
experiments into reusable estimators with consistent `fit`/`predict` APIs.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

These implementations prioritize clarity and education. For production workloads,
use a mature library such as scikit-learn.
