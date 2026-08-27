"""Generate two fake 'lecture note' PDFs so you can try the pipeline before
you have your own material in data/pdfs/.

    python demo/make_sample_pdfs.py
"""

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, PageBreak

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Each inner list is one PDF; each string is one page.
DOCS = {
    "unit2-optimisation.pdf": [
        """<b>Gradient Descent: the core idea</b><br/><br/>
        Gradient descent is an iterative optimisation algorithm used to minimise a
        loss function. At each step we compute the gradient of the loss with
        respect to every parameter, and then move the parameters a small distance
        in the direction opposite to that gradient. The gradient points in the
        direction of steepest increase, so moving against it decreases the loss.
        The update rule is theta = theta - alpha * grad(L), where alpha is the
        learning rate. The algorithm stops when the gradient is close to zero, when
        the loss stops improving, or when a fixed number of epochs is reached.
        Because the method only uses local slope information, it finds a local
        minimum rather than a guaranteed global minimum. For convex loss surfaces,
        such as linear regression with squared error, every local minimum is also
        the global minimum, so this distinction does not matter. For neural
        networks the surface is non-convex and the distinction matters a great
        deal, although in practice most local minima found by gradient descent on
        large networks turn out to have similar loss values.""",

        """<b>The learning rate</b><br/><br/>
        The learning rate alpha controls how large each step is. It is the single
        most important hyperparameter to tune. If the learning rate is too small,
        training is stable but extremely slow, and the optimiser may stall in a
        flat region before reaching a good solution. If the learning rate is too
        large, the parameter updates overshoot the minimum, the loss oscillates,
        and in severe cases the loss diverges to infinity or becomes NaN. A common
        diagnostic is to plot the training loss per epoch: a smooth downward curve
        suggests a reasonable rate, a jagged or rising curve suggests the rate is
        too high, and an almost flat curve suggests it is too low. Learning rate
        schedules reduce alpha over time, taking large steps early when far from
        the minimum and small careful steps later. Common schedules include step
        decay, exponential decay, and cosine annealing. Adaptive optimisers such as
        Adam and RMSProp maintain a separate effective learning rate per parameter,
        derived from a running average of recent gradient magnitudes, which reduces
        the amount of manual tuning needed.""",

        """<b>Batch, stochastic and mini-batch variants</b><br/><br/>
        Batch gradient descent computes the gradient over the entire training set
        before making one update. This gives a smooth, accurate gradient estimate,
        but each step is expensive and the whole dataset must fit in memory.
        Stochastic gradient descent, or SGD, updates the parameters after every
        single training example. Each step is cheap and the noise in the updates
        can help escape shallow local minima, but the path to the minimum is erratic
        and the final result oscillates around the optimum rather than settling.
        Mini-batch gradient descent is the compromise used in practice: the gradient
        is computed over a small batch, typically between 32 and 256 examples. This
        keeps updates frequent, uses hardware efficiently through vectorisation, and
        averages away some of the noise. Batch size interacts with learning rate:
        larger batches give less noisy gradients and therefore tolerate larger
        learning rates.""",
    ],
    "unit3-ml-basics.pdf": [
        """<b>Overfitting and underfitting</b><br/><br/>
        A model overfits when it learns patterns that are specific to the training
        data, including its noise, rather than the underlying regularity that
        generalises. The symptom is a large gap between training performance and
        validation performance: training error keeps falling while validation error
        flattens and then rises. A model underfits when it is too simple to capture
        the real structure in the data, and the symptom is that both training and
        validation error remain high together. Remedies for overfitting include
        collecting more data, reducing model capacity, adding regularisation such as
        L1 or L2 penalties, using dropout in neural networks, and stopping training
        early at the point where validation error is lowest. Remedies for
        underfitting are the opposite: increase capacity, train longer, add more
        informative features, or reduce the strength of regularisation.""",

        """<b>The bias-variance tradeoff</b><br/><br/>
        The expected prediction error of a model can be decomposed into three parts:
        bias squared, variance, and irreducible noise. Bias is the error introduced
        by approximating a complicated real relationship with a simpler model; a
        linear model fitted to curved data has high bias. Variance is the amount by
        which the fitted model would change if it were trained on a different sample
        from the same distribution; a very deep decision tree has high variance
        because small changes in the data produce a very different tree. Irreducible
        noise is the part of the target that no model can explain, and it sets a
        floor on achievable error. Simple models sit at the high-bias, low-variance
        end and tend to underfit. Complex models sit at the low-bias, high-variance
        end and tend to overfit. Total error as a function of model complexity is
        therefore U-shaped, and the best model is the one at the bottom of that
        curve, not the most flexible one available. Ensemble methods exploit this
        decomposition directly: bagging averages many high-variance models to reduce
        variance, while boosting combines many high-bias weak learners to reduce
        bias.""",

        """<b>Cross validation</b><br/><br/>
        A single train-test split gives a noisy estimate of performance, because the
        estimate depends on which examples happened to land in the test set. K-fold
        cross validation reduces this noise. The data is shuffled and divided into k
        equally sized folds. The model is then trained k separate times; on each
        run, one distinct fold is held out for evaluation and the remaining k-1
        folds are used for training. The k scores are averaged to give the final
        estimate, and their standard deviation indicates how sensitive the result is
        to the particular split. Typical values of k are 5 and 10. Leave-one-out
        cross validation is the extreme case where k equals the number of examples;
        it is nearly unbiased but very expensive and has high variance. Stratified
        k-fold preserves the class proportions within each fold, which matters for
        imbalanced classification. An important rule is that any preprocessing
        fitted from data, such as scaling or feature selection, must be fitted
        inside each training fold rather than on the whole dataset, otherwise
        information leaks from the held-out fold and the estimate is optimistic.""",
    ],
}


def main():
    out_dir = config.PDF_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()

    for filename, pages in DOCS.items():
        path = out_dir / filename
        doc = SimpleDocTemplate(str(path), pagesize=A4, title=filename)

        flow = []
        for i, page_text in enumerate(pages):
            flow.append(Paragraph(page_text, styles["BodyText"]))
            if i < len(pages) - 1:
                flow.append(PageBreak())

        doc.build(flow)
        print(f"wrote {path}  ({len(pages)} pages)")

    print("\nNow run: python ingest.py")


if __name__ == "__main__":
    main()
