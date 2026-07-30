"""Shared test utility functions."""

import numpy as np


def norm(inner_product, *components):
    """
    The norm of a vector made up of one or more components, under the
    given inner product.

    """
    return np.sqrt(sum(inner_product(c, c) for c in components))


def report_inner_product_error(a, b, scale, label_a="a", label_b="b"):
    """
    Calculate and return the scaled difference between two inner
    products that should be equal, and print diagnostics.

    ``scale`` should be the product of the norms of the vectors in the
    inner product. For an adjoint test <L(x), y> = <x, L*(y)> this is the
    larger of the two Cauchy-Schwarz bounds:

        max(|L(x)| |y|, |x| |L*(y)|)

    For a norm <x, x> it is the value itself, |x|^2.

    The rounding error in computing an inner product is proportional to
    the product of the norms of its arguments, not to the value of the
    inner product, so dividing by this scale measures the error relative
    to what rounding alone can produce. Dividing by the inner products
    themselves instead would inflate the error by 1/|cos(theta)|, where
    theta is the angle between the arguments, and random vectors with
    many components are close to orthogonal.

    """
    error = abs(a - b)
    scaled_error = error / scale
    relative_error = error / max(abs(a), abs(b))
    cosine = max(abs(a), abs(b)) / scale

    labels = [label_a, label_b, "Relative error", "|cos(theta)|", "Scaled error"]
    width = max(len(label) for label in labels)

    # Printed output is useful for debugging, it will be suppressed by default when
    # pytest is executing the calling test.
    print()
    print(f"{label_a:{width}} = {a:23.16e}")
    print(f"{label_b:{width}} = {b:23.16e}")
    print(f"{'Relative error':{width}} = {relative_error:23.16e}")
    print(f"{'|cos(theta)|':{width}} = {cosine:23.16e}")
    print(f"{'Scaled error':{width}} = {scaled_error:23.16e}")

    return scaled_error
