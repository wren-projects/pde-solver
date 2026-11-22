# ruff: noqa: PLC0415
from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from wren_common.types import Scalar, ScalarTypes

from wren_ttd._numpy_api import implements_ufunc

if TYPE_CHECKING:
    from wren_ttd.core import TTD

from .multiply import multiply


def _ttd_slash_scalar[DType: np.floating](
    a: TTD[DType], b: Scalar, out: TTD[DType] | None = None
) -> TTD[DType]:
    """Divide a TTD by a scalar while preserving its TT representation."""
    if b == 0.0:
        raise ValueError("Cannot divide by zero.")

    reciprocal = cast(Scalar, np.divide(a.dtype.type(1), b))
    return multiply(a, reciprocal, out)


@implements_ufunc("divide")
def divide[DType: np.floating](
    a: TTD[DType] | Scalar,
    b: TTD[DType] | Scalar,
    out: TTD[DType] | None = None,
) -> TTD[DType]:
    """Divide a TTD by a scalar while preserving its TT representation."""
    from wren_ttd.core import TTD

    if isinstance(a, TTD) and isinstance(b, ScalarTypes):
        return _ttd_slash_scalar(a, b, out)

    raise NotImplementedError("TTD division is only supports a scalar division.")
