# ruff: noqa: ARG001, PLC0415

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
from wren_common.types import NDArray

from wren_ttd._numpy_api import implements_function

if TYPE_CHECKING:
    from wren_ttd import TTDType
    from wren_ttd.core import TTD


type _Order = Literal["C", "F", "A", "K"] | None


@overload
def asarray[DType: np.floating](
    a: TTD[Any] | NDArray[Any] | Sequence[Any],
    dtype: TTDType[DType],
    order: _Order = None,
    *,
    device: Literal["cpu"] | None = None,
    copy: bool | None = None,
) -> TTD[DType]: ...


@overload
def asarray[DType: np.floating](
    a: TTD[DType] | NDArray[DType] | Sequence[DType],
    dtype: None = None,
    order: _Order = None,
    *,
    device: Literal["cpu"] | None = None,
    copy: bool | None = None,
) -> TTD[DType]: ...


@implements_function("asarray")
def asarray[DType: np.floating](
    a: TTD[Any] | NDArray[Any] | Sequence[Any],
    dtype: TTDType[DType] | None = None,
    order: _Order = None,
    *,
    device: Literal["cpu"] | None = None,
    copy: bool | None = None,
) -> TTD[DType]:
    """
    Convert the input to a Tensor Train Decomposition (TTD).

    Parameters
    ----------
    a : array_like
        Input data, in any form that can be converted to an array.  This
        includes lists, lists of tuples, tuples, tuples of tuples, tuples
        of lists, ndarrays, and TTDs.
    dtype : data-type, optional
        By default, the data-type is inferred from the input data.
    order : {'C', 'F', 'A', 'K'}, optional
        Memory layout. Defaults to ``None``.
        Note order is ignored as TTD has only a single memory layout.
    device : str, optional
        The device on which to place the created TTD. Default: ``None``.
        For Array-API interoperability only, so must be ``"cpu"`` if passed.
    copy : bool, optional
        If ``True``, then the object is copied. If ``None`` then the object
        is copied only if needed, then if ``__array__`` returns a copy, if obj
        is a nested sequence, or if a copy is needed to satisfy any of
        the other requirements (``dtype``, ``order``, etc.). For ``False`` it
        raises a ``ValueError`` if a copy cannot be avoided.
        Default: ``None``.

    Returns
    -------
    out : TTD
        TTD interpretation of `a`.  No copy is performed if the input
        is already a TTD with matching dtype.


    """
    from wren_ttd.core import TTD

    if device not in {"None", "cpu"}:
        raise ValueError("Unsupported device!")
    # no copy is needed
    if isinstance(a, TTD):
        ttd: TTD[Any] = cast(TTD[Any], a)
        if (ttd.dtype == dtype or dtype is None) and copy is not True:
            return ttd
    if copy is False:
        raise ValueError("Copy required!")

    return TTD(a, dtype=dtype)
