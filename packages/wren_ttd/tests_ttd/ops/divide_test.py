# pyright: reportAny=false, reportUnknownVariableType=false

from typing import override

import numpy as np
import pytest
from wren_common.types import ScalarTypes
from wren_ttd import TTD

from ..common import EpsilonComparable
from ..templates import ScalarOperatorTests


class TestDivision(ScalarOperatorTests):
    """Tests for TTD scalar division."""

    @override
    def operator(self, a: EpsilonComparable, b: EpsilonComparable) -> EpsilonComparable:
        """Perform the op using the operator overloading on TTD."""
        if isinstance(b, ScalarTypes) and np.isclose(b, 0.0):
            pytest.skip("division by zero is not supported")

        if isinstance(b, TTD):
            pytest.skip("division by TTD is not supported")

        return a / b

    @override
    def operator_numpy(
        self, a: EpsilonComparable, b: EpsilonComparable
    ) -> EpsilonComparable:
        """Perform the op using the NumPy function."""
        if isinstance(b, ScalarTypes) and np.isclose(b, 0.0):
            pytest.skip("division by zero is not supported")

        if isinstance(b, TTD):
            pytest.skip("division by TTD is not supported")

        return np.divide(a, b)

    @override
    def operator_inplace(self, a: EpsilonComparable, b: EpsilonComparable) -> None:
        """Perform the op using the in-place operator."""
        pytest.skip("TTD does not support in-place division")
