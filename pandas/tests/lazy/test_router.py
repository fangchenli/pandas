"""
Tests for lazy pandas backend routing.

Storage decides: an expression runs on the kernels of its inputs' storage;
mixed-storage inputs go to eager pandas. No operation overrides storage, so
the decision takes the inputs' storage alone.
"""

import pytest

from pandas.lazy.backends.router import decide_expr_backend


class TestDecideExprBackend:
    @pytest.mark.parametrize("storage", ["numpy", "arrow"])
    def test_follows_storage(self, storage):
        assert decide_expr_backend(storage) == storage

    def test_mixed_inputs_go_to_eager(self):
        assert decide_expr_backend("mixed") == "eager"

    def test_scalar_only_runs_on_numpy(self):
        assert decide_expr_backend("none") == "numpy"
