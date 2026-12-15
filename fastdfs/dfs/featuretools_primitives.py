"""Featuretools aggregation primitives used only by the Featuretools planner."""

from __future__ import annotations

import featuretools as ft
from woodwork.column_schema import ColumnSchema


class Quantile25(ft.primitives.AggregationPrimitive):
    """Calculates the 25th percentile (Q1) of a numeric column."""

    name = "quantile_25"
    input_types = [ColumnSchema(semantic_tags=["numeric"])]
    return_type = ColumnSchema(semantic_tags=["numeric"])

    def get_function(self):
        def quantile_25(x):
            return x.quantile(0.25)

        return quantile_25


class Quantile75(ft.primitives.AggregationPrimitive):
    """Calculates the 75th percentile (Q3) of a numeric column."""

    name = "quantile_75"
    input_types = [ColumnSchema(semantic_tags=["numeric"])]
    return_type = ColumnSchema(semantic_tags=["numeric"])

    def get_function(self):
        def quantile_75(x):
            return x.quantile(0.75)

        return quantile_75


class DiscreteEntropy(ft.primitives.AggregationPrimitive):
    """Calculates the discrete entropy of a categorical column.

    Entropy formula: -Σ(p * log2(p)) where p is the probability of each category.
    This measures the uncertainty/randomness in the categorical distribution.
    """

    name = "discrete_entropy"
    input_types = [ColumnSchema(semantic_tags=["category"])]
    return_type = ColumnSchema(semantic_tags=["numeric"])

    def get_function(self):
        def discrete_entropy(x):
            from collections import Counter

            import numpy as np

            non_null_values = x.dropna()
            if len(non_null_values) == 0:
                return np.nan
            counts = Counter(non_null_values)
            total = len(non_null_values)
            probs = [count / total for count in counts.values()]
            return -sum(p * np.log2(p) for p in probs if p > 0)

        return discrete_entropy
