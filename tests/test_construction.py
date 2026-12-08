"""Numerical check of Proposition 3 (explicit looped induction construction)."""
from src.analysis.construction import worst_case_error


def test_looped_construction_converges_to_transition_frequencies():
    e10 = worst_case_error(beta=10.0, K=2, n=20)
    e30 = worst_case_error(beta=30.0, K=2, n=20)
    assert e30 < 1e-9 and e30 < e10 < 2e-2


def test_same_weights_work_for_more_iterations():
    assert worst_case_error(beta=30.0, K=3, n=10) < 1e-9
    assert worst_case_error(beta=30.0, K=6, n=10) < 1e-9


def test_single_head_variant_two_passes():
    """One head, re-used as previous-token head (pass 1) and induction head (pass 2)."""
    e10 = worst_case_error(beta=10.0, K=2, n=20, one_head=True)
    e30 = worst_case_error(beta=30.0, K=2, n=20, one_head=True)
    assert e30 < 1e-9 and e30 < e10 < 2e-2
