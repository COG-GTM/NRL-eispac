import numpy as np
import pytest

import eispac
from eispac.core.safe_tie import eval_tied, is_safe_tied


@pytest.mark.parametrize(
    'expr, expected',
    [
        ('', True),
        ('p[1]+0.06', True),
        ('p[2]', True),
        ('p[5]', True),
        ('p[8]', True),
        ('2*p[0]', True),
        ('p[0]/2', True),
        ('(p[1]+p[2])/2', True),
    ],
)
def test_is_safe_tied_accepts_legit_expressions(expr, expected):
    assert is_safe_tied(expr) is expected


@pytest.mark.parametrize(
    'expr',
    [
        "__import__('os').system('x')",
        "open('/tmp/x','w')",
        "p[0].__class__",
        "os.system('x')",
        'p[-1]',
        '1;2',
        'p[0] if True else 1',
        'p[0]()',
        'foo',
        'len(p)',
        'p.__class__',
    ],
)
def test_is_safe_tied_rejects_malicious_and_invalid_expressions(expr):
    assert not is_safe_tied(expr)


@pytest.mark.parametrize(
    'expr, expected',
    [
        ('p[1]+0.06', 20.06),
        ('p[2]', 30.0),
        ('p[5]', 60.0),
        ('p[8]', 90.0),
        ('2*p[0]', 20.0),
        ('p[0]/2', 5.0),
        ('(p[1]+p[2])/2', 25.0),
    ],
)
def test_eval_tied_computes_correct_results(expr, expected):
    p = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
    assert eval_tied(expr, p) == pytest.approx(expected)


@pytest.mark.parametrize(
    'expr',
    [
        "__import__('os').system('x')",
        "open('/tmp/x','w')",
        "p[0].__class__",
        "os.system('x')",
        'p[-1]',
        '1;2',
        'p[0] if True else 1',
        'p[0]()',
        'foo',
    ],
)
def test_eval_tied_rejects_malicious_and_invalid_expressions(expr):
    p = np.array([10.0, 20.0, 30.0])
    with pytest.raises(ValueError):
        eval_tied(expr, p)


def test_eisfittemplate_neutralizes_unsafe_tied_expression():
    malicious = "__import__('os').system('touch /tmp/eispac_pwned')"
    template = eispac.EISFitTemplate(parinfo=[
        {'value': 1.0, 'tied': malicious},
        {'value': 2.0},
        {'value': 3.0},
    ])

    assert str(template.parinfo[0]['tied']).strip() == ''
    assert str(template.parinfo[0]['tied']) != malicious
