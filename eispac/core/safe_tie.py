"""Safe parsing and evaluation of MPFIT "tied" parameter expressions.

The ``tied`` field of a fit parameter defines a fixed relationship between one
parameter and one or more others, e.g. ``"p[1] + 0.06"`` or ``"p[2]"``. These
expressions originate from template files (HDF5/TOML) that may come from
untrusted sources. Historically MPFIT evaluated them with ``exec()``, which
allowed arbitrary code execution when a malicious template supplied something
like ``"__import__('os').system('...')"``.

This module replaces that with a strict allowlist parser/evaluator: only
references to ``p[<non-negative int>]``, numeric literals, parentheses, and
basic arithmetic operators are permitted. Anything else is rejected.
"""

__all__ = ['is_safe_tied', 'eval_tied']

import ast
import operator

# Binary/unary operators permitted in a tied expression.
_BINOP_FUNCS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARYOP_FUNCS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# ast.Num is deprecated (numeric literals are ast.Constant on Python >= 3.8)
# but we still reference it for backwards compatibility.
_NUM_TYPE = getattr(ast, 'Num', ())


def _unwrap_index(node):
    """Return the expression inside a subscript, handling the pre-3.9 Index."""
    if type(node).__name__ == 'Index':  # Python < 3.9 wraps the index
        return node.value
    return node


def _get_index_value(node):
    """Return a non-negative int subscript index, or None if not allowed."""
    node = _unwrap_index(node)
    # Allow an optional unary minus/plus so we can explicitly reject negatives.
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _get_index_value(node.operand)
        if inner is None:
            return None
        return _UNARYOP_FUNCS[type(node.op)](inner)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        return None
    if isinstance(node, _NUM_TYPE):
        if isinstance(node.n, int) and not isinstance(node.n, bool):
            return node.n
        return None
    return None


def _check_node(node):
    """Recursively verify that ``node`` only contains allowed constructs."""
    if isinstance(node, ast.BinOp):
        return (type(node.op) in _BINOP_FUNCS
                and _check_node(node.left) and _check_node(node.right))
    if isinstance(node, ast.UnaryOp):
        return type(node.op) in _UNARYOP_FUNCS and _check_node(node.operand)
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, _NUM_TYPE):
        return isinstance(node.n, (int, float)) and not isinstance(node.n, bool)
    if isinstance(node, ast.Subscript):
        # Only p[<non-negative int>] is allowed.
        if not (isinstance(node.value, ast.Name) and node.value.id == 'p'):
            return False
        index = _get_index_value(node.slice)
        return isinstance(index, int) and index >= 0
    return False


def _parse_tied(expr):
    """Return the AST body for a tied expression, or None if it can't parse."""
    try:
        tree = ast.parse(expr, mode='eval')
    except (SyntaxError, ValueError):
        return None
    return tree.body


def is_safe_tied(expr):
    """Return True if ``expr`` is a safe tied expression.

    An empty (or whitespace-only) string is considered safe: it simply means
    the parameter is not tied. Non-string inputs are rejected.
    """
    if not isinstance(expr, str):
        return False
    stripped = expr.strip()
    if stripped == '':
        return True
    body = _parse_tied(stripped)
    if body is None:
        return False
    return _check_node(body)


def _eval_node(node, p):
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOP_FUNCS:
        return _BINOP_FUNCS[type(node.op)](_eval_node(node.left, p),
                                           _eval_node(node.right, p))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOP_FUNCS:
        return _UNARYOP_FUNCS[type(node.op)](_eval_node(node.operand, p))
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, _NUM_TYPE) and isinstance(node.n, (int, float)) \
            and not isinstance(node.n, bool):
        return node.n
    if isinstance(node, ast.Subscript) \
            and isinstance(node.value, ast.Name) and node.value.id == 'p':
        index = _get_index_value(node.slice)
        if isinstance(index, int) and index >= 0:
            return p[index]
    raise ValueError('Unsafe or invalid tied expression')


def eval_tied(expr, p):
    """Safely evaluate a tied expression against the parameter vector ``p``.

    Parameters
    ----------
    expr : str
        The tied expression, e.g. ``"p[1] + 0.06"``.
    p : sequence
        The current parameter vector referenced by ``p[i]``.

    Returns
    -------
    The numeric result of the expression.

    Raises
    ------
    ValueError
        If ``expr`` contains anything outside the allowed grammar
        (references to ``p[<int>]``, numeric literals, and arithmetic).
    """
    if not isinstance(expr, str):
        raise ValueError('tied expression must be a string')
    body = _parse_tied(expr.strip())
    if body is None or not _check_node(body):
        raise ValueError(f'Unsafe or invalid tied expression: {expr!r}')
    return _eval_node(body, p)
