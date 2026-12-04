"""Tests de l'empreinte du code utilisée par les caches (src/fingerprint.py)."""

from src.fingerprint import CodeFingerprint
from src.modeling import train

BASE = '''
"""Module."""
def cost(fn, fp):
    """Coût."""
    return 10 * fn + fp
'''


def test_presentation_sans_effet() -> None:
    """Commentaires, docstrings, mise en forme et annotations ne changent pas l'empreinte."""
    restyled = '''
def cost(fn: int, fp: int) -> int:  # coût métier
    """Autre docstring."""
    return (10 * fn
            + fp)
'''
    assert CodeFingerprint.of_source(BASE) == CodeFingerprint.of_source(restyled)


def test_changement_de_calcul_detecte() -> None:
    """Une constante ou une opération modifiée change l'empreinte."""
    assert CodeFingerprint.of_source(BASE) != CodeFingerprint.of_source(BASE.replace("10 *", "20 *"))
    assert CodeFingerprint.of_source(BASE) != CodeFingerprint.of_source(BASE.replace("+ fp", "- fp"))


def test_empreinte_d_un_module_stable() -> None:
    """Deux calculs successifs sur le même module donnent la même empreinte."""
    assert CodeFingerprint.of_module(train) == CodeFingerprint.of_module(train)
