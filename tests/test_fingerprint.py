"""Tests de l'empreinte du code utilisée par les caches (src/fingerprint.py)."""

import pytest

from src.fingerprint import CodeFingerprint
from src.modeling import train

BASE = '''
"""Module."""
def cost(fn, fp):
    """Coût."""
    return 10 * fn + fp
'''


def same(first: str, second: str) -> bool:
    """Vrai si les deux sources ont la même empreinte."""
    return CodeFingerprint.of_source(first) == CodeFingerprint.of_source(second)


def dataclass_source(annotation: str) -> str:
    """Petite dataclass dont le champ `rate` porte l'annotation donnée."""
    return f"""
import dataclasses
import typing
from dataclasses import KW_ONLY, InitVar, dataclass
from typing import ClassVar, Final

@dataclass
class Settings:
    rate: {annotation} = 3
"""


def test_presentation_sans_effet() -> None:
    """Commentaires, docstrings, mise en forme et annotations ne changent pas l'empreinte."""
    restyled = '''
def cost(fn: int, fp: int) -> int:  # coût métier
    """Autre docstring."""
    return (10 * fn
            + fp)
'''
    assert same(BASE, restyled)


def test_changement_de_calcul_detecte() -> None:
    """Une constante ou une opération modifiée change l'empreinte."""
    assert not same(BASE, BASE.replace("10 *", "20 *"))
    assert not same(BASE, BASE.replace("+ fp", "- fp"))


def test_empreinte_d_un_module_stable() -> None:
    """Deux calculs successifs sur le même module donnent la même empreinte."""
    assert CodeFingerprint.of_module(train) == CodeFingerprint.of_module(train)


def test_annotation_de_type_ordinaire_sans_effet() -> None:
    """Changer le type annoncé d'un champ (int, float) ne change pas le calcul."""
    assert same(dataclass_source("int"), dataclass_source("float"))


@pytest.mark.parametrize(
    "marker",
    [
        "ClassVar[int]",
        "typing.ClassVar[int]",
        "InitVar[int]",
        "dataclasses.InitVar[int]",
        "KW_ONLY",
        "dataclasses.KW_ONLY",
        "Final",
        "typing.Final[int]",
        "'ClassVar[int]'",
    ],
)
def test_annotation_qui_change_le_comportement_detectee(marker: str) -> None:
    """ClassVar, InitVar, KW_ONLY et Final modifient une dataclass : nouvelle empreinte."""
    assert not same(dataclass_source("int"), dataclass_source(marker))


def test_qualification_d_un_marqueur_sans_effet() -> None:
    """ClassVar importé ou qualifié (typing.ClassVar), quel que soit son type : même empreinte."""
    assert same(dataclass_source("ClassVar[int]"), dataclass_source("typing.ClassVar[float]"))


def test_marqueurs_distincts_entre_eux() -> None:
    """ClassVar et InitVar n'ont pas le même effet : empreintes différentes."""
    assert not same(dataclass_source("ClassVar[int]"), dataclass_source("InitVar[int]"))


def test_valeur_par_defaut_d_un_parametre_detectee() -> None:
    """Une valeur par défaut de paramètre modifiée change le calcul."""
    source = "def cost(fn, fp, weight=10):\n    return weight * fn + fp\n"
    assert not same(source, source.replace("weight=10", "weight=5"))


def test_fonction_asynchrone() -> None:
    """Fonction async : docstring et annotations ignorées, corps pris en compte."""
    source = 'async def load(path):\n    """Charge."""\n    return path\n'
    restyled = "async def load(path: str) -> str:\n    return path\n"
    assert same(source, restyled)
    assert not same(source, source.replace("return path", "return None"))


def test_docstring_de_classe_sans_effet() -> None:
    """La docstring d'une classe est retirée, une classe vide reste valide."""
    documented = 'class Model:\n    """Modèle."""\n'
    assert same(documented, "class Model:\n    pass\n")
    assert same(documented, 'class Model:\n    """Autre description."""\n')


def test_source_invalide_propage_l_erreur() -> None:
    """Un texte qui n'est pas du Python valide lève SyntaxError, sans empreinte par défaut."""
    with pytest.raises(SyntaxError):
        CodeFingerprint.of_source("def cost(:\n")
