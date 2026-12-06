"""Tests de l'écriture atomique des fichiers de cache (src/cache_io.py).

Chaque test écrit dans un dossier temporaire : aucun cache du projet n'est lu ni écrit.
Exécution depuis la racine du projet : uv run pytest tests/test_cache_io.py
"""

from pathlib import Path
from typing import BinaryIO, NoReturn

import pytest

from src import cache_io
from src.cache_io import AtomicFile

CONTENT = b"resultat"


def write_content(stream: BinaryIO) -> None:
    """Écrivain minimal : quelques octets connus."""
    stream.write(CONTENT)


def failing_writer(stream: BinaryIO) -> NoReturn:
    """Écrivain qui échoue après une écriture partielle (bogue de sérialisation)."""
    stream.write(b"partiel")
    raise ValueError("sérialisation impossible")


def interrupted_writer(stream: BinaryIO) -> NoReturn:
    """Écrivain interrompu par l'utilisateur (Ctrl+C) après une écriture partielle."""
    stream.write(b"partiel")
    raise KeyboardInterrupt


def refuse_replace(source: object, destination: object) -> NoReturn:
    """Remplace os.replace : simule un fichier verrouillé (antivirus, synchronisation OneDrive)."""
    raise PermissionError(13, "Accès refusé")


def leftovers(directory: Path) -> list[Path]:
    """Fichiers temporaires restés dans le dossier."""
    return list(directory.glob("*.tmp"))


def test_ecriture_cree_le_fichier_et_son_dossier(tmp_path: Path) -> None:
    """Le dossier parent est créé, le contenu est complet et aucun temporaire ne reste."""
    path = tmp_path / "sous" / "dossier" / "resultat.bin"
    AtomicFile(path).write(write_content)
    assert path.read_bytes() == CONTENT
    assert not leftovers(path.parent)


def test_ecriture_remplace_un_fichier_existant(tmp_path: Path) -> None:
    """Un fichier déjà présent est remplacé en entier."""
    path = tmp_path / "resultat.bin"
    path.write_bytes(b"ancien contenu plus long")
    AtomicFile(path).write(write_content)
    assert path.read_bytes() == CONTENT


def test_echec_de_l_ecrivain_propage_sans_toucher_la_cible(tmp_path: Path) -> None:
    """Une erreur pendant l'écriture remonte ; le fichier cible garde son ancien contenu."""
    path = tmp_path / "resultat.bin"
    path.write_bytes(b"ancien")
    with pytest.raises(ValueError, match="sérialisation"):
        AtomicFile(path).write(failing_writer)
    assert path.read_bytes() == b"ancien"
    assert not leftovers(tmp_path)


def test_echec_du_renommage_propage_et_nettoie(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """os.replace refusé : write lève l'erreur, sans laisser de fichier temporaire."""
    monkeypatch.setattr(cache_io.os, "replace", refuse_replace)
    path = tmp_path / "resultat.bin"
    with pytest.raises(PermissionError):
        AtomicFile(path).write(write_content)
    assert not path.exists()
    assert not leftovers(tmp_path)


def test_interruption_nettoie_le_temporaire(tmp_path: Path) -> None:
    """Une interruption pendant l'écriture remonte et ne laisse pas de fichier partiel."""
    path = tmp_path / "resultat.bin"
    with pytest.raises(KeyboardInterrupt):
        AtomicFile(path).write(interrupted_writer)
    assert not path.exists()
    assert not leftovers(tmp_path)


def test_ecriture_tolerante_reussie(tmp_path: Path) -> None:
    """Écriture tolérante réussie : True et fichier complet."""
    path = tmp_path / "resultat.bin"
    assert AtomicFile(path).write_tolerant(write_content) is True
    assert path.read_bytes() == CONTENT


def test_ecriture_tolerante_absorbe_les_erreurs_systeme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Erreur système (fichier verrouillé, disque plein) : False, avertissement, aucun résidu."""
    monkeypatch.setattr(cache_io.os, "replace", refuse_replace)
    path = tmp_path / "resultat.bin"
    assert AtomicFile(path).write_tolerant(write_content) is False
    assert not path.exists()
    assert not leftovers(tmp_path)
    assert "Écriture du cache impossible" in caplog.text
    assert "resultat.bin" in caplog.text
    assert str(tmp_path) not in caplog.text  # nom du fichier seulement, pas le chemin complet


def test_ecriture_tolerante_dossier_impossible_a_creer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Le dossier du cache ne peut pas être créé (un fichier porte déjà son nom) : False."""
    blocker = tmp_path / "bloque"
    blocker.write_bytes(b"")
    assert AtomicFile(blocker / "resultat.bin").write_tolerant(write_content) is False
    assert "Écriture du cache impossible" in caplog.text


def test_ecriture_tolerante_propage_les_erreurs_de_programmation(tmp_path: Path) -> None:
    """Une erreur qui n'est pas une erreur système (bogue de sérialisation) n'est pas masquée."""
    with pytest.raises(ValueError, match="sérialisation"):
        AtomicFile(tmp_path / "resultat.bin").write_tolerant(failing_writer)
    assert not leftovers(tmp_path)


def test_ecriture_tolerante_propage_l_interruption(tmp_path: Path) -> None:
    """Ctrl+C n'est jamais absorbé par l'écriture tolérante."""
    with pytest.raises(KeyboardInterrupt):
        AtomicFile(tmp_path / "resultat.bin").write_tolerant(interrupted_writer)
    assert not leftovers(tmp_path)
