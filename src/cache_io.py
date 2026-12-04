"""Écriture atomique des fichiers de cache du projet.

Les caches (validations croisées, explications SHAP) stockent des résultats coûteux. Leur
écriture doit garantir deux propriétés :

- atomicité : le contenu est écrit dans un fichier temporaire unique du même dossier, puis
  renommé (os.replace). Un fichier partiel n'est jamais pris pour un résultat valide, et deux
  processus qui écrivent la même clé ne se gênent pas ;
- tolérance : un cache est une optimisation. Une erreur système à l'écriture (fichier verrouillé
  par un antivirus ou par OneDrive sous Windows, disque plein, droits insuffisants) ne doit pas
  faire perdre un résultat qui vient d'être calculé : write_tolerant la journalise et renvoie
  False. Les autres erreurs (bogue de sérialisation, interruption) remontent toujours.
"""

import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

logger = logging.getLogger(__name__)

# Fonction qui écrit le contenu du cache dans un flux binaire ouvert
Writer = Callable[[BinaryIO], None]


class AtomicFile:
    """Fichier de cache écrit en une seule opération visible (temporaire puis renommage)."""

    def __init__(self, path: Path) -> None:
        """Mémorise le chemin final ; son dossier est créé à la première écriture."""
        self._path = path

    @property
    def path(self) -> Path:
        """Chemin final du fichier."""
        return self._path

    def write(self, writer: Writer) -> None:
        """Écrit le contenu produit par `writer`, puis le rend visible par un renommage atomique.

        Toute exception (y compris une interruption) supprime le fichier temporaire puis remonte ;
        le fichier final garde alors son contenu précédent, ou reste absent.
        """
        directory = self._path.parent
        directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=directory, prefix=f"{self._path.stem}.", suffix=".tmp")
        try:
            with os.fdopen(descriptor, "wb") as stream:
                writer(stream)
            os.replace(temporary, self._path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def write_tolerant(self, writer: Writer) -> bool:
        """Comme write, mais une erreur système est journalisée au lieu d'être propagée.

        Renvoie True si le fichier a été écrit, False sinon. Seules les erreurs OSError (droits,
        verrou, disque plein, dossier impossible à créer) sont absorbées. Le journal ne contient
        que le nom du fichier et la nature de l'erreur, jamais le chemin complet.
        """
        try:
            self.write(writer)
        except OSError as error:
            logger.warning(
                "Écriture du cache impossible, résultat conservé en mémoire : %s (%s : %s)",
                self._path.name,
                type(error).__name__,
                error.strerror or "erreur système",
            )
            return False
        return True
