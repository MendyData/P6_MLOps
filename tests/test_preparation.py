"""Tests de la préparation : téléchargement, séparation du holdout et statut des échéances.

Le téléchargement est testé avec un faux module kagglehub : aucun accès réseau, aucun
identifiant Kaggle lu (l'authentification est remplacée).
Exécution depuis la racine du projet : uv run pytest
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from kagglehub.exceptions import KaggleApiHTTPError

import src.dataset
from src.config import COMPETITION, ProjectEnvironment
from src.dataset import EXPECTED_RAW_FILES, FileFingerprint, HoldoutSplitter, KaggleDownloader
from src.features import TableFeatures


@dataclass
class FakeKagglehub:
    """Remplaçant de kagglehub : enregistre les appels et exécute un comportement imposé."""

    behaviour: Callable[[Path], None]
    calls: list[dict[str, object]] = field(default_factory=list)

    def competition_download(self, competition: str, output_dir: str, force_download: bool) -> str:
        """Simule le téléchargement dans ``output_dir`` et renvoie ce dossier.

        Comme kagglehub, refuse un dossier de sortie non vide sans ``force_download``.
        """
        self.calls.append({"competition": competition, "output_dir": output_dir, "force": force_download})
        if not force_download and any(Path(output_dir).iterdir()):
            raise FileExistsError(f"output_dir is not empty: {output_dir}")
        self.behaviour(Path(output_dir))
        return output_dir


@dataclass
class DownloadSandbox:
    """Téléchargeur dirigé vers des dossiers temporaires, et compteur d'appels d'authentification."""

    raw_dir: Path
    competition_dir: Path
    auth_calls: list[None]
    downloader: KaggleDownloader


@pytest.fixture
def download_sandbox(tmp_path: Path) -> DownloadSandbox:
    """Téléchargeur vers des dossiers temporaires, sans lire aucun identifiant."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    competition_dir = raw_dir / COMPETITION
    auth_calls: list[None] = []
    downloader = KaggleDownloader(
        raw_dir=raw_dir, competition_dir=competition_dir, authenticate=lambda: auth_calls.append(None)
    )
    return DownloadSandbox(raw_dir, competition_dir, auth_calls, downloader)


def _install_fake(monkeypatch: pytest.MonkeyPatch, behaviour: Callable[[Path], None]) -> FakeKagglehub:
    """Remplace le module kagglehub utilisé par src.dataset par un faux."""
    fake = FakeKagglehub(behaviour)
    monkeypatch.setattr(src.dataset, "kagglehub", fake)
    return fake


def _http_error(status_code: int | None) -> KaggleApiHTTPError:
    """Erreur HTTP Kaggle avec le code donné (None : erreur sans réponse)."""
    if status_code is None:
        return KaggleApiHTTPError("erreur sans réponse")
    response = requests.Response()
    response.status_code = status_code
    return KaggleApiHTTPError(f"erreur {status_code}", response=response)


def _write_all(directory: Path, content: str = "SK_ID_CURR\n1\n") -> None:
    """Écrit les 9 fichiers attendus de la compétition dans ``directory``."""
    for name in EXPECTED_RAW_FILES:
        (directory / name).write_text(content, encoding="utf-8")


def _raise(error: Exception) -> Callable[[Path], None]:
    """Comportement de téléchargement qui lève ``error``."""

    def behaviour(_: Path) -> None:
        """Lève l'erreur imposée."""
        raise error

    return behaviour


def test_telechargement_ne_retelecharge_pas_des_fichiers_presents(
    download_sandbox: DownloadSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Les 9 fichiers déjà présents : ni authentification ni appel à Kaggle."""
    _write_all(download_sandbox.raw_dir)
    fake = _install_fake(monkeypatch, _raise(AssertionError("téléchargement inattendu")))

    assert download_sandbox.downloader.download() == download_sandbox.raw_dir
    assert fake.calls == [] and download_sandbox.auth_calls == []


def test_telechargement_deplace_les_csv_dans_data_raw(
    download_sandbox: DownloadSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Téléchargement forcé : les CSV du sous-dossier de compétition sont déplacés dans data/raw."""
    (download_sandbox.raw_dir / "application_train.csv").write_text("ancien\n", encoding="utf-8")

    def write_files(output_dir: Path) -> None:
        """Simule l'archive décompressée : les 9 CSV attendus et un fichier non CSV."""
        _write_all(output_dir, "nouveau\n")
        (output_dir / "LISEZMOI.txt").write_text("ignoré\n", encoding="utf-8")

    fake = _install_fake(monkeypatch, write_files)

    assert download_sandbox.downloader.download(force=True) == download_sandbox.raw_dir
    assert fake.calls == [
        {"competition": COMPETITION, "output_dir": str(download_sandbox.competition_dir), "force": True}
    ]
    assert download_sandbox.auth_calls == [None]
    assert (download_sandbox.raw_dir / "application_train.csv").read_text(encoding="utf-8") == "nouveau\n"
    assert all((download_sandbox.raw_dir / name).exists() for name in EXPECTED_RAW_FILES)
    assert not (download_sandbox.raw_dir / "LISEZMOI.txt").exists()
    assert sorted(p.name for p in download_sandbox.competition_dir.iterdir()) == ["LISEZMOI.txt"]


def test_telechargement_relance_si_un_fichier_manque(
    download_sandbox: DownloadSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Jeu incomplet après un premier téléchargement : relance complète, malgré ses restes.

    Le premier téléchargement a laissé un fichier non CSV dans le dossier de la compétition :
    kagglehub refuse un dossier non vide sans force_download, d'où une relance forcée.
    """
    (download_sandbox.raw_dir / "application_train.csv").write_text("SK_ID_CURR\n1\n", encoding="utf-8")
    download_sandbox.competition_dir.mkdir()
    (download_sandbox.competition_dir / "LISEZMOI.txt").write_text("reste\n", encoding="utf-8")
    fake = _install_fake(monkeypatch, _write_all)

    download_sandbox.downloader.download()

    assert [call["force"] for call in fake.calls] == [True]
    assert all((download_sandbox.raw_dir / name).exists() for name in EXPECTED_RAW_FILES)


def test_telechargement_incomplet_nomme_les_fichiers_manquants(
    download_sandbox: DownloadSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Archive incomplète : erreur explicite qui nomme les fichiers absents, au lieu d'un échec tardif."""

    def write_two(output_dir: Path) -> None:
        """Simule une archive tronquée : deux fichiers sur neuf."""
        (output_dir / "application_train.csv").write_text("SK_ID_CURR\n", encoding="utf-8")
        (output_dir / "bureau.csv").write_text("SK_ID_CURR\n", encoding="utf-8")

    _install_fake(monkeypatch, write_two)

    with pytest.raises(FileNotFoundError, match="7 fichier") as excinfo:
        download_sandbox.downloader.download()
    assert "bureau_balance.csv" in str(excinfo.value)
    assert "application_train.csv" not in str(excinfo.value)


def test_telechargement_403_explique_l_acceptation_du_reglement(
    download_sandbox: DownloadSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refus 403 : PermissionError explicite pointant vers le règlement, sans trace HTTP chaînée."""
    _install_fake(monkeypatch, _raise(_http_error(403)))

    with pytest.raises(PermissionError, match=rf"403.*competitions/{COMPETITION}/rules") as excinfo:
        download_sandbox.downloader.download()

    assert excinfo.value.__cause__ is None and excinfo.value.__suppress_context__
    assert not (download_sandbox.raw_dir / "application_train.csv").exists()


@pytest.mark.parametrize("status_code", [401, None], ids=["401", "sans_reponse"])
def test_telechargement_propage_les_autres_erreurs_http(
    download_sandbox: DownloadSandbox, monkeypatch: pytest.MonkeyPatch, status_code: int | None
) -> None:
    """Toute autre erreur HTTP (ou sans réponse) est propagée telle quelle."""
    error = _http_error(status_code)
    _install_fake(monkeypatch, _raise(error))

    with pytest.raises(KaggleApiHTTPError, match="erreur") as excinfo:
        download_sandbox.downloader.download()

    assert excinfo.value is error


def test_separation_du_holdout_reproductible_disjointe_et_stratifiee() -> None:
    """1 000 demandes, 8 % de défauts : même résultat à chaque appel, parties disjointes, 20 % en
    holdout, taux de défaut conservé dans les deux parties (stratification)."""
    ids = pd.Series(np.arange(100_000, 101_000))
    target = pd.Series((np.arange(1_000) % 25 < 2).astype(int))
    dev, holdout = HoldoutSplitter().split(ids, target)
    dev_again, holdout_again = HoldoutSplitter().split(ids, target)

    assert np.array_equal(holdout, holdout_again) and np.array_equal(dev, dev_again)
    assert len(np.intersect1d(dev, holdout)) == 0 and len(dev) + len(holdout) == 1_000
    assert len(holdout) == 200
    rate = target.set_axis(ids)
    assert rate[holdout].mean() == rate[dev].mean() == 0.08


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param(lambda part: part, True, id="identique"),
        pytest.param(
            lambda part: part.mask(part.index == part.index[0], 1 - part), False, id="cible_modifiee"
        ),
        pytest.param(lambda part: part.iloc[::-1], False, id="ordre_inverse"),
        pytest.param(lambda part: part.iloc[1:], False, id="une_demande_en_moins"),
    ],
)
def test_partie_developpement_reconnue_seulement_a_l_identique(
    change: Callable[[pd.Series], pd.Series], expected: bool
) -> None:
    """Découpage rejoué sur le fichier brut, dans son ordre : la partie développement n'est
    reconnue qu'avec les mêmes demandes, dans le même ordre, et la même cible."""
    ids = pd.Series(np.random.default_rng(0).permutation(np.arange(100_000, 101_000)))
    target = pd.Series((np.arange(1_000) % 25 < 2).astype(int))
    development_ids, _ = HoldoutSplitter().split(ids, target)
    development = target.set_axis(ids).loc[development_ids]

    assert HoldoutSplitter().is_development_part(ids, target, change(development)) is expected


def test_fichier_de_developpement_reconnu_par_son_empreinte_et_son_contenu(tmp_path: Path) -> None:
    """Refus d'un bon contenu sous une autre empreinte, et d'un autre contenu sous la bonne."""
    ids = pd.Series(np.arange(100_000, 101_000))
    target = pd.Series((np.arange(1_000) % 25 < 2).astype(int))
    development_ids, _ = HoldoutSplitter().split(ids, target)
    path = tmp_path / "train.parquet"
    development = target.set_axis(ids).loc[development_ids].to_frame("TARGET")
    development.to_parquet(path)
    training_version = FileFingerprint.of(path)

    assert HoldoutSplitter().is_development_file(ids, target, path, training_version)
    assert not HoldoutSplitter().is_development_file(ids, target, path, "0" * FileFingerprint.LENGTH)

    # Fichier de la version, mais dans un autre ordre : ce n'est pas la partie développement
    development.iloc[::-1].to_parquet(path)
    assert not HoldoutSplitter().is_development_file(ids, target, path, FileFingerprint.of(path))


def _payments(rows: list[tuple]) -> pd.DataFrame:
    """Table installments_payments minimale : une ligne par paiement."""
    columns = [
        "SK_ID_CURR",
        "SK_ID_PREV",
        "NUM_INSTALMENT_VERSION",
        "NUM_INSTALMENT_NUMBER",
        "DAYS_INSTALMENT",
        "AMT_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "AMT_PAYMENT",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_statut_des_echeances_couvre_chaque_cas() -> None:
    """À temps, en retard, partielle, sans paiement, non échue ; agrégats sur les échéances échues."""
    payments = _payments(
        [
            # échéance 1 : payée en deux fois, à temps ; en flottants, 0.1 + 0.7 < 0.8 (écart d'arrondi)
            (1, 10, 1, 1, -100, 0.8, -105, 0.1),
            (1, 10, 1, 1, -100, 0.8, -101, 0.7),
            # échéance 2 : payée intégralement, en retard
            (1, 10, 1, 2, -70, 50.0, -60, 50.0),
            # échéance 3 : payée à moitié
            (1, 10, 1, 3, -40, 50.0, -40, 25.0),
            # échéance 4 : aucun paiement enregistré
            (1, 10, 1, 4, -10, 50.0, np.nan, np.nan),
            # échéance 5 : due après la demande
            (1, 10, 1, 5, 20, 50.0, np.nan, np.nan),
        ]
    )
    status = TableFeatures.instalment_status(payments).sort_values("due_day")["status"].tolist()
    assert status == ["a_temps", "en_retard", "partielle", "sans_paiement", "non_echue"]

    # Agrégats : calculés sur les 4 échéances échues, chacune dans une seule part
    agg = TableFeatures.installments(payments).loc[1]
    assert agg["INST_COUNT"] == 4
    assert agg["INST_LATE_SHARE"] == agg["INST_PARTIAL_SHARE"] == 0.25
    assert agg["INST_UNPAID_COUNT"] == 1
    assert agg["INST_DAYS_LATE_MAX"] == 10


def test_telechargeur_sans_secret_dans_sa_representation(tmp_path: Path) -> None:
    """La fonction d'authentification (méthode liée à l'environnement) n'apparaît pas dans le repr."""
    environment = ProjectEnvironment({"KAGGLE_API_TOKEN": "KGAT_secret"})
    downloader = KaggleDownloader(raw_dir=tmp_path, authenticate=environment.setup_kaggle_auth)
    assert "KGAT_secret" not in repr(downloader)
