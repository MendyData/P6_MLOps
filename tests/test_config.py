"""Tests de l'environnement du projet : fichier .env, coûts, URI de suivi MLflow, Kaggle.

La résolution reçoit l'environnement en paramètre : les tests ne dépendent donc ni du .env
du projet ni des variables de la session.
Exécution depuis la racine du projet : uv run pytest tests/test_config.py
"""

from pathlib import Path

import pytest

from src.config import DEFAULT_MLFLOW_TRACKING_URI, ProjectEnvironment


def test_uri_de_suivi() -> None:
    """Serveur local par défaut ; MLFLOW_TRACKING_URI l'emporte (CI) ; une valeur vide est ignorée."""
    assert ProjectEnvironment({}).tracking_uri() == DEFAULT_MLFLOW_TRACKING_URI
    environ = {"MLFLOW_TRACKING_URI": "http://mlflow.example:8080"}
    assert ProjectEnvironment(environ).tracking_uri() == "http://mlflow.example:8080"
    assert ProjectEnvironment({"MLFLOW_TRACKING_URI": "  "}).tracking_uri() == DEFAULT_MLFLOW_TRACKING_URI


def test_fichier_env_sans_les_variables_du_serveur(tmp_path: Path) -> None:
    """Les secrets du serveur MLflow n'entrent jamais dans l'environnement des notebooks.

    Comme python-dotenv par défaut, une variable déjà définie n'est pas écrasée ; sans .env
    (CI), rien n'est chargé et rien n'échoue.
    """
    env_file = tmp_path / ".env"
    env_file.write_text(
        "COST_FN=12\nMLFLOW_BACKEND_STORE_URI=postgresql://u:secret@h:5432/d\n", encoding="utf-8"
    )
    environ: dict[str, str] = {}
    ProjectEnvironment(environ).load_env_file(env_file)
    assert environ == {"COST_FN": "12"}

    environ = {"COST_FN": "20"}
    ProjectEnvironment(environ).load_env_file(env_file)
    assert environ == {"COST_FN": "20"}

    environ = {}
    ProjectEnvironment(environ).load_env_file(tmp_path / "absent.env")
    assert environ == {}


def test_cout_par_defaut_et_lecture() -> None:
    """Absent ou vide : valeur par défaut ; sinon la valeur lue."""
    assert ProjectEnvironment({}).read_cost("COST_FN", 10.0) == 10.0
    assert ProjectEnvironment({"COST_FN": " "}).read_cost("COST_FN", 10.0) == 10.0
    assert ProjectEnvironment({"COST_FN": "20"}).read_cost("COST_FN", 10.0) == 20.0


@pytest.mark.parametrize("raw", ["dix", "0", "nan"])
def test_cout_invalide_refuse(raw: str) -> None:
    """Non numérique, nul ou non fini : erreur explicite qui nomme la variable, au lieu de fausser
    en silence tous les coûts, seuils et comparaisons de modèles."""
    with pytest.raises(ValueError, match="COST_FN"):
        ProjectEnvironment({"COST_FN": raw}).read_cost("COST_FN", 10.0)


@pytest.mark.parametrize(
    ("environ", "key", "expected"),
    [
        # Un KAGGLE_API_TOKEN déjà présent n'est jamais remplacé par kaggle.json
        pytest.param(
            {"KAGGLE_API_TOKEN": "KGAT_existant"},
            "KGAT_fichier",
            {"KAGGLE_API_TOKEN": "KGAT_existant"},
            id="token_deja_defini",
        ),
        pytest.param({}, "KGAT_abc", {"KAGGLE_API_TOKEN": "KGAT_abc"}, id="token_kgat_copie"),
        # Une ancienne clé reste dans le fichier : copiée, elle serait envoyée comme un token
        pytest.param({}, "ancienne", {}, id="ancienne_cle_ignoree"),
    ],
)
def test_token_kaggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environ: dict[str, str],
    key: str,
    expected: dict[str, str],
) -> None:
    """Seul un token KGAT_ de ~/.kaggle/kaggle.json est rendu disponible à kagglehub."""
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "kaggle.json").write_text(f'{{"key": "{key}"}}', encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    environ = dict(environ)
    ProjectEnvironment(environ).setup_kaggle_auth()
    assert environ == expected


def test_aucun_secret_dans_la_representation() -> None:
    """Le repr (traces d'erreur, sorties de notebook, diffs pytest) n'affiche pas l'environnement."""
    environ = {"KAGGLE_API_TOKEN": "KGAT_secret", "MLFLOW_TRACKING_URI": "http://u:motdepasse@h"}
    environment = ProjectEnvironment(environ)
    assert "KGAT_secret" not in repr(environment) and "motdepasse" not in repr(environment)
    assert environment != ProjectEnvironment(dict(environ))  # égalité par identité, sans comparer
    hash(environment)  # hachable malgré le dictionnaire mutable qu'il porte
