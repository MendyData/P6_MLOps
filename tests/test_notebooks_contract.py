"""Contrat méthodologique des notebooks 03 et 04 : le jeu d'évaluation final reste protégé.

Nature du contrôle : heuristique statique. Le code des cellules est analysé par l'arbre
syntaxique Python (module ast), sans exécuter les notebooks et sans lire leurs sorties ; les
commentaires et le contenu des chaînes ne comptent donc jamais comme du code. Ce contrôle
détecte les écarts de protocole les plus courants, mais il ne remplace pas la revue du
protocole : un alias de variable, un appel indirect ou une fonction importée peuvent lui
échapper.

Jeu d'évaluation : holdout en exécution complète, jeu de substitution en mode de contrôle.
Il est repéré par les noms ``holdout``, ``y_holdout``, ``X_holdout`` et par l'attribut
``.evaluation`` (par exemple ``DATA.evaluation``).

Règles du notebook 03 (modélisation) :
- R1 : le jeu d'évaluation n'apparaît qu'après la fixation de ``BEST_PARAMS`` et du seuil ;
- R2 : ``THRESHOLD`` est affecté une seule fois, par ``BusinessCost().best_threshold(...)`` appliqué à des
  prédictions out-of-fold (attribut ``.oof``) ;
- R3 : ``best_threshold`` n'est jamais appelé sur le jeu d'évaluation (règle commune aux
  deux notebooks) ;
- R4 : aucun entraînement (``fit``, ``PipelineFitting.fit``, ``CrossValidation.out_of_fold``...) ne suit le
  premier accès au jeu d'évaluation ni ne l'utilise.

Règles du notebook 04 (registre et serving) :
- R3 (commune) ;
- R5 : aucun entraînement ni choix de seuil (``best_threshold``, ``fit``, ``out_of_fold``...), ni
  import des classes qui les portent (``BusinessCost``, ``PipelineFitting``, ``CrossValidation``) ;
- R6 : ``THRESHOLD`` est lu depuis le run final ou la version enregistrée
  (``final_run["params.threshold"]`` ou ``tags["threshold"]``), jamais recalculé ;
- R7 : la promotion passe par ``ModelRegistryManager.promote`` ; aucun appel direct à
  ``set_registered_model_alias`` avec l'alias champion ;
- R8 : le run retenu est rapproché de la version actuelle du notebook 03 : instruction de
  premier niveau ``RunProvenance.require_same_notebook(final_run["tags.notebook_sha"], ...)``,
  avant tout enregistrement (``register_run_model``, ``register_model``) ;
- R9 : chaque tag lu par la garde de promotion (mesures, coûts, données, état du code et du
  notebook, écart-type du coût et effectifs) est nommé par une chaîne littérale du notebook :
  une version enregistrée sans l'un d'eux serait toujours refusée.

Chaque règle est une fonction qui renvoie la liste des violations ; elle est appliquée aux
vrais notebooks et à des notebooks synthétiques qui la violent volontairement.
"""

import ast
from collections.abc import Callable, Iterator
from pathlib import Path

import nbformat
import pytest
from nbformat.notebooknode import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from src.config import PROJ_ROOT
from src.modeling.registry import COST_SD_TAG, COUNT_TAGS, REQUIRED_TAGS
from src.tracking import CODE_MODIFIED_TAG, NOTEBOOK_COMMITTED_TAG

NOTEBOOK_03 = PROJ_ROOT / "notebooks" / "03_modelisation.ipynb"
NOTEBOOK_04 = PROJ_ROOT / "notebooks" / "04_registry_serving.ipynb"

# Noms de variables et attribut qui désignent le jeu d'évaluation final
EVALUATION_NAMES = frozenset({"holdout", "y_holdout", "X_holdout"})
EVALUATION_ATTRIBUTE = "evaluation"
# Méthode de choix du seuil (BusinessCost.best_threshold) et attribut des prédictions out-of-fold
THRESHOLD_SEARCH = "best_threshold"
OOF_ATTRIBUTE = "oof"
# Appels qui ajustent un modèle ou une transformation (PipelineFitting.fit compris :
# le nom de méthode suffit ; CrossValidation.out_of_fold ajuste un pipeline par pli)
TRAINING_CALLS = frozenset({"fit", "cross_validate", "out_of_fold", "fit_transform", "partial_fit"})
# Appels interdits dans le notebook 04 : entraînement et choix du seuil
FORBIDDEN_IN_04 = TRAINING_CALLS | {THRESHOLD_SEARCH}
# Imports interdits dans le notebook 04 : ces appels et les classes de src.modeling.train qui
# les portent
FORBIDDEN_IMPORTS_IN_04 = FORBIDDEN_IN_04 | {"BusinessCost", "PipelineFitting", "CrossValidation"}
# Clés sous lesquelles le notebook 03 enregistre le seuil (paramètre du run, tag de version)
THRESHOLD_KEYS = frozenset({"params.threshold", "threshold"})
CHAMPION_NAMES = frozenset({"CHAMPION_ALIAS"})
# Contrôle de provenance du run (R8) : méthode, classe, tag lu ; enregistrements qu'il précède
NOTEBOOK_CHECK = "require_same_notebook"
PROVENANCE_CLASS = "RunProvenance"
RUN_NOTEBOOK_TAG = "tags.notebook_sha"
REGISTRATIONS = frozenset({"register_run_model", "register_model"})
CHAMPION_VALUE = "champion"
# Tags lus par la garde de promotion (R9), repris des constantes du registre et de la provenance
GUARD_INPUT_TAGS = (*REQUIRED_TAGS, CODE_MODIFIED_TAG, NOTEBOOK_COMMITTED_TAG, COST_SD_TAG, *COUNT_TAGS)

Cells = list[ast.Module]
Rule = Callable[[Cells], list[str]]


class NotebookCode:
    """Lecture du code des cellules d'un notebook sous forme d'arbres syntaxiques."""

    @staticmethod
    def neutralize_magics(source: str) -> str:
        """Remplace les commandes magiques et shell d'IPython par ``pass``.

        L'indentation et le nombre de lignes sont conservés ; la première ligne d'une magie
        de cellule (``%%time`` par exemple) est retirée, le reste étant du Python.
        """
        lines = source.splitlines()
        if lines and lines[0].lstrip().startswith("%%"):
            lines[0] = ""
        neutral = []
        for line in lines:
            stripped = line.lstrip()
            if stripped.startswith(("%", "!")):
                neutral.append(line[: len(line) - len(stripped)] + "pass")
            else:
                neutral.append(line)
        return "\n".join(neutral)

    @classmethod
    def parse(cls, source: str, position: int) -> ast.Module:
        """Arbre syntaxique d'une cellule ; une cellule illisible fait échouer le contrôle."""
        try:
            return ast.parse(cls.neutralize_magics(source))
        except SyntaxError as error:
            pytest.fail(f"Cellule de code {position} illisible, contrôle impossible : {error}")

    @classmethod
    def cells(cls, notebook: NotebookNode) -> Cells:
        """Arbres syntaxiques des cellules de code, dans l'ordre du notebook."""
        sources = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
        return [cls.parse(source, position) for position, source in enumerate(sources)]

    @classmethod
    def read(cls, path: Path) -> Cells:
        """Arbres syntaxiques des cellules de code d'un fichier notebook."""
        return cls.cells(nbformat.read(path, as_version=4))


class CodeQuery:
    """Requêtes élémentaires sur l'arbre syntaxique d'une cellule ou d'une expression."""

    @staticmethod
    def call_name(call: ast.Call) -> str | None:
        """Nom de la fonction appelée : ``f(...)`` -> f, ``objet.methode(...)`` -> methode."""
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return None

    @classmethod
    def calls(cls, node: ast.AST) -> Iterator[tuple[str, ast.Call]]:
        """Appels contenus dans un nœud, avec le nom de la fonction appelée."""
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                name = cls.call_name(child)
                if name is not None:
                    yield name, child

    @staticmethod
    def uses_evaluation(node: ast.AST) -> bool:
        """Le nœud lit ou écrit le jeu d'évaluation (nom réservé ou attribut ``.evaluation``)."""
        return any(
            (isinstance(child, ast.Name) and child.id in EVALUATION_NAMES)
            or (isinstance(child, ast.Attribute) and child.attr == EVALUATION_ATTRIBUTE)
            for child in ast.walk(node)
        )

    @staticmethod
    def target_names(target: ast.expr) -> set[str]:
        """Noms affectés par une cible, y compris dans un dépaquetage ``a, b = ...``."""
        return {child.id for child in ast.walk(target) if isinstance(child, ast.Name)}

    @classmethod
    def assignments(cls, cells: Cells, name: str) -> list[tuple[int, ast.stmt]]:
        """Affectations d'un nom (``=``, ``: type =``, ``+=``, boucle ``for``), par cellule."""
        found = []
        for position, cell in enumerate(cells):
            for node in ast.walk(cell):
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, ast.AnnAssign | ast.AugAssign | ast.For):
                    targets = [node.target]
                else:
                    continue
                if any(name in cls.target_names(target) for target in targets):
                    found.append((position, node))
        return found

    @staticmethod
    def value(statement: ast.stmt) -> ast.AST:
        """Partie droite d'une affectation (itérable pour une boucle ``for``)."""
        if isinstance(statement, ast.For):
            return statement.iter
        value = getattr(statement, "value", None)
        return value if value is not None else statement

    @classmethod
    def first_evaluation_cell(cls, cells: Cells) -> int | None:
        """Position de la première cellule qui utilise le jeu d'évaluation, ou None."""
        return next((i for i, cell in enumerate(cells) if cls.uses_evaluation(cell)), None)

    @staticmethod
    def string_constants(node: ast.AST) -> set[str]:
        """Chaînes littérales contenues dans un nœud."""
        return {
            child.value
            for child in ast.walk(node)
            if isinstance(child, ast.Constant) and isinstance(child.value, str)
        }


class ProtocolRules:
    """Règles du contrat ; chacune renvoie la liste des violations (vide si respectée)."""

    @staticmethod
    def is_oof_threshold(statement: ast.stmt) -> bool:
        """Affectation dont la valeur est ``best_threshold(...)`` sur des prédictions ``.oof``."""
        value = CodeQuery.value(statement)
        if not isinstance(value, ast.Call) or CodeQuery.call_name(value) != THRESHOLD_SEARCH:
            return False
        arguments = [*value.args, *(keyword.value for keyword in value.keywords)]
        reads_oof = any(
            isinstance(child, ast.Attribute) and child.attr == OOF_ATTRIBUTE
            for argument in arguments
            for child in ast.walk(argument)
        )
        return reads_oof and not CodeQuery.uses_evaluation(value)

    @classmethod
    def evaluation_after_freeze(cls, cells: Cells) -> list[str]:
        """R1 : le jeu d'évaluation n'apparaît qu'après BEST_PARAMS et le seuil OOF."""
        violations = []
        params = CodeQuery.assignments(cells, "BEST_PARAMS")
        thresholds = [p for p, s in CodeQuery.assignments(cells, "THRESHOLD") if cls.is_oof_threshold(s)]
        first_access = CodeQuery.first_evaluation_cell(cells)
        if not params:
            violations.append("BEST_PARAMS n'est jamais fixé")
        if not thresholds:
            violations.append("THRESHOLD n'est jamais fixé par best_threshold sur des prédictions .oof")
        if first_access is None:
            violations.append("le jeu d'évaluation n'est jamais utilisé : évaluation finale absente")
        if violations:
            return violations
        frozen = max(params[0][0], thresholds[0])
        if first_access <= frozen:
            violations.append(
                f"jeu d'évaluation utilisé cellule {first_access}, avant ou pendant la fixation "
                f"des hyperparamètres (cellule {params[0][0]}) et du seuil (cellule {thresholds[0]})"
            )
        return violations

    @classmethod
    def threshold_from_oof(cls, cells: Cells) -> list[str]:
        """R2 : THRESHOLD est affecté une seule fois, par best_threshold sur des prédictions OOF."""
        assignments = CodeQuery.assignments(cells, "THRESHOLD")
        if not assignments:
            return ["THRESHOLD n'est jamais affecté"]
        violations = [
            f"cellule {position} : THRESHOLD affecté sans best_threshold(..., *.oof) "
            f"(ligne {statement.lineno} de la cellule)"
            for position, statement in assignments
            if not cls.is_oof_threshold(statement)
        ]
        if len(assignments) > 1:
            positions = [position for position, _ in assignments]
            violations.append(f"THRESHOLD affecté {len(assignments)} fois (cellules {positions})")
        return violations

    @staticmethod
    def no_threshold_search_on_evaluation(cells: Cells) -> list[str]:
        """R3 : best_threshold n'est jamais appelé sur le jeu d'évaluation."""
        return [
            f"cellule {position} : best_threshold appliqué au jeu d'évaluation"
            for position, cell in enumerate(cells)
            for name, call in CodeQuery.calls(cell)
            if name == THRESHOLD_SEARCH and CodeQuery.uses_evaluation(call)
        ]

    @staticmethod
    def no_training_after_evaluation(cells: Cells) -> list[str]:
        """R4 : aucun ajustement après le premier accès au jeu d'évaluation, ni sur celui-ci."""
        first_access = CodeQuery.first_evaluation_cell(cells)
        violations = []
        for position, cell in enumerate(cells):
            for name, call in CodeQuery.calls(cell):
                if name not in TRAINING_CALLS:
                    continue
                if CodeQuery.uses_evaluation(call):
                    violations.append(f"cellule {position} : {name} appliqué au jeu d'évaluation")
                elif first_access is not None and position >= first_access:
                    violations.append(
                        f"cellule {position} : {name} après le premier accès au jeu d'évaluation "
                        f"(cellule {first_access})"
                    )
        return violations

    @staticmethod
    def no_refit_nor_threshold_search(cells: Cells) -> list[str]:
        """R5 : le notebook 04 n'ajuste aucun modèle et ne rechoisit pas le seuil."""
        violations = [
            f"cellule {position} : appel interdit {name}(...)"
            for position, cell in enumerate(cells)
            for name, _ in CodeQuery.calls(cell)
            if name in FORBIDDEN_IN_04
        ]
        for position, cell in enumerate(cells):
            for node in ast.walk(cell):
                if isinstance(node, ast.ImportFrom | ast.Import):
                    imported = {alias.name.rsplit(".", 1)[-1] for alias in node.names}
                    violations.extend(
                        f"cellule {position} : import interdit de {name}"
                        for name in sorted(imported & FORBIDDEN_IMPORTS_IN_04)
                    )
        return violations

    @staticmethod
    def threshold_read_from_registry(cells: Cells) -> list[str]:
        """R6 : THRESHOLD est lu depuis le run final ou la version enregistrée, sans calcul."""
        assignments = CodeQuery.assignments(cells, "THRESHOLD")
        if not assignments:
            return ["THRESHOLD n'est jamais lu depuis le run final ou le registre"]
        violations = []
        for position, statement in assignments:
            value = CodeQuery.value(statement)
            keys = {
                key
                for child in ast.walk(value)
                if isinstance(child, ast.Subscript)
                for key in CodeQuery.string_constants(child.slice)
            }
            if not keys & THRESHOLD_KEYS:
                violations.append(
                    f"cellule {position} : THRESHOLD ne provient pas de params.threshold ni du tag threshold"
                )
            if CodeQuery.uses_evaluation(value) or any(
                name == THRESHOLD_SEARCH for name, _ in CodeQuery.calls(value)
            ):
                violations.append(f"cellule {position} : THRESHOLD recalculé au lieu d'être lu")
        return violations

    @staticmethod
    def champion_via_manager(cells: Cells) -> list[str]:
        """R7 : la promotion passe par ModelRegistryManager.promote, jamais par l'alias direct."""
        violations = []
        calls = [
            (position, name, call)
            for position, cell in enumerate(cells)
            for name, call in CodeQuery.calls(cell)
        ]
        for position, name, call in calls:
            if name != "set_registered_model_alias":
                continue
            arguments = [*call.args, *(keyword.value for keyword in call.keywords)]
            names = {n for argument in arguments for n in CodeQuery.target_names(argument)}
            strings = {s for argument in arguments for s in CodeQuery.string_constants(argument)}
            if names & CHAMPION_NAMES or CHAMPION_VALUE in strings:
                violations.append(f"cellule {position} : alias champion posé directement")
        if not any(name == "ModelRegistryManager" for _, name, _ in calls):
            violations.append("ModelRegistryManager n'est jamais instancié")
        if not any(name == "promote" for _, name, _ in calls):
            violations.append("aucune promotion par le gestionnaire du registre (promote)")
        return violations

    @staticmethod
    def is_run_provenance_check(statement: ast.stmt) -> bool:
        """Instruction ``RunProvenance.require_same_notebook(...)`` qui lit le tag notebook_sha.

        Seule une instruction de premier niveau de la cellule compte : placé dans un if, un try
        ou une fonction, l'appel n'est pas garanti. Appelé sur un autre objet, ou sans le tag
        du run en argument, il ne contrôle pas la provenance du run.
        """
        if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)):
            return False
        function = statement.value.func
        return (
            isinstance(function, ast.Attribute)
            and function.attr == NOTEBOOK_CHECK
            and isinstance(function.value, ast.Name)
            and function.value.id == PROVENANCE_CLASS
            and RUN_NOTEBOOK_TAG in CodeQuery.string_constants(statement.value)
        )

    @classmethod
    def run_matches_current_notebook(cls, cells: Cells) -> list[str]:
        """R8 : le run est rapproché du notebook 03 actuel avant tout enregistrement.

        Limite de l'analyse statique : un enregistrement appelé par un alias
        (``reg = manager.register_run_model``) n'est pas repéré.
        """
        checks = [
            (position, statement.lineno)
            for position, cell in enumerate(cells)
            for statement in cell.body
            if cls.is_run_provenance_check(statement)
        ]
        if not checks:
            return ["le run n'est jamais rapproché du notebook 03 actuel (require_same_notebook)"]
        return [
            f"cellule {position} : enregistrement avant le contrôle de provenance du run"
            for position, cell in enumerate(cells)
            for name, call in CodeQuery.calls(cell)
            if name in REGISTRATIONS and (position, call.lineno) < checks[0]
        ]

    @staticmethod
    def guard_tags_written(cells: Cells) -> list[str]:
        """R9 : chaque tag lu par la garde est nommé par une chaîne littérale du notebook.

        Limite de l'analyse statique : la présence de la clé est vérifiée, pas sa valeur ni
        son passage effectif à ``register_run_model`` (vérifiés par la garde elle-même, qui
        refuse une version sans ces tags).
        """
        written = set().union(*(CodeQuery.string_constants(cell) for cell in cells))
        return [
            f"tag lu par la garde jamais écrit dans le notebook 04 : {tag}"
            for tag in GUARD_INPUT_TAGS
            if tag not in written
        ]


RULES_03: dict[str, Rule] = {
    "R1 évaluation après fixation": ProtocolRules.evaluation_after_freeze,
    "R2 seuil OOF unique": ProtocolRules.threshold_from_oof,
    "R3 pas de seuil sur l'évaluation": ProtocolRules.no_threshold_search_on_evaluation,
    "R4 pas d'entraînement après l'évaluation": ProtocolRules.no_training_after_evaluation,
}
RULES_04: dict[str, Rule] = {
    "R3 pas de seuil sur l'évaluation": ProtocolRules.no_threshold_search_on_evaluation,
    "R5 ni ajustement ni choix de seuil": ProtocolRules.no_refit_nor_threshold_search,
    "R6 seuil lu dans le registre": ProtocolRules.threshold_read_from_registry,
    "R7 promotion par le gestionnaire": ProtocolRules.champion_via_manager,
    "R8 run du notebook 03 actuel": ProtocolRules.run_matches_current_notebook,
    "R9 tags de la garde écrits": ProtocolRules.guard_tags_written,
}


def synthetic(*sources: str) -> Cells:
    """Notebook synthétique en mémoire, lu par le même chemin que les vrais notebooks."""
    cells = [new_markdown_cell("# Notebook synthétique")]
    cells += [new_code_cell(source) for source in sources]
    return NotebookCode.cells(new_notebook(cells=cells))


def version_tags_source(tags: tuple[str, ...]) -> str:
    """Code d'une cellule qui construit les tags de version avec les clés données."""
    return "tags = {" + ", ".join(f"'{tag}': '1'" for tag in tags) + "}"


# Notebooks synthétiques conformes, base des variantes fautives
VALID_03 = (
    "DATA = loader.load()\nBEST_PARAMS = {'num_leaves': 31}",
    "THRESHOLD, cost = BusinessCost().best_threshold(y, best_cv.oof)",
    "final = PipelineFitting.fit(pipeline, X, y)",
    "holdout = DATA.evaluation.drop(columns='TARGET')\n"
    "metrics = ScoreEvaluator().evaluate(y_holdout, p, THRESHOLD)",
)
VALID_04 = (
    "manager = ModelRegistryManager(client, MODEL_NAME)",
    "THRESHOLD = float(final_run['params.threshold'])",
    version_tags_source(GUARD_INPUT_TAGS) + "\n"
    "RunProvenance.require_same_notebook(final_run['tags.notebook_sha'], NOTEBOOK_03)\n"
    "version, created = manager.register_run_model(RUN_ID, MODEL_URI, tags=tags)",
    "holdout = data.evaluation.drop(columns='TARGET')\noutput = registered.predict(holdout)",
    "manager.promote(version.version, guard=PromotionGuard())",
)


# Vrais notebooks


def test_notebooks_du_contrat_presents() -> None:
    """Les notebooks contrôlés existent : un renommage fait échouer le contrôle au lieu de l'ignorer."""
    absent = [path.name for path in (NOTEBOOK_03, NOTEBOOK_04) if not path.exists()]
    assert absent == [], f"notebooks du contrat introuvables : {absent}"


@pytest.mark.parametrize("rule", RULES_03.values(), ids=RULES_03.keys())
def test_notebook_03_respecte_le_contrat(rule: Rule) -> None:
    """Le notebook 03 respecte chaque règle du protocole."""
    assert rule(NotebookCode.read(NOTEBOOK_03)) == []


@pytest.mark.parametrize("rule", RULES_04.values(), ids=RULES_04.keys())
def test_notebook_04_respecte_le_contrat(rule: Rule) -> None:
    """Le notebook 04 respecte chaque règle du protocole."""
    assert rule(NotebookCode.read(NOTEBOOK_04)) == []


# Témoins positifs : les notebooks synthétiques de base sont conformes


@pytest.mark.parametrize(("rules", "sources"), [(RULES_03, VALID_03), (RULES_04, VALID_04)], ids=["03", "04"])
def test_notebooks_synthetiques_conformes_acceptes(rules: dict[str, Rule], sources: tuple[str, ...]) -> None:
    """Sans violation, aucune règle ne signale d'écart (pas de faux positif de construction)."""
    cells = synthetic(*sources)
    assert {name: rule(cells) for name, rule in rules.items()} == {name: [] for name in rules}


# Lecture du code : commentaires, chaînes et commandes magiques


def test_commentaire_citant_le_holdout_ignore() -> None:
    """Un commentaire qui cite le holdout avant la fixation du seuil n'est pas un accès."""
    cells = synthetic("# le holdout reste fermé ici\n" + VALID_03[0], *VALID_03[1:])
    assert ProtocolRules.evaluation_after_freeze(cells) == []


def test_diese_dans_une_chaine_ne_masque_pas_l_acces() -> None:
    """Un « # » dans une chaîne ne coupe pas la ligne : l'accès qui suit reste détecté."""
    cells = synthetic(VALID_03[0], "print('# étape'); holdout = DATA.evaluation", *VALID_03[1:])
    assert ProtocolRules.evaluation_after_freeze(cells) != []


def test_commandes_magiques_tolerees() -> None:
    """Les commandes magiques et shell d'IPython ne bloquent pas l'analyse."""
    cells = synthetic("%%time\n%matplotlib inline\n!pip list\nif True:\n    %time x = 1", *VALID_03)
    assert ProtocolRules.evaluation_after_freeze(cells) == []


def test_cellule_illisible_fait_echouer_le_controle() -> None:
    """Une cellule qui n'est pas du Python valide fait échouer explicitement le contrôle."""
    with pytest.raises(pytest.fail.Exception, match="illisible"):
        synthetic("def incomplet(:")


# Tests négatifs : notebook 03


@pytest.mark.parametrize(
    ("rule", "sources", "message"),
    [
        pytest.param(
            ProtocolRules.evaluation_after_freeze,
            (VALID_03[0], VALID_03[3], VALID_03[1]),
            "avant ou pendant",
            id="holdout_avant_le_seuil",
        ),
        pytest.param(
            ProtocolRules.evaluation_after_freeze,
            (VALID_03[1], VALID_03[3]),
            "BEST_PARAMS",
            id="hyperparametres_jamais_fixes",
        ),
        pytest.param(
            ProtocolRules.evaluation_after_freeze,
            VALID_03[:3],
            "jamais utilisé",
            id="evaluation_absente",
        ),
        pytest.param(
            ProtocolRules.threshold_from_oof,
            (*VALID_03, "THRESHOLD, cost = BusinessCost().best_threshold(y_holdout, holdout_proba)"),
            "sans best_threshold",
            id="seuil_choisi_sur_le_holdout",
        ),
        pytest.param(
            ProtocolRules.no_threshold_search_on_evaluation,
            (*VALID_03, "t, c = BusinessCost().best_threshold(y_holdout, holdout_proba)"),
            "best_threshold appliqué",
            id="recherche_de_seuil_sur_le_holdout",
        ),
        pytest.param(
            ProtocolRules.threshold_from_oof,
            (VALID_03[0], "THRESHOLD = 0.5", *VALID_03[1:]),
            "affecté 2 fois",
            id="seuil_reaffecte_avant_evaluation",
        ),
        pytest.param(
            ProtocolRules.threshold_from_oof,
            (VALID_03[0], "THRESHOLD = 0.5", VALID_03[3]),
            "sans best_threshold",
            id="seuil_fixe_a_la_main",
        ),
        pytest.param(
            ProtocolRules.no_training_after_evaluation,
            (*VALID_03, "final = PipelineFitting.fit(pipeline, X, y)"),
            "après le premier accès",
            id="entrainement_apres_evaluation",
        ),
        pytest.param(
            ProtocolRules.no_training_after_evaluation,
            (*VALID_03[:3], "model.fit(DATA.evaluation, y)"),
            "appliqué au jeu d'évaluation",
            id="entrainement_sur_evaluation",
        ),
    ],
)
def test_violation_du_notebook_03_detectee(rule: Rule, sources: tuple[str, ...], message: str) -> None:
    """Chaque règle du notebook 03 détecte un notebook synthétique qui la viole."""
    violations = rule(synthetic(*sources))
    assert any(message in violation for violation in violations), violations


# Tests négatifs : notebook 04


@pytest.mark.parametrize(
    "forbidden",
    [
        "pipeline.fit(X, y)",
        "model = PipelineFitting.fit(pipeline, X, y)",
        "result = CrossValidation.out_of_fold(pipeline, X, y, folds)",
        "t, c = BusinessCost().best_threshold(y, proba)",
        "from src.modeling.train import BusinessCost",
        "from src.modeling.train import PipelineFitting",
    ],
    ids=[
        "fit",
        "pipeline_fitting",
        "out_of_fold",
        "best_threshold",
        "import_business_cost",
        "import_fitting",
    ],
)
def test_ajustement_ou_choix_de_seuil_dans_le_04_detecte(forbidden: str) -> None:
    """R5 : tout ajustement ou choix de seuil dans le notebook 04 est signalé."""
    assert ProtocolRules.no_refit_nor_threshold_search(synthetic(*VALID_04, forbidden)) != []


@pytest.mark.parametrize(
    ("threshold", "message"),
    [
        pytest.param("THRESHOLD = 0.4", "ne provient pas", id="valeur_codee_en_dur"),
        pytest.param(
            "THRESHOLD, _ = BusinessCost().best_threshold(y_holdout, proba)",
            "recalculé",
            id="recalcule_sur_le_holdout",
        ),
    ],
)
def test_seuil_non_lu_dans_le_registre_detecte(threshold: str, message: str) -> None:
    """R6 : un seuil fixé à la main ou recalculé dans le notebook 04 est signalé."""
    violations = ProtocolRules.threshold_read_from_registry(synthetic(VALID_04[0], threshold, *VALID_04[2:]))
    assert any(message in violation for violation in violations), violations


def test_seuil_absent_du_04_detecte() -> None:
    """R6 : le notebook 04 doit lire le seuil explicitement."""
    violations = ProtocolRules.threshold_read_from_registry(synthetic(VALID_04[0], *VALID_04[2:]))
    assert violations == ["THRESHOLD n'est jamais lu depuis le run final ou le registre"]


@pytest.mark.parametrize(
    "direct_alias",
    [
        "client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version.version)",
        "client.set_registered_model_alias(MODEL_NAME, alias='champion', version='3')",
    ],
    ids=["constante", "litteral"],
)
def test_alias_champion_pose_directement_detecte(direct_alias: str) -> None:
    """R7 : poser l'alias champion sans le gestionnaire du registre est signalé."""
    violations = ProtocolRules.champion_via_manager(synthetic(*VALID_04, direct_alias))
    assert any("posé directement" in violation for violation in violations), violations


def test_promotion_absente_detectee() -> None:
    """R7 : un notebook 04 sans appel à promote ne promeut pas par le gestionnaire."""
    violations = ProtocolRules.champion_via_manager(synthetic(*VALID_04[:3]))
    assert violations == ["aucune promotion par le gestionnaire du registre (promote)"]


# Contrôle de provenance conforme et enregistrement, réutilisés par les cas de R8
CHECK = "RunProvenance.require_same_notebook(final_run['tags.notebook_sha'], NOTEBOOK_03)"
REGISTER = "version, created = manager.register_run_model(RUN_ID, MODEL_URI, tags=tags)"
NOT_CHECKED = ["le run n'est jamais rapproché du notebook 03 actuel (require_same_notebook)"]
REGISTERED_FIRST = ["cellule 0 : enregistrement avant le contrôle de provenance du run"]


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        pytest.param((REGISTER,), NOT_CHECKED, id="controle_absent"),
        pytest.param((REGISTER, CHECK), REGISTERED_FIRST, id="controle_apres_enregistrement"),
        pytest.param(
            ("manager.register_run_model(RUN_ID, MODEL_URI)\n" + CHECK,),
            REGISTERED_FIRST,
            id="controle_apres_dans_la_meme_cellule",
        ),
        pytest.param(
            ("mlflow.register_model(MODEL_URI, MODEL_NAME)", CHECK), REGISTERED_FIRST, id="register_model"
        ),
        pytest.param(
            ("manager.register_run_model(RUN_ID, MODEL_URI)", CHECK, REGISTER),
            REGISTERED_FIRST,
            id="un_enregistrement_sur_deux_avant",
        ),
        pytest.param(("if False:\n    " + CHECK, REGISTER), NOT_CHECKED, id="controle_sous_condition"),
        pytest.param(
            ("try:\n    " + CHECK + "\nexcept Exception:\n    pass", REGISTER), NOT_CHECKED, id="try"
        ),
        pytest.param(("def f():\n    " + CHECK, REGISTER), NOT_CHECKED, id="fonction_jamais_appelee"),
        pytest.param(
            ("other.require_same_notebook(final_run['tags.notebook_sha'], NOTEBOOK_03)", REGISTER),
            NOT_CHECKED,
            id="autre_objet",
        ),
        pytest.param(
            ("RunProvenance.require_same_notebook(None, NOTEBOOK_03)", REGISTER),
            NOT_CHECKED,
            id="sans_le_tag",
        ),
    ],
)
def test_run_non_rapproche_du_notebook_03_detecte(sources: tuple[str, ...], expected: list[str]) -> None:
    """R8 : enregistrer un run sans l'avoir rapproché du notebook 03 actuel est signalé."""
    assert ProtocolRules.run_matches_current_notebook(synthetic(*sources)) == expected


def test_controle_de_provenance_dans_une_cellule_anterieure_accepte() -> None:
    """R8 : le contrôle peut précéder l'enregistrement dans une cellule antérieure."""
    assert ProtocolRules.run_matches_current_notebook(synthetic(CHECK, REGISTER)) == []


@pytest.mark.parametrize("missing", GUARD_INPUT_TAGS)
def test_tag_de_la_garde_non_ecrit_detecte(missing: str) -> None:
    """R9 : un tag lu par la garde absent des tags de version est signalé, et nommé."""
    tags = tuple(tag for tag in GUARD_INPUT_TAGS if tag != missing)
    violations = ProtocolRules.guard_tags_written(synthetic(version_tags_source(tags), CHECK, REGISTER))
    assert violations == [f"tag lu par la garde jamais écrit dans le notebook 04 : {missing}"]


def test_tag_de_la_garde_cite_en_commentaire_non_compte() -> None:
    """R9 : un tag seulement cité dans un commentaire n'est pas écrit."""
    tags = tuple(tag for tag in GUARD_INPUT_TAGS if tag != COST_SD_TAG)
    source = f"# '{COST_SD_TAG}' à ajouter\n" + version_tags_source(tags)
    violations = ProtocolRules.guard_tags_written(synthetic(source, CHECK, REGISTER))
    assert violations == [f"tag lu par la garde jamais écrit dans le notebook 04 : {COST_SD_TAG}"]
