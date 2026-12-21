"""Contrat méthodologique des notebooks 01 à 04 : le jeu d'évaluation final reste protégé.

Nature du contrôle : heuristique statique. Le code des cellules est analysé par l'arbre
syntaxique Python (module ast), sans exécuter les notebooks et sans lire leurs sorties ; les
commentaires et le contenu des chaînes ne comptent donc jamais comme du code. Ce contrôle
détecte les écarts de protocole les plus courants, mais il ne remplace pas la revue du
protocole : un alias de variable, un appel indirect ou une fonction importée peuvent lui
échapper.

Jeu d'évaluation : holdout en exécution complète, jeu de substitution en mode de contrôle.
Il est repéré par les noms ``holdout``, ``y_holdout``, ``X_holdout`` et par l'attribut
``.evaluation`` (par exemple ``DATA.evaluation``) ; dans les notebooks 01 et 02, aussi par
``holdout_ids``, les identifiants que renvoie le découpage ``HoldoutSplitter().split(...)``.

Règle du notebook 01 (exploration) :
- R10 : le holdout n'est plus utilisé après le découpage : ni ses identifiants ni le jeu complet
  dont il est tiré (noms lus par les arguments du découpage) n'apparaissent dans les cellules
  suivantes.

Règle du notebook 02 (préparation) :
- R11 : le holdout ne sert qu'au contrôle du tirage (cellule du découpage), à la construction
  des variables par les mêmes règles (le découpage porte sur le jeu produit par
  ``FeatureBuilder.build``) et à l'export (cellule qui écrit les fichiers, ``to_parquet``). Le
  jeu complet construit, qui contient le holdout, reste lu par les contrôles de jointure, de
  couverture et de transformation : ces contrôles n'y mesurent rien sur la cible.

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

NOTEBOOK_01 = PROJ_ROOT / "notebooks" / "01_exploration_donnees.ipynb"
NOTEBOOK_02 = PROJ_ROOT / "notebooks" / "02_preparation_donnees.ipynb"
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
# Découpage développement / holdout des notebooks 01 et 02 (R10, R11) : classe, méthode et nom
# des identifiants du holdout qu'il renvoie
SPLITTER_CLASS = "HoldoutSplitter"
SPLIT_METHOD = "split"
HOLDOUT_IDS = "holdout_ids"
# Construction des variables (FeatureBuilder.build) et export des jeux du notebook 02 (R11)
BUILD_METHOD = "build"
EXPORT_METHOD = "to_parquet"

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

    @classmethod
    def uses_holdout(cls, node: ast.AST) -> bool:
        """Le nœud désigne le holdout : jeu d'évaluation ou identifiants issus du découpage."""
        return cls.uses_evaluation(node) or any(
            isinstance(child, ast.Name) and child.id == HOLDOUT_IDS for child in ast.walk(node)
        )

    @staticmethod
    def is_holdout_split(call: ast.Call) -> bool:
        """Appel ``HoldoutSplitter(...).split(...)`` ou ``HoldoutSplitter.split(...)``."""
        function = call.func
        if not (isinstance(function, ast.Attribute) and function.attr == SPLIT_METHOD):
            return False
        owner = function.value.func if isinstance(function.value, ast.Call) else function.value
        return isinstance(owner, ast.Name) and owner.id == SPLITTER_CLASS

    @classmethod
    def argument_names(cls, call: ast.Call) -> set[str]:
        """Noms lus par les arguments d'un appel (``f(df["A"], y=s)`` -> df, s)."""
        return {
            name
            for argument in [*call.args, *(k.value for k in call.keywords)]
            for name in cls.target_names(argument)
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

    @staticmethod
    def holdout_splits(cells: Cells) -> list[tuple[int, ast.Call]]:
        """Découpages développement / holdout (``HoldoutSplitter().split``), avec leur cellule."""
        return [
            (position, call)
            for position, cell in enumerate(cells)
            for _, call in CodeQuery.calls(cell)
            if CodeQuery.is_holdout_split(call)
        ]

    @classmethod
    def holdout_dropped_after_split(cls, cells: Cells) -> list[str]:
        """R10 : dans le notebook 01, le holdout n'est plus utilisé après le découpage.

        Limite de l'analyse statique : une copie du jeu complet faite dans la cellule du
        découpage (``copie = app_train_full``) n'est pas suivie.
        """
        splits = cls.holdout_splits(cells)
        if len(splits) != 1:
            return [f"{len(splits)} découpages développement / holdout au lieu d'un seul"]
        split_cell, call = splits[0]
        source = CodeQuery.argument_names(call)
        violations = []
        for position in range(split_cell + 1, len(cells)):
            names = sorted(CodeQuery.target_names(cells[position]) & source)
            if CodeQuery.uses_holdout(cells[position]):
                violations.append(
                    f"cellule {position} : holdout utilisé après le découpage (cellule {split_cell})"
                )
            if names:
                violations.append(
                    f"cellule {position} : jeu complet {names} utilisé après le découpage "
                    f"(cellule {split_cell})"
                )
        return violations

    @classmethod
    def holdout_only_for_split_and_export(cls, cells: Cells) -> list[str]:
        """R11 : dans le notebook 02, le holdout ne sert qu'au tirage, à la construction et à l'export.

        Construction : le découpage porte sur un jeu affecté par ``FeatureBuilder(...).build()``,
        de sorte que le holdout reçoit ses variables des mêmes règles que la partie développement.
        Limite de l'analyse statique : ce que fait la cellule du découpage ou celle de l'export
        avec le holdout n'est pas examiné.
        """
        splits = cls.holdout_splits(cells)
        if len(splits) != 1:
            return [f"{len(splits)} découpages développement / holdout au lieu d'un seul"]
        split_cell, call = splits[0]
        built = {
            name
            for cell in cells
            for node in ast.walk(cell)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and CodeQuery.call_name(node.value) == BUILD_METHOD
            for target in node.targets
            for name in CodeQuery.target_names(target)
        }
        violations = []
        if not CodeQuery.argument_names(call) & built:
            violations.append(
                f"cellule {split_cell} : le découpage ne porte pas sur le jeu construit par "
                "FeatureBuilder.build"
            )
        exports = {
            position
            for position, cell in enumerate(cells)
            if any(name == EXPORT_METHOD for name, _ in CodeQuery.calls(cell))
        }
        if not exports:
            violations.append("aucune cellule n'exporte les jeux préparés (to_parquet)")
        violations.extend(
            f"cellule {position} : holdout utilisé hors du contrôle du tirage et de l'export"
            for position, cell in enumerate(cells)
            if position != split_cell and position not in exports and CodeQuery.uses_holdout(cell)
        )
        return violations


RULES_01: dict[str, Rule] = {
    "R10 holdout écarté après le découpage": ProtocolRules.holdout_dropped_after_split,
}
RULES_02: dict[str, Rule] = {
    "R11 holdout limité au tirage et à l'export": ProtocolRules.holdout_only_for_split_and_export,
}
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


# Contrôle de provenance conforme et enregistrement du run (notebook 04)
CHECK = "RunProvenance.require_same_notebook(final_run['tags.notebook_sha'], NOTEBOOK_03)"
REGISTER = "version, created = manager.register_run_model(RUN_ID, MODEL_URI, tags=tags)"

# Notebooks synthétiques conformes, base des variantes fautives
VALID_01 = (
    "app_train_full = pd.read_csv(path)\n"
    "dev_ids, holdout_ids = HoldoutSplitter().split(app_train_full['SK_ID_CURR'], app_train_full['TARGET'])\n"
    "app_train = app_train_full[app_train_full['SK_ID_CURR'].isin(dev_ids)]\ndel app_train_full",
    "rate = app_train['TARGET'].mean()",
)
VALID_02 = (
    "train_full, test = FeatureBuilder(RAW_DATA_DIR).build()",
    "train_ids, holdout_ids = HoldoutSplitter().split(train_full.index.to_series(), train_full['TARGET'])\n"
    "train, holdout = train_full.loc[train_ids], train_full.loc[holdout_ids]\n"
    "rates = [train['TARGET'].mean(), holdout['TARGET'].mean()]",
    "auc = TableFeatures.univariate_auc(train['A'], train['TARGET'])",
    "for name, df in {'train': train, 'holdout': holdout, 'test': test}.items():\n    df.to_parquet(name)",
)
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
    version_tags_source(GUARD_INPUT_TAGS) + "\n" + CHECK + "\n" + REGISTER,
    "holdout = data.evaluation.drop(columns='TARGET')\noutput = registered.predict(holdout)",
    "manager.promote(version.version, guard=PromotionGuard())",
)


# Vrais notebooks


def test_notebooks_du_contrat_presents() -> None:
    """Les notebooks contrôlés existent : un renommage fait échouer le contrôle au lieu de l'ignorer."""
    absent = [path.name for path in (NOTEBOOK_01, NOTEBOOK_02, NOTEBOOK_03, NOTEBOOK_04) if not path.exists()]
    assert absent == [], f"notebooks du contrat introuvables : {absent}"


@pytest.mark.parametrize("rule", RULES_01.values(), ids=RULES_01.keys())
def test_notebook_01_respecte_le_contrat(rule: Rule) -> None:
    """Le notebook 01 respecte chaque règle du protocole."""
    assert rule(NotebookCode.read(NOTEBOOK_01)) == []


@pytest.mark.parametrize("rule", RULES_02.values(), ids=RULES_02.keys())
def test_notebook_02_respecte_le_contrat(rule: Rule) -> None:
    """Le notebook 02 respecte chaque règle du protocole."""
    assert rule(NotebookCode.read(NOTEBOOK_02)) == []


@pytest.mark.parametrize("rule", RULES_03.values(), ids=RULES_03.keys())
def test_notebook_03_respecte_le_contrat(rule: Rule) -> None:
    """Le notebook 03 respecte chaque règle du protocole."""
    assert rule(NotebookCode.read(NOTEBOOK_03)) == []


@pytest.mark.parametrize("rule", RULES_04.values(), ids=RULES_04.keys())
def test_notebook_04_respecte_le_contrat(rule: Rule) -> None:
    """Le notebook 04 respecte chaque règle du protocole."""
    assert rule(NotebookCode.read(NOTEBOOK_04)) == []


# Une violation volontaire par règle : la règle la signale, et rien d'autre


@pytest.mark.parametrize(
    ("rule", "sources", "expected"),
    [
        pytest.param(
            ProtocolRules.evaluation_after_freeze,
            (VALID_03[0], VALID_03[3], VALID_03[1]),
            [
                "jeu d'évaluation utilisé cellule 1, avant ou pendant la fixation "
                "des hyperparamètres (cellule 0) et du seuil (cellule 2)"
            ],
            id="R1_holdout_avant_le_seuil",
        ),
        pytest.param(
            ProtocolRules.threshold_from_oof,
            (VALID_03[0], "THRESHOLD = 0.5", VALID_03[3]),
            ["cellule 1 : THRESHOLD affecté sans best_threshold(..., *.oof) (ligne 1 de la cellule)"],
            id="R2_seuil_fixe_a_la_main",
        ),
        pytest.param(
            ProtocolRules.no_threshold_search_on_evaluation,
            (*VALID_03, "t, c = BusinessCost().best_threshold(y_holdout, holdout_proba)"),
            ["cellule 4 : best_threshold appliqué au jeu d'évaluation"],
            id="R3_seuil_choisi_sur_le_holdout",
        ),
        pytest.param(
            ProtocolRules.no_training_after_evaluation,
            (*VALID_03, "final = PipelineFitting.fit(pipeline, X, y)"),
            ["cellule 4 : fit après le premier accès au jeu d'évaluation (cellule 3)"],
            id="R4_entrainement_apres_evaluation",
        ),
        pytest.param(
            ProtocolRules.no_refit_nor_threshold_search,
            (
                *VALID_04,
                "from src.modeling.train import PipelineFitting\nmodel = PipelineFitting.fit(pipeline, X, y)",
            ),
            ["cellule 5 : appel interdit fit(...)", "cellule 5 : import interdit de PipelineFitting"],
            id="R5_reentrainement_dans_le_04",
        ),
        pytest.param(
            ProtocolRules.threshold_read_from_registry,
            (VALID_04[0], "THRESHOLD = 0.4", *VALID_04[2:]),
            ["cellule 1 : THRESHOLD ne provient pas de params.threshold ni du tag threshold"],
            id="R6_seuil_code_en_dur",
        ),
        pytest.param(
            ProtocolRules.champion_via_manager,
            (*VALID_04, "client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version.version)"),
            ["cellule 5 : alias champion posé directement"],
            id="R7_alias_champion_pose_directement",
        ),
        pytest.param(
            ProtocolRules.run_matches_current_notebook,
            (REGISTER, CHECK),
            ["cellule 0 : enregistrement avant le contrôle de provenance du run"],
            id="R8_controle_apres_enregistrement",
        ),
        pytest.param(
            ProtocolRules.guard_tags_written,
            (
                version_tags_source(tuple(tag for tag in GUARD_INPUT_TAGS if tag != COST_SD_TAG)),
                CHECK,
                REGISTER,
            ),
            [f"tag lu par la garde jamais écrit dans le notebook 04 : {COST_SD_TAG}"],
            id="R9_tag_de_la_garde_manquant",
        ),
        pytest.param(
            ProtocolRules.holdout_dropped_after_split,
            (*VALID_01, "print(len(holdout_ids))"),
            ["cellule 2 : holdout utilisé après le découpage (cellule 0)"],
            id="R10_holdout_relu_apres_le_decoupage",
        ),
        pytest.param(
            ProtocolRules.holdout_dropped_after_split,
            (VALID_01[0].removesuffix("\ndel app_train_full"), "rate = app_train_full['TARGET'].mean()"),
            ["cellule 1 : jeu complet ['app_train_full'] utilisé après le découpage (cellule 0)"],
            id="R10_jeu_complet_explore_apres_le_decoupage",
        ),
        pytest.param(
            ProtocolRules.holdout_only_for_split_and_export,
            (
                *VALID_02[:3],
                "auc = TableFeatures.univariate_auc(holdout['A'], holdout['TARGET'])",
                VALID_02[3],
            ),
            ["cellule 3 : holdout utilisé hors du contrôle du tirage et de l'export"],
            id="R11_mesure_sur_le_holdout",
        ),
        pytest.param(
            ProtocolRules.holdout_only_for_split_and_export,
            ("train_full = pd.read_csv(path)", *VALID_02[1:]),
            ["cellule 1 : le découpage ne porte pas sur le jeu construit par FeatureBuilder.build"],
            id="R11_holdout_hors_de_la_construction",
        ),
    ],
)
def test_violation_du_contrat_detectee(rule: Rule, sources: tuple[str, ...], expected: list[str]) -> None:
    """Chaque règle signale un notebook synthétique qui la viole, avec un message qui situe l'écart."""
    assert rule(synthetic(*sources)) == expected
