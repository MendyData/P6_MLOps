"""Empreinte du code qui détermine un résultat mis en cache.

Les caches du projet (validations croisées, explications SHAP) doivent être invalidés dès
que le code de calcul change, mais pas lorsque seule sa présentation change. L'empreinte
est donc calculée sur l'arbre syntaxique (AST) du module, normalisé :

- commentaires et mise en forme : absents de l'AST, sans effet ;
- docstrings : retirées, sans effet ;
- annotations de type : retirées, sans effet (elles ne modifient pas le calcul), sauf les
  marqueurs qui changent le comportement d'une dataclass ou d'une classe (ClassVar, InitVar,
  KW_ONLY, Final) : ils sont conservés sous leur seul nom racine, de sorte que
  `x: ClassVar[int] = 3` et `x: int = 3` diffèrent, mais pas `typing.ClassVar[int]` et
  `ClassVar[float]` ;
- toute autre modification (instruction, constante, nom, appel) : nouvelle empreinte.
"""

import ast
import hashlib
import inspect
from types import ModuleType

# Annotations qui modifient le comportement d'une classe : un champ ClassVar ou KW_ONLY n'est
# pas un champ de dataclass, un InitVar n'est passé qu'au constructeur, Final interdit la
# réaffectation. Elles sont repérées par leur nom racine, qualifié ou non (typing.ClassVar).
BEHAVIOURAL_ANNOTATIONS = frozenset({"ClassVar", "InitVar", "KW_ONLY", "Final"})


class _PresentationStripper(ast.NodeTransformer):
    """Retire de l'AST ce qui ne change pas le résultat d'un calcul."""

    @staticmethod
    def _without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        """Corps sans sa docstring de tête (une instruction `pass` si le corps devient vide)."""
        first = body[0] if body else None
        is_docstring = (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        )
        if is_docstring:
            body = body[1:]
        return body or [ast.Pass()]

    def visit_Module(self, node: ast.Module) -> ast.Module:
        """Module sans sa docstring."""
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        """Classe sans sa docstring."""
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        """Fonction sans docstring ni annotation de retour."""
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        node.returns = None
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        """Fonction asynchrone sans docstring ni annotation de retour."""
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        node.returns = None
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        """Paramètre sans annotation de type."""
        node.annotation = None
        return node

    @classmethod
    def _root_name(cls, annotation: ast.expr) -> str | None:
        """Nom racine d'une annotation : `ClassVar` pour `typing.ClassVar[int]` ou `'ClassVar[int]'`."""
        if isinstance(annotation, ast.Subscript):
            return cls._root_name(annotation.value)
        if isinstance(annotation, ast.Attribute):
            return annotation.attr
        if isinstance(annotation, ast.Name):
            return annotation.id
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            # Annotation écrite entre guillemets : analysée comme une expression
            try:
                parsed = ast.parse(annotation.value, mode="eval")
            except SyntaxError:
                return None
            return cls._root_name(parsed.body)
        return None

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        """Affectation annotée : un marqueur de comportement est réduit à son nom, le reste neutralisé."""
        self.generic_visit(node)
        root = self._root_name(node.annotation)
        kept = root if root in BEHAVIOURAL_ANNOTATIONS else "_"
        node.annotation = ast.Name(id=kept, ctx=ast.Load())
        return node


class CodeFingerprint:
    """Empreinte SHA-256 du code d'un module, insensible à sa présentation."""

    @staticmethod
    def of_source(source: str) -> str:
        """Empreinte d'un texte source Python."""
        tree = _PresentationStripper().visit(ast.parse(source))
        return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()

    @classmethod
    def of_module(cls, module: ModuleType) -> str:
        """Empreinte du code source d'un module importé, relu sur le disque au moment de l'appel.

        Le fichier a pu changer depuis l'import, alors que l'ancien code reste en mémoire :
        pour décrire le code réellement exécuté, un module calcule son empreinte une seule fois,
        à son chargement (constante ``CODE_FINGERPRINT`` de src/modeling/train.py et
        src/explain.py), et les clés de cache lisent cette constante.
        """
        return cls.of_source(inspect.getsource(module))
