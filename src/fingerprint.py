"""Empreinte du code qui détermine un résultat mis en cache.

Les caches du projet (validations croisées, explications SHAP) doivent être invalidés dès
que le code de calcul change, mais pas lorsque seule sa présentation change. L'empreinte
est donc calculée sur l'arbre syntaxique (AST) du module, normalisé :

- commentaires et mise en forme : absents de l'AST, sans effet ;
- docstrings : retirées, sans effet ;
- annotations de type : retirées, sans effet (elles ne modifient pas le calcul) ;
- toute autre modification (instruction, constante, nom, appel) : nouvelle empreinte.
"""

import ast
import hashlib
import inspect
from types import ModuleType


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

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        """Affectation annotée : l'annotation est remplacée par un nom neutre."""
        self.generic_visit(node)
        node.annotation = ast.Name(id="_", ctx=ast.Load())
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
        """Empreinte du code source d'un module importé."""
        return cls.of_source(inspect.getsource(module))
