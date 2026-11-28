"""Procedência dos resultados: commit, mudanças não commitadas e resumo do código que gerou cada saída.

O commit sozinho não basta: uma execução feita com mudanças locais registra um commit que não contém o código
que a gerou. Por isso cada saída grava também se a árvore estava suja, o SHA-256 do diff e o SHA-256 do próprio
código (este vale também numa cópia sem git, como a levada ao PC do laboratório).
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def git_state(ws: Path) -> dict:
    """{"commit", "arvore_suja", "diff_sha256"}; só arquivos rastreados contam (commit "" fora de um repositório)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)

    try:
        head = git("rev-parse", "--short", "HEAD")
    except OSError:
        head = None
    if head is None or head.returncode:
        return {"commit": "", "arvore_suja": None, "diff_sha256": ""}
    diff = git("diff", "HEAD", "--", ".").stdout
    return {"commit": head.stdout.strip(), "arvore_suja": bool(diff),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else ""}


def code_files(ws: Path, patterns: tuple[str, ...]) -> list[Path]:
    return sorted({q for pat in patterns for q in ws.glob(pat) if "__pycache__" not in q.parts})


def code_digest(ws: Path, patterns: tuple[str, ...]) -> str:
    """SHA-256 do caminho e do conteúdo dos arquivos que casam com os padrões (glob relativo a `ws`)."""
    h = hashlib.sha256()
    for p in code_files(ws, patterns):
        h.update(p.relative_to(ws).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def provenance(ws: Path, patterns: tuple[str, ...]) -> dict:
    """Estado do git + resumo do código, para gravar junto de cada resultado. Arquivo de código ainda não
    rastreado pelo git também suja a árvore (o diff não o enxerga, mas ele entrou na execução)."""
    st = git_state(ws)
    if st["commit"]:
        tracked = set(subprocess.run(["git", "-C", str(ws), "ls-files"], capture_output=True,
                                     text=True).stdout.splitlines())
        novos = [p.relative_to(ws).as_posix() for p in code_files(ws, patterns)
                 if p.relative_to(ws).as_posix() not in tracked]
        if novos:
            st = {**st, "arvore_suja": True, "nao_rastreados": novos}
    return {**st, "codigo_sha256": code_digest(ws, patterns)}
