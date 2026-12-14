"""Custom Render Graph NodeTree and auto-generated WGSL node package."""

from __future__ import annotations

from . import graph_tree, wgsl_parser


def register() -> None:
    graph_tree.register()
    wgsl_parser.register()


def unregister() -> None:
    wgsl_parser.unregister()
    graph_tree.unregister()
