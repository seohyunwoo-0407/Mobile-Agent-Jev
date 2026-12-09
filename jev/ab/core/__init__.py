"""CORE unit of the A->B loop: pure logic (stdlib + numpy only; google.protobuf imported lazily).

Modules: types (shared dataclasses), forest (forest dict helpers), candidates (R4 + fixes F1-F5,
hit test, scroll regions), render (candidate text, action lines), labels, actions (Q1 list, app
resolution, swipe paths, type plan), parse_a (A output parser), prompts (all prompt texts),
image (smart_resize port).
"""
