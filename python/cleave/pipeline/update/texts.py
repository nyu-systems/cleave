"""Why a conflict gets no repair: the outcomes of the search, and a bug.

A refusal is an exception whose text is one of these, filled in. ``Derivation.refused``
holds it, and a tiling that shows the conflict is rejected with ``"{full}: {text}"``
(``pipeline.plans``); the tilings that hold the dim whole have no conflict and stay.
"""

from __future__ import annotations


class Refused(Exception):
    """No repair is derived for this conflict; ``str(e)`` says why."""


# The flat graph could not be built again on prefixes of the looped dim, or evaluated
# there: without the program's own states there is nothing to test a candidate against.
NO_TEST = "{full} has no test on prefixes of the dim it reduces: {why}"
# No enumerated update reproduced the program's states.
NO_RULE = "no update of {state} within {budget} ops reproduces the flat graph on its prefixes"
# Updates reproduce them, but none in a form a loop folds into the state's buffer in place.
NO_EMIT = ("no update of {state} within {budget} ops that reproduces the flat graph on its "
           "prefixes can be emitted in place ({count} found, e.g. {example})")
# Every update that reproduced them fails the float replay of the loop.
NO_REPLAY = "every update of {loops} that reproduces the flat graph fails the float replay ({case})"
BUG = "{type}: {message} (a bug in the update search)"


def bug(error: BaseException) -> str:
    """The refusal of an unexpected exception: it names itself."""
    message = str(error).splitlines()[0] if str(error) else ""
    return BUG.format(type=type(error).__name__, message=message)
