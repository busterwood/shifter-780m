"""Development and maintenance tools for shifter-780m.

These are reference oracles, checkpoint packers/patchers, vocabulary builders,
and inspection utilities maintained alongside the server. They are *not* part
of the runtime server path (``shifter_serve``); they import it where needed
(e.g. :mod:`shifter_serve.sqref`).

Run any tool as a module from a checkout or an installed distribution::

    python -m shifter_tools.gguf_dump model.gguf
    python -m shifter_tools.qwen4_ref --model MODEL.gguf --ids 5,22,39

The C++ checkpoint converters (``make_shi4``, ``convert_*_shi4``) live in the
repo's ``tools/`` directory and are built by the Makefile, not packaged here.
"""