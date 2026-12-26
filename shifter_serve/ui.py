"""Assemble two self-contained pages lazily, without static file routes."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def page(name):
    def asset(filename):
        return (Path(__file__).with_name('static') / filename).read_text(encoding='utf-8')

    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, interactive-widget=resizes-content">
<title>shifter-780m · {name}</title>
<style>{asset('shared.css')}\n{asset(name + '.css')}</style></head>
<body class="{name}"><header><nav>
<strong class="brand"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 2 4 14h7l-1 8 10-12h-7z"/></svg>shifter<b>-780m</b></strong>
<a href="/dashboard">Dashboard</a><a href="/chat">Chat</a>
<span id="state" role="status">Connecting</span></nav></header>
{asset(name + '.html')}
<script>'use strict';
{asset('shared.js')}
{asset('markdown.js') if name == 'chat' else ''}
{asset(name + '.js')}</script></body></html>'''
