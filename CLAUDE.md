# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

This is a personal tech blog focusing on ML/AI and ML/AI compilation. 


## Commands

```bash
npm run build   # build site → public/
npm run dev     # build + watch for changes + serve at localhost:3000
```

There are no tests or linter. The build itself is the verification step — if `npm run build` completes without error, the output is valid.

## Architecture

This is a zero-framework static site generator. The entire build pipeline lives in `src/`:

- **`src/build.js`** — entry point. Reads `posts/*.md`, parses frontmatter with `gray-matter`, converts Markdown to HTML with `marked` (code blocks highlighted via `highlight.js`), then writes to `public/`. Also contains the dev server (`--watch` flag). The `config` object at the top of this file holds the blog title, author, description, and URL.

- **`src/template.js`** — pure functions that return HTML strings. `layout()` wraps any page in the full HTML shell (nav, footer, theme toggle script). `postList()` renders the home page post index. `postPage()` renders a single post. All user content is passed through `escHtml()` before being embedded.

- **`src/styles.css`** — copied verbatim to `public/styles.css` on each build. Dark/light mode is driven by `[data-theme]` on `<html>`, toggled via `localStorage` + `prefers-color-scheme`. Syntax highlighting token colors are defined here as scoped CSS rules (no external hljs stylesheet needed).

**Output structure** (`public/`, gitignored):
```
public/
  index.html
  styles.css
  feed.xml
  posts/{slug}/index.html
```

**Post frontmatter** (required: `title`, `date`; optional: `slug`, `description`):
```yaml
---
title: Post Title
date: 2026-03-07
description: Used in meta description.
slug: custom-url-slug   # defaults to filename without .md
pinned: "false"
---
```

Posts missing `title` or `date` are skipped with a warning rather than failing the build.
