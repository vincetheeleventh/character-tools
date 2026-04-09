# UI Standard — LoRA Toolbox

A living design guide for all tools in this toolbox. Every tool UI should follow this standard.

---

## Core Principles

**1. One project folder, one source of truth**
The user picks a project directory once. All tools read from and write to the same known subdirectories inside it. No tool ever asks "where do you want to save this?" — it already knows.

**2. Fast startup**
The target is ≤2 seconds from double-click to interactive window. Avoid heavy imports at module load time. Defer API connections until first use.

**3. Standalone but wired**
Each tool can be invoked directly (`py -3 -m tools.generator`) or via the shared UI. The CLI always works without the UI. The UI is an optional wrapper — never a requirement.

**4. Progressive disclosure**
The most common action is one click. Advanced options are visible but secondary. Defaults should be sensible for 90% of runs.

---

## Technology Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| UI host | [pywebview](https://pywebview.flowrl.com/) | Native window, fast startup, no browser needed |
| Frontend | Vanilla HTML/CSS/JS | Zero build step, instant reload, no bundler |
| Fonts | Google Fonts (Inter + JetBrains Mono) | Modern, readable, free |
| Backend | Python 3.12+ (64-bit) | ML ecosystem compatibility |
| Config | TOML via stdlib `tomllib` | Human-readable, no extra deps |

**Requirement:** 64-bit Python 3.12+ from python.org (not the Windows Store version).

---

## Project Directory Contract

```
my_project/
├── seed/           ← input reference images (user provides)
├── dataset/        ← image + caption pairs (triggerword_##.png + .txt)
├── output/         ← trained LoRA files (.safetensors)
└── project.toml    ← all config persists here
```

**Rules:**
- Tools never write outside the project directory
- `project.toml` is the single source of shared config
- Tools create missing subdirectories silently
- Naming convention: `{trigger_word}_{index:02d}.{ext}` (e.g. `sks_01.png`)

---

## File Structure

```
Toolbox/
├── core/               ← shared utilities
│   ├── config.py       ← TOML management, ProjectConfig dataclass
│   ├── dataset.py      ← scanning, naming, indexing
│   └── gemini.py       ← Gemini API client
├── tools/
│   └── my_tool/
│       ├── __init__.py
│       ├── __main__.py     ← CLI entry (python -m tools.my_tool)
│       └── logic.py        ← core logic, no UI code here
└── ui/
    ├── app.py          ← pywebview launcher + Python API
    └── index.html      ← full frontend (self-contained)
```

**Rule:** Logic never imports from `ui/`. The UI imports from `tools/` and `core/` but not vice versa.

---

## Python API (pywebview Bridge)

The `ToolboxAPI` class in `ui/app.py` is the only Python↔JS boundary.

**Naming:** Methods are `snake_case`. They map to JS as `window.pywebview.api.method_name()`.

**Return values:** Always return JSON-serializable dicts or primitives. Never return objects.

**Async pattern for tools:**
```python
# DON'T return a result synchronously (blocks UI)
def run_tool(self, ...):
    result = subprocess.run(...)   # blocks — bad
    return result

# DO stream output via evaluate_js and return immediately
def run_tool(self, ...):
    threading.Thread(target=self._stream_subprocess, ...).start()
    return {"started": True}       # returns immediately — good
```

**Callbacks into JS:**
```python
# Python → JS (only from threads)
self._window.evaluate_js('appendLog(`line of output`)')
self._window.evaluate_js('onToolComplete(true)')
```

**Standard JS callbacks all tools must implement:**
```javascript
appendLog(line, type)        // type: 'info'|'warn'|'error'|'success'|'dim'
onToolComplete(success, code) // called when subprocess finishes
```

---

## UI Design System

### Colors
```css
--bg-base:       #0d0d12   /* app background */
--bg-surface:    #13131c   /* panels, sidebar */
--bg-raised:     #1a1a28   /* cards, inputs */
--accent-1:      #7c3aed   /* primary purple */
--accent-2:      #a855f7   /* lighter purple */
--text-primary:  #e8e8f0
--text-secondary:#8888a8
--green:         #22c55e
--yellow:        #f59e0b
--red:           #ef4444
```

### Typography
- UI text: **Inter** (weights 400, 500, 600, 700)
- Log output / paths / code: **JetBrains Mono**
- Base size: **13px**

### Layout
```
┌──────────────────────────────────────┐
│ Topbar: logo | project path | actions│ 52px
├──────────┬───────────────────────────┤
│ Sidebar  │ Main panel (tool content) │ flex
│ 220px    │                           │
├──────────┴───────────────────────────┤
│ Log output panel                     │ 220px
└──────────────────────────────────────┘
```

### Interaction States
- **Idle:** Run button visible, stop button hidden
- **Running:** Overlay shown, run button hidden, stop button visible, log streams
- **Complete:** Overlay dismissed, `onToolComplete()` fires, project state refreshed

### Status Badges
```html
<span class="status-badge ready">  <!-- green -->
<span class="status-badge warn">   <!-- yellow -->
<span class="status-badge empty">  <!-- muted -->
<span class="status-badge running"> <!-- blue, animated dot -->
```

---

## Adding a New Tool

1. **Create the tool module:**
   ```
   tools/my_tool/
   ├── __init__.py
   ├── __main__.py    ← argparse CLI
   └── logic.py       ← core logic
   ```

2. **Follow the `core` contracts:** Load config with `load_project()`, scan dataset with `scan_dataset()`, use `get_client()` for Gemini.

3. **Add to the UI:**
   - Add a nav item in `index.html` sidebar
   - Add a `<div id="panel-mytool" class="panel">` with your tool's form
   - Add a `run_my_tool(project_dir, options)` method to `ToolboxAPI` in `app.py`

4. **Test CLI first:**
   ```bash
   py -3 -m tools.my_tool --help
   py -3 -m tools.my_tool --project-dir ./test_project
   ```

---

## Running the UI

```bash
# Install once (64-bit Python required)
py -3 -m pip install pywebview

# Launch
py -3 ui/app.py
```

Or double-click `launch.bat`:
```batch
@echo off
py -3 ui/app.py
```
