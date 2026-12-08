"""Multi-line terminal input reader (stdlib-only, single-line passthrough safe).

Supported multi-line inputs:
- Trailing backslash `\\` joins lines with `\\n`.
- Opening `\"\"\"` reads until closing `\"\"\"` (strips wrapper, preserves inner newlines).
- Opening ``` code fence reads until matching closing ``` fence (keeps fences intact).
- Explicit `<<<` reads until `>>>`; `/multi` reads until `END` (or `>>>`).
- Ordinary single-line input returns immediately unchanged.
"""


def _fence_prefix(line):
    stripped = line.lstrip()
    if not stripped.startswith('```'):
        return None
    count = 0
    for ch in stripped:
        if ch == '`':
            count += 1
        else:
            break
    return '`' * count


def read_multiline(ask_fn, primary_prompt='', continuation_prompt='... '):
    """Read one prompt from `ask_fn`, seamlessly handling multi-line blocks and continuations.

    Propagates `EOFError` on an empty first line. If `EOFError` happens mid-block,
    returns whatever text was accumulated so far.
    """
    first = ask_fn(primary_prompt)
    stripped = first.strip()

    # Explicit heredoc / multi-line start delimiters
    if stripped == '<<<' or stripped == '/multi':
        end_markers = ('>>>',) if stripped == '<<<' else ('END', '>>>')
        lines = []
        while True:
            try:
                nxt = ask_fn(continuation_prompt)
            except EOFError:
                break
            if nxt.strip() in end_markers:
                break
            lines.append(nxt)
        return '\n'.join(lines)

    # Triple-quote fenced block (strip outer """ markers, preserve inner newlines)
    lstripped = first.lstrip()
    if lstripped.startswith('"""'):
        if len(stripped) >= 6 and stripped.startswith('"""') and stripped.endswith('"""'):
            return stripped[3:-3]
        lines = []
        after_open = lstripped[3:]
        if after_open:
            lines.append(after_open)
        while True:
            try:
                nxt = ask_fn(continuation_prompt)
            except EOFError:
                break
            if nxt.strip() == '"""':
                break
            if nxt.rstrip().endswith('"""'):
                before_close = nxt.rstrip()[:-3]
                if before_close:
                    lines.append(before_close)
                break
            lines.append(nxt)
        return '\n'.join(lines)

    # Markdown code fence block (keep opening and closing fences intact for prompts)
    fence = _fence_prefix(first)
    if fence is not None:
        if len(stripped) >= len(fence) * 2 and stripped.endswith(fence):
            return first
        lines = [first]
        while True:
            try:
                nxt = ask_fn(continuation_prompt)
            except EOFError:
                break
            lines.append(nxt)
            if nxt.strip() == fence:
                break
        return '\n'.join(lines)

    # Trailing backslash line continuation
    if first.endswith('\\'):
        lines = [first[:-1]]
        while True:
            try:
                nxt = ask_fn(continuation_prompt)
            except EOFError:
                break
            if nxt.endswith('\\'):
                lines.append(nxt[:-1])
            else:
                lines.append(nxt)
                break
        return '\n'.join(lines)

    # Ordinary single-line input: return completely unchanged
    return first
