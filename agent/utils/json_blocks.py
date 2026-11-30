# ==========================================================================
# Master Thesis - Model JSON Code Blocks
#   - André Filipe Gomes Silvestre, 20240502
# ==========================================================================

from collections.abc import Iterator


def iter_json_code_blocks(text: str) -> Iterator[str]:
    """Extract complete JSON or unlabelled Markdown fences in one line pass.

    Closing fences occupy their own line. A compact fence whose JSON payload
    and closing delimiter share the opening line is accepted too. Backticks
    inside JSON strings are preserved for the JSON decoder to interpret.

    Args:
        text: Model response with optional surrounding prose and code fences.

    Yields:
        str: Each complete candidate payload in source order.
    """
    offset = 0
    body_start = 0
    fence_length = 0
    fence_marker = ""
    is_json = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if fence_length:
            if stripped.startswith(fence_marker) and not stripped.strip("`"):
                if is_json:
                    yield text[body_start:offset].strip()
                fence_length = 0
        else:
            opening = line.find("```")
            if opening >= 0:
                fence = line[opening:]
                fence_length = len(fence) - len(fence.lstrip("`"))
                fence_marker = "`" * fence_length
                info = fence[fence_length:].strip()
                is_json = not info or info.lower() == "json"
                body_start = offset + len(line)
                compact = info[4:].lstrip() if info[:4].lower() == "json" else info
                if compact.startswith("{") and compact.endswith(fence_marker):
                    yield compact[:-fence_length].strip()
                    fence_length = 0
        offset += len(line)
