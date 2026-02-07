from typing import List

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        cut = end

        # próbuj ciąć w sensownym miejscu
        for sep in [". ", "; ", ": ", " - ", ", ", " "]:
            pos = text.rfind(sep, start, end)
            if pos != -1 and pos > start + int(chunk_size * 0.6):
                cut = pos + len(sep)
                break

        chunk = text[start:cut].strip()
        if chunk:
            chunks.append(chunk)

        next_start = max(cut - overlap, cut)
        if next_start <= start:
            next_start = cut
        start = next_start

    return chunks
