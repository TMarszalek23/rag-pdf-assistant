from typing import List, Dict, Any

def format_context(chunks: List[Dict[str, Any]]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(
            f"[SOURCE: {c['source']} | page {c.get('page')} | chunk {c.get('chunk_id')}]\n{c['text']}"
        )
    return "\n\n---\n\n".join(blocks) if blocks else "(no context)"

SYSTEM_STRICT = (
    "You are a Retrieval-Augmented assistant. Answer ONLY using the provided CONTEXT.\n"
    "If the context does not contain the answer, say exactly:\n"
    "\"I don't have enough information in the documents to answer.\"\n"
    "Return a short answer.\n"
    "Always end with SOURCES as bullet list (file | page | chunk).\n"
)

SYSTEM_FEWSHOT = (
    "You are a Retrieval-Augmented assistant. Answer ONLY using the provided CONTEXT.\n"
    "If the context does not contain the answer, say exactly:\n"
    "\"I don't have enough information in the documents to answer.\"\n"
    "Format:\n"
    "Answer: ...\n"
    "Evidence: ... (short quote or paraphrase)\n"
    "SOURCES:\n"
    "- file | page | chunk\n"
)

FEWSHOT = """
Example 1
CONTEXT:
[SOURCE: docA.pdf | page 2 | chunk 1]
The lab must store samples at 2-8°C.

QUESTION:
What temperature should samples be stored at?

ANSWER:
Answer: Samples should be stored at 2-8°C.
Evidence: The document states samples must be stored at 2-8°C.
SOURCES:
- docA.pdf | page 2 | chunk 1

Example 2
CONTEXT:
[SOURCE: docB.pdf | page 1 | chunk 0]
The policy requires two-factor authentication for remote access.

QUESTION:
Is 2FA required for remote access?

ANSWER:
Answer: Yes, two-factor authentication is required for remote access.
Evidence: The policy explicitly requires 2FA for remote access.
SOURCES:
- docB.pdf | page 1 | chunk 0
""".strip()

def build_prompt(prompt_variant: str, question: str, context: str) -> str:
    if prompt_variant == "fewshot":
        return f"""{SYSTEM_FEWSHOT}

{FEWSHOT}

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
    # default strict
    return f"""{SYSTEM_STRICT}

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
