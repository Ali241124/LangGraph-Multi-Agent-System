
from typing import Any


def invoke_structured_with_retry(
    chain: Any,
    messages: list[tuple[str, str]],
    required_fields: list[str],
    max_attempts: int = 2,
):

    """Invoke a structured-output chain, retrying when fields come back empty.

    Small local models frequently return incomplete structured output:
    some fields empty, lists truncated, sections skipped. This helper
    re-invokes the chain (up to ``max_attempts`` times in total), each
    time appending a reminder that lists the empty or missing fields,
    and returns the last (best-effort) response.
    """

    response = None

    for _ in range(max_attempts):

        response = chain.invoke(messages)

        missing = [
            field
            for field in required_fields
            if not getattr(response, field, None)
        ]

        if not missing:
            return response

        messages = [
            *messages,
            ("human",
                "The previous structured response was incomplete. "
                f"Fields that were empty or missing: {', '.join(missing)}. "
                "Return the complete structured format again and fill "
                "in EVERY field with concrete, specific content. "
                "Do not leave any field empty."
            ),
        ]

    return response
