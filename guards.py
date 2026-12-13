import re
from collections import deque

import pandas as pd


BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    """Return the first matching guard decision."""
    if text is None or pd.isna(text) or not str(text).strip():
        return "empty"

    text = str(text)

    if len(text) > 300:
        return "too_long"

    lowered = text.lower()
    if any(keyword in lowered for keyword in BLOCKED_KEYWORDS):
        return "blocked_keyword"

    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        # Keep only calls in the half-open interval:
        # (timestamp - window_seconds, timestamp]
        cutoff = timestamp - self.window_seconds

        while self.calls and self.calls[0] <= cutoff:
            self.calls.popleft()

        if len(self.calls) >= self.max_calls:
            return False

        self.calls.append(timestamp)
        return True


def build_guard_results():
    tests = pd.read_csv("data/guard_tests.csv")
    tests["got"] = tests["text"].apply(guard)
    tests["pass"] = tests["expected"] == tests["got"]

    results = tests[["test_id", "expected", "got", "pass"]]
    results.to_csv("outputs/guard_results.csv", index=False)

    print("GUARD RESULTS")
    print(results.to_string(index=False))
    print(f"\nPassed: {results['pass'].sum()}/{len(results)}")


def build_rate_limit_results():
    timestamps = list(range(12)) + [59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)

    results = []
    for timestamp in timestamps:
        results.append({
            "index": len(results),
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp),
        })

    df = pd.DataFrame(results)
    df.to_csv("outputs/rate_limit_results.csv", index=False)

    print("\nRATE LIMIT RESULTS")
    print(df.to_string(index=False))


if __name__ == "__main__":
    build_guard_results()
    build_rate_limit_results()
