---
paths:
  - "tests/**/*.py"
---
# Tests

- No network and no real key: `MockAnthropic`, a fake `query_fn`, or the `api` fixture in `test_real_client.py` when the request must fit the real SDK.
- Test behaviour a user would notice. One test may check several cases of the same rule.
- A bug fix starts with a test that fails.
