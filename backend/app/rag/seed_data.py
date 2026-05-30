"""
seed_data.py — Populate the FAISS vector store with 20 common Python errors.

Run once (after installing requirements) with:

    python -m app.rag.seed_data          (from backend/ directory)

or

    python backend/app/rag/seed_data.py  (from project root)

Each of the 10 error types has 2 realistic examples so the RAG agent can
surface relevant prior fixes during the self-correction loop.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# ── Allow running from project root without installing the package ──────────
_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.rag.vector_store import get_vector_store  # noqa: E402

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)

# ---------------------------------------------------------------------------
# Seed dataset — 20 entries, 2 per error type
# ---------------------------------------------------------------------------

SEED_ENTRIES: list[dict] = [

    # ── ZeroDivisionError ──────────────────────────────────────────────────
    {
        "error_type": "ZeroDivisionError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 3, in <module>\n"
            "    result = 10 / 0\n"
            "ZeroDivisionError: division by zero"
        ),
        "buggy_code": (
            "numerator = 10\n"
            "denominator = 0\n"
            "result = numerator / denominator\n"
            "print(result)"
        ),
        "fixed_code": (
            "numerator = 10\n"
            "denominator = 0\n"
            "if denominator != 0:\n"
            "    result = numerator / denominator\n"
            "    print(result)\n"
            "else:\n"
            "    print('Error: cannot divide by zero')"
        ),
        "explanation": (
            "Guard division operations with a zero-check before performing them. "
            "Alternatively use a try/except ZeroDivisionError block."
        ),
    },
    {
        "error_type": "ZeroDivisionError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"stats.py\", line 6, in average\n"
            "    return total / count\n"
            "ZeroDivisionError: division by zero"
        ),
        "buggy_code": (
            "def average(numbers):\n"
            "    total = sum(numbers)\n"
            "    count = len(numbers)\n"
            "    return total / count\n\n"
            "print(average([]))"
        ),
        "fixed_code": (
            "def average(numbers):\n"
            "    if not numbers:\n"
            "        return 0.0\n"
            "    return sum(numbers) / len(numbers)\n\n"
            "print(average([]))"
        ),
        "explanation": (
            "Check for an empty list before computing the average. "
            "`len([])` returns 0, causing division by zero."
        ),
    },

    # ── IndexError ─────────────────────────────────────────────────────────
    {
        "error_type": "IndexError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in <module>\n"
            "    print(items[5])\n"
            "IndexError: list index out of range"
        ),
        "buggy_code": (
            "items = [10, 20, 30]\n"
            "print(items[5])"
        ),
        "fixed_code": (
            "items = [10, 20, 30]\n"
            "index = 5\n"
            "if index < len(items):\n"
            "    print(items[index])\n"
            "else:\n"
            "    print(f'Index {index} is out of range (list has {len(items)} items)')"
        ),
        "explanation": (
            "Always validate that the index is within [0, len(list)-1] before "
            "accessing it, or use a try/except IndexError block."
        ),
    },
    {
        "error_type": "IndexError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 4, in get_last\n"
            "    return data[-1]\n"
            "IndexError: list index out of range"
        ),
        "buggy_code": (
            "def get_last(data):\n"
            "    return data[-1]\n\n"
            "result = get_last([])\n"
            "print(result)"
        ),
        "fixed_code": (
            "def get_last(data):\n"
            "    if not data:\n"
            "        return None\n"
            "    return data[-1]\n\n"
            "result = get_last([])\n"
            "print(result)"
        ),
        "explanation": (
            "Negative indexing on an empty list raises IndexError. "
            "Check `if not data` before accessing any element."
        ),
    },

    # ── KeyError ───────────────────────────────────────────────────────────
    {
        "error_type": "KeyError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in <module>\n"
            "    print(user['email'])\n"
            "KeyError: 'email'"
        ),
        "buggy_code": (
            "user = {'name': 'Alice', 'age': 30}\n"
            "print(user['email'])"
        ),
        "fixed_code": (
            "user = {'name': 'Alice', 'age': 30}\n"
            "print(user.get('email', 'No email provided'))"
        ),
        "explanation": (
            "Use `dict.get(key, default)` to safely access a key that may be absent. "
            "Alternatively check `if 'email' in user` before accessing."
        ),
    },
    {
        "error_type": "KeyError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"config.py\", line 5, in load\n"
            "    return settings['database']['host']\n"
            "KeyError: 'database'"
        ),
        "buggy_code": (
            "settings = {'app': {'debug': True}}\n\n"
            "def load():\n"
            "    return settings['database']['host']\n\n"
            "print(load())"
        ),
        "fixed_code": (
            "settings = {'app': {'debug': True}}\n\n"
            "def load():\n"
            "    db = settings.get('database', {})\n"
            "    return db.get('host', 'localhost')\n\n"
            "print(load())"
        ),
        "explanation": (
            "Chain `.get()` calls for nested dict access. "
            "Each level falls back to an empty dict so the next `.get()` is safe."
        ),
    },

    # ── TypeError ──────────────────────────────────────────────────────────
    {
        "error_type": "TypeError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in <module>\n"
            "    result = 'Score: ' + 42\n"
            "TypeError: can only concatenate str (not \"int\") to str"
        ),
        "buggy_code": (
            "score = 42\n"
            "result = 'Score: ' + score\n"
            "print(result)"
        ),
        "fixed_code": (
            "score = 42\n"
            "result = f'Score: {score}'\n"
            "print(result)"
        ),
        "explanation": (
            "Python does not implicitly convert integers to strings during "
            "concatenation. Use an f-string or `str(score)` to convert first."
        ),
    },
    {
        "error_type": "TypeError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 4, in <module>\n"
            "    total = add(3, '4')\n"
            "TypeError: unsupported operand type(s) for +: 'int' and 'str'"
        ),
        "buggy_code": (
            "def add(a, b):\n"
            "    return a + b\n\n"
            "total = add(3, '4')\n"
            "print(total)"
        ),
        "fixed_code": (
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n\n"
            "total = add(3, int('4'))\n"
            "print(total)"
        ),
        "explanation": (
            "Ensure both operands share the same type before using `+`. "
            "Convert `'4'` to `int('4')` at the call site, or add type coercion "
            "inside the function."
        ),
    },

    # ── AttributeError ─────────────────────────────────────────────────────
    {
        "error_type": "AttributeError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in <module>\n"
            "    print(name.upper())\n"
            "AttributeError: 'NoneType' object has no attribute 'upper'"
        ),
        "buggy_code": (
            "name = None\n"
            "print(name.upper())"
        ),
        "fixed_code": (
            "name = None\n"
            "if name is not None:\n"
            "    print(name.upper())\n"
            "else:\n"
            "    print('Name is not set')"
        ),
        "explanation": (
            "A variable set to `None` has no string methods. Always check for "
            "`None` before calling methods on values that could be `None`."
        ),
    },
    {
        "error_type": "AttributeError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 3, in <module>\n"
            "    items.push(4)\n"
            "AttributeError: 'list' object has no attribute 'push'"
        ),
        "buggy_code": (
            "items = [1, 2, 3]\n"
            "items.push(4)\n"
            "print(items)"
        ),
        "fixed_code": (
            "items = [1, 2, 3]\n"
            "items.append(4)\n"
            "print(items)"
        ),
        "explanation": (
            "Python lists use `.append()` to add an element, not `.push()` "
            "(which is JavaScript syntax). Use `dir(obj)` to list valid methods."
        ),
    },

    # ── NameError ──────────────────────────────────────────────────────────
    {
        "error_type": "NameError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in <module>\n"
            "    print(mesage)\n"
            "NameError: name 'mesage' is not defined"
        ),
        "buggy_code": (
            "message = 'Hello, world!'\n"
            "print(mesage)"
        ),
        "fixed_code": (
            "message = 'Hello, world!'\n"
            "print(message)"
        ),
        "explanation": (
            "The variable name `mesage` is a typo for `message`. "
            "Python is case-sensitive and requires exact spelling."
        ),
    },
    {
        "error_type": "NameError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 5, in <module>\n"
            "    print(total)\n"
            "NameError: name 'total' is not defined"
        ),
        "buggy_code": (
            "def calculate():\n"
            "    total = 100\n\n"
            "calculate()\n"
            "print(total)"
        ),
        "fixed_code": (
            "def calculate():\n"
            "    total = 100\n"
            "    return total\n\n"
            "result = calculate()\n"
            "print(result)"
        ),
        "explanation": (
            "`total` is a local variable inside `calculate()` and is not accessible "
            "outside. Return it from the function and assign the return value."
        ),
    },

    # ── ImportError ────────────────────────────────────────────────────────
    {
        "error_type": "ImportError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 1, in <module>\n"
            "    import numpay\n"
            "ModuleNotFoundError: No module named 'numpay'"
        ),
        "buggy_code": (
            "import numpay as np\n\n"
            "arr = np.array([1, 2, 3])\n"
            "print(arr)"
        ),
        "fixed_code": (
            "import numpy as np\n\n"
            "arr = np.array([1, 2, 3])\n"
            "print(arr)"
        ),
        "explanation": (
            "`numpay` is a typo for `numpy`. Install it with `pip install numpy` "
            "and correct the import spelling."
        ),
    },
    {
        "error_type": "ImportError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 1, in <module>\n"
            "    from math import squrt\n"
            "ImportError: cannot import name 'squrt' from 'math'"
        ),
        "buggy_code": (
            "from math import squrt\n\n"
            "print(squrt(16))"
        ),
        "fixed_code": (
            "from math import sqrt\n\n"
            "print(sqrt(16))"
        ),
        "explanation": (
            "`squrt` is a typo for `sqrt`. Check the module's documentation "
            "or use `dir(math)` to list available names."
        ),
    },

    # ── ValueError ─────────────────────────────────────────────────────────
    {
        "error_type": "ValueError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in <module>\n"
            "    age = int('twenty')\n"
            "ValueError: invalid literal for int() with base 10: 'twenty'"
        ),
        "buggy_code": (
            "user_input = 'twenty'\n"
            "age = int(user_input)\n"
            "print(f'Age: {age}')"
        ),
        "fixed_code": (
            "user_input = 'twenty'\n"
            "try:\n"
            "    age = int(user_input)\n"
            "    print(f'Age: {age}')\n"
            "except ValueError:\n"
            "    print(f\"'{user_input}' is not a valid integer.\")"
        ),
        "explanation": (
            "`int()` raises ValueError for non-numeric strings. Wrap in a "
            "try/except block to handle invalid user input gracefully."
        ),
    },
    {
        "error_type": "ValueError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in <module>\n"
            "    idx = fruits.index('mango')\n"
            "ValueError: 'mango' is not in list"
        ),
        "buggy_code": (
            "fruits = ['apple', 'banana', 'cherry']\n"
            "idx = fruits.index('mango')\n"
            "print(idx)"
        ),
        "fixed_code": (
            "fruits = ['apple', 'banana', 'cherry']\n"
            "if 'mango' in fruits:\n"
            "    idx = fruits.index('mango')\n"
            "    print(idx)\n"
            "else:\n"
            "    print('mango not found in the list')"
        ),
        "explanation": (
            "`list.index()` raises ValueError if the element is absent. "
            "Check membership with `in` before calling `.index()`."
        ),
    },

    # ── RecursionError ─────────────────────────────────────────────────────
    {
        "error_type": "RecursionError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in factorial\n"
            "    return n * factorial(n)\n"
            "  [Previous line repeated 996 more times]\n"
            "RecursionError: maximum recursion depth exceeded"
        ),
        "buggy_code": (
            "def factorial(n):\n"
            "    return n * factorial(n)\n\n"
            "print(factorial(5))"
        ),
        "fixed_code": (
            "def factorial(n):\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)\n\n"
            "print(factorial(5))"
        ),
        "explanation": (
            "The recursive call must pass `n - 1` (not `n`) so the input shrinks "
            "toward the base case `n <= 1`.  Without this the recursion is infinite."
        ),
    },
    {
        "error_type": "RecursionError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in count_down\n"
            "    count_down(n)\n"
            "  [Previous line repeated 996 more times]\n"
            "RecursionError: maximum recursion depth exceeded in comparison"
        ),
        "buggy_code": (
            "def count_down(n):\n"
            "    if n == 0:\n"
            "        print('Done')\n"
            "    count_down(n)\n\n"
            "count_down(3)"
        ),
        "fixed_code": (
            "def count_down(n):\n"
            "    if n == 0:\n"
            "        print('Done')\n"
            "        return\n"
            "    print(n)\n"
            "    count_down(n - 1)\n\n"
            "count_down(3)"
        ),
        "explanation": (
            "The base case check was missing a `return` statement, so the recursive "
            "call `count_down(n)` still executed even when n == 0.  Add `return` "
            "after printing 'Done' and decrement n in the recursive call."
        ),
    },

    # ── FileNotFoundError ──────────────────────────────────────────────────
    {
        "error_type": "FileNotFoundError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 2, in <module>\n"
            "    with open('data.txt') as f:\n"
            "FileNotFoundError: [Errno 2] No such file or directory: 'data.txt'"
        ),
        "buggy_code": (
            "with open('data.txt') as f:\n"
            "    content = f.read()\n"
            "print(content)"
        ),
        "fixed_code": (
            "from pathlib import Path\n\n"
            "file_path = Path('data.txt')\n"
            "if file_path.exists():\n"
            "    content = file_path.read_text()\n"
            "    print(content)\n"
            "else:\n"
            "    print(f\"File '{file_path}' not found.\")"
        ),
        "explanation": (
            "Check whether the file exists with `Path.exists()` before opening it. "
            "Alternatively wrap `open()` in a try/except FileNotFoundError block."
        ),
    },
    {
        "error_type": "FileNotFoundError",
        "language": "python",
        "error_message": (
            "Traceback (most recent call last):\n"
            "  File \"main.py\", line 3, in load_config\n"
            "    with open(path) as f:\n"
            "FileNotFoundError: [Errno 2] No such file or directory: 'config/settings.json'"
        ),
        "buggy_code": (
            "import json\n\n"
            "def load_config(path):\n"
            "    with open(path) as f:\n"
            "        return json.load(f)\n\n"
            "cfg = load_config('config/settings.json')\n"
            "print(cfg)"
        ),
        "fixed_code": (
            "import json\n"
            "from pathlib import Path\n\n"
            "def load_config(path: str) -> dict:\n"
            "    p = Path(path)\n"
            "    if not p.exists():\n"
            "        raise FileNotFoundError(f'Config file not found: {p.resolve()}')\n"
            "    with p.open() as f:\n"
            "        return json.load(f)\n\n"
            "try:\n"
            "    cfg = load_config('config/settings.json')\n"
            "    print(cfg)\n"
            "except FileNotFoundError as e:\n"
            "    print(e)"
        ),
        "explanation": (
            "Resolve the path and check existence before opening. "
            "Raise a descriptive FileNotFoundError with the resolved absolute path "
            "to make debugging easier."
        ),
    },
]


# ---------------------------------------------------------------------------
# Seeding function
# ---------------------------------------------------------------------------


def seed(clear_existing: bool = False) -> None:
    """Populate the FAISS vector store with all seed entries.

    Args:
        clear_existing: If ``True``, delete the saved index first and start
                        from scratch.  Defaults to ``False`` (append mode —
                        skips seeding if the store already has data).
    """
    from pathlib import Path
    from app.config import FAISS_INDEX_PATH

    store = get_vector_store()

    if clear_existing:
        store._index.reset()          # type: ignore[attr-defined]
        store._metadata.clear()
        logger.info("seed: cleared existing index.")

    if store.size > 0 and not clear_existing:
        logger.info(
            "seed: store already contains %d vectors — skipping. "
            "Run with clear_existing=True to re-seed.",
            store.size,
        )
        return

    logger.info("seed: adding %d entries to FAISS …", len(SEED_ENTRIES))
    store.add_batch(SEED_ENTRIES)
    store.save()

    logger.info(
        "seed: done. %d vectors saved to %s.", store.size, FAISS_INDEX_PATH
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Seed the Code Mentor Agent FAISS vector store with common Python errors."
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear any existing index before seeding.",
    )
    args = parser.parse_args()
    seed(clear_existing=args.clear)
