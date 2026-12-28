"""Allow running as `python3 -m glm_pricing`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
