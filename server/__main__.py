import asyncio
from .runtime import amain
from .serve_options import parse

if __name__ == "__main__":
    asyncio.run(amain(parse()))
