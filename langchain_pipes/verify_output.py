import re
from typing import List

from langchain_core.runnables import Runnable

from langchain_pipes.extract_products import ProductExtractionResult


class VerifyOutputPipe(Runnable[List[ProductExtractionResult], List[ProductExtractionResult]]):
    def invoke(self, results: List[ProductExtractionResult], config=None, **kwargs) -> List[ProductExtractionResult]:
        valid = []
        for r in results:
            if self._is_valid_format(r.products):
                valid.append(r)
            else:
                print(f'Invalid format for product - {r.products}, throwing..')
        return valid

    def _is_valid_format(self, text: str) -> bool:
        pattern = re.compile(r'^(\d+\s*x\s*)?([\w\s/]+),?([\w\s,.-]*)$', re.MULTILINE)
        return all(pattern.match(line) for line in text.strip().splitlines() if line)
