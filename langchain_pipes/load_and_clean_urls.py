import re
from typing import List

from langchain_core.runnables import Runnable
from pydantic import BaseModel, HttpUrl, validator
from pydantic import ValidationError


class ImageUrlList(BaseModel):
    urls: List[HttpUrl]

    @validator('urls', pre=True, each_item=True)
    def validate_url(cls, v):
        if len(v) > 255:
            raise ValueError('URL too long')
        if not re.match(r'^[\x00-\x7F]+$', v):
            raise ValueError('Non-latin characters in URL')
        return v


class LoadAndCleanUrlsPipe(Runnable[str, List[str]]):
    """
    Runnable to load and clean URLs from a text file.
    Input: file path (str)
    Output: List of cleaned URLs (List[str])
    """

    def invoke(self, file_path: str, config=None, **kwargs) -> List[str]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        if '\x00' in content:
            raise ValueError('File appears to be binary')
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        cleaned = []
        for line in lines:
            if len(line) > 255:
                continue
            if not re.match(r'^[\x00-\x7F]+$', line):
                continue
            if not re.match(r'^https?://', line):
                continue
            cleaned.append(line)
        try:
            return ImageUrlList(urls=cleaned).urls
        except ValidationError as e:
            raise ValueError(f'Invalid URLs: {e}')
