import base64
from typing import List

import requests
from langchain_core.runnables import Runnable
from pydantic import BaseModel, HttpUrl


class ImageData(BaseModel):
    url: HttpUrl
    base64_image: str


def download_image_as_base64(url: str) -> str:
    resp = requests.get(url)
    resp.raise_for_status()
    return base64.b64encode(resp.content).decode('utf-8')


class DownloadImagePipe(Runnable[List[str], List[ImageData]]):
    def invoke(self, urls: List[str], config=None, **kwargs) -> List[ImageData]:
        result = []
        for url in urls:
            b64 = download_image_as_base64(url)
            result.append(ImageData(url=url, base64_image=b64))
        return result
