from typing import List
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, HttpUrl

from langchain_pipes.load_and_clean_urls import ImageUrlList


class ProductExtractionResult(BaseModel):
    url: HttpUrl
    products: str
    unclear: Optional[str] = None


class ExtractProductsPipe(Runnable[List[ImageUrlList], List[ProductExtractionResult]]):
    def __init__(self, llm):
        self.llm = llm
        self.template = ChatPromptTemplate(
            [
                ("system",
                 "As an expert retail product merchandiser, list out all the products from the image.\n\nUse the following format\n2 x 400g cans cannellini beans\n2 clove/s garlic, finely chopped\n5 tbsp soured cream\n\nCouple of notes\n- do not list out any non-food product\n- when in doubt, do not list out the product but do mention at the bottom potential list of products that was missed out because they are unclear"),
                (
                    "human",
                    [
                        {"type": "image_url", "image_url": {"url": "{image_url}"}},
                    ],
                ),
            ]
        )

    def invoke(self, images: List[ImageUrlList], config=None, **kwargs) -> List[ProductExtractionResult]:
        results = []
        for img in images:
            full_prompt = self.template.invoke({"image_url": f"{str(img)}"})
            out = self.llm.invoke(full_prompt)
            products, unclear = self._parse_output(out.content)
            results.append(ProductExtractionResult(url=img, products=products, unclear=unclear))
        return results

    def _parse_output(self, text: str):
        lines = text.strip().splitlines()
        products = []
        unclear = []
        for line in lines:
            if line.lower().startswith('potential list of products'):
                unclear.append(line)
            else:
                products.append(line)
        return '\n'.join(products), '\n'.join(unclear) if unclear else None
