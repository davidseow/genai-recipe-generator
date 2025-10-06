import argparse

from langchain_core.runnables import RunnableSequence
from langchain_google_vertexai import ChatVertexAI

from langchain_pipes.extract_products import ExtractProductsPipe
from langchain_pipes.load_and_clean_urls import LoadAndCleanUrlsPipe
from langchain_pipes.verify_output import VerifyOutputPipe


def main():
    parser = argparse.ArgumentParser(description='Food Product Extractor')
    parser.add_argument('file', type=str, help='Path to text file with image URLs')
    args = parser.parse_args()
    llm = ChatVertexAI(model='gemini-2.0-flash-lite-001',
                       temperature=0,
                       max_tokens=1000,
                       max_retries=0,
                       response_mime_type='text/plain'
                       )
    pipe = RunnableSequence(
        LoadAndCleanUrlsPipe(),
        ExtractProductsPipe(llm),
        # VerifyOutputPipe()
    )
    results = pipe.invoke(args.file)
    for r in results:
        print(f'URL: {r.url}')
        print(r.products)
        if r.unclear:
            print(r.unclear)
        print('-' * 40)


if __name__ == '__main__':
    main()
