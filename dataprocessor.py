from pdfreader import read_pdf
from chunker import chunk_pages
from embedder import embed_chunks
from vectorstore import vector_data_to_upsert

path_pdf = "./resources/HR_Policy_Sample.pdf" 

def run():
    pages = read_pdf(path_pdf)
    chunks = chunk_pages(pages)
    embeddings = embed_chunks(chunks)
    vector_data_to_upsert(chunks,embeddings,namespace="hr_policy")

if __name__ == "__main__":
    run()