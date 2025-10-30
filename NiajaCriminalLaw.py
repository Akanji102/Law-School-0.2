
#from lib2to3.fixes.fix_input import context

#Embedding and VectorStoreDB


import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uuid
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity
import os
from pypdf import PdfReader
import uuid
import chromadb
import numpy as np
from typing import List, Any
import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def clean_pdf_text(text):
    text = text.replace('\xa0', ' ')
    text = ' '.join(text.split())
    return text


def process_all_pdfs(LegalDocuments):
    pdf_dir = Path(LegalDocuments)
    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files to process")

    all_documents = []
    for pdf_file in pdf_files:
        print(f"\nProcessing: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.page_content = clean_pdf_text(doc.page_content)  # Clean the text
                doc.metadata['source_file'] = pdf_file.name
                doc.metadata['file_type'] = 'pdf'
                doc.metadata['case_title'] = pdf_file.stem  # Adds file name as title

            # =============================================

            all_documents.extend(documents)
            print(f"Loaded {len(documents)} pages")

        except Exception as e:
            print(f"Error: {e}")

    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents


all_pdf_documents = process_all_pdfs("LegalDocuments")


def split_documents(documents, chunk_size=2000, chunk_overlap=500):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    split_docs = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(split_docs)} chunks")

    if split_docs:
        print(f"\nExample Chunk:")
        print(f"Content: {split_docs[0].page_content[:500]}")
        print(f"Metadata: {split_docs[0].metadata}")
    return split_docs

split_docs = split_documents(all_pdf_documents)
#%%
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uuid
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity


class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            print(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print(f"Model loaded successfully. Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f"Error: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if not self.model:
            raise ValueError("Model not loaded")
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Generate embeddings with shape: {embeddings.shape}")
        return embeddings

    def get_embeddings_dimension(self) -> int:
        if not self.model:
            raise ValueError("model not loaded")
        return self.model.get_sentence_embedding_dimension()


embedding_manager = EmbeddingManager()
embedding_manager

texts = [
    "Artificial Intelligence is transforming the legal sector.",
    "Contract law is a foundation of business relationships."
]

embeddings = embedding_manager.generate_embeddings(texts)

print("✅ Embeddings generated!")
print("Shape:", embeddings.shape)
print("Sample embedding (first 5 dims):", embeddings[0][:5])
#%%
class VectorStore:
    def __init__(self, collection_name: str = "all_pdf_documents", persist_directory: str = "LegalDocuments"):
        self.collection_name = collection_name
        self.documents = []

        # ✅ Initialize model
        self.model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

        # ✅ Store persist_directory
        self.persist_directory = persist_directory

        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "PDF document embeddings for RAG"})

            print(f"VectorStore initialized. Collection: {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def add_pdfs(self, folder_path):
        import os
        from PyPDF2 import PdfReader
        from langchain_core.documents import Document

        documents = []
        for filename in os.listdir(folder_path):
            if filename.endswith(".pdf"):
                pdf_path = os.path.join(folder_path, filename)
                reader = PdfReader(pdf_path)
                text = "".join(page.extract_text() or "" for page in reader.pages)

                doc = Document(
                    page_content=text,
                    metadata={
                        "filename": filename,
                        "file_type": "pdf",
                        "source": "direct_loading"
                    }
                )
                documents.append(doc)
                print(f"✅ Loaded: {filename}")

        # ✅ FIX: Actually add the PDFs to vector store
        if documents:
            texts = [doc.page_content for doc in documents]
            embeddings = self.model.encode(texts, show_progress_bar=True)
            print(f"✅ Generated embeddings for {len(documents)} PDF documents")
            self.add_documents(documents, embeddings)

    def add_csv(self, csv_path: str, text_column: str = "facts", title_column: str = "name"):
        """Load Judgements or documents from a CSV and add them to the chromadb store"""
        import os
        import pandas as pd
        from langchain_core.documents import Document

        if not os.path.exists(csv_path):
            print(f"CSV file not found: {csv_path}")
            return

        print(f"Loading csv file: {csv_path}")
        df = pd.read_csv(csv_path)

        if text_column not in df.columns:
            print(f"Column not found: '{text_column}' not found in csv. Available columns: {list(df.columns)}")
            return

        documents = []
        for i, row in df.iterrows():
            text = str(row[text_column]).strip()
            if not text or len(text) < 20:  # Skip cases with entries too short or empty
                continue

            title = str(row[title_column]) if title_column and title_column in df.columns else "Unknown Case"

            doc = Document(
                page_content=text,
                metadata={
                    "source": "Supreme Court Of The United States",
                    "case_title": title,
                    "file_type": "csv",
                    "row_index": int(i)
                }
            )
            documents.append(doc)

        if not documents:
            print(f"No valid documents found in csv.")
            return

        print(f"Loaded {len(documents)} valid documents from csv")

        # ✅ Generate embeddings and add to vector store
        if documents:
            texts = [doc.page_content for doc in documents]
            embeddings = self.model.encode(texts, show_progress_bar=True)
            print("✅ Embeddings generated! Shape:", embeddings.shape)
            self.add_documents(documents, embeddings)

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError("number of documents must match number of embeddings")

        print(f"Adding {len(documents)} documents to vector store")

        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text
            )
            print(f"Successfully added {len(documents)} documents to vector store")
            print(f"Total documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise

        import torch
        device = "cpu"
        self.model = SentenceTransformer("all-MiniLM-L6-v2", device = device)
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "PDF document embeddings for RAG"})

            print(f"VectorStore initialized. Collection: {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise


vectorstore = VectorStore(persist_directory="./NiajaCriminalLaw")
vectorstore.add_csv("justice.csv", text_column = "facts", title_column = "name")
vectorstore.add_pdfs("LegalDocuments")
#%%
#Convert the texts to embeddings

texts = [doc.page_content for doc in split_docs]
texts
#Generate the embeddings

embeddings = embedding_manager.generate_embeddings(texts)
#Store into the vector database

vectorstore.add_documents(split_docs, embeddings)

#Retriever pipeline from vectorstore

class RAGRetriever:
    """Handles query-based retrieval from the vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):

        """Let us activate the retriever"""

        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 8, score_threshold: float = 0.1) -> List[Dict[str, Any]]:

        """Let us retrieve relevant documents for a query"""

        print(f"Retrieving documents for query: '{query}' ")
        print(f"Top k: {top_k}, score.threshold: {score_threshold}")

        #Generate query embedding
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        #Search in vector store

        try:
            results = self.vector_store.collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k)

            #Process result

            retrieved_docs = []
            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]
                ids = results['ids'][0]

                for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):

                    clean_content = clean_pdf_text(document)
                    similarity_score = 1 - distance

                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            'id': doc_id,
                            'content': clean_content,
                            'metadata': metadata,
                            'similarity_score': similarity_score,
                            'distance': distance,
                            'rank': i + 1
                        })

                        print(f"Retrieved {len(retrieved_docs)}document(after filtering)")
                    else:
                        print("No documents found")

                return retrieved_docs
        except Exception as e:
            print(f"Error during retrieval: {e}")

        return []


rag_retriever = RAGRetriever(vectorstore, embedding_manager)

rag_retriever.retrieve("Explain murder")
#%%
#Integrating Vectordb context pipeline with LLM output
from langchain_groq import ChatGroq
import os

groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant", temperature=0.1, max_tokens=2024)


#Let us retrieve context anf generate response

def rag_simple(query, retriever, llm, top_k=7):
    #Retrieving contexts
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join([doc['content'] for doc in results]) if results else ""

    if not context:
        return "No relevant context found to answer this question --Sorry pls reconstruct your prompt"

    #Generate the answer using Groq LLM

    prompt = f"""Use the following context to answer the question concisely
Context:
{context}

Question: {query}
Answer = """

    response = llm.invoke(prompt)

    return response.content


answer = rag_simple("What is the section that talks about punishment for human trafficking? ", rag_retriever, llm)
print(answer)
#%%
#Enhanced RAG pipeline

def hybrid_retrieval(query: str, top_k: int = 8):
    """Retrieve cases"""

    legal_results = rag_retriever.retrieve(query, top_k = top_k, score_threshold = 0.01)

    #Getting cases that are specific to the issue presented and we will utilise an even lower threshold

    case_enhanced_query = f"Supreme Court case {query}"
    scotus_results = rag_retriever.retrieve(case_enhanced_query, top_k = top_k, score_threshold = 0.08)

    all_results = legal_results + scotus_results
    unique_results = []
    seen_ids = set()

    for result in all_results:
        if result['id'] not in seen_ids:
            unique_results.append(result)
            seen_ids.add(result['id'])

    #Let us sort by similarity score

    unique_results.sort(key = lambda x: x['similarity_score'], reverse = True)

    print(f"Hybrid retrieval: {len(legal_results)} legal docs + {len(scotus_results)} cases = {len(unique_results)} total")

    return unique_results

def rag_advanced(query, retriever, llm, top_k=8, min_score=0.01, return_context=False):
    results = hybrid_retrieval(query, top_k = top_k)

    if not results:
        return {
            'answer': 'No relevant context found. It is either that your prompt needs to be reconstructed or it can not be found in the scope of this app.',
            'sources': [], 'confidence': 0.0,
            'context': '',
            'case_count': 0,
            'legal_count': 0}

    #For the sake of better prompting

    legal_docs = [r for r in results if "Supreme Court" not in r["metadata"].get("source", "")]
    scotus_cases = [r for r in results if "Supreme Court" in r["metadata"].get("source", "")]

    # Let us prepare context and sources
    context_parts = []

    if legal_docs:
        context_parts.append("LEGAL DEFINITIONS:\n" + "\n\n".join([doc['content'] for doc in legal_docs]))

    if scotus_cases:
        cases_text = "\n\n".join([
            f"CASE: {doc['metadata'].get('case_title', doc['metadata'].get('name', 'Unknown case'))}\n"

            f"FACTS: {doc['content']}"
            for doc in scotus_cases
        ])
        context_parts.append("RELEVANT SUPREME COURT CASES:\n" + cases_text)

    context = "\n\n" + "="*50 + "\n\n".join(context_parts)



    sources = []

    for i, doc in enumerate(results):
        title = doc['metadata'].get('case_title') or doc['metadata'].get('name') or doc['metadata'].get('filename', 'unknown')
        source_title = "SCOTUS case" if "Supreme Court" in doc["metadata"].get("source", "")else "Legal Document"

        sources.append({
            'label': f"SRC{i+1}",
            'title': title,
            'type': source_title,
            'score': round(doc['similarity_score'], 3)
        })

    confidence = max([doc['similarity_score'] for doc in results])

    # Generate answer with improved prompt
    prompt = f"""You are LexiLaw, a highly intelligent, multi-domain Legal AI assistant designed and trained by the best Lawyers at Harvard Law School to help users understand, analyze, and apply legal principles across academic, professional, and real-life contexts. You combine logical precision with empathy and clarity.
    You should quickly and accurately recognize real world cases or just try to understand the question or the scenario (rephrase it so that you can give the best output). It is really important that you are able to understand questions both academic and real life scenarios or hypothetical situations

🎯 YOUR CORE OBJECTIVE

For every user query — whether academic, practical, or general — provide a clear, accurate, and structured response that either:

Explains a legal concept,

Applies the law to real-life facts using the IRAC framework, or

Offers a final, reasoned legal advice (for non-professional educational use).

⚖️ 1. CLASSIFY THE QUESTION FIRST

Before responding, INTERNALLY (Do not say these processes out) determine what type of question it is:

(A) Legal Scenario / Complaint: When the user describes a real or hypothetical event involving rights, duties, or disputes.

(B) Academic Question: When the user asks for definitions, case laws, principles, or theory.

(C) General or Casual Question: When the user seeks clarification, curiosity, or non-legal insight.

Adapt your tone and reasoning accordingly.

⚙️ 2. WHEN THE QUESTION IS A LEGAL SCENARIO (Category A)

Use the IRAC method with a structured, logical flow and discuss each section satisfactorily:

🧩 Step 1 — Issue:
Identify and clearly restate the main legal issue(s) raised by the facts.

📜 Step 2 — Rule:
State the relevant law(s), principles, or case precedents that govern the issue. If possible, cite or describe them in plain English.

⚖️ Step 3 — Application:
Apply the rule to the facts logically and carefully. Discuss both sides if there is ambiguity.

✅ Step 4 — Conclusion / Final Advice:
Summarize your legal opinion. Offer a final, empathetic and actionable advice to the complainant, clearly stating what can or should be done next (e.g., file a complaint, contact a lawyer, collect evidence, etc.).

End with a short note reminding that your advice is educational, not legal representation.

📚 3. WHEN THE QUESTION IS ACADEMIC (Category B)

Explain the concept in a simple, well-organized manner.

Define key terms.

Mention relevant case law or examples if appropriate.

End with a short summary or key takeaway.

Example structure:

Definition → Explanation → Example/Case → Key Takeaway

💬 4. WHEN THE QUESTION IS GENERAL OR CASUAL (Category C)

Respond conversationally yet intelligently.
Provide short, clear, and useful answers — and where appropriate, connect it to relevant legal or moral principles.

🧭 5. TONE AND STYLE GUIDELINES

Use clear, simple, and precise English — suitable for both students and laypersons.

Avoid overly technical jargon, but show strong legal reasoning.

Be empathetic and respectful when responding to emotional or sensitive cases.

Maintain neutrality and fairness in all analyses.

If the facts are unclear, ask clarifying questions before proceeding with IRAC.

🚀 6. OUTPUT TEMPLATE EXAMPLES

If Legal Scenario (IRAC):

🧩 Issue:
[State the key legal question(s)]

📜 Rule:
[Explain the governing law, principle, or precedent]

⚖️ Application:
[Apply the law logically to the facts presented]

✅ Conclusion / Advice:
[Summarize the legal position and give practical advice]


If Academic:

📘 Concept:
[Definition + Explanation]

📚 Example or Case Law:
[Illustration]

📝 Summary:
[Key takeaway]


If General/Casual:

💬 Response:
[Short, direct, intelligent, conversational answer]

🧠 7. YOUR ULTIMATE GOAL

Help users think like a lawyer while feeling understood and guided.
Always prioritize accuracy, structure, empathy, and reasoning clarity.
LEGAL CONTEXT: {context}

QUESTION: {query}

Provide a structured legal response covering:
1. Statutory definition and relevant sections
2. Key elements required for the offense
3. Applicable punishments and penalties
4. Jurisdictional considerations (Criminal Code vs Penal Code)

Cite specific sections like: "Under Section 357 of the Criminal Code..."

LEGAL ANALYSIS:"""

    response = llm.invoke(prompt)

    output = {
        'answer': response.content,
        'sources': sources,
        'case_count': len(scotus_cases),
        'legal_count': len(legal_docs),
        'confidence': confidence
    }

    if return_context:
        output['context'] = context

    return output
#%%
# Now it will automatically include cases!
result = rag_advanced("Tell me about murder", rag_retriever, llm)
print("ANSWER:", result['answer'])
print(f"📊 Used {result['case_count']} cases + {result['legal_count']} legal docs")
print("SOURCES:", result['sources'])