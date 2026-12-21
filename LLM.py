import numpy as np
import pymupdf
import ollama

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class StudyAI:
    def __init__(self, model="qwen3:8b", chunk_size=300):

        self.model = model
        self.chunk_size = chunk_size

        self.documents = []
        self.sources = []

        self.vectorizer = TfidfVectorizer()
        self.X = None

    def read_file(self, file):

        file = Path(file)

        if file.suffix.lower() == ".pdf":
            with pymupdf.open(file) as pdf:
                return [(page.number + 1, page.get_text()) for page in pdf]

        elif file.suffix.lower() in [".py", ".txt", ".md"]:
            return [(None, file.read_text(encoding="utf-8-sig"))]

        return []

    def chunk_text(self, text):

        words = text.split()

        chunks = []

        for i in range(0, len(words), self.chunk_size):
            chunk = words[i : i + self.chunk_size]

            chunks.append(" ".join(chunk))

        return chunks

    def add_folder(self, folder):

        folder = Path(folder)

        for file in folder.rglob("*"):
            if file.is_file():
                pages = self.read_file(file)

                for page, text in pages:
                    chunks = self.chunk_text(text)

                    for chunk in chunks:
                        self.documents.append(chunk)

                        self.sources.append({"file": str(file), "page": page})

        self.X = None

        print(f"Number of documents: {len(self.documents)}")

    def build_database(self):

        if not self.documents:
            raise ValueError("No documents loaded.")

        self.X = self.vectorizer.fit_transform(self.documents)

        print(f"Matrix dimensions: {self.X.shape}")

    def search(self, question, k=5):

        if self.X is None:
            raise ValueError("Run build_database() first.")

        q = self.vectorizer.transform([question])

        similarity = cosine_similarity(q, self.X).flatten()

        indices = np.argsort(similarity)[::-1][:k]

        results = []

        for i in indices:
            if similarity[i] > 0:
                results.append(
                    {
                        "score": similarity[i],
                        "source": self.sources[i],
                        "text": self.documents[i],
                    }
                )

        return results

    def ask(self, question, k=5):

        results = self.search(question, k)

        if not results:
            return "Ingen relevante dokumenter fundet."

        context = "\n\n".join(f"Source: {r['source']}\n{r['text']}" for r in results)

        prompt = f"""
        Answer the question using the provided material.

        Explain mathematical calculations step by step.
        Cite the relevant files and page numbers.
        If the material is insufficient, state this clearly.

        Material:
        {context}

        Question:
        {question}
        """

        response = ollama.chat(
            model=self.model, messages=[{"role": "user", "content": prompt}]
        )

        return response["message"]["content"]


AI = StudyAI()

AI.add_folder("Dokumenter")

AI.build_database()

print(Path.cwd())
print(Path("Dokumenter").exists())

print(len(AI.documents))
print(len(AI.sources))

print(AI.documents[0])
print(AI.sources[0])

results = AI.search("Vasicek model", k=3)

for result in results:
    print(result["source"])
    print(result["score"])
    print(result["text"])
    print("-" * 50)


answer = AI.ask(
    """
    Derive the stationary distribution of the
    Vasicek model using the notation from my slides.
    Explain every mathematical step.
    """,
    k=5,
)

print(answer)
