# Technical document Q&A app using RAG 

 This is is a small app where you input PDF documents so that you can ask questions about the PDF contents.

 The pipeline looks like this:

 PDFs  -> Chunks -> Embeddings -> Store in a vector db -> Pass a query -> Generate query embeddings -> Retrieve relevant chunks from vector db ->
 Build context from relevant chunks -> Generate LLM prompt using the context -> Pass the prompt to the LLM API -> Natural language answer.
 
 Generated answers will contain source citations which include document name and page number.
 
I'm using two chunking strategies:
- Fixed token size using tiktoken
- Sentence based chunking using nltk

For generating embeddings I'm using Cohere embed, for the vector database Chromadb, and Cohere Chat for generating natural language answers.
