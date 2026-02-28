import express from "express";
import multer from "multer";
import fs from "fs";
import dotenv from "dotenv";
import fetch from "node-fetch";
import { ChromaClient } from "chromadb";
import { GoogleGenerativeAI } from "@google/generative-ai";

dotenv.config();

const app = express();
const PORT = process.env.PORT || 3000;
app.use(express.json());

// creation of a client
const chroma = new ChromaClient({
  path: process.env.CHROMA_DB_HOST || "http://localhost:8000",
});
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const gemini = genAI.getGenerativeModel({
  model: process.env.LLM_MODEL_NAME || "gemini-2.5-flash",
});
const collection = await chroma.getOrCreateCollection({ name: "documents" });
const upload = multer({ dest: process.env.RAG_DATA_DIR || "uploads/" });


function chunkText(
  text,
  chunkSize = parseInt(process.env.CHUNK_LENGTH) || 500,
) {
  const chunks = [];
  let start = 0;
  while (start < text.length) {
    chunks.push(text.slice(start, start + chunkSize));
    start += chunkSize;
  }
  return chunks;
}

// getembedd
async function getEmbedding(text) {
  const response = await fetch(
    `https://router.huggingface.co/hf-inference/models/${process.env.EMBED_MODEL_NAME || "sentence-transformers/all-MiniLM-L6-v2"}/pipeline/feature-extraction`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${process.env.HF_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        inputs: text,
        options: { wait_for_model: true },
      }),
    },
  );

  if (!response.ok) {
    const err = await response.text();
    throw new Error(err);
  }

  const data = await response.json();
  return Array.isArray(data[0]) ? data[0] : data;
}



// the health endpoint
app.get("/health", (req, res) => {
  res.status(200).json({ status: "ok" });
});

//storage of the embed
app.post("/upload", upload.array("files"), async (req, res) => {
  try {
    if (!req.files || req.files.length === 0)
      return res.status(400).json({ error: "No files uploaded" });

    let totalChunks = 0;

    for (const file of req.files) {
      const text = fs.readFileSync(file.path, "utf-8");
      const chunks = chunkText(text);
      console.log(`File: ${file.originalname} | Chunks: ${chunks.length}`);

      for (let i = 0; i < chunks.length; i++) {
        console.log(`Embedding chunk ${i + 1}/${chunks.length}...`);
        const embedding = await getEmbedding(chunks[i]);

        await collection.add({
          ids: [`chunk-${file.originalname}-${Date.now()}-${i}`],
          embeddings: [embedding],
          documents: [chunks[i]],
        });
      }

      totalChunks += chunks.length;
      fs.unlinkSync(file.path); 
    }

    res.json({ message: "Files processed and stored", chunks: totalChunks });
  } catch (err) {
    console.error("UPLOAD ERROR:", err.message);
    res.status(500).json({ error: err.message });
  }
});

//post end point
app.post("/chat", async (req, res) => {
  try {
    const { query } = req.body;
    if (!query) return res.status(400).json({ error: "No query provided" });

    const queryEmbedding = await getEmbedding(query);

  
    const results = await collection.query({
      queryEmbeddings: [queryEmbedding],
      nResults: 3,
    });

    const context = results.documents[0].join("\n\n");
    console.log("Retrieved context:\n", context);

    // chat
    const prompt = `You are a helpful assistant. Use the context below to answer the question.

Context:
${context}

Question: ${query}

Answer:`;

    const result = await gemini.generateContent(prompt);
    const answer = result.response.text();

    res.json({ answer, context: results.documents[0] });
  } catch (err) {
    console.error("CHAT ERROR:", err.message);
    res.status(500).json({ error: err.message });
  }
});


app.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});
